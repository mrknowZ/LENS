"""Streamlit live viva forensic screening workbench for LENS-Forensics."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_MODELS_DIR,
    build_forensic_pdf_report,
    create_viva_demo_presets,
    load_or_bootstrap_artifacts,
    run_forensic_analysis,
    strip_internal_arrays,
)
from lens import load_config, load_rgb_image
from lens.stage0_covariates import extract_stage0_covariates
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage2_patch_scorer import PatchScorer
from lens.stage3_pooling import make_pooler
from lens.stage5_calibration import TRIAGE_CLASSES


@st.cache_resource
def _get_cached_presets() -> Dict[str, Dict[str, Any]]:
    return create_viva_demo_presets()


@st.cache_resource
def _warm_local_models(patch_size: int) -> Dict[str, Any]:
    cfg = load_config()
    return load_or_bootstrap_artifacts(
        models_dir=DEFAULT_MODELS_DIR,
        patch_size=patch_size,
        config=cfg,
    )


def _decode_b64_image(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img)


def _analyze_via_api(
    api_url: str,
    image_bytes: bytes,
    filename: str,
    tau: float,
    topk_alpha: float,
    patch_size: int,
    min_component_area: int,
) -> Dict[str, Any]:
    import httpx

    endpoint = api_url.rstrip("/") + "/analyze"
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            endpoint,
            files={"file": (filename, image_bytes, "application/octet-stream")},
            data={
                "tau": str(tau),
                "topk_alpha": str(topk_alpha),
                "patch_size": str(patch_size),
                "min_component_area": str(min_component_area),
            },
        )
        resp.raise_for_status()
        payload = resp.json()

    # Rehydrate RGB arrays from base64 PNGs so visualizers and PDF export work identically.
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        rgb = load_rgb_image(pil_img)

    heatmaps = payload.get("heatmaps", {})
    channel_rgb: Dict[str, np.ndarray] = {}
    for ch_key in ("c1_npr", "c2_frequency", "c3_noise", "c4_vae"):
        if ch_key in heatmaps:
            channel_rgb[ch_key] = _decode_b64_image(heatmaps[ch_key])

    fused_rgb = (
        _decode_b64_image(heatmaps["fused_heatmap"])
        if "fused_heatmap" in heatmaps
        else rgb
    )
    overlay_rgb = (
        _decode_b64_image(heatmaps["localization_overlay"])
        if "localization_overlay" in heatmaps
        else rgb
    )
    binary_mask = (
        (_decode_b64_image(heatmaps["binary_mask"]) > 127).astype(np.uint8)
        if "binary_mask" in heatmaps
        else np.zeros(rgb.shape[:2], dtype=np.uint8)
    )

    payload["_arrays"] = {
        "prepared_rgb": rgb,
        "fused_heatmap_rgb": fused_rgb,
        "localization_overlay": overlay_rgb,
        "binary_mask": binary_mask,
        "channel_heatmaps_rgb": channel_rgb,
    }
    return payload


def _plot_triage_bars(triage_probs: Dict[str, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=130)
    classes = list(TRIAGE_CLASSES)
    vals = [float(triage_probs.get(c, 0.0)) for c in classes]
    colors = ["#16a34a", "#dc2626", "#ea580c", "#2563eb"]
    y_pos = np.arange(len(classes))
    ax.barh(y_pos, vals, color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Posterior Probability", fontsize=9)
    ax.set_title("Stage 5: 4-Class Forensic Triage", fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for idx, val in enumerate(vals):
        ax.text(min(val + 0.02, 0.96), idx, f"{val:.3f}", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def frequency_screen(folder: Path) -> None:
    metrics = json.loads((folder / "metrics.json").read_text())
    evaluation = json.loads((folder / "evaluation.json").read_text())
    threshold = evaluation["C2"]["threshold"]
    st.caption("Native-resolution frequency detector · OpenSDID SD1.5 · Image-level screening")
    left, middle, right = st.columns(3)
    left.metric("Test AUROC", f"{metrics['test_all']['C2']['auc']:.3f}")
    middle.metric("Small-edit AUROC (≤5%)", f"{metrics['test_small']['C2']['auc']:.3f}")
    right.metric("Test accuracy", f"{evaluation['C2']['accuracy']:.2%}")
    with np.load(folder / "scores.npz") as data:
        test = data["splits"] == "test"
        real = test & (data["labels"] == 0)
        small = test & (data["labels"] == 1) & (data["areas"] <= .05)
        flagged = data["C2"] >= threshold
        st.caption(f"At the validation threshold, the detector flagged {sum(flagged & small)} of "
                   f"{sum(small)} small edits and {sum(flagged & real)} of {sum(real)} authentic images.")
    upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"])
    examples = {"Select a test example": None}
    manifest = PROJECT_ROOT / "data/expanded/manifest.json"
    if manifest.exists():
        for row in json.loads(manifest.read_text()):
            if row["split"] != "test" or "shard" not in row:
                continue
            if row["triage_class"] == "AI-Edited" and row["mask_area_ratio"] > .05:
                continue
            examples.setdefault(row["triage_class"], row)
            if len(examples) == 4:
                break
    choice = st.selectbox("Or check a held-out example", list(examples))
    example = examples[choice]
    if upload is None and example is None:
        return
    try:
        source = upload if upload is not None else PROJECT_ROOT / example["image_path"]
        with Image.open(source) as image:
            rgb = load_rgb_image(image)
    except OSError:
        st.error("Could not open the image. Choose another file.")
        return
    quality = extract_stage0_covariates(rgb)
    features = extract_c2_frequency(rgb, patch_size=8, jpeg_qf=quality.jpeg_qf)
    scorer = PatchScorer.load(folder / "c2.pkl")
    patch_map = scorer.predict_patch_map(features["features"], features["grid_shape"])
    pooling = metrics["pooling"]
    pooler = make_pooler(method=pooling["method"], alpha=pooling["topk_alpha"],
                         blur_ksize=pooling["blur_ksize"], mean_weight=pooling["mean_weight"])
    score = pooler.pool(patch_map, patch_size=8)
    preview, result = st.columns(2)
    preview.image(rgb, width="stretch")
    result.subheader("AI manipulation flagged" if score >= threshold else "Below detection threshold")
    result.metric("Detection score", f"{score:.5f}")
    result.caption(f"Validation threshold {threshold:.5f}. The score is not a calibrated probability.")
    if upload is None:
        result.write(f"Reference label · {choice}")
        result.caption(f"{example['sample_id']} · Mask area {example['mask_area_ratio']:.2%}")


def main() -> None:
    st.set_page_config(
        page_title="LENS-Forensics Screening Workbench",
        page_icon="🔍",
        layout="wide",
    )

    st.title("LENS-Forensics: Small-Area AI Edit Screening Workbench")
    expanded = PROJECT_ROOT / "outputs/expanded"
    if all((expanded / file).exists() for file in ("c2.pkl", "metrics.json", "evaluation.json", "scores.npz")):
        view = st.sidebar.radio("Analysis", ["Frequency detector", "Localization workbench"])
        if view == "Frequency detector":
            frequency_screen(expanded)
            return
    st.caption(
        "Localized Evidence for Small-Area AI Edits (<=5% edit regime) — "
        "Zero 224x224 downsampling, Top-k anti-dilution pooling, RGB-guided localization, "
        "and Quality-Mondrian conformal abstention."
    )

    cfg = load_config()
    default_p = int(cfg.get("stage1_channels", {}).get("patch_size", 8))
    default_alpha = float(cfg.get("stage3_pooling", {}).get("topk_alpha", 0.05))
    default_min_area = int(cfg.get("stage4_localization", {}).get("min_component_area", 32))

    with st.sidebar:
        st.header("Execution Mode")
        mode = st.radio(
            "Pipeline Backend",
            options=["Direct Local Pipeline (CPU)", "FastAPI Backend URL"],
            index=0,
        )
        api_url = "http://127.0.0.1:8000"
        if mode == "FastAPI Backend URL":
            api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")

        st.header("Pipeline Parameters")
        patch_size = st.selectbox("Patch Size (p x p)", options=[4, 8, 16], index=[4, 8, 16].index(default_p))
        topk_alpha = st.slider("Stage 3 Top-k Alpha", min_value=0.01, max_value=0.25, value=default_alpha, step=0.01)
        tau = st.slider("Stage 4 Localization Threshold (tau)", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        min_component_area = st.number_input(
            "Min Connected Component Area (px)", min_value=0, max_value=2000, value=default_min_area, step=8
        )

        st.header("Channel Heatmap Toggles")
        show_c1 = st.checkbox("C1: NPR (2x2 Pixel Relations)", value=True)
        show_c2 = st.checkbox("C2: 2D DCT & Haar Frequency", value=True)
        show_c3 = st.checkbox("C3: SRM Noise Residuals", value=True)
        show_c4 = st.checkbox("C4: SD-VAE LPIPS (if cached)", value=True)

    st.subheader("1. Input Image or Viva Demo Preset")
    col_up, col_presets = st.columns([1.2, 1.8])

    with col_up:
        uploaded = st.file_uploader(
            "Upload an image (PNG, JPEG, WebP, BMP, TIFF)",
            type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
        )

    presets = _get_cached_presets()
    with col_presets:
        st.write("**Quick Viva Demo Presets:**")
        p_cols = st.columns(3)
        for col, preset_name in zip(p_cols, presets.keys()):
            if col.button(preset_name, width="stretch"):
                st.session_state["demo_preset_name"] = preset_name
                st.session_state["demo_bytes"] = presets[preset_name]["bytes"]
                st.session_state["demo_filename"] = presets[preset_name]["filename"]
                st.session_state["demo_desc"] = presets[preset_name]["description"]

    active_bytes: Optional[bytes] = None
    active_name: str = "sample.png"
    active_desc: Optional[str] = None

    if uploaded is not None:
        active_bytes = uploaded.getvalue()
        active_name = uploaded.name
        active_desc = f"Uploaded image ({len(active_bytes) / 1024:.1f} KB)"
    elif "demo_bytes" in st.session_state:
        active_bytes = st.session_state["demo_bytes"]
        active_name = st.session_state.get("demo_filename", "preset.png")
        active_desc = st.session_state.get("demo_desc", st.session_state.get("demo_preset_name"))

    if active_bytes is None:
        st.info("Upload an image above or click one of the three Quick Viva Demo Presets to run screening.")
        return

    if active_desc:
        st.caption(f"Active input: `{active_name}` — {active_desc}")

    with st.spinner("Running LENS Stage 0 -> Stage 5 screening..."):
        if mode == "FastAPI Backend URL":
            try:
                analysis = _analyze_via_api(
                    api_url=api_url,
                    image_bytes=active_bytes,
                    filename=active_name,
                    tau=float(tau),
                    topk_alpha=float(topk_alpha),
                    patch_size=int(patch_size),
                    min_component_area=int(min_component_area),
                )
            except Exception as exc:
                st.error(f"FastAPI request failed ({exc}). Switching to Direct Local Pipeline.")
                _warm_local_models(int(patch_size))
                c4_cache = DEFAULT_FEATURES_DIR / "c4_vae_features.npz"
                analysis = run_forensic_analysis(
                    image_input=active_bytes,
                    filename=active_name,
                    tau=float(tau),
                    topk_alpha=float(topk_alpha),
                    patch_size=int(patch_size),
                    min_component_area=int(min_component_area),
                    models_dir=DEFAULT_MODELS_DIR,
                    config=cfg,
                    c4_cache_path=c4_cache if c4_cache.exists() else None,
                    include_base64=False,
                )
        else:
            _warm_local_models(int(patch_size))
            c4_cache = DEFAULT_FEATURES_DIR / "c4_vae_features.npz"
            analysis = run_forensic_analysis(
                image_input=active_bytes,
                filename=active_name,
                tau=float(tau),
                topk_alpha=float(topk_alpha),
                patch_size=int(patch_size),
                min_component_area=int(min_component_area),
                models_dir=DEFAULT_MODELS_DIR,
                config=cfg,
                c4_cache_path=c4_cache if c4_cache.exists() else None,
                include_base64=False,
            )

    arrays = analysis["_arrays"]
    prepared_rgb = arrays["prepared_rgb"]
    cov = analysis["covariates"]
    sparsity = analysis["sparsity"]

    # Abstention banner
    if analysis["abstain_flag"]:
        reason = analysis.get("abstain_reason") or "Severe quality degradation or conformal ambiguity"
        st.warning(f"Inconclusive — Degraded Input | {reason}", icon="⚠️")
    else:
        triage = analysis["triage_label"]
        if triage in ("AI-Edited", "Fully AI-Generated"):
            st.error(
                f"Screening Verdict: **{triage}** | Calibrated P(AI) = {analysis['calibrated_prob']:.3f} "
                f"| Edited Area = {analysis['edited_area_ratio'] * 100:.2f}%"
            )
        else:
            st.success(
                f"Screening Verdict: **{triage}** | Calibrated P(AI) = {analysis['calibrated_prob']:.3f}"
            )

    # Stage 0 Quality Diagnostics
    st.subheader("2. Stage 0 Intake & Quality Diagnostics")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("JPEG QF", f"{cov['jpeg_qf']:.1f}")
    m2.metric("Laplacian Blur Var", f"{cov['laplacian_var']:.2f}")
    m3.metric("Haar Noise MAD", f"{cov['wavelet_noise_mad']:.3f}")
    m4.metric("Chroma Blockiness", f"{cov['chroma_blockiness']:.3f}")
    m5.metric("EXIF Tags", f"{'Yes' if cov['has_exif'] else 'No'} ({cov['exif_tags_count']})")
    m6.metric("C2PA Provenance", "Present" if cov["has_c2pa"] else "Absent")
    if cov.get("warning_reasons"):
        st.caption("Quality warnings: " + "; ".join(cov["warning_reasons"]))

    # Localization & Fused Evidence
    st.subheader("3. RGB-Guided Localization & Binary Edit Mask")
    v1, v2, v3, v4 = st.columns(4)
    v1.image(prepared_rgb, caption=f"Input ({prepared_rgb.shape[1]}x{prepared_rgb.shape[0]})", width="stretch")
    v2.image(arrays["fused_heatmap_rgb"], caption="Fused Anomaly Heatmap", width="stretch")
    v3.image(arrays["localization_overlay"], caption="RGB-Guided Overlay & Contours", width="stretch")
    v4.image(
        (arrays["binary_mask"] * 255).astype(np.uint8),
        caption=f"Binary Mask ({analysis['num_components']} comp., {analysis['edited_area_ratio']*100:.2f}%)",
        width="stretch",
    )

    # Individual Channel Heatmaps
    st.subheader("4. Stage 1 Channel Anomaly Heatmaps")
    selected_channels = []
    if show_c1:
        selected_channels.append(("c1_npr", "C1: NPR (2x2 Pixel Relations)"))
    if show_c2:
        selected_channels.append(("c2_frequency", "C2: 2D DCT & Haar"))
    if show_c3:
        selected_channels.append(("c3_noise", "C3: SRM Noise Residuals"))
    if show_c4:
        selected_channels.append(("c4_vae", "C4: SD-VAE LPIPS"))

    if selected_channels:
        ch_cols = st.columns(len(selected_channels))
        ch_maps = arrays.get("channel_heatmaps_rgb", {})
        ch_stats = analysis.get("channels", {})
        for col, (ch_key, ch_title) in zip(ch_cols, selected_channels):
            info = ch_stats.get(ch_key, {})
            if ch_key in ch_maps and info.get("available", False):
                col.image(
                    ch_maps[ch_key],
                    caption=f"{ch_title} (mean={info['mean']:.3f}, max={info['max']:.3f})",
                    width="stretch",
                )
            else:
                col.info(f"{ch_title}: unavailable ({info.get('reason', 'GPU/cache absent')})")

    # Stage 5 Triage & Sparsity
    st.subheader("5. Stage 5 Calibration, Conformal Risk & Spatial Sparsity")
    t_col1, t_col2 = st.columns([1.3, 1.0])
    with t_col1:
        fig_bar = _plot_triage_bars(analysis["triage_probabilities"])
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

    with t_col2:
        s1, s2 = st.columns(2)
        s1.metric("Gini Coefficient", f"{sparsity.get('gini', 0.0):.4f}")
        s2.metric("Top-1% Energy Frac", f"{sparsity.get('top1_energy_fraction', 0.0):.4f}")
        s3, s4 = st.columns(2)
        s3.metric("Top-k Anomaly Score", f"{analysis['anomaly_score']:.4f}")
        s4.metric("Calibrated P(AI)", f"{analysis['calibrated_prob']:.4f}")
        s5, s6 = st.columns(2)
        s5.metric("Conformal p-value", f"{analysis['conformal_p_value']:.4f}")
        s6.metric("CPU Latency", f"{analysis['latency_ms']:.1f} ms")

    # Export JSON and PDF
    st.subheader("6. Export Forensic Report")
    json_payload = json.dumps(strip_internal_arrays(analysis), indent=2)
    pdf_bytes = build_forensic_pdf_report(analysis, prepared_rgb, filename=active_name)

    exp1, exp2 = st.columns(2)
    exp1.download_button(
        label="Download JSON Forensic Report",
        data=json_payload.encode("utf-8"),
        file_name=f"{Path(active_name).stem}_lens_report.json",
        mime="application/json",
        width="stretch",
    )
    exp2.download_button(
        label="Download Printable PDF Report",
        data=pdf_bytes,
        file_name=f"{Path(active_name).stem}_lens_report.pdf",
        mime="application/pdf",
        width="stretch",
    )


if __name__ == "__main__":
    main()
