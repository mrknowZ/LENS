"""LENS-Forensics application inference, visualization, and reporting helpers."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lens import (
    load_config,
    load_rgb_image,
    prepare_image_no_resample,
)
from lens.stage0_covariates import Stage0Covariates, extract_stage0_covariates
from lens.stage1_c1_npr import extract_c1_npr
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage1_c3_noise import extract_c3_noise
from lens.stage1_c4_vae import extract_c4_vae
from lens.stage2_patch_scorer import PatchScorer, build_patch_labels
from lens.stage3_pooling import pool_patch_scores
from lens.stage4_localization import localize_edits
from lens.stage5_calibration import (
    TRIAGE_CLASSES,
    Stage5Calibrator,
    extract_sparsity_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
DEFAULT_FEATURES_DIR = PROJECT_ROOT / "data" / "features"

_ARTIFACT_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}


def _sanitize_patch_size(patch_size: int) -> int:
    p = int(patch_size)
    if p not in (4, 8, 16):
        raise ValueError(f"patch_size must be one of {{4, 8, 16}}, got {patch_size}")
    return p


def _extract_cpu_channels(
    rgb: np.ndarray,
    cov: Stage0Covariates,
    patch_size: int,
    c4_cache_path: Optional[Union[str, Path]] = None,
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract C1-C3 CPU channels (plus optional cached C4) with zero 224x224 resampling."""
    h, w = rgb.shape[:2]
    target_size = 512 if max(h, w) > 1024 else None
    prepared_rgb, orig_hw = prepare_image_no_resample(
        rgb, target_size=target_size, patch_size=patch_size
    )

    c1 = extract_c1_npr(prepared_rgb, patch_size=patch_size)
    c2 = extract_c2_frequency(prepared_rgb, patch_size=patch_size, jpeg_qf=cov.jpeg_qf)
    c3 = extract_c3_noise(prepared_rgb, patch_size=patch_size)

    grid_shape = c1["grid_shape"]
    if c2["grid_shape"] != grid_shape or c3["grid_shape"] != grid_shape:
        raise RuntimeError(
            f"Channel grid mismatch: c1={grid_shape}, c2={c2['grid_shape']}, c3={c3['grid_shape']}"
        )

    c4: Dict[str, Any] = {
        "available": False,
        "features": None,
        "grid_shape": grid_shape,
        "feature_names": [],
        "channel": "c4_vae",
        "reason": "C4 cache not configured",
    }
    if c4_cache_path is not None and Path(c4_cache_path).exists():
        c4 = extract_c4_vae(
            prepared_rgb,
            patch_size=patch_size,
            cache_path=c4_cache_path,
            sample_id=sample_id,
            allow_model_load=False,
        )

    return {
        "prepared_rgb": prepared_rgb,
        "original_hw": orig_hw,
        "c1_npr": c1,
        "c2_frequency": c2,
        "c3_noise": c3,
        "c4_vae": c4,
        "grid_shape": grid_shape,
    }


def _compute_channel_anomaly_map(
    channel_features: np.ndarray,
    grid_shape: Tuple[int, int],
    scaler_mean: Optional[np.ndarray] = None,
    scaler_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a bounded [0, 1] per-patch spatial energy map for a single channel."""
    feats = np.nan_to_num(np.asarray(channel_features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if feats.size == 0:
        return np.zeros(grid_shape, dtype=np.float32)

    if scaler_mean is not None and scaler_scale is not None and scaler_mean.shape[0] == feats.shape[1]:
        denom = np.maximum(np.asarray(scaler_scale, dtype=np.float32), 1e-6)
        z = (feats - np.asarray(scaler_mean, dtype=np.float32)) / denom
    else:
        med = np.median(feats, axis=0, keepdims=True)
        mad = np.median(np.abs(feats - med), axis=0, keepdims=True) * 1.4826
        denom = np.maximum(mad, np.std(feats, axis=0, keepdims=True) + 1e-6)
        z = (feats - med) / np.maximum(denom, 1e-6)

    rms = np.sqrt(np.mean(z * z, axis=1))
    norm_map = 1.0 - np.exp(-rms / 2.5)
    return np.clip(norm_map, 0.0, 1.0).reshape(grid_shape).astype(np.float32)


def _bootstrap_cpu_artifacts(
    patch_size: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit lightweight CPU Stage 2 PatchScorer and Stage 5 Stage5Calibrator on local benchmark."""
    from data_pipeline.datasets import build_local_camera_benchmark, split_by_source_image_id

    seed = int(config.get("project", {}).get("seeds", [42])[0])
    model_type = str(config.get("stage2_scorer", {}).get("model_type", "lightgbm"))
    ring_radius = int(config.get("stage2_scorer", {}).get("boundary_ring_radius", 8))
    topk_alpha = float(config.get("stage3_pooling", {}).get("topk_alpha", 0.05))
    pooling_method = str(config.get("stage3_pooling", {}).get("method", "topk"))
    conformal_alpha = float(config.get("stage5_calibration", {}).get("conformal_alpha", 0.05))
    qf_bins = list(config.get("stage5_calibration", {}).get("qf_bins", [0, 60, 80, 101]))
    min_jpeg_qf = float(config.get("stage0_covariates", {}).get("min_jpeg_qf", 40.0))
    min_lap_var = float(config.get("stage0_covariates", {}).get("min_laplacian_var", 15.0))

    records = build_local_camera_benchmark(n_sources=28, seed=seed)
    splits = split_by_source_image_id(
        records, train_ratio=0.5, cal_ratio=0.4, test_ratio=0.1, seed=seed
    )

    X_train: List[np.ndarray] = []
    y_train: List[np.ndarray] = []
    feature_names: List[str] = []
    channel_dims: Dict[str, int] = {}

    for rec in splits["train"]:
        if rec.triage_class not in ("Unaltered", "AI-Edited", "Fully AI-Generated"):
            continue
        rgb = rec.image_array if rec.image_array is not None else load_rgb_image(rec.image_path)
        cov = extract_stage0_covariates(rgb, config=config)
        extracted = _extract_cpu_channels(rgb, cov, patch_size=patch_size)
        feats = np.concatenate(
            [
                extracted["c1_npr"]["features"],
                extracted["c2_frequency"]["features"],
                extracted["c3_noise"]["features"],
            ],
            axis=1,
        ).astype(np.float32)
        if not feature_names:
            feature_names = (
                list(extracted["c1_npr"]["feature_names"])
                + list(extracted["c2_frequency"]["feature_names"])
                + list(extracted["c3_noise"]["feature_names"])
            )
            channel_dims = {
                "c1_npr": len(extracted["c1_npr"]["feature_names"]),
                "c2_frequency": len(extracted["c2_frequency"]["feature_names"]),
                "c3_noise": len(extracted["c3_noise"]["feature_names"]),
            }
        if rec.mask_array is not None and np.any(rec.mask_array > 0):
            labels = build_patch_labels(
                rec.mask_array,
                patch_size=patch_size,
                boundary_ring_radius=ring_radius,
            ).reshape(-1)
        else:
            labels = np.zeros(feats.shape[0], dtype=np.int64)
        X_train.append(feats)
        y_train.append(labels)

    scorer = PatchScorer(model_type=model_type, seed=seed)
    scorer.fit(np.vstack(X_train), np.concatenate(y_train))

    cal_scores: List[float] = []
    cal_labels: List[int] = []
    cal_qfs: List[float] = []
    cal_maps: List[np.ndarray] = []
    cal_triage: List[str] = []

    for rec in splits["cal"]:
        rgb = rec.image_array if rec.image_array is not None else load_rgb_image(rec.image_path)
        cov = extract_stage0_covariates(rgb, config=config)
        extracted = _extract_cpu_channels(rgb, cov, patch_size=patch_size)
        feats = np.concatenate(
            [
                extracted["c1_npr"]["features"],
                extracted["c2_frequency"]["features"],
                extracted["c3_noise"]["features"],
            ],
            axis=1,
        ).astype(np.float32)
        score_map = scorer.predict_patch_map(feats, extracted["grid_shape"])
        pooled = pool_patch_scores(
            score_map,
            method=pooling_method,
            alpha=topk_alpha,
            image=extracted["prepared_rgb"],
            patch_size=patch_size,
        )
        cal_scores.append(pooled)
        cal_labels.append(1 if rec.triage_class in ("AI-Edited", "Fully AI-Generated") else 0)
        cal_qfs.append(cov.jpeg_qf)
        cal_maps.append(score_map)
        cal_triage.append(rec.triage_class)

    calibrator = Stage5Calibrator(
        conformal_alpha=conformal_alpha,
        qf_bins=qf_bins,
        min_jpeg_qf=min_jpeg_qf,
        min_laplacian_var=min_lap_var,
    )
    calibrator.fit(
        scores=np.asarray(cal_scores, dtype=np.float32),
        labels=np.asarray(cal_labels, dtype=np.int64),
        jpeg_qfs=np.asarray(cal_qfs, dtype=np.float32),
        score_maps=cal_maps,
        triage_labels=cal_triage,
    )

    return {
        "scorer": scorer,
        "calibrator": calibrator,
        "metadata": {
            "source": "bootstrap_local_benchmark",
            "patch_size": patch_size,
            "model_type": model_type,
            "tau": 0.5,
            "topk_alpha": topk_alpha,
            "min_component_area": int(config.get("stage4_localization", {}).get("min_component_area", 32)),
            "channels": ["c1_npr", "c2_frequency", "c3_noise"],
            "channel_dims": channel_dims,
            "feature_names": feature_names,
            "n_features": scorer.n_features_in_,
        },
        "loaded_from_disk": False,
    }


def load_or_bootstrap_artifacts(
    models_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 8,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load persisted Stage 2 & Stage 5 models from disk or bootstrap-fit cleanly on CPU."""
    cfg = config if config is not None else load_config()
    p = _sanitize_patch_size(patch_size)
    m_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    cache_key = (str(m_dir.resolve()), p)
    if cache_key in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[cache_key]

    meta_path = m_dir / "model_metadata.json"
    cal_path = m_dir / "stage5_calibrator.pkl"
    specific_scorer = m_dir / f"patch_scorer_p{p}.pkl"
    default_scorer = m_dir / "patch_scorer.pkl"

    scorer_path: Optional[Path] = None
    if specific_scorer.exists():
        scorer_path = specific_scorer
    elif default_scorer.exists() and meta_path.exists():
        try:
            meta_check = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta_check.get("patch_size", 8)) == p:
                scorer_path = default_scorer
        except Exception:
            scorer_path = None
    elif default_scorer.exists() and p == int(cfg.get("stage1_channels", {}).get("patch_size", 8)):
        scorer_path = default_scorer

    if scorer_path is not None and cal_path.exists():
        try:
            scorer = PatchScorer.load(scorer_path)
            calibrator = Stage5Calibrator.load(cal_path)
            meta: Dict[str, Any] = {}
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.setdefault("source", "pretrained_disk")
            meta["patch_size"] = p
            meta.setdefault("model_type", scorer.model_type)
            meta.setdefault("tau", 0.5)
            meta.setdefault("topk_alpha", float(cfg.get("stage3_pooling", {}).get("topk_alpha", 0.05)))
            meta.setdefault(
                "min_component_area",
                int(cfg.get("stage4_localization", {}).get("min_component_area", 32)),
            )
            meta.setdefault("channels", ["c1_npr", "c2_frequency", "c3_noise"])
            bundle = {
                "scorer": scorer,
                "calibrator": calibrator,
                "metadata": meta,
                "loaded_from_disk": True,
            }
            _ARTIFACT_CACHE[cache_key] = bundle
            return bundle
        except Exception:
            pass

    bundle = _bootstrap_cpu_artifacts(patch_size=p, config=cfg)
    _ARTIFACT_CACHE[cache_key] = bundle
    return bundle


def encode_png_base64(image_u8: np.ndarray) -> str:
    """Encode an HxW or HxWx3 uint8 RGB/grayscale array as a base64 PNG string."""
    arr = np.asarray(image_u8)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_heatmap_rgb(heatmap: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Upsample a [0, 1] heatmap to target_hw and apply Inferno colormap as uint8 RGB."""
    h, w = int(target_hw[0]), int(target_hw[1])
    hm = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    hm = np.clip(hm, 0.0, 1.0)
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    u8 = np.clip(np.rint(hm * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_localization_overlay(
    rgb: np.ndarray,
    heatmap: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend RGB image with Inferno anomaly heatmap and green/cyan edit contours."""
    h, w = rgb.shape[:2]
    cmap_rgb = render_heatmap_rgb(heatmap, (h, w)).astype(np.float32)
    base = np.asarray(rgb, dtype=np.float32)
    blended = (1.0 - alpha) * base + alpha * cmap_rgb
    out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if np.any(mask_u8):
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 180), thickness=2)
    return out


def _read_image_preserving_metadata(
    image_or_bytes: Union[str, Path, np.ndarray, bytes],
    filename: Optional[str] = None,
) -> Tuple[Optional[Path], np.ndarray, Optional[Path]]:
    """Return (path_for_stage0_or_None, rgb_array, temp_path_to_cleanup)."""
    if isinstance(image_or_bytes, (str, Path)):
        p = Path(image_or_bytes)
        return p, load_rgb_image(p), None

    if isinstance(image_or_bytes, np.ndarray):
        return None, load_rgb_image(image_or_bytes), None

    raw = bytes(image_or_bytes)
    suffix = Path(filename).suffix.lower() if filename else ""
    if suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        suffix = ".jpg" if raw[:2] == b"\xff\xd8" else ".png"

    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(raw)
        tmp.flush()
    finally:
        tmp.close()
    tmp_path = Path(tmp.name)
    rgb = load_rgb_image(tmp_path)
    return tmp_path, rgb, tmp_path


def run_forensic_analysis(
    image_input: Union[str, Path, np.ndarray, bytes],
    filename: Optional[str] = None,
    tau: Optional[float] = None,
    topk_alpha: Optional[float] = None,
    patch_size: Optional[int] = None,
    min_component_area: Optional[int] = None,
    models_dir: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    c4_cache_path: Optional[Union[str, Path]] = None,
    sample_id: Optional[str] = None,
    include_base64: bool = True,
) -> Dict[str, Any]:
    """Execute the full Stage 0 -> Stage 5 LENS pipeline on a single input image."""
    cfg = config if config is not None else load_config()
    p = _sanitize_patch_size(
        patch_size if patch_size is not None else int(cfg.get("stage1_channels", {}).get("patch_size", 8))
    )
    artifacts = load_or_bootstrap_artifacts(models_dir=models_dir, patch_size=p, config=cfg)
    meta = artifacts["metadata"]

    tau_val = float(tau if tau is not None else meta.get("tau", 0.5))
    alpha_val = float(
        topk_alpha
        if topk_alpha is not None
        else cfg.get("stage3_pooling", {}).get("topk_alpha", 0.05)
    )
    alpha_val = float(np.clip(alpha_val, 1e-4, 1.0))
    min_area_val = int(
        min_component_area
        if min_component_area is not None
        else cfg.get("stage4_localization", {}).get("min_component_area", 32)
    )
    gf_radius = int(cfg.get("stage4_localization", {}).get("guided_filter_radius", 8))
    gf_eps = float(cfg.get("stage4_localization", {}).get("guided_filter_eps", 0.01))
    pooling_method = str(cfg.get("stage3_pooling", {}).get("method", "topk"))

    if c4_cache_path is None:
        default_c4 = DEFAULT_FEATURES_DIR / "c4_vae_features.npz"
        if default_c4.exists():
            c4_cache_path = default_c4

    tmp_path: Optional[Path] = None
    try:
        stage0_source, rgb, tmp_path = _read_image_preserving_metadata(image_input, filename=filename)

        t_total_0 = time.perf_counter()

        t0 = time.perf_counter()
        cov = extract_stage0_covariates(
            stage0_source if stage0_source is not None else rgb,
            config=cfg,
        )
        t_stage0_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        extracted = _extract_cpu_channels(
            rgb,
            cov=cov,
            patch_size=p,
            c4_cache_path=c4_cache_path,
            sample_id=sample_id,
        )
        t_stage1_ms = (time.perf_counter() - t1) * 1000.0

        prepared_rgb = extracted["prepared_rgb"]
        grid_shape = extracted["grid_shape"]
        c1 = extracted["c1_npr"]
        c2 = extracted["c2_frequency"]
        c3 = extracted["c3_noise"]
        c4 = extracted["c4_vae"]

        scorer: PatchScorer = artifacts["scorer"]
        calibrator: Stage5Calibrator = artifacts["calibrator"]

        cpu_feats = np.concatenate(
            [c1["features"], c2["features"], c3["features"]], axis=1
        ).astype(np.float32)

        # Include C4 features only if both C4 cache is available and scorer expects them
        if (
            c4.get("available")
            and c4.get("features") is not None
            and scorer.n_features_in_ == cpu_feats.shape[1] + c4["features"].shape[1]
        ):
            all_feats = np.concatenate([cpu_feats, c4["features"]], axis=1).astype(np.float32)
        else:
            all_feats = cpu_feats

        t2 = time.perf_counter()
        score_map = scorer.predict_patch_map(all_feats, grid_shape)
        t_stage2_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        anomaly_score = float(
            pool_patch_scores(
                score_map,
                method=pooling_method,
                alpha=alpha_val,
                image=prepared_rgb,
                patch_size=p,
            )
        )
        t_stage3_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        loc = localize_edits(
            score_map=score_map,
            rgb_image=prepared_rgb,
            tau=tau_val,
            guided_filter_radius=gf_radius,
            guided_filter_eps=gf_eps,
            min_component_area=min_area_val,
        )
        t_stage4_ms = (time.perf_counter() - t4) * 1000.0

        t5 = time.perf_counter()
        stage5_out = calibrator.predict_one(
            anomaly_score=anomaly_score,
            score_map=score_map,
            covariates=cov,
            heatmap=loc["heatmap"],
        )
        sparsity = stage5_out.get("sparsity") or extract_sparsity_features(
            score_map, heatmap=loc["heatmap"]
        )
        t_stage5_ms = (time.perf_counter() - t5) * 1000.0

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Build per-channel spatial anomaly maps using scaler statistics when aligned
    scaler_mean = getattr(scorer.scaler, "mean_", None)
    scaler_scale = getattr(scorer.scaler, "scale_", None)
    d1 = c1["features"].shape[1]
    d2 = c2["features"].shape[1]
    d3 = c3["features"].shape[1]
    can_slice_scaler = (
        scaler_mean is not None
        and scaler_scale is not None
        and len(scaler_mean) >= d1 + d2 + d3
    )

    ch_maps: Dict[str, np.ndarray] = {
        "c1_npr": _compute_channel_anomaly_map(
            c1["features"],
            grid_shape,
            scaler_mean[:d1] if can_slice_scaler else None,
            scaler_scale[:d1] if can_slice_scaler else None,
        ),
        "c2_frequency": _compute_channel_anomaly_map(
            c2["features"],
            grid_shape,
            scaler_mean[d1 : d1 + d2] if can_slice_scaler else None,
            scaler_scale[d1 : d1 + d2] if can_slice_scaler else None,
        ),
        "c3_noise": _compute_channel_anomaly_map(
            c3["features"],
            grid_shape,
            scaler_mean[d1 + d2 : d1 + d2 + d3] if can_slice_scaler else None,
            scaler_scale[d1 + d2 : d1 + d2 + d3] if can_slice_scaler else None,
        ),
    }

    if c4.get("available") and c4.get("features") is not None:
        ch_maps["c4_vae"] = _compute_channel_anomaly_map(c4["features"], grid_shape)

    channels_summary: Dict[str, Dict[str, Any]] = {}
    for ch_key, ch_data in [("c1_npr", c1), ("c2_frequency", c2), ("c3_noise", c3)]:
        m = ch_maps[ch_key]
        channels_summary[ch_key] = {
            "available": True,
            "feature_dim": int(ch_data["features"].shape[1]),
            "grid_shape": [int(grid_shape[0]), int(grid_shape[1])],
            "mean": float(np.mean(m)),
            "max": float(np.max(m)),
            "std": float(np.std(m)),
        }

    if "c4_vae" in ch_maps:
        m4 = ch_maps["c4_vae"]
        channels_summary["c4_vae"] = {
            "available": True,
            "feature_dim": int(c4["features"].shape[1]),
            "grid_shape": [int(grid_shape[0]), int(grid_shape[1])],
            "mean": float(np.mean(m4)),
            "max": float(np.max(m4)),
            "std": float(np.std(m4)),
        }
    else:
        channels_summary["c4_vae"] = {
            "available": False,
            "reason": str(c4.get("reason", "C4 VAE cache unavailable on CPU")),
        }

    h_img, w_img = prepared_rgb.shape[:2]
    overlay_rgb = render_localization_overlay(
        prepared_rgb, loc["heatmap"], loc["binary_mask"]
    )
    fused_rgb = render_heatmap_rgb(loc["heatmap"], (h_img, w_img))
    binary_u8 = (loc["binary_mask"].astype(np.uint8)) * 255

    heatmaps_b64: Dict[str, str] = {}
    channel_rgb_arrays: Dict[str, np.ndarray] = {}
    for ch_key, ch_map in ch_maps.items():
        ch_rgb = render_heatmap_rgb(ch_map, (h_img, w_img))
        channel_rgb_arrays[ch_key] = ch_rgb
        if include_base64:
            heatmaps_b64[ch_key] = encode_png_base64(ch_rgb)

    if include_base64:
        heatmaps_b64["fused_heatmap"] = encode_png_base64(fused_rgb)
        heatmaps_b64["localization_overlay"] = encode_png_base64(overlay_rgb)
        heatmaps_b64["binary_mask"] = encode_png_base64(binary_u8)

    conformal_p = float(
        stage5_out.get(
            "conformal_p_value",
            max(
                float(stage5_out.get("p_authentic", 0.0)),
                float(stage5_out.get("p_edited", 0.0)),
            ),
        )
    )
    triage_probs = {
        cls_name: float(stage5_out.get("triage_probabilities", {}).get(cls_name, 0.0))
        for cls_name in TRIAGE_CLASSES
    }

    return {
        "covariates": cov.to_dict(),
        "channels": channels_summary,
        "heatmaps": heatmaps_b64,
        "anomaly_score": float(anomaly_score),
        "calibrated_prob": float(stage5_out["calibrated_prob"]),
        "conformal_p_value": conformal_p,
        "conformal_p_values": {
            "authentic": float(stage5_out.get("p_authentic", 0.0)),
            "edited": float(stage5_out.get("p_edited", 0.0)),
        },
        "conformal_prediction_set": list(stage5_out.get("conformal_set", [])),
        "conformal_confidence": float(stage5_out.get("conformal_confidence", 0.0)),
        "abstain_flag": bool(stage5_out["abstain_flag"]),
        "abstain_reason": stage5_out.get("abstain_reason"),
        "triage_label": str(stage5_out["triage_label"]),
        "triage_probabilities": triage_probs,
        "sparsity": {k: float(v) for k, v in sparsity.items()},
        "edited_area_ratio": float(loc["edited_area_ratio"]),
        "num_components": int(loc["num_components"]),
        "latency_ms": float(total_ms),
        "stage_timings_ms": {
            "stage0_covariates": round(t_stage0_ms, 3),
            "stage1_channels": round(t_stage1_ms, 3),
            "stage2_scorer": round(t_stage2_ms, 3),
            "stage3_pooling": round(t_stage3_ms, 3),
            "stage4_localization": round(t_stage4_ms, 3),
            "stage5_calibration": round(t_stage5_ms, 3),
        },
        "parameters": {
            "tau": tau_val,
            "topk_alpha": alpha_val,
            "patch_size": p,
            "min_component_area": min_area_val,
            "image_shape": [int(h_img), int(w_img)],
            "model_source": str(meta.get("source", "unknown")),
            "model_type": str(meta.get("model_type", scorer.model_type)),
        },
        # Non-JSON visual arrays stripped before API JSON response
        "_arrays": {
            "prepared_rgb": prepared_rgb,
            "score_map": score_map,
            "fused_heatmap": loc["heatmap"],
            "fused_heatmap_rgb": fused_rgb,
            "localization_overlay": overlay_rgb,
            "binary_mask": loc["binary_mask"],
            "channel_heatmaps_rgb": channel_rgb_arrays,
        },
    }


def strip_internal_arrays(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serializable copy of run_forensic_analysis output."""
    return {k: v for k, v in result.items() if k != "_arrays"}


def create_viva_demo_presets() -> Dict[str, Dict[str, Any]]:
    """Build deterministic demo PNG/JPEG presets from local camera benchmark samples."""
    from data_pipeline.datasets import build_local_camera_benchmark

    records = build_local_camera_benchmark(n_sources=12, seed=42)
    unaltered = next(r for r in records if r.triage_class == "Unaltered")
    small_edits = [
        r
        for r in records
        if r.triage_class == "AI-Edited" and 0.005 <= r.mask_area_ratio <= 0.03
    ]
    if not small_edits:
        small_edits = [r for r in records if r.triage_class == "AI-Edited"]
    edited = small_edits[0]

    def _to_bytes(arr: np.ndarray, fmt: str, **save_kwargs: Any) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format=fmt, **save_kwargs)
        return buf.getvalue()

    return {
        "Unaltered Photo": {
            "filename": f"{unaltered.sample_id}.png",
            "bytes": _to_bytes(unaltered.image_array, "PNG"),
            "description": "Authentic synthetic-camera reference photograph (PNG, unaltered).",
        },
        "Small-Area AI Edit (<=3%)": {
            "filename": f"{edited.sample_id}.png",
            "bytes": _to_bytes(edited.image_array, "PNG"),
            "description": (
                f"Localized generative edit ({edited.mask_area_ratio * 100:.2f}% area, "
                f"bin {edited.area_bin})."
            ),
        },
        "Heavily JPEG-Compressed (QF=15)": {
            "filename": f"{edited.sample_id}_qf15.jpg",
            "bytes": _to_bytes(edited.image_array, "JPEG", quality=15),
            "description": "Severely re-compressed JPEG (QF=15) expected to trigger Stage 5 abstention.",
        },
    }


def build_forensic_pdf_report(
    analysis: Dict[str, Any],
    rgb_image: np.ndarray,
    filename: str = "sample_image",
) -> bytes:
    """Render a printable single-page forensic screening PDF report using Matplotlib."""
    arrays = analysis.get("_arrays", {})
    fused_rgb = arrays.get("fused_heatmap_rgb")
    overlay_rgb = arrays.get("localization_overlay")
    binary_mask = arrays.get("binary_mask")

    cov = analysis["covariates"]
    sparsity = analysis["sparsity"]
    triage_probs = analysis["triage_probabilities"]

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(11.0, 8.5), dpi=150)
        fig.patch.set_facecolor("white")

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        fig.suptitle(
            "LENS-Forensics — Automated Screening Report",
            fontsize=15,
            fontweight="bold",
            y=0.97,
        )
        fig.text(
            0.5,
            0.935,
            f"Sample: {filename}   |   Generated: {ts}   |   Latency: {analysis['latency_ms']:.1f} ms",
            ha="center",
            fontsize=9,
            color="#444444",
        )

        if analysis["abstain_flag"]:
            verdict_text = f"INCONCLUSIVE — DEGRADED INPUT ({analysis.get('abstain_reason') or 'Abstained'})"
            verdict_color = "#b45309"
            verdict_bg = "#fef3c7"
        else:
            verdict_text = (
                f"Triage: {analysis['triage_label']}  |  "
                f"Calibrated P(AI): {analysis['calibrated_prob']:.3f}  |  "
                f"Edited Area: {analysis['edited_area_ratio'] * 100:.2f}%"
            )
            verdict_color = "#991b1b" if analysis["triage_label"] in ("AI-Edited", "Fully AI-Generated") else "#166534"
            verdict_bg = "#fee2e2" if analysis["triage_label"] in ("AI-Edited", "Fully AI-Generated") else "#dcfce7"

        fig.text(
            0.5,
            0.895,
            verdict_text,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=verdict_color,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=verdict_bg, edgecolor=verdict_color, linewidth=1.2),
        )

        # Top visual row: 4 image panels
        panels = [
            ("Input RGB", rgb_image, None),
            ("Fused Anomaly Heatmap", fused_rgb if fused_rgb is not None else rgb_image, None),
            ("RGB-Guided Overlay", overlay_rgb if overlay_rgb is not None else rgb_image, None),
            ("Binary Edit Mask", binary_mask if binary_mask is not None else np.zeros(rgb_image.shape[:2]), "gray"),
        ]
        for idx, (title, img_arr, cmap) in enumerate(panels):
            ax = fig.add_axes([0.05 + idx * 0.232, 0.49, 0.21, 0.34])
            ax.imshow(img_arr, cmap=cmap)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.axis("off")

        # Bottom-left: Triage probabilities bar chart
        ax_bar = fig.add_axes([0.08, 0.10, 0.38, 0.30])
        classes = list(TRIAGE_CLASSES)
        vals = [float(triage_probs.get(c, 0.0)) for c in classes]
        colors = ["#16a34a", "#dc2626", "#ea580c", "#2563eb"]
        y_pos = np.arange(len(classes))
        ax_bar.barh(y_pos, vals, color=colors, alpha=0.88)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(classes, fontsize=8.5)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0.0, 1.05)
        ax_bar.set_xlabel("Probability", fontsize=8.5)
        ax_bar.set_title("Stage 5: 4-Class Forensic Triage", fontsize=10, fontweight="bold")
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
        for y_i, v in enumerate(vals):
            ax_bar.text(min(v + 0.02, 0.96), y_i, f"{v:.3f}", va="center", fontsize=8)

        # Bottom-right: Stage 0 covariates & sparsity summary box
        ax_txt = fig.add_axes([0.52, 0.08, 0.44, 0.34])
        ax_txt.axis("off")
        summary_lines = [
            "Stage 0 Intake & Quality Covariates",
            f"  - JPEG Quality Factor: {cov['jpeg_qf']:.1f}",
            f"  - Laplacian Blur Var:  {cov['laplacian_var']:.2f}",
            f"  - Haar Noise MAD:      {cov['wavelet_noise_mad']:.3f}",
            f"  - Chroma Blockiness:   {cov['chroma_blockiness']:.3f}",
            f"  - EXIF / C2PA Present: {cov['has_exif']} / {cov['has_c2pa']}",
            "",
            "Stage 3-5 Scores & Spatial Sparsity",
            f"  - Top-k Anomaly Score: {analysis['anomaly_score']:.4f}",
            f"  - Conformal p-value:   {analysis['conformal_p_value']:.4f}",
            f"  - Gini Coefficient:    {sparsity.get('gini', 0.0):.4f}",
            f"  - Top-1% Energy Frac:  {sparsity.get('top1_energy_fraction', 0.0):.4f}",
            f"  - Components / Area:   {analysis['num_components']} / {analysis['edited_area_ratio']*100:.2f}%",
        ]
        ax_txt.text(
            0.02,
            0.96,
            "\n".join(summary_lines),
            va="top",
            ha="left",
            family="monospace",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return buf.getvalue()
