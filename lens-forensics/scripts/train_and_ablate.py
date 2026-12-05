"""Multi-seed training, ablation, baseline comparison, and robustness runner for LENS."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import FrozenCLIPProbe, stratify_baseline_results
from baselines.run_aeroblade import run_aeroblade
from baselines.run_npr import run_npr
from baselines.run_trufor import run_trufor
from data_pipeline.datasets import (
    SampleRecord,
    assign_area_bin,
    build_local_camera_benchmark,
    load_autosplice,
    load_cocoglide,
    load_controlled_edits,
    split_by_source_image_id,
)
from data_pipeline.degradations import (
    apply_gaussian_blur,
    apply_illumination_shift,
    apply_jpeg_compression,
    apply_mask_occlusion,
    apply_rotation,
    apply_sensor_noise,
)
from lens import AREA_BIN_LABELS, load_config, load_rgb_image, prepare_image_no_resample
from lens.metrics import (
    bootstrap_ci,
    compute_ap,
    compute_auroc,
    compute_aurc,
    compute_balanced_accuracy,
    compute_boundary_tolerant_f1,
    compute_brier_score,
    compute_confusion_matrix,
    compute_coverage_at_risk,
    compute_ece,
    compute_iou,
    compute_pixel_f1,
    compute_risk_coverage_curve,
    compute_tpr_at_fpr,
    holm_bonferroni,
    paired_delong_test,
    paired_wilcoxon_test,
)
from lens.stage0_covariates import Stage0Covariates, extract_stage0_covariates
from lens.stage1_c1_npr import extract_c1_npr
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage1_c3_noise import extract_c3_noise
from lens.stage1_c4_vae import extract_c4_vae
from lens.stage1_c5_dino import extract_c5_dino
from lens.stage2_patch_scorer import (
    PatchScorer,
    build_patch_labels,
    sample_balanced_patch_indices,
)
from lens.stage3_pooling import (
    HybridMeanTopKPooling,
    MaxPooling,
    MeanPooling,
    SmoothedTopKPooling,
    TextureWeightedTopKPooling,
    TopKPooling,
    make_pooler,
)
from lens.stage4_localization import localize_edits, rgb_guided_filter
from lens.stage5_calibration import TRIAGE_CLASSES, Stage5Calibrator, extract_sparsity_features


BIN_NAMES: List[str] = [b[0] for b in AREA_BIN_LABELS]
SMALL_BIN_NAMES: set[str] = {"0-1%", "1-2.5%", "2.5-5%"}


def _align_mask_no_resample(
    mask: np.ndarray,
    target_size: Optional[int],
    patch_size: int,
) -> np.ndarray:
    """Align a binary mask identically to prepare_image_no_resample without interpolation."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = np.max(arr, axis=-1)
    arr = (arr > 0).astype(np.uint8)
    h, w = arr.shape[:2]

    if target_size is not None:
        if h > target_size:
            top = (h - target_size) // 2
            arr = arr[top : top + target_size, :]
        elif h < target_size:
            pad_top = (target_size - h) // 2
            pad_bot = target_size - h - pad_top
            arr = np.pad(arr, ((pad_top, pad_bot), (0, 0)), mode="constant", constant_values=0)

        h_cur, w_cur = arr.shape[:2]
        if w_cur > target_size:
            left = (w_cur - target_size) // 2
            arr = arr[:, left : left + target_size]
        elif w_cur < target_size:
            pad_left = (target_size - w_cur) // 2
            pad_right = target_size - w_cur - pad_left
            arr = np.pad(arr, ((0, 0), (pad_left, pad_right)), mode="constant", constant_values=0)

    h_out, w_out = arr.shape[:2]
    pad_h = (patch_size - (h_out % patch_size)) % patch_size
    pad_w = (patch_size - (w_out % patch_size)) % patch_size
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _compute_traditional_splice_cue(c3_features: np.ndarray) -> float:
    """Compute unsupervised local SRM noise-inconsistency cue for traditional splice triage."""
    if c3_features.size == 0:
        return 0.0
    # Columns 0..2 are SRM residual patch variances across the 3 high-pass filters.
    log_var = np.log1p(np.maximum(c3_features[:, :3], 0.0))
    med = np.median(log_var, axis=0, keepdims=True)
    mad = np.median(np.abs(log_var - med), axis=0, keepdims=True) * 1.4826
    z = np.abs(log_var - med) / np.maximum(mad, 0.08)
    patch_dev = np.sqrt(np.mean(z * z, axis=1))
    k = max(1, int(np.ceil(0.05 * patch_dev.size)))
    top_mean = float(np.mean(np.sort(patch_dev)[-k:]))
    med_val = float(np.median(patch_dev))
    return float(np.clip((top_mean - med_val) / 4.0, 0.0, 1.0))


def _load_records_from_manifest(manifest_path: Path, path_prefix: str = "") -> List[SampleRecord]:
    """Load records directly from a dataset manifest JSON (e.g. produced by colab_gpu_extract).

    ``path_prefix`` remaps the Colab ``/content/drive/MyDrive`` prefix to a local
    mount (e.g. ``G:\\My Drive`` when Google Drive for Desktop is installed).
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"--manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text())
    if not raw:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    def remap(p: Optional[str]) -> Optional[str]:
        if p and path_prefix:
            return p.replace("/content/drive/MyDrive", path_prefix).replace("/", "\\")
        return p

    records: List[SampleRecord] = []
    for r in raw:
        records.append(
            SampleRecord(
                sample_id=r["sample_id"],
                source_image_id=r["source_image_id"],
                image_path=remap(r.get("image_path")),
                mask_path=remap(r.get("mask_path")),
                label=int(r["label"]),
                triage_class=r.get("triage_class", ""),
                mask_area_ratio=float(r.get("mask_area_ratio", 0.0) or 0.0),
                area_bin=r.get("area_bin", "none"),
                generator=r.get("generator", ""),
                dataset_name=r.get("dataset_name", ""),
                split=r.get("split"),
            )
        )
    return records


def _load_records_from_dataset_dir(dataset_dir: Path) -> List[SampleRecord]:
    """Load real dataset records from controlled_edits, autosplice, and/or cocoglide."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"--dataset-dir does not exist: {dataset_dir}")

    records: List[SampleRecord] = []
    sub_loaders: List[Tuple[str, Callable[[Path], List[SampleRecord]]]] = [
        ("controlled_edits", lambda p: load_controlled_edits(p, include_arrays=False)),
        ("autosplice", lambda p: load_autosplice(p, include_arrays=False)),
        ("cocoglide", lambda p: load_cocoglide(p, include_arrays=False)),
    ]
    for sub_name, loader_fn in sub_loaders:
        sub_path = dataset_dir / sub_name
        if sub_path.is_dir():
            records.extend(loader_fn(sub_path))

    if not records:
        if (dataset_dir / "JPEG-100").is_dir() or "autosplice" in dataset_dir.name.lower():
            records = load_autosplice(dataset_dir, include_arrays=False)
        elif (dataset_dir / "metadata.csv").exists() or "cocoglide" in dataset_dir.name.lower():
            records = load_cocoglide(dataset_dir, include_arrays=False)
        else:
            records = load_controlled_edits(dataset_dir, include_arrays=False)

    if not records:
        raise RuntimeError(f"No valid dataset records discovered in {dataset_dir}")
    return records


def _resolve_optional_cache(features_dir: Optional[Path], candidates: Sequence[str]) -> Optional[Path]:
    if features_dir is None or not features_dir.is_dir():
        return None
    for name in candidates:
        p = features_dir / name
        if p.exists():
            return p
    return None


def _extract_sample_entry(
    rec: SampleRecord,
    patch_size: int,
    target_size: Optional[int],
    config: Dict[str, Any],
    c4_cache: Optional[Path] = None,
    c5_cache: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract Stage 0 + Stage 1 features and aligned RGB/mask for one SampleRecord."""
    raw_rgb = rec.load_image()
    raw_mask = rec.load_mask(shape=raw_rgb.shape[:2])

    cov_input: Any = rec.image_path if (rec.image_path and Path(rec.image_path).exists()) else raw_rgb

    t0 = time.perf_counter()
    cov = extract_stage0_covariates(cov_input, config=config)
    stage0_ms = (time.perf_counter() - t0) * 1000.0

    prep_rgb, _ = prepare_image_no_resample(raw_rgb, target_size=target_size, patch_size=patch_size)
    prep_mask = _align_mask_no_resample(raw_mask, target_size=target_size, patch_size=patch_size)

    tc1 = time.perf_counter()
    c1 = extract_c1_npr(prep_rgb, patch_size=patch_size)
    c1_ms = (time.perf_counter() - tc1) * 1000.0

    tc2 = time.perf_counter()
    c2 = extract_c2_frequency(prep_rgb, patch_size=patch_size, jpeg_qf=cov.jpeg_qf)
    c2_ms = (time.perf_counter() - tc2) * 1000.0

    tc3 = time.perf_counter()
    c3 = extract_c3_noise(prep_rgb, patch_size=patch_size)
    c3_ms = (time.perf_counter() - tc3) * 1000.0

    c4: Optional[Dict[str, Any]] = None
    if c4_cache is not None:
        res_c4 = extract_c4_vae(
            prep_rgb,
            patch_size=patch_size,
            cache_path=c4_cache,
            sample_id=rec.sample_id,
            allow_model_load=False,
        )
        if res_c4.get("available") and res_c4.get("features") is not None:
            c4 = res_c4

    c5: Optional[Dict[str, Any]] = None
    if c5_cache is not None:
        res_c5 = extract_c5_dino(
            prep_rgb,
            patch_size=patch_size,
            cache_path=c5_cache,
            sample_id=rec.sample_id,
            allow_model_load=False,
        )
        if res_c5.get("available") and res_c5.get("features") is not None:
            c5 = res_c5

    return {
        "record": rec,
        "rgb": prep_rgb,
        "mask": prep_mask,
        "cov": cov,
        "grid_shape": tuple(c1["grid_shape"]),
        "c1": c1["features"],
        "c2": c2["features"],
        "c3": c3["features"],
        "c4": c4["features"] if c4 is not None else None,
        "c5": c5["features"] if c5 is not None else None,
        "trad_cue": _compute_traditional_splice_cue(c3["features"]),
        "timings_ms": {
            "stage0": stage0_ms,
            "c1": c1_ms,
            "c2": c2_ms,
            "c3": c3_ms,
            "stage0_to_c3": stage0_ms + c1_ms + c2_ms + c3_ms,
        },
    }


def _assemble_channel_features(entry: Dict[str, Any], channels: Sequence[str]) -> np.ndarray:
    parts = [entry[ch] for ch in channels if entry.get(ch) is not None]
    if len(parts) != len(channels):
        missing = [ch for ch in channels if entry.get(ch) is None]
        raise RuntimeError(f"Missing channel features {missing} for sample {entry['record'].sample_id}")
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=1).astype(np.float32)


def _resolve_compute_device(requested: str = "auto") -> Tuple[str, Optional[str], Optional[float]]:
    """Resolve compute device ('cuda' or 'cpu') and return GPU name + VRAM (GB) if CUDA is active."""
    req = str(requested or "auto").strip().lower()
    try:
        import torch  # type: ignore
    except ImportError:
        return "cpu", None, None

    if req == "cpu":
        return "cpu", None, None
    if torch.cuda.is_available() and (req == "auto" or req.startswith("cuda")):
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return "cuda", str(props.name), float(props.total_memory / (1024 ** 3))
    return "cpu", None, None


def _extract_and_cache_gpu_features(
    records: Sequence[SampleRecord],
    features_dir: Path,
    config: Dict[str, Any],
    device: str,
    batch_size: int = 4,
    seed: int = 42,
) -> None:
    """Extract C4 (SD1.5/SD2.1 VAE LPIPS), C5 (DINOv2), AEROBLADE, and CLIP caches on GPU."""
    import gc
    import torch  # type: ignore
    from baselines import FrozenCLIPProbe
    from lens.stage1_c4_vae import FEATURE_NAMES as C4_NAMES, VAEFeatureExtractor, save_c4_features_npz
    from lens.stage1_c5_dino import (
        FEATURE_NAMES as C5_NAMES,
        DINOv2PatchControl,
        save_c5_features_npz,
        save_dino_ref_stats,
    )

    features_dir.mkdir(parents=True, exist_ok=True)
    target_size = config.get("project", {}).get("image_size", 512)
    target_size = int(target_size) if target_size else None
    patch_size = int(config.get("stage1_channels", {}).get("patch_size", 8))
    vae_models = list(
        config.get("stage1_channels", {}).get(
            "vae_models", ["stabilityai/sd-vae-ft-mse", "sd2-community/stable-diffusion-2-1-base"]
        )
    )
    bs = max(1, int(batch_size))

    prep_imgs = [
        prepare_image_no_resample(rec.load_image(), target_size=target_size, patch_size=patch_size)[0]
        for rec in records
    ]
    sample_ids = [r.sample_id for r in records]

    # 1. C4 VAE + AEROBLADE
    c4_path = features_dir / "c4_vae_features.npz"
    if not c4_path.exists():
        print(f"[LENS-GPU] Extracting C4 (SD1.5/SD2.1 VAE LPIPS) on {device} (batch={bs})...", flush=True)
        c4_ext = VAEFeatureExtractor(vae_models=vae_models, device=device).load_models()
        c4_res = c4_ext.extract_batch(prep_imgs, patch_size=patch_size, batch_size=bs)
        c4_feats = [np.asarray(r["features"], dtype=np.float32) for r in c4_res]
        c4_grids = [tuple(r["grid_shape"]) for r in c4_res]
        save_c4_features_npz(
            output_path=c4_path,
            features=c4_feats,
            sample_ids=sample_ids,
            grid_shapes=c4_grids,
            patch_size=patch_size,
            feature_names=C4_NAMES,
        )
        c4_idx = C4_NAMES.index("min_vae_lpips")
        gh, gw = c4_grids[0]
        aero_maps = np.stack([f[:, c4_idx].reshape(gh, gw) for f in c4_feats], axis=0).astype(np.float32)
        aero_scores = np.mean(-aero_maps, axis=(1, 2)).astype(np.float32)
        np.savez_compressed(
            features_dir / "aeroblade_scores.npz",
            sample_ids=np.asarray(sample_ids, dtype=str),
            scores=aero_scores,
            error_maps=aero_maps,
        )
        del c4_ext
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. C5 DINOv2 (reference stats fitted strictly on train authentic split)
    c5_path = features_dir / "c5_dino_features.npz"
    if not c5_path.exists():
        print(f"[LENS-GPU] Extracting C5 (DINOv2 Mahalanobis) on {device} (batch={bs})...", flush=True)
        sp = split_by_source_image_id(records, train_ratio=0.6, cal_ratio=0.2, test_ratio=0.2, seed=int(seed))
        train_auth_imgs = [
            prepare_image_no_resample(r.load_image(), target_size=target_size, patch_size=patch_size)[0]
            for r in sp["train"]
            if r.label == 0
        ]
        dino_ctrl = DINOv2PatchControl(device=device).load_model()
        dino_stats = dino_ctrl.fit_reference_stats(train_auth_imgs, reg=1e-3, batch_size=bs, seed=int(seed))
        save_dino_ref_stats(dino_stats, features_dir / "dino_ref_stats.npz")
        c5_res = dino_ctrl.extract_batch(prep_imgs, patch_size=patch_size, batch_size=bs)
        save_c5_features_npz(
            output_path=c5_path,
            features=[np.asarray(r["features"], dtype=np.float32) for r in c5_res],
            sample_ids=sample_ids,
            grid_shapes=[tuple(r["grid_shape"]) for r in c5_res],
            patch_size=patch_size,
            feature_names=C5_NAMES,
        )
        del dino_ctrl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Frozen CLIP Probe embeddings
    clip_path = features_dir / "clip_embeddings.npz"
    if not clip_path.exists():
        print(f"[LENS-GPU] Extracting FrozenCLIPProbe embeddings on {device}...", flush=True)
        clip_probe = FrozenCLIPProbe(seed=int(seed), device=device, allow_model_load=True)
        clip_emb = clip_probe.extract_embeddings(records, batch_size=max(4, bs * 2))
        FrozenCLIPProbe.save_embeddings_npz(
            clip_path,
            embeddings=clip_emb,
            sample_ids=sample_ids,
            labels=[int(r.label) for r in records],
        )
        del clip_probe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _fit_stage2_scorer(
    train_entries: Sequence[Dict[str, Any]],
    channels: Sequence[str],
    patch_size: int,
    boundary_ring_radius: int,
    model_type: str,
    seed: int,
    max_train_patches: int = 16384,
    device: str = "auto",
    config: Optional[Dict[str, Any]] = None,
) -> PatchScorer:
    """Train Stage 2 PatchScorer strictly on train split, excluding boundary ring and traditional splices."""
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for entry in train_entries:
        rec: SampleRecord = entry["record"]
        if rec.triage_class not in ("Unaltered", "AI-Edited", "Fully AI-Generated"):
            continue
        feats = _assemble_channel_features(entry, channels)
        if rec.label == 1 and np.any(entry["mask"] > 0):
            labels = build_patch_labels(
                entry["mask"],
                patch_size=patch_size,
                boundary_ring_radius=boundary_ring_radius,
            ).reshape(-1)
        else:
            labels = np.zeros(feats.shape[0], dtype=np.int64)
        valid = labels != -1
        if np.any(valid):
            X_list.append(feats[valid])
            y_list.append(labels[valid])

    if not X_list:
        raise RuntimeError("No valid training patches remain after boundary-ring exclusion.")

    s2_cfg = (config or {}).get("stage2_scorer", {})
    per_image_balanced = bool(s2_cfg.get("per_image_balanced_sampling", True))
    n_valid = int(sum(y.shape[0] for y in y_list))

    if max_train_patches > 0 and n_valid > max_train_patches:
        if per_image_balanced:
            sel = sample_balanced_patch_indices(
                y_list,
                max_patches=int(max_train_patches),
                seed=int(seed),
            )
            y_all = np.concatenate(y_list)
        else:
            y_all = np.concatenate(y_list)
            rng = np.random.default_rng(int(seed))
            pos_idx = np.where(y_all == 1)[0]
            neg_idx = np.where(y_all == 0)[0]
            n_pos_keep = min(pos_idx.size, max_train_patches // 2)
            n_neg_keep = min(neg_idx.size, max_train_patches - n_pos_keep)
            sel_pos = (
                rng.choice(pos_idx, size=n_pos_keep, replace=False)
                if pos_idx.size > n_pos_keep
                else pos_idx
            )
            sel_neg = (
                rng.choice(neg_idx, size=n_neg_keep, replace=False)
                if neg_idx.size > n_neg_keep
                else neg_idx
            )
            sel = np.concatenate([sel_pos, sel_neg])
            rng.shuffle(sel)
        del y_list

        # Gather subsampled rows without materializing the full stacked X_all matrix in RAM.
        n_cols = X_list[0].shape[1]
        X_sub = np.empty((sel.size, n_cols), dtype=np.float32)
        y_sub = y_all[sel]
        offsets = np.cumsum([0] + [x.shape[0] for x in X_list[:-1]])
        chunk_ids = np.searchsorted(offsets, sel, side="right") - 1
        for cid in np.unique(chunk_ids):
            mask_c = chunk_ids == cid
            local_rows = sel[mask_c] - offsets[cid]
            X_sub[mask_c] = X_list[int(cid)][local_rows]
        del X_list, y_all, sel, offsets, chunk_ids
        X_all = X_sub
        y_all = y_sub
    else:
        y_all = np.concatenate(y_list)
        del y_list
        X_all = np.vstack(X_list)
        del X_list

    extra_kwargs: Dict[str, Any] = {}
    if model_type == "lightgbm":
        extra_kwargs["n_jobs"] = 4
    elif model_type == "mlp":
        if "mlp_dropout" in s2_cfg:
            extra_kwargs["dropout"] = float(s2_cfg["mlp_dropout"])
        if "mlp_weight_decay" in s2_cfg:
            extra_kwargs["weight_decay"] = float(s2_cfg["mlp_weight_decay"])
    scorer = PatchScorer(model_type=model_type, seed=seed, device=device, **extra_kwargs)
    scorer.fit(X_all, y_all)
    return scorer


def _build_stage3_pooler(
    config: Dict[str, Any],
    topk_alpha: Optional[float] = None,
) -> Any:
    """Instantiate the configured Stage 3 pooling operator via make_pooler."""
    pool_cfg = config.get("stage3_pooling", {})
    return make_pooler(
        method=str(pool_cfg.get("method", "topk")),
        alpha=float(topk_alpha if topk_alpha is not None else pool_cfg.get("topk_alpha", 0.05)),
        blur_ksize=int(pool_cfg.get("blur_ksize", 3)),
        mean_weight=float(pool_cfg.get("mean_weight", 0.5)),
    )


def _select_val_threshold(
    cal_entries: Sequence[Dict[str, Any]],
    cal_score_maps: Sequence[np.ndarray],
    config: Dict[str, Any],
) -> float:
    """Select localization threshold tau strictly on the calibration split."""
    loc_cfg = config.get("stage4_localization", {})
    gf_r = int(loc_cfg.get("guided_filter_radius", 8))
    gf_eps = float(loc_cfg.get("guided_filter_eps", 0.01))
    min_area = int(loc_cfg.get("min_component_area", 32))

    pos_indices = [
        i
        for i, e in enumerate(cal_entries)
        if e["record"].label == 1 and np.any(e["mask"] > 0)
    ]
    if not pos_indices:
        return 0.5

    # Precompute RGB-guided heatmaps once so threshold sweep avoids redundant filtering.
    guided_maps: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx in pos_indices:
        rgb = cal_entries[idx]["rgb"]
        gt = cal_entries[idx]["mask"]
        h, w = rgb.shape[:2]
        upsampled = cv2.resize(
            np.nan_to_num(cal_score_maps[idx], nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        hm = rgb_guided_filter(rgb, upsampled, radius=gf_r, eps=gf_eps)
        guided_maps.append((hm, gt))

    best_tau = 0.5
    best_f1 = -1.0
    for cand in (0.35, 0.45, 0.50, 0.55, 0.65):
        f1s: List[float] = []
        for hm, gt in guided_maps:
            raw = (hm >= float(cand)).astype(np.uint8)
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
            bin_mask = np.zeros(hm.shape, dtype=np.uint8)
            if n_lbl > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                valid_ids = np.where(areas >= min_area)[0] + 1
                if valid_ids.size > 0:
                    lut = np.zeros(n_lbl, dtype=np.uint8)
                    lut[valid_ids] = 1
                    bin_mask = lut[labels]
            f1s.append(compute_pixel_f1(bin_mask, gt))
        mean_f1 = float(np.mean(f1s))
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_tau = float(cand)
    return best_tau


def _evaluate_entries_with_scorer(
    entries: Sequence[Dict[str, Any]],
    scorer: PatchScorer,
    channels: Sequence[str],
    patch_size: int,
    topk_alpha: float,
    tau: float,
    config: Dict[str, Any],
    run_localization: bool = True,
    localize_pos_only: bool = False,
) -> Dict[str, Any]:
    """Compute patch score maps, pooled scores, and Stage 4 localization masks."""
    loc_cfg = config.get("stage4_localization", {})
    gf_r = int(loc_cfg.get("guided_filter_radius", 8))
    gf_eps = float(loc_cfg.get("guided_filter_eps", 0.01))
    min_area = int(loc_cfg.get("min_component_area", 32))

    pooler = _build_stage3_pooler(config, topk_alpha=topk_alpha)
    score_maps: List[np.ndarray] = []
    pooled_scores: List[float] = []
    heatmaps: List[Optional[np.ndarray]] = []
    pred_masks: List[Optional[np.ndarray]] = []
    stage2_ms: List[float] = []
    stage3_ms: List[float] = []
    stage4_ms: List[float] = []

    for entry in entries:
        feats = _assemble_channel_features(entry, channels)
        t2 = time.perf_counter()
        smap = scorer.predict_patch_map(feats, entry["grid_shape"])
        stage2_ms.append((time.perf_counter() - t2) * 1000.0)

        t3 = time.perf_counter()
        pscore = pooler.pool(smap, image=entry["rgb"], patch_size=patch_size)
        stage3_ms.append((time.perf_counter() - t3) * 1000.0)

        score_maps.append(smap)
        pooled_scores.append(float(pscore))

        if run_localization and (not localize_pos_only or entry["record"].label == 1):
            t4 = time.perf_counter()
            loc = localize_edits(
                smap,
                entry["rgb"],
                tau=tau,
                guided_filter_radius=gf_r,
                guided_filter_eps=gf_eps,
                min_component_area=min_area,
            )
            stage4_ms.append((time.perf_counter() - t4) * 1000.0)
            heatmaps.append(loc["heatmap"])
            pred_masks.append(loc["binary_mask"])
        else:
            heatmaps.append(None)
            pred_masks.append(None)

    return {
        "score_maps": score_maps,
        "pooled_scores": np.asarray(pooled_scores, dtype=np.float32),
        "heatmaps": heatmaps,
        "pred_masks": pred_masks,
        "stage2_ms": stage2_ms,
        "stage3_ms": stage3_ms,
        "stage4_ms": stage4_ms,
    }


def _safe_bootstrap(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int,
    seed: int,
) -> Tuple[float, float, float]:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return (float("nan"), float("nan"), float("nan"))
    return bootstrap_ci(y_true, y_score, metric_fn, n_resamples=n_resamples, seed=seed)


def _compute_stratified_stats_with_ci(
    records: Sequence[SampleRecord],
    scores: np.ndarray,
    pred_masks: Optional[Sequence[Optional[np.ndarray]]],
    gt_masks: Optional[Sequence[np.ndarray]],
    n_resamples: int,
    seed: int,
    ref_scores: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute 6-bin + Overall metrics with bootstrap 95% CIs and optional paired DeLong."""
    labels = np.array([int(r.label) for r in records], dtype=np.int64)
    bins = [
        r.area_bin if (r.area_bin and not (r.label == 1 and r.area_bin == "none")) else assign_area_bin(r.mask_area_ratio, label=r.label)
        for r in records
    ]
    neg_idx = np.where(labels == 0)[0]
    pos_idx = np.where(labels == 1)[0]

    def _mask_metrics(indices: Sequence[int]) -> Tuple[float, float, float]:
        if pred_masks is None or gt_masks is None:
            return float("nan"), float("nan"), float("nan")
        f1s, ious, bf1s = [], [], []
        for idx in indices:
            pm = pred_masks[idx]
            if pm is None:
                continue
            pm_bin = (np.asarray(pm) >= 0.5).astype(np.uint8) if np.issubdtype(np.asarray(pm).dtype, np.floating) else (np.asarray(pm) > 0).astype(np.uint8)
            gt = gt_masks[idx]
            if pm_bin.shape[:2] != gt.shape[:2]:
                import cv2

                pm_bin = cv2.resize(pm_bin, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            f1s.append(compute_pixel_f1(pm_bin, gt))
            ious.append(compute_iou(pm_bin, gt))
            bf1s.append(compute_boundary_tolerant_f1(pm_bin, gt, tolerance_px=4))
        if not f1s:
            return float("nan"), float("nan"), float("nan")
        return float(np.mean(f1s)), float(np.mean(ious)), float(np.mean(bf1s))

    out: Dict[str, Dict[str, Any]] = {}
    strata: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for b_name in BIN_NAMES:
        b_pos = np.array([i for i in pos_idx if bins[i] == b_name], dtype=np.int64)
        sel = np.concatenate([neg_idx, b_pos]) if (b_pos.size > 0 and neg_idx.size > 0) else np.array([], dtype=np.int64)
        strata.append((b_name, sel, b_pos))
    strata.append(("Overall", np.arange(len(records), dtype=np.int64), pos_idx))

    for name, sel, pos_subset in strata:
        if sel.size == 0 or np.unique(labels[sel]).size < 2:
            auc_est, auc_lo, auc_hi = float("nan"), float("nan"), float("nan")
            ap_est, ap_lo, ap_hi = float("nan"), float("nan"), float("nan")
            tpr_val = float("nan")
            delong_p = float("nan")
        else:
            yt = labels[sel]
            ys = scores[sel]
            auc_est, auc_lo, auc_hi = _safe_bootstrap(yt, ys, compute_auroc, n_resamples, seed)
            ap_est, ap_lo, ap_hi = _safe_bootstrap(yt, ys, compute_ap, n_resamples, seed)
            tpr_val = compute_tpr_at_fpr(yt, ys, target_fpr=0.01)
            if ref_scores is not None:
                dl = paired_delong_test(yt, ref_scores[sel], ys)
                delong_p = float(dl["p_value"])
            else:
                delong_p = float("nan")

        pf1, piou, bf1 = _mask_metrics(pos_subset.tolist())
        out[name] = {
            "n_pos": int(pos_subset.size),
            "n_neg": int(neg_idx.size),
            "auroc": auc_est,
            "auroc_ci_low": auc_lo,
            "auroc_ci_high": auc_hi,
            "ap": ap_est,
            "ap_ci_low": ap_lo,
            "ap_ci_high": ap_hi,
            "tpr_at_1pct_fpr": tpr_val,
            "pixel_f1": pf1,
            "pixel_iou": piou,
            "boundary_f1": bf1,
            "delong_p": delong_p,
        }
    return out


def _per_seed_bin_stats(
    seed_records_list: Sequence[Sequence[SampleRecord]],
    seed_scores_list: Sequence[np.ndarray],
) -> Dict[str, Tuple[float, float]]:
    """Compute per-seed mean and std AUROC across seeds for each area bin + Overall."""
    bin_vals: Dict[str, List[float]] = {b: [] for b in BIN_NAMES + ["Overall"]}
    for recs, scores in zip(seed_records_list, seed_scores_list):
        labels = np.array([int(r.label) for r in recs], dtype=np.int64)
        bins = [
            r.area_bin if (r.area_bin and not (r.label == 1 and r.area_bin == "none")) else assign_area_bin(r.mask_area_ratio, label=r.label)
            for r in recs
        ]
        neg_idx = np.where(labels == 0)[0]
        pos_idx = np.where(labels == 1)[0]
        for b_name in BIN_NAMES:
            b_pos = np.array([i for i in pos_idx if bins[i] == b_name], dtype=np.int64)
            if b_pos.size > 0 and neg_idx.size > 0:
                sel = np.concatenate([neg_idx, b_pos])
                val = compute_auroc(labels[sel], scores[sel])
                if np.isfinite(val):
                    bin_vals[b_name].append(val)
        ov = compute_auroc(labels, scores)
        if np.isfinite(ov):
            bin_vals["Overall"].append(ov)

    summary: Dict[str, Tuple[float, float]] = {}
    for k, vals in bin_vals.items():
        if vals:
            summary[k] = (float(np.mean(vals)), float(np.std(vals)))
        else:
            summary[k] = (float("nan"), float("nan"))
    return summary


def _json_sanitize(obj: Any) -> Any:
    """Convert numpy types and NaN/Inf cleanly into JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _small_area_auroc_ci(
    records: Sequence[SampleRecord],
    scores: np.ndarray,
    n_resamples: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Compute AUROC + bootstrap CI on pooled <=5% edit bins vs negatives."""
    labels = np.array([int(r.label) for r in records], dtype=np.int64)
    sel = np.array(
        [
            i
            for i, r in enumerate(records)
            if r.label == 0 or r.area_bin in SMALL_BIN_NAMES
        ],
        dtype=np.int64,
    )
    if sel.size == 0 or np.unique(labels[sel]).size < 2:
        return (float("nan"), float("nan"), float("nan"))
    return _safe_bootstrap(labels[sel], scores[sel], compute_auroc, n_resamples, seed)


def run_experiments(
    config: Dict[str, Any],
    records: List[SampleRecord],
    seeds: Sequence[int],
    output_dir: Path,
    features_dir: Optional[Path] = None,
    bootstrap_resamples: int = 1000,
    quick_mode: bool = False,
    device: Optional[str] = None,
    model_type_override: Optional[str] = None,
    extract_gpu: bool = False,
    gpu_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the full multi-seed Stage 0-5 experiment suite and persist outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    target_size = config.get("project", {}).get("image_size", 512)
    target_size = int(target_size) if target_size else None
    requested_device = str(device or config.get("project", {}).get("device", "auto"))
    resolved_device, gpu_name, gpu_vram_gb = _resolve_compute_device(requested_device)
    gpu_bs = int(gpu_batch_size or config.get("gpu", {}).get("batch_size", 4))
    default_patch = int(config.get("stage1_channels", {}).get("patch_size", 8))
    default_model_type = str(
        model_type_override or config.get("stage2_scorer", {}).get("model_type", "lightgbm")
    )
    default_ring_r = int(config.get("stage2_scorer", {}).get("boundary_ring_radius", 8))
    pool_cfg = config.get("stage3_pooling", {})
    default_pool_method = str(pool_cfg.get("method", "topk"))
    default_alpha = float(pool_cfg.get("topk_alpha", 0.05))
    default_blur_ksize = int(pool_cfg.get("blur_ksize", 3))
    default_mean_weight = float(pool_cfg.get("mean_weight", 0.5))
    conformal_alpha = float(config.get("stage5_calibration", {}).get("conformal_alpha", 0.05))
    qf_bins = list(config.get("stage5_calibration", {}).get("qf_bins", [0, 60, 80, 101]))
    min_jpeg_qf = float(config.get("stage0_covariates", {}).get("min_jpeg_qf", 40.0))
    min_lap_var = float(config.get("stage0_covariates", {}).get("min_laplacian_var", 15.0))

    if gpu_name:
        print(
            f"[LENS] Compute device: {resolved_device} ({gpu_name}, {gpu_vram_gb:.1f} GB VRAM) | "
            f"Stage2 scorer={default_model_type}",
            flush=True,
        )
    else:
        print(f"[LENS] Compute device: {resolved_device} | Stage2 scorer={default_model_type}", flush=True)

    if extract_gpu:
        target_feat_dir = features_dir if features_dir is not None else (output_dir / "features")
        _extract_and_cache_gpu_features(
            records=records,
            features_dir=target_feat_dir,
            config=config,
            device=resolved_device,
            batch_size=gpu_bs,
            seed=int(seeds[0]),
        )
        features_dir = target_feat_dir

    c4_cache = _resolve_optional_cache(features_dir, ["c4_vae_features.npz", "c4_vae.npz"])
    c5_cache = _resolve_optional_cache(features_dir, ["c5_dino_features.npz", "c5_dino.npz"])
    aero_cache = _resolve_optional_cache(
        features_dir, ["aeroblade_scores.npz", "aeroblade.npz", "c4_vae_features.npz"]
    )
    clip_cache = _resolve_optional_cache(
        features_dir, ["clip_probe_features.npz", "clip_embeddings.npz", "clip_probe.npz"]
    )
    npr_cache = _resolve_optional_cache(features_dir, ["npr_scores.npz"])
    trufor_cache = _resolve_optional_cache(features_dir, ["trufor_scores.npz"])

    # Pre-extract CPU Stage 0 + C1-C3 (+ optional C4/C5 cache) once per (sample_id, patch_size)
    feature_cache: Dict[int, Dict[str, Dict[str, Any]]] = {default_patch: {}}
    print(f"[LENS] Extracting Stage 0 + C1-C3 features for {len(records)} samples (p={default_patch})...", flush=True)
    for rec in records:
        feature_cache[default_patch][rec.sample_id] = _extract_sample_entry(
            rec,
            patch_size=default_patch,
            target_size=target_size,
            config=config,
            c4_cache=c4_cache,
            c5_cache=c5_cache,
        )

    c4_all_available = all(
        feature_cache[default_patch][r.sample_id]["c4"] is not None for r in records
    )
    c5_all_available = all(
        feature_cache[default_patch][r.sample_id]["c5"] is not None for r in records
    )

    cpu_channels = ["c1", "c2", "c3"]
    gpu_cfg_channels = list(
        config.get("stage1_channels", {}).get("active_gpu_channels", ["c1", "c3", "c4", "c5"])
    )
    use_gpu_channels = bool(c4_all_available and c5_all_available)
    main_channels = gpu_cfg_channels if use_gpu_channels else cpu_channels
    channel_tag = "+".join(ch.upper() for ch in main_channels)
    main_note = f"LENS GPU ({channel_tag})" if use_gpu_channels else "LENS CPU (C1+C2+C3)"
    channel_full_names = {
        "c1": "c1_npr",
        "c2": "c2_frequency",
        "c3": "c3_noise",
        "c4": "c4_vae",
        "c5": "c5_dino",
    }
    main_channel_names = [channel_full_names.get(ch, ch) for ch in main_channels]
    print(
        f"[LENS] Active pipeline channels: {main_channels} ({main_note}) | "
        f"Pooling={default_pool_method}(alpha={default_alpha})",
        flush=True,
    )

    # Storage across seeds for pooled out-of-sample evaluation (zero leakage)
    oof_records: List[SampleRecord] = []
    oof_gt_masks: List[np.ndarray] = []
    oof_lens_scores: List[float] = []
    oof_lens_masks: List[Optional[np.ndarray]] = []
    seed_test_records: List[List[SampleRecord]] = []
    seed_lens_scores: List[np.ndarray] = []

    # Table 1 baseline OOF storage
    baseline_oof_scores: Dict[str, List[np.ndarray]] = {
        "NPR": [],
        "TruFor": [],
        "AEROBLADE": [],
        "CLIP-Probe": [],
    }
    baseline_oof_masks: Dict[str, List[Optional[np.ndarray]]] = {
        "NPR": [],
        "TruFor": [],
        "AEROBLADE": [],
    }
    baseline_available: Dict[str, bool] = {
        "NPR": True,
        "TruFor": True,
        "AEROBLADE": False,
        "CLIP-Probe": False,
    }
    baseline_notes: Dict[str, str] = {
        "NPR": "CPU 2x2 GAP NPR",
        "TruFor": "Noiseprint SRM CPU fallback",
        "AEROBLADE": "GPU/cache absent",
        "CLIP-Probe": "GPU/cache absent",
    }
    baseline_seed_scores: Dict[str, List[np.ndarray]] = {k: [] for k in baseline_oof_scores}

    # Table 2 pooling OOF storage
    pooling_specs: List[Tuple[str, Any]] = [
        ("Mean", MeanPooling()),
        ("Max", MaxPooling()),
        ("TopK(alpha=0.01)", TopKPooling(alpha=0.01)),
        ("TopK(alpha=0.05)", TopKPooling(alpha=0.05)),
        ("TopK(alpha=0.10)", TopKPooling(alpha=0.10)),
        ("TopK(alpha=0.25)", TopKPooling(alpha=0.25)),
        ("TextureWeightedTopK(alpha=0.05)", TextureWeightedTopKPooling(alpha=0.05)),
        ("SmoothedTopK(alpha=0.25)", SmoothedTopKPooling(alpha=0.25, blur_ksize=3)),
        ("HybridMeanTopK(alpha=0.25)", HybridMeanTopKPooling(alpha=0.25, mean_weight=0.5, blur_ksize=3)),
    ]
    pooling_oof_scores: Dict[str, List[float]] = {name: [] for name, _ in pooling_specs}
    pooling_seed_scores: Dict[str, List[np.ndarray]] = {name: [] for name, _ in pooling_specs}

    # E7 4-class triage OOF storage
    oof_triage_true: List[str] = []
    oof_triage_pred_sparsity: List[str] = []
    oof_triage_pred_global: List[str] = []

    # Table 4 robustness & conformal OOF storage
    degradation_specs: List[Tuple[str, Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = [
        ("Clean", lambda im, mk: (im.copy(), mk.copy())),
        ("JPEG QF=100", lambda im, mk: (apply_jpeg_compression(im, 100), mk.copy())),
        ("JPEG QF=90", lambda im, mk: (apply_jpeg_compression(im, 90), mk.copy())),
        ("JPEG QF=75", lambda im, mk: (apply_jpeg_compression(im, 75), mk.copy())),
        ("JPEG QF=50", lambda im, mk: (apply_jpeg_compression(im, 50), mk.copy())),
        ("Blur sigma=0.5", lambda im, mk: (apply_gaussian_blur(im, 0.5), mk.copy())),
        ("Blur sigma=1.0", lambda im, mk: (apply_gaussian_blur(im, 1.0), mk.copy())),
        ("Blur sigma=2.0", lambda im, mk: (apply_gaussian_blur(im, 2.0), mk.copy())),
        ("Sensor Noise sigma=8.0", lambda im, mk: (apply_sensor_noise(im, 8.0, seed=42), mk.copy())),
        ("Illumination Shift", lambda im, mk: (apply_illumination_shift(im, 20.0, 1.15), mk.copy())),
        ("Mask Occlusion 50%", lambda im, mk: apply_mask_occlusion(im, mk, 0.5, seed=42)),
        ("Rotation 5 deg", lambda im, mk: apply_rotation(im, mk, 5.0)),
        ("Rotation 15 deg", lambda im, mk: apply_rotation(im, mk, 15.0)),
        ("Rotation 90 deg", lambda im, mk: apply_rotation(im, mk, 90.0)),
    ]
    robust_oof: Dict[str, Dict[str, List[Any]]] = {
        cond: {
            "records": [],
            "scores": [],
            "probs": [],
            "abstain": [],
            "pixel_f1s": [],
        }
        for cond, _ in degradation_specs
    }

    # Conformal comparison (clean + stress degraded mix)
    conformal_streams: Dict[str, Dict[str, Dict[str, List[Any]]]] = {}
    for scope in ("Clean+Mixed", "Clean Only", "Degraded Only"):
        conformal_streams[scope] = {
            mode: {"y": [], "prob": [], "conf": [], "in_set": [], "abstain": []}
            for mode in ("Unconditional", "Quality-Mondrian")
        }

    # Canonical artifacts from seeds[0]
    canonical_artifacts: Optional[Dict[str, Any]] = None
    e10_artifacts: Optional[Dict[str, Any]] = None
    qualitative_records: Dict[str, Dict[str, Any]] = {}

    n_unique_sources = len({r.source_image_id for r in records})
    # Ensure cal split has >= 10 sources (~20 negative samples) so alpha=0.05 conformal p-values
    # can resolve below 0.05 (1 / (1 + 20) = 0.0476 <= 0.05) rather than always outputting {0, 1}.
    if n_unique_sources >= 45:
        split_ratios = (0.6, 0.2, 0.2)
    elif n_unique_sources >= 24:
        split_ratios = (0.4, 0.42, 0.18)
    else:
        split_ratios = (0.5, 0.3, 0.2)
    max_patches_fit = 12288 if quick_mode else 24576
    seed_robust_states: List[Dict[str, Any]] = []

    for seed_idx, seed in enumerate(seeds):
        print(f"[LENS] Running seed {seed} ({seed_idx + 1}/{len(seeds)})...", flush=True)
        splits = split_by_source_image_id(
            records,
            train_ratio=split_ratios[0],
            cal_ratio=split_ratios[1],
            test_ratio=split_ratios[2],
            seed=int(seed),
        )
        train_recs, cal_recs, test_recs = splits["train"], splits["cal"], splits["test"]
        train_entries = [feature_cache[default_patch][r.sample_id] for r in train_recs]
        cal_entries = [feature_cache[default_patch][r.sample_id] for r in cal_recs]
        test_entries = [feature_cache[default_patch][r.sample_id] for r in test_recs]

        # Fit canonical Stage 2 PatchScorer on train split
        scorer = _fit_stage2_scorer(
            train_entries,
            channels=main_channels,
            patch_size=default_patch,
            boundary_ring_radius=default_ring_r,
            model_type=default_model_type,
            seed=int(seed),
            max_train_patches=max_patches_fit,
            device=resolved_device,
            config=config,
        )

        # Calibration split evaluation (zero leakage)
        cal_eval = _evaluate_entries_with_scorer(
            cal_entries,
            scorer=scorer,
            channels=main_channels,
            patch_size=default_patch,
            topk_alpha=default_alpha,
            tau=0.5,
            config=config,
            run_localization=False,
        )
        val_tau = _select_val_threshold(cal_entries, cal_eval["score_maps"], config)

        cal_labels = np.array([int(r.label) for r in cal_recs], dtype=np.int64)
        cal_qfs = np.array([e["cov"].jpeg_qf for e in cal_entries], dtype=np.float32)
        cal_triage = [r.triage_class for r in cal_recs]
        cal_trad = [float(e["trad_cue"]) for e in cal_entries]

        mondrian_cal = Stage5Calibrator(
            conformal_alpha=conformal_alpha,
            qf_bins=qf_bins,
            min_jpeg_qf=min_jpeg_qf,
            min_laplacian_var=min_lap_var,
            topk_alpha=default_alpha,
            tau=val_tau,
            seed=int(seed),
        ).fit(
            scores=cal_eval["pooled_scores"],
            labels=cal_labels,
            jpeg_qfs=cal_qfs,
            score_maps=cal_eval["score_maps"],
            triage_labels=cal_triage,
            trad_scores=cal_trad,
        )

        uncond_cal = Stage5Calibrator(
            conformal_alpha=conformal_alpha,
            qf_bins=[0, 101],
            min_jpeg_qf=0.0,
            min_laplacian_var=0.0,
            topk_alpha=default_alpha,
            tau=val_tau,
            seed=int(seed),
        ).fit(
            scores=cal_eval["pooled_scores"],
            labels=cal_labels,
            jpeg_qfs=cal_qfs,
            score_maps=cal_eval["score_maps"],
            triage_labels=cal_triage,
            trad_scores=cal_trad,
        )

        # Global-score-only 4-class triage baseline (H4 ablation)
        global_triage_clf = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=int(seed)
        )
        cal_probs_1d = np.asarray(
            [mondrian_cal.calibrate_score(float(s)) for s in cal_eval["pooled_scores"]],
            dtype=np.float64,
        ).reshape(-1, 1)
        if np.unique(cal_triage).size >= 2:
            global_triage_clf.fit(cal_probs_1d, cal_triage)

        # Held-out test evaluation
        test_eval = _evaluate_entries_with_scorer(
            test_entries,
            scorer=scorer,
            channels=main_channels,
            patch_size=default_patch,
            topk_alpha=default_alpha,
            tau=val_tau,
            config=config,
            run_localization=True,
        )

        oof_records.extend(test_recs)
        oof_gt_masks.extend([e["mask"] for e in test_entries])
        oof_lens_scores.extend(test_eval["pooled_scores"].tolist())
        oof_lens_masks.extend(test_eval["pred_masks"])
        seed_test_records.append(list(test_recs))
        seed_lens_scores.append(test_eval["pooled_scores"])

        # Table 2 pooling on identical fixed patch score_maps
        for p_name, pooler in pooling_specs:
            p_scores = np.array(
                [
                    pooler.pool(smap, image=entry["rgb"], patch_size=default_patch)
                    for smap, entry in zip(test_eval["score_maps"], test_entries)
                ],
                dtype=np.float32,
            )
            pooling_oof_scores[p_name].extend(p_scores.tolist())
            pooling_seed_scores[p_name].append(p_scores)

        # Stage 5 triage on test
        for idx, (rec, entry, smap, pscore, hm, pmask) in enumerate(
            zip(
                test_recs,
                test_entries,
                test_eval["score_maps"],
                test_eval["pooled_scores"],
                test_eval["heatmaps"],
                test_eval["pred_masks"],
            )
        ):
            s5_m = mondrian_cal.predict_one(
                anomaly_score=float(pscore),
                score_map=smap,
                covariates=entry["cov"],
                heatmap=hm,
                trad_score=entry["trad_cue"],
                mondrian=True,
            )

            oof_triage_true.append(rec.triage_class)
            oof_triage_pred_sparsity.append(str(s5_m["triage_label"]))
            if np.unique(cal_triage).size >= 2:
                g_pred = str(
                    global_triage_clf.predict(np.array([[s5_m["calibrated_prob"]]]))[0]
                )
            else:
                g_pred = "Unaltered"
            oof_triage_pred_global.append(g_pred)

            # Save representative qualitative examples from canonical seed
            if seed_idx == 0:
                if rec.triage_class == "Unaltered" and "Unaltered" not in qualitative_records:
                    qualitative_records["Unaltered"] = {
                        "rgb": entry["rgb"],
                        "gt_mask": entry["mask"],
                        "heatmap": hm,
                        "binary_mask": pmask,
                        "calibrated_prob": float(s5_m["calibrated_prob"]),
                        "anomaly_score": float(pscore),
                        "triage_label": str(s5_m["triage_label"]),
                        "abstain_flag": bool(s5_m["abstain_flag"]),
                        "area_bin": rec.area_bin,
                        "mask_area_ratio": float(rec.mask_area_ratio),
                        "sample_id": rec.sample_id,
                    }
                elif rec.triage_class == "AI-Edited" and rec.area_bin in SMALL_BIN_NAMES:
                    if "AI-Edited (<=5%)" not in qualitative_records:
                        qualitative_records["AI-Edited (<=5%)"] = {
                            "rgb": entry["rgb"],
                            "gt_mask": entry["mask"],
                            "heatmap": hm,
                            "binary_mask": pmask,
                            "calibrated_prob": float(s5_m["calibrated_prob"]),
                            "anomaly_score": float(pscore),
                            "triage_label": str(s5_m["triage_label"]),
                            "abstain_flag": bool(s5_m["abstain_flag"]),
                            "area_bin": rec.area_bin,
                            "mask_area_ratio": float(rec.mask_area_ratio),
                            "sample_id": rec.sample_id,
                        }
                elif rec.triage_class == "AI-Edited" and rec.mask_area_ratio >= 0.10:
                    if "AI-Edited (>10%)" not in qualitative_records:
                        qualitative_records["AI-Edited (>10%)"] = {
                            "rgb": entry["rgb"],
                            "gt_mask": entry["mask"],
                            "heatmap": hm,
                            "binary_mask": pmask,
                            "calibrated_prob": float(s5_m["calibrated_prob"]),
                            "anomaly_score": float(pscore),
                            "triage_label": str(s5_m["triage_label"]),
                            "abstain_flag": bool(s5_m["abstain_flag"]),
                            "area_bin": rec.area_bin,
                            "mask_area_ratio": float(rec.mask_area_ratio),
                            "sample_id": rec.sample_id,
                        }
                elif rec.triage_class == "Traditionally Edited" and "Traditionally Edited" not in qualitative_records:
                    qualitative_records["Traditionally Edited"] = {
                        "rgb": entry["rgb"],
                        "gt_mask": entry["mask"],
                        "heatmap": hm,
                        "binary_mask": pmask,
                        "calibrated_prob": float(s5_m["calibrated_prob"]),
                        "anomaly_score": float(pscore),
                        "triage_label": str(s5_m["triage_label"]),
                        "abstain_flag": bool(s5_m["abstain_flag"]),
                        "area_bin": rec.area_bin,
                        "mask_area_ratio": float(rec.mask_area_ratio),
                        "sample_id": rec.sample_id,
                    }

        # Save canonical seed artifacts for app/api.py & app/streamlit_app.py
        if seed_idx == 0:
            canonical_artifacts = {
                "scorer": scorer,
                "calibrator": mondrian_cal,
                "val_tau": val_tau,
                "seed": int(seed),
            }

        # Baselines on identical train/test split
        npr_res = run_npr(
            records=test_recs,
            train_records=train_recs,
            cache_path=npr_cache,
            seed=int(seed),
            return_masks=True,
        )
        if npr_res.get("available"):
            baseline_oof_scores["NPR"].append(np.asarray(npr_res["scores"], dtype=np.float32))
            baseline_seed_scores["NPR"].append(np.asarray(npr_res["scores"], dtype=np.float32))
            if npr_res.get("pred_masks") is not None:
                baseline_oof_masks["NPR"].extend(npr_res["pred_masks"])
            baseline_notes["NPR"] = str(npr_res.get("backend", "npr"))

        trufor_res = run_trufor(
            records=test_recs,
            cache_path=trufor_cache,
            allow_fallback=True,
            return_masks=True,
        )
        if trufor_res.get("available"):
            baseline_oof_scores["TruFor"].append(np.asarray(trufor_res["scores"], dtype=np.float32))
            baseline_seed_scores["TruFor"].append(np.asarray(trufor_res["scores"], dtype=np.float32))
            if trufor_res.get("pred_masks") is not None:
                baseline_oof_masks["TruFor"].extend(trufor_res["pred_masks"])
            baseline_notes["TruFor"] = str(trufor_res.get("backend", "trufor"))

        aero_res = run_aeroblade(
            records=test_recs,
            cache_path=aero_cache,
            allow_model_load=False,
            patch_size=default_patch,
            pooling="mean",
            return_masks=True,
        )
        if aero_res.get("available"):
            baseline_available["AEROBLADE"] = True
            baseline_oof_scores["AEROBLADE"].append(np.asarray(aero_res["scores"], dtype=np.float32))
            baseline_seed_scores["AEROBLADE"].append(np.asarray(aero_res["scores"], dtype=np.float32))
            if aero_res.get("pred_masks") is not None:
                baseline_oof_masks["AEROBLADE"].extend(aero_res["pred_masks"])
            baseline_notes["AEROBLADE"] = str(aero_res.get("backend", "aeroblade"))

        clip_res = FrozenCLIPProbe(seed=int(seed), allow_model_load=False).evaluate(
            records=test_recs,
            train_records=train_recs,
            cache_path=clip_cache,
        )
        if clip_res.get("available"):
            baseline_available["CLIP-Probe"] = True
            baseline_oof_scores["CLIP-Probe"].append(np.asarray(clip_res["scores"], dtype=np.float32))
            baseline_seed_scores["CLIP-Probe"].append(np.asarray(clip_res["scores"], dtype=np.float32))
            baseline_notes["CLIP-Probe"] = str(clip_res.get("backend", "clip_probe"))

        # Table 4: Record Clean OOF metrics now and defer heavy degradations until Table 2 finishes.
        # When main_channels includes GPU C4/C5 caches (unavailable per degraded image), evaluate
        # Table 4 robustness/conformal and Table 3F E10 CPU latency on a matched CPU-channel twin.
        if main_channels == cpu_channels:
            r_scorer, r_m_cal, r_u_cal, r_tau, r_test_eval = (
                scorer,
                mondrian_cal,
                uncond_cal,
                val_tau,
                test_eval,
            )
        else:
            r_scorer = _fit_stage2_scorer(
                train_entries,
                channels=cpu_channels,
                patch_size=default_patch,
                boundary_ring_radius=default_ring_r,
                model_type=default_model_type,
                seed=int(seed),
                max_train_patches=max_patches_fit,
                device=resolved_device,
                config=config,
            )
            r_cal_eval = _evaluate_entries_with_scorer(
                cal_entries,
                scorer=r_scorer,
                channels=cpu_channels,
                patch_size=default_patch,
                topk_alpha=default_alpha,
                tau=0.5,
                config=config,
                run_localization=False,
            )
            r_tau = _select_val_threshold(cal_entries, r_cal_eval["score_maps"], config)
            r_m_cal = Stage5Calibrator(
                conformal_alpha=conformal_alpha,
                qf_bins=qf_bins,
                min_jpeg_qf=min_jpeg_qf,
                min_laplacian_var=min_lap_var,
                topk_alpha=default_alpha,
                tau=r_tau,
                seed=int(seed),
            ).fit(
                scores=r_cal_eval["pooled_scores"],
                labels=cal_labels,
                jpeg_qfs=cal_qfs,
                score_maps=r_cal_eval["score_maps"],
                triage_labels=cal_triage,
                trad_scores=cal_trad,
            )
            r_u_cal = Stage5Calibrator(
                conformal_alpha=conformal_alpha,
                qf_bins=[0, 101],
                min_jpeg_qf=0.0,
                min_laplacian_var=0.0,
                topk_alpha=default_alpha,
                tau=r_tau,
                seed=int(seed),
            ).fit(
                scores=r_cal_eval["pooled_scores"],
                labels=cal_labels,
                jpeg_qfs=cal_qfs,
                score_maps=r_cal_eval["score_maps"],
                triage_labels=cal_triage,
                trad_scores=cal_trad,
            )
            r_test_eval = _evaluate_entries_with_scorer(
                test_entries,
                scorer=r_scorer,
                channels=cpu_channels,
                patch_size=default_patch,
                topk_alpha=default_alpha,
                tau=r_tau,
                config=config,
                run_localization=True,
            )
            del r_cal_eval

        if seed_idx == 0:
            e10_artifacts = {
                "scorer": r_scorer,
                "calibrator": r_m_cal,
                "val_tau": float(r_tau),
            }

        for rec, entry, pscore, smap, hm, pmask in zip(
            test_recs,
            test_entries,
            r_test_eval["pooled_scores"],
            r_test_eval["score_maps"],
            r_test_eval["heatmaps"],
            r_test_eval["pred_masks"],
        ):
            s5 = r_m_cal.predict_one(
                anomaly_score=float(pscore),
                score_map=smap,
                covariates=entry["cov"],
                heatmap=hm,
                trad_score=entry["trad_cue"],
                mondrian=True,
            )
            s5_u_r = r_u_cal.predict_one(
                anomaly_score=float(pscore),
                score_map=smap,
                covariates=entry["cov"],
                heatmap=hm,
                trad_score=entry["trad_cue"],
                mondrian=False,
            )
            robust_oof["Clean"]["records"].append(rec)
            robust_oof["Clean"]["scores"].append(float(pscore))
            robust_oof["Clean"]["probs"].append(float(s5["calibrated_prob"]))
            robust_oof["Clean"]["abstain"].append(bool(s5["abstain_flag"]))
            if rec.label == 1 and pmask is not None:
                robust_oof["Clean"]["pixel_f1s"].append(compute_pixel_f1(pmask, entry["mask"]))

            for scope in ("Clean+Mixed", "Clean Only"):
                conformal_streams[scope]["Quality-Mondrian"]["y"].append(int(rec.label))
                conformal_streams[scope]["Quality-Mondrian"]["prob"].append(float(s5["calibrated_prob"]))
                conformal_streams[scope]["Quality-Mondrian"]["conf"].append(float(s5["conformal_confidence"]))
                conformal_streams[scope]["Quality-Mondrian"]["in_set"].append(int(rec.label) in s5["conformal_set"])
                conformal_streams[scope]["Quality-Mondrian"]["abstain"].append(bool(s5["abstain_flag"]))

                conformal_streams[scope]["Unconditional"]["y"].append(int(rec.label))
                conformal_streams[scope]["Unconditional"]["prob"].append(float(s5_u_r["calibrated_prob"]))
                conformal_streams[scope]["Unconditional"]["conf"].append(float(s5_u_r["conformal_confidence"]))
                conformal_streams[scope]["Unconditional"]["in_set"].append(int(rec.label) in s5_u_r["conformal_set"])
                conformal_streams[scope]["Unconditional"]["abstain"].append(bool(s5_u_r["abstain_flag"]))

        seed_robust_states.append(
            {
                "seed_idx": int(seed_idx),
                "scorer": r_scorer,
                "mondrian_cal": r_m_cal,
                "uncond_cal": r_u_cal,
                "val_tau": float(r_tau),
                "test_recs": list(test_recs),
            }
        )
        del cal_eval, test_eval, r_test_eval
        gc.collect()

    # ------------------------------------------------------------------
    # Aggregate Table 1: Stratified 6-bin Benchmark vs Baselines
    # ------------------------------------------------------------------
    oof_lens_arr = np.asarray(oof_lens_scores, dtype=np.float32)
    lens_stats = _compute_stratified_stats_with_ci(
        oof_records,
        oof_lens_arr,
        oof_lens_masks,
        oof_gt_masks,
        bootstrap_resamples,
        int(seeds[0]),
        ref_scores=None,
    )
    lens_seed_stats = _per_seed_bin_stats(seed_test_records, seed_lens_scores)

    table1_rows: List[Dict[str, Any]] = []
    for b_name in BIN_NAMES + ["Overall"]:
        st = lens_stats[b_name]
        sm, ss = lens_seed_stats[b_name]
        table1_rows.append(
            {
                "method": "LENS",
                "area_bin": b_name,
                "available": True,
                "n_pos": st["n_pos"],
                "n_neg": st["n_neg"],
                "auroc": st["auroc"],
                "auroc_ci_low": st["auroc_ci_low"],
                "auroc_ci_high": st["auroc_ci_high"],
                "ap": st["ap"],
                "ap_ci_low": st["ap_ci_low"],
                "ap_ci_high": st["ap_ci_high"],
                "tpr_at_1pct_fpr": st["tpr_at_1pct_fpr"],
                "pixel_f1": st["pixel_f1"],
                "pixel_iou": st["pixel_iou"],
                "boundary_f1": st["boundary_f1"],
                "delong_p_vs_lens": float("nan"),
                "delong_p_holm_vs_lens": float("nan"),
                "auroc_seed_mean": sm,
                "auroc_seed_std": ss,
                "note": main_note,
            }
        )

    delong_p_indices_t1: List[int] = []
    delong_p_vals_t1: List[float] = []
    for b_method in ("NPR", "TruFor", "AEROBLADE", "CLIP-Probe"):
        if not baseline_available[b_method] or not baseline_oof_scores[b_method]:
            for b_name in BIN_NAMES + ["Overall"]:
                table1_rows.append(
                    {
                        "method": b_method,
                        "area_bin": b_name,
                        "available": False,
                        "n_pos": lens_stats[b_name]["n_pos"],
                        "n_neg": lens_stats[b_name]["n_neg"],
                        "auroc": float("nan"),
                        "auroc_ci_low": float("nan"),
                        "auroc_ci_high": float("nan"),
                        "ap": float("nan"),
                        "ap_ci_low": float("nan"),
                        "ap_ci_high": float("nan"),
                        "tpr_at_1pct_fpr": float("nan"),
                        "pixel_f1": float("nan"),
                        "pixel_iou": float("nan"),
                        "boundary_f1": float("nan"),
                        "delong_p_vs_lens": float("nan"),
                        "delong_p_holm_vs_lens": float("nan"),
                        "auroc_seed_mean": float("nan"),
                        "auroc_seed_std": float("nan"),
                        "note": baseline_notes[b_method],
                    }
                )
            continue

        b_scores = np.concatenate(baseline_oof_scores[b_method], axis=0)
        b_masks = baseline_oof_masks.get(b_method) if b_method != "CLIP-Probe" else None
        if b_masks is not None and len(b_masks) != len(oof_records):
            b_masks = None
        b_stats = _compute_stratified_stats_with_ci(
            oof_records,
            b_scores,
            b_masks,
            oof_gt_masks,
            bootstrap_resamples,
            int(seeds[0]),
            ref_scores=oof_lens_arr,
        )
        b_seed_stats = _per_seed_bin_stats(seed_test_records, baseline_seed_scores[b_method])
        for b_name in BIN_NAMES + ["Overall"]:
            st = b_stats[b_name]
            sm, ss = b_seed_stats[b_name]
            row_idx = len(table1_rows)
            table1_rows.append(
                {
                    "method": b_method,
                    "area_bin": b_name,
                    "available": True,
                    "n_pos": st["n_pos"],
                    "n_neg": st["n_neg"],
                    "auroc": st["auroc"],
                    "auroc_ci_low": st["auroc_ci_low"],
                    "auroc_ci_high": st["auroc_ci_high"],
                    "ap": st["ap"],
                    "ap_ci_low": st["ap_ci_low"],
                    "ap_ci_high": st["ap_ci_high"],
                    "tpr_at_1pct_fpr": st["tpr_at_1pct_fpr"],
                    "pixel_f1": st["pixel_f1"],
                    "pixel_iou": st["pixel_iou"],
                    "boundary_f1": st["boundary_f1"],
                    "delong_p_vs_lens": st["delong_p"],
                    "delong_p_holm_vs_lens": float("nan"),
                    "auroc_seed_mean": sm,
                    "auroc_seed_std": ss,
                    "note": baseline_notes[b_method],
                }
            )
            if np.isfinite(st["delong_p"]):
                delong_p_indices_t1.append(row_idx)
                delong_p_vals_t1.append(float(st["delong_p"]))

    if delong_p_vals_t1:
        adj_t1 = holm_bonferroni(delong_p_vals_t1)
        for row_idx, adj_p in zip(delong_p_indices_t1, adj_t1):
            table1_rows[row_idx]["delong_p_holm_vs_lens"] = adj_p

    pd.DataFrame(table1_rows).to_csv(output_dir / "table1_mask_area.csv", index=False)

    # ------------------------------------------------------------------
    # Aggregate Table 2: Dilution Mechanism Proof (Fixed Patch Features)
    # ------------------------------------------------------------------
    mean_oof_arr = np.asarray(pooling_oof_scores["Mean"], dtype=np.float32)
    table2_rows: List[Dict[str, Any]] = []
    delong_p_indices_t2: List[int] = []
    delong_p_vals_t2: List[float] = []

    for p_name, _ in pooling_specs:
        p_arr = np.asarray(pooling_oof_scores[p_name], dtype=np.float32)
        p_stats = _compute_stratified_stats_with_ci(
            oof_records,
            p_arr,
            None,
            None,
            bootstrap_resamples,
            int(seeds[0]),
            ref_scores=mean_oof_arr if p_name != "Mean" else None,
        )
        p_seed_stats = _per_seed_bin_stats(seed_test_records, pooling_seed_scores[p_name])

        # Also extract Mean baseline stats for delta_auroc_vs_mean
        if p_name == "Mean":
            mean_stats_ref = p_stats

        for b_name in BIN_NAMES + ["Overall"]:
            st = p_stats[b_name]
            sm, ss = p_seed_stats[b_name]
            mean_auc = mean_stats_ref[b_name]["auroc"]
            delta_auc = (
                float(st["auroc"] - mean_auc)
                if (np.isfinite(st["auroc"]) and np.isfinite(mean_auc))
                else float("nan")
            )
            row_idx = len(table2_rows)
            table2_rows.append(
                {
                    "pooling_method": p_name,
                    "area_bin": b_name,
                    "n_pos": st["n_pos"],
                    "n_neg": st["n_neg"],
                    "auroc": st["auroc"],
                    "auroc_ci_low": st["auroc_ci_low"],
                    "auroc_ci_high": st["auroc_ci_high"],
                    "ap": st["ap"],
                    "tpr_at_1pct_fpr": st["tpr_at_1pct_fpr"],
                    "delta_auroc_vs_mean": delta_auc,
                    "delong_p_vs_mean": st["delong_p"],
                    "delong_p_holm_vs_mean": float("nan"),
                    "auroc_seed_mean": sm,
                    "auroc_seed_std": ss,
                }
            )
            if p_name != "Mean" and np.isfinite(st["delong_p"]):
                delong_p_indices_t2.append(row_idx)
                delong_p_vals_t2.append(float(st["delong_p"]))

    if delong_p_vals_t2:
        adj_t2 = holm_bonferroni(delong_p_vals_t2)
        for row_idx, adj_p in zip(delong_p_indices_t2, adj_t2):
            table2_rows[row_idx]["delong_p_holm_vs_mean"] = adj_p

    pd.DataFrame(table2_rows).to_csv(output_dir / "table2_dilution.csv", index=False)

    # Free Table 1 & Table 2 mask/score lists before heavy robustness & Table 3 ablations
    del (
        oof_records,
        oof_gt_masks,
        oof_lens_scores,
        oof_lens_masks,
        seed_test_records,
        seed_lens_scores,
        baseline_oof_scores,
        baseline_oof_masks,
        baseline_seed_scores,
        pooling_oof_scores,
        pooling_seed_scores,
    )
    gc.collect()

    # Compute Table 4 degradation stress conditions one condition at a time so at most
    # one condition's temporary feature cache is held in RAM.
    loc_cfg = config.get("stage4_localization", {})
    gf_r_deg = int(loc_cfg.get("guided_filter_radius", 8))
    gf_eps_deg = float(loc_cfg.get("guided_filter_eps", 0.01))
    min_area_deg = int(loc_cfg.get("min_component_area", 32))
    pooler_deg = _build_stage3_pooler(config, topk_alpha=default_alpha)

    extra_deg_specs = list(degradation_specs[1:]) + [
        ("JPEG QF=25", lambda im, mk: (apply_jpeg_compression(im, qf=25), mk.copy()))
    ]
    for cond_name, deg_fn in extra_deg_specs:
        cond_cache: Dict[str, Dict[str, Any]] = {}
        is_conformal_stress = cond_name in (
            "JPEG QF=50",
            "Blur sigma=2.0",
            "Sensor Noise sigma=8.0",
            "JPEG QF=25",
        )
        is_table4_cond = cond_name != "JPEG QF=25"
        for st in seed_robust_states:
            if quick_mode and st["seed_idx"] > 0:
                continue
            sc_s: PatchScorer = st["scorer"]
            m_cal: Stage5Calibrator = st["mondrian_cal"]
            u_cal: Stage5Calibrator = st["uncond_cal"]
            tau_s = float(st["val_tau"])
            for rec in st["test_recs"]:
                sid = rec.sample_id
                if sid not in cond_cache:
                    base_entry = feature_cache[default_patch][sid]
                    deg_img, deg_mask = deg_fn(base_entry["rgb"], base_entry["mask"])
                    cov_deg = extract_stage0_covariates(deg_img, config=config)
                    c1_d = extract_c1_npr(deg_img, patch_size=default_patch)
                    c2_d = extract_c2_frequency(deg_img, patch_size=default_patch, jpeg_qf=cov_deg.jpeg_qf)
                    c3_d = extract_c3_noise(deg_img, patch_size=default_patch)
                    cond_cache[sid] = {
                        "img": deg_img,
                        "mask": deg_mask,
                        "cov": cov_deg,
                        "feats": np.concatenate([c1_d["features"], c2_d["features"], c3_d["features"]], axis=1),
                        "grid_shape": c1_d["grid_shape"],
                    }
                cd = cond_cache[sid]
                smap_d = sc_s.predict_patch_map(cd["feats"], cd["grid_shape"])
                pscore_d = float(pooler_deg.pool(smap_d, image=cd["img"], patch_size=default_patch))
                if is_table4_cond and rec.label == 1:
                    loc_d = localize_edits(
                        smap_d,
                        cd["img"],
                        tau=tau_s,
                        guided_filter_radius=gf_r_deg,
                        guided_filter_eps=gf_eps_deg,
                        min_component_area=min_area_deg,
                    )
                else:
                    loc_d = {"heatmap": None, "binary_mask": None}
                s5_m = m_cal.predict_one(
                    anomaly_score=pscore_d,
                    score_map=smap_d,
                    covariates=cd["cov"],
                    heatmap=loc_d["heatmap"],
                    mondrian=True,
                )
                if is_table4_cond:
                    robust_oof[cond_name]["records"].append(rec)
                    robust_oof[cond_name]["scores"].append(pscore_d)
                    robust_oof[cond_name]["probs"].append(float(s5_m["calibrated_prob"]))
                    robust_oof[cond_name]["abstain"].append(bool(s5_m["abstain_flag"]))
                    if rec.label == 1 and loc_d["binary_mask"] is not None:
                        robust_oof[cond_name]["pixel_f1s"].append(
                            compute_pixel_f1(loc_d["binary_mask"], cd["mask"])
                        )
                if is_conformal_stress:
                    s5_u = u_cal.predict_one(
                        anomaly_score=pscore_d,
                        score_map=smap_d,
                        covariates=cd["cov"],
                        heatmap=loc_d["heatmap"],
                        mondrian=False,
                    )
                    for scope in ("Clean+Mixed", "Degraded Only"):
                        conformal_streams[scope]["Quality-Mondrian"]["y"].append(int(rec.label))
                        conformal_streams[scope]["Quality-Mondrian"]["prob"].append(float(s5_m["calibrated_prob"]))
                        conformal_streams[scope]["Quality-Mondrian"]["conf"].append(float(s5_m["conformal_confidence"]))
                        conformal_streams[scope]["Quality-Mondrian"]["in_set"].append(int(rec.label) in s5_m["conformal_set"])
                        conformal_streams[scope]["Quality-Mondrian"]["abstain"].append(bool(s5_m["abstain_flag"]))

                        conformal_streams[scope]["Unconditional"]["y"].append(int(rec.label))
                        conformal_streams[scope]["Unconditional"]["prob"].append(float(s5_u["calibrated_prob"]))
                        conformal_streams[scope]["Unconditional"]["conf"].append(float(s5_u["conformal_confidence"]))
                        conformal_streams[scope]["Unconditional"]["in_set"].append(int(rec.label) in s5_u["conformal_set"])
                        conformal_streams[scope]["Unconditional"]["abstain"].append(bool(s5_u["abstain_flag"]))
        del cond_cache
        gc.collect()

    del seed_robust_states
    gc.collect()

    # ------------------------------------------------------------------
    # Table 3: Channel, Boundary-Ring, Patch-Size, Scorer, E7 Triage, E10 Latency
    # ------------------------------------------------------------------
    table3_rows: List[Dict[str, Any]] = []

    table3_memo: Dict[Tuple[Tuple[str, ...], int, int, str, bool], Dict[str, Any]] = {}

    def _run_ablation_variant(
        channels: Sequence[str],
        patch_size: int,
        boundary_ring_radius: int,
        model_type: str,
        measure_scorer_latency: bool = False,
    ) -> Dict[str, Any]:
        memo_key = (tuple(channels), int(patch_size), int(boundary_ring_radius), str(model_type), bool(measure_scorer_latency))
        if memo_key in table3_memo:
            return dict(table3_memo[memo_key])

        if patch_size not in feature_cache:
            print(f"[LENS] Extracting features for patch_size={patch_size}...", flush=True)
            feature_cache[patch_size] = {
                rec.sample_id: _extract_sample_entry(
                    rec,
                    patch_size=patch_size,
                    target_size=target_size,
                    config=config,
                    c4_cache=(c4_cache if patch_size == default_patch else None),
                    c5_cache=(c5_cache if patch_size == default_patch else None),
                )
                for rec in records
            }

        var_records: List[SampleRecord] = []
        var_scores: List[float] = []
        f1s: List[float] = []
        ious: List[float] = []
        bf1s: List[float] = []
        scorer_lat_ms: List[float] = []

        ablate_seeds = seeds[:1] if (quick_mode and (patch_size != default_patch or model_type == "mlp")) else seeds
        for seed in ablate_seeds:
            sp = split_by_source_image_id(
                records,
                train_ratio=split_ratios[0],
                cal_ratio=split_ratios[1],
                test_ratio=split_ratios[2],
                seed=int(seed),
            )
            tr_e = [feature_cache[patch_size][r.sample_id] for r in sp["train"]]
            ca_e = [feature_cache[patch_size][r.sample_id] for r in sp["cal"]]
            te_e = [feature_cache[patch_size][r.sample_id] for r in sp["test"]]

            sc = _fit_stage2_scorer(
                tr_e,
                channels=channels,
                patch_size=patch_size,
                boundary_ring_radius=boundary_ring_radius,
                model_type=model_type,
                seed=int(seed),
                max_train_patches=max_patches_fit,
                device=resolved_device,
                config=config,
            )
            ca_ev = _evaluate_entries_with_scorer(
                ca_e, sc, channels, patch_size, default_alpha, 0.5, config, run_localization=False
            )
            tau_v = _select_val_threshold(ca_e, ca_ev["score_maps"], config)
            te_ev = _evaluate_entries_with_scorer(
                te_e, sc, channels, patch_size, default_alpha, tau_v, config, run_localization=True, localize_pos_only=True
            )
            var_records.extend(sp["test"])
            var_scores.extend(te_ev["pooled_scores"].tolist())
            for rec_t, pm_t, entry_t in zip(sp["test"], te_ev["pred_masks"], te_e):
                if rec_t.label == 1 and pm_t is not None:
                    f1s.append(compute_pixel_f1(pm_t, entry_t["mask"]))
                    ious.append(compute_iou(pm_t, entry_t["mask"]))
                    bf1s.append(compute_boundary_tolerant_f1(pm_t, entry_t["mask"], tolerance_px=4))
            if measure_scorer_latency:
                scorer_lat_ms.extend(te_ev["stage2_ms"])
            del sc, tr_e, ca_e, te_e, ca_ev, te_ev
            gc.collect()

        scores_arr = np.asarray(var_scores, dtype=np.float32)
        labels_arr = np.array([int(r.label) for r in var_records], dtype=np.int64)
        ov_auc, ov_lo, ov_hi = _safe_bootstrap(
            labels_arr, scores_arr, compute_auroc, bootstrap_resamples, int(seeds[0])
        )
        sm_auc, sm_lo, sm_hi = _small_area_auroc_ci(
            var_records, scores_arr, bootstrap_resamples, int(seeds[0])
        )
        ov_ap = compute_ap(labels_arr, scores_arr)

        lat_mean = (
            float(np.mean([e["timings_ms"]["stage0_to_c3"] for e in feature_cache[patch_size].values()]))
            if not measure_scorer_latency
            else float(np.mean(scorer_lat_ms))
        )
        lat_std = (
            float(np.std([e["timings_ms"]["stage0_to_c3"] for e in feature_cache[patch_size].values()]))
            if not measure_scorer_latency
            else float(np.std(scorer_lat_ms))
        )
        out_res = {
            "overall_auroc": ov_auc,
            "overall_auroc_ci_low": ov_lo,
            "overall_auroc_ci_high": ov_hi,
            "small_area_auroc": sm_auc,
            "small_area_auroc_ci_low": sm_lo,
            "small_area_auroc_ci_high": sm_hi,
            "overall_ap": ov_ap,
            "pixel_f1": float(np.mean(f1s)) if f1s else float("nan"),
            "pixel_iou": float(np.mean(ious)) if ious else float("nan"),
            "boundary_f1": float(np.mean(bf1s)) if bf1s else float("nan"),
            "latency_ms_mean": lat_mean,
            "latency_ms_std": lat_std,
        }
        table3_memo[memo_key] = out_res
        return dict(out_res)

    # 3A. Channel ablation
    channel_configs: List[Tuple[str, Sequence[str], bool, str]] = [
        ("C1 (NPR)", ["c1"], True, "Single channel C1"),
        ("C2 (DCT+Haar)", ["c2"], True, "Single channel C2"),
        ("C3 (SRM Noise)", ["c3"], True, "Single channel C3"),
        ("C1+C2+C3 (LENS-CPU)", ["c1", "c2", "c3"], True, "Full CPU channel fusion"),
        ("C1+C2+C3+C4", ["c1", "c2", "c3", "c4"], c4_all_available, "CPU + cached SD-VAE LPIPS" if c4_all_available else "C4 .npz cache absent"),
        ("C1+C2+C3+C4+C5", ["c1", "c2", "c3", "c4", "c5"], c4_all_available and c5_all_available, "CPU + cached C4 + C5 DINOv2" if (c4_all_available and c5_all_available) else "C4/C5 .npz cache absent"),
        ("C3+C4+C5", ["c3", "c4", "c5"], c4_all_available and c5_all_available, "SRM Noise + cached C4 + C5 DINOv2" if (c4_all_available and c5_all_available) else "C4/C5 .npz cache absent"),
        ("C1+C3+C4+C5", ["c1", "c3", "c4", "c5"], c4_all_available and c5_all_available, "NPR + SRM + cached C4 + C5 DINOv2" if (c4_all_available and c5_all_available) else "C4/C5 .npz cache absent"),
    ]
    for label, chs, is_avail, note in channel_configs:
        if not is_avail:
            table3_rows.append(
                {
                    "ablation_group": "channel",
                    "variant": label,
                    "available": False,
                    "overall_auroc": float("nan"),
                    "overall_auroc_ci_low": float("nan"),
                    "overall_auroc_ci_high": float("nan"),
                    "small_area_auroc": float("nan"),
                    "small_area_auroc_ci_low": float("nan"),
                    "small_area_auroc_ci_high": float("nan"),
                    "overall_ap": float("nan"),
                    "pixel_f1": float("nan"),
                    "pixel_iou": float("nan"),
                    "boundary_f1": float("nan"),
                    "balanced_accuracy": float("nan"),
                    "macro_f1": float("nan"),
                    "latency_ms_mean": float("nan"),
                    "latency_ms_std": float("nan"),
                    "notes": note,
                }
            )
            continue
        res = _run_ablation_variant(chs, default_patch, default_ring_r, default_model_type)
        table3_rows.append(
            {
                "ablation_group": "channel",
                "variant": label,
                "available": True,
                **res,
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "notes": note,
            }
        )

    # 3B. Boundary-ring radius ablation
    for r in (0, 4, 8, 16):
        res = _run_ablation_variant(main_channels, default_patch, r, default_model_type)
        table3_rows.append(
            {
                "ablation_group": "boundary_ring_radius",
                "variant": f"r={r}",
                "available": True,
                **res,
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "notes": f"dilate(M,{r}) XOR erode(M,{r})",
            }
        )

    # 3C. Patch size ablation
    for p in (4, 8, 16):
        ablate_chs = main_channels if p == default_patch else cpu_channels
        res = _run_ablation_variant(ablate_chs, p, default_ring_r, default_model_type)
        if p != default_patch:
            feature_cache.pop(p, None)
            gc.collect()
        table3_rows.append(
            {
                "ablation_group": "patch_size",
                "variant": f"p={p}",
                "available": True,
                **res,
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "notes": f"Non-overlapping {p}x{p} patch grid ({'+'.join(c.upper() for c in ablate_chs)})",
            }
        )

    # 3D. Scorer ablation
    for m_type in ("lightgbm", "logreg", "mlp"):
        res = _run_ablation_variant(
            main_channels, default_patch, default_ring_r, m_type, measure_scorer_latency=True
        )
        table3_rows.append(
            {
                "ablation_group": "scorer",
                "variant": m_type,
                "available": True,
                **res,
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "notes": f"Stage 2 scorer={m_type} (latency=Stage 2 scoring ms)",
            }
        )

    # 3E. E7 4-Class Triage Balanced Accuracy (H4)
    bal_acc_sp = compute_balanced_accuracy(oof_triage_true, oof_triage_pred_sparsity)
    macro_f1_sp = float(f1_score(oof_triage_true, oof_triage_pred_sparsity, labels=TRIAGE_CLASSES, average="macro", zero_division=0))
    per_cls_f1_sp = f1_score(oof_triage_true, oof_triage_pred_sparsity, labels=TRIAGE_CLASSES, average=None, zero_division=0)
    cm_sp = compute_confusion_matrix(oof_triage_true, oof_triage_pred_sparsity, labels=TRIAGE_CLASSES)

    bal_acc_gl = compute_balanced_accuracy(oof_triage_true, oof_triage_pred_global)
    macro_f1_gl = float(f1_score(oof_triage_true, oof_triage_pred_global, labels=TRIAGE_CLASSES, average="macro", zero_division=0))

    table3_rows.append(
        {
            "ablation_group": "triage_e7",
            "variant": "4-Class Triage (With Sparsity)",
            "available": True,
            "overall_auroc": float("nan"),
            "overall_auroc_ci_low": float("nan"),
            "overall_auroc_ci_high": float("nan"),
            "small_area_auroc": float("nan"),
            "small_area_auroc_ci_low": float("nan"),
            "small_area_auroc_ci_high": float("nan"),
            "overall_ap": float("nan"),
            "pixel_f1": float("nan"),
            "pixel_iou": float("nan"),
            "boundary_f1": float("nan"),
            "balanced_accuracy": bal_acc_sp,
            "macro_f1": macro_f1_sp,
            "latency_ms_mean": float("nan"),
            "latency_ms_std": float("nan"),
            "notes": "Gini + top-1% energy + Stage 5 triage",
        }
    )
    table3_rows.append(
        {
            "ablation_group": "triage_e7",
            "variant": "4-Class Triage (Global Score Only)",
            "available": True,
            "overall_auroc": float("nan"),
            "overall_auroc_ci_low": float("nan"),
            "overall_auroc_ci_high": float("nan"),
            "small_area_auroc": float("nan"),
            "small_area_auroc_ci_low": float("nan"),
            "small_area_auroc_ci_high": float("nan"),
            "overall_ap": float("nan"),
            "pixel_f1": float("nan"),
            "pixel_iou": float("nan"),
            "boundary_f1": float("nan"),
            "balanced_accuracy": bal_acc_gl,
            "macro_f1": macro_f1_gl,
            "latency_ms_mean": float("nan"),
            "latency_ms_std": float("nan"),
            "notes": "Ablated: calibrated_prob only (no spatial sparsity)",
        }
    )

    # 3F. E10 CPU Latency benchmark (measured after warmup on 512x512 samples)
    assert canonical_artifacts is not None
    can_scorer: PatchScorer = canonical_artifacts["scorer"]
    can_cal: Stage5Calibrator = canonical_artifacts["calibrator"]
    can_tau: float = float(canonical_artifacts["val_tau"])
    e10_src = canonical_artifacts if main_channels == cpu_channels else e10_artifacts
    assert e10_src is not None
    e10_scorer: PatchScorer = e10_src["scorer"]
    e10_cal: Stage5Calibrator = e10_src["calibrator"]
    e10_tau: float = float(e10_src["val_tau"])
    lat_samples = list(feature_cache[default_patch].values())[: min(20, len(records))]
    pool_e10 = _build_stage3_pooler(config, topk_alpha=default_alpha)
    gf_r = int(config.get("stage4_localization", {}).get("guided_filter_radius", 8))
    gf_eps = float(config.get("stage4_localization", {}).get("guided_filter_eps", 0.01))
    min_area = int(config.get("stage4_localization", {}).get("min_component_area", 32))
    # Warmup
    if lat_samples:
        _w_rgb = lat_samples[0]["rgb"]
        _w_cov = extract_stage0_covariates(_w_rgb, config=config)
        _w_c1 = extract_c1_npr(_w_rgb, patch_size=default_patch)
        _w_c2 = extract_c2_frequency(_w_rgb, patch_size=default_patch, jpeg_qf=_w_cov.jpeg_qf)
        _w_c3 = extract_c3_noise(_w_rgb, patch_size=default_patch)
        _w_f = np.concatenate([_w_c1["features"], _w_c2["features"], _w_c3["features"]], axis=1)
        _w_sm = e10_scorer.predict_patch_map(_w_f, _w_c1["grid_shape"])
        _w_ps = pool_e10.pool(_w_sm, image=_w_rgb, patch_size=default_patch)
        _w_loc = localize_edits(
            _w_sm,
            _w_rgb,
            tau=e10_tau,
            guided_filter_radius=gf_r,
            guided_filter_eps=gf_eps,
            min_component_area=min_area,
        )
        _ = e10_cal.predict_one(anomaly_score=_w_ps, score_map=_w_sm, covariates=_w_cov, heatmap=_w_loc["heatmap"])

    timings: Dict[str, List[float]] = {
        k: []
        for k in (
            "Stage0",
            "C1",
            "C2",
            "C3",
            "Stage0+C1+C2+C3",
            "Stage2",
            "Stage3",
            "Stage4",
            "Stage5",
            "Full Pipeline (Stage0-5)",
        )
    }

    for item in lat_samples:
        rgb = item["rgb"]
        t_start = time.perf_counter()

        ts0 = time.perf_counter()
        cov = extract_stage0_covariates(rgb, config=config)
        d0 = (time.perf_counter() - ts0) * 1000.0

        tc1 = time.perf_counter()
        r1 = extract_c1_npr(rgb, patch_size=default_patch)
        d1 = (time.perf_counter() - tc1) * 1000.0

        tc2 = time.perf_counter()
        r2 = extract_c2_frequency(rgb, patch_size=default_patch, jpeg_qf=cov.jpeg_qf)
        d2 = (time.perf_counter() - tc2) * 1000.0

        tc3 = time.perf_counter()
        r3 = extract_c3_noise(rgb, patch_size=default_patch)
        d3 = (time.perf_counter() - tc3) * 1000.0

        feats = np.concatenate([r1["features"], r2["features"], r3["features"]], axis=1)

        ts2 = time.perf_counter()
        sm = e10_scorer.predict_patch_map(feats, r1["grid_shape"])
        ds2 = (time.perf_counter() - ts2) * 1000.0

        ts3 = time.perf_counter()
        ps = pool_e10.pool(sm, image=rgb, patch_size=default_patch)
        ds3 = (time.perf_counter() - ts3) * 1000.0

        ts4 = time.perf_counter()
        loc = localize_edits(
            sm, rgb, tau=e10_tau, guided_filter_radius=gf_r, guided_filter_eps=gf_eps, min_component_area=min_area
        )
        ds4 = (time.perf_counter() - ts4) * 1000.0

        ts5 = time.perf_counter()
        _ = e10_cal.predict_one(anomaly_score=ps, score_map=sm, covariates=cov, heatmap=loc["heatmap"])
        ds5 = (time.perf_counter() - ts5) * 1000.0

        d_full = (time.perf_counter() - t_start) * 1000.0

        timings["Stage0"].append(d0)
        timings["C1"].append(d1)
        timings["C2"].append(d2)
        timings["C3"].append(d3)
        timings["Stage0+C1+C2+C3"].append(d0 + d1 + d2 + d3)
        timings["Stage2"].append(ds2)
        timings["Stage3"].append(ds3)
        timings["Stage4"].append(ds4)
        timings["Stage5"].append(ds5)
        timings["Full Pipeline (Stage0-5)"].append(d_full)

    for stage_name, vals in timings.items():
        table3_rows.append(
            {
                "ablation_group": "latency_e10",
                "variant": stage_name,
                "available": True,
                "overall_auroc": float("nan"),
                "overall_auroc_ci_low": float("nan"),
                "overall_auroc_ci_high": float("nan"),
                "small_area_auroc": float("nan"),
                "small_area_auroc_ci_low": float("nan"),
                "small_area_auroc_ci_high": float("nan"),
                "overall_ap": float("nan"),
                "pixel_f1": float("nan"),
                "pixel_iou": float("nan"),
                "boundary_f1": float("nan"),
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "latency_ms_mean": float(np.mean(vals)) if vals else float("nan"),
                "latency_ms_std": float(np.std(vals)) if vals else float("nan"),
                "notes": f"Measured over {len(vals)} CPU 512x512 runs (p={default_patch})",
            }
        )

    pd.DataFrame(table3_rows).to_csv(output_dir / "table3_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # Table 4: Robustness Across Degradations & Conformal Risk-Coverage
    # ------------------------------------------------------------------
    table4_suffix = "" if main_channels == cpu_channels else " (C1+C2+C3)"
    table4_rows: List[Dict[str, Any]] = []
    for cond_name, _ in degradation_specs:
        bucket = robust_oof[cond_name]
        recs_c = bucket["records"]
        yt = np.array([int(r.label) for r in recs_c], dtype=np.int64)
        ys = np.asarray(bucket["scores"], dtype=np.float32)
        yp = np.asarray(bucket["probs"], dtype=np.float32)
        abst = np.asarray(bucket["abstain"], dtype=bool)

        auc_est, auc_lo, auc_hi = _safe_bootstrap(yt, ys, compute_auroc, bootstrap_resamples, int(seeds[0]))
        ap_est = compute_ap(yt, ys)

        f1s = list(bucket.get("pixel_f1s", []))
        keep = ~abst
        sel_auc = (
            compute_auroc(yt[keep], ys[keep])
            if (np.sum(keep) > 0 and np.unique(yt[keep]).size >= 2)
            else float("nan")
        )

        table4_rows.append(
            {
                "section": "robustness",
                "condition": cond_name,
                "n_samples": int(len(recs_c)),
                "auroc": auc_est,
                "auroc_ci_low": auc_lo,
                "auroc_ci_high": auc_hi,
                "ap": ap_est,
                "pixel_f1": float(np.mean(f1s)) if f1s else float("nan"),
                "ece": compute_ece(yt, yp),
                "brier": compute_brier_score(yt, yp),
                "aurc": compute_aurc(yt, yp),
                "coverage_at_5pct_risk": compute_coverage_at_risk(yt, yp, target_risk=0.05),
                "empirical_coverage": float("nan"),
                "abstain_rate": float(np.mean(abst)) if abst.size else 0.0,
                "selective_auroc": sel_auc,
                "notes": f"Held-out test degradation{table4_suffix}",
            }
        )

    conformal_curves_export: Dict[str, Any] = {}
    for scope in ("Clean+Mixed", "Clean Only", "Degraded Only"):
        for mode in ("Unconditional", "Quality-Mondrian"):
            d = conformal_streams[scope][mode]
            yt = np.asarray(d["y"], dtype=np.int64)
            yp = np.asarray(d["prob"], dtype=np.float64)
            conf = np.asarray(d["conf"], dtype=np.float64)
            in_set = np.asarray(d["in_set"], dtype=bool)
            abst = np.asarray(d["abstain"], dtype=bool)

            ece = compute_ece(yt, yp)
            brier = compute_brier_score(yt, yp)
            aurc = compute_aurc(yt, yp, confidence=conf)
            cov5 = compute_coverage_at_risk(yt, yp, confidence=conf, target_risk=0.05)
            emp_cov = float(np.mean(in_set)) if in_set.size else float("nan")
            abst_rate = float(np.mean(abst)) if abst.size else 0.0
            keep = ~abst
            sel_auc = (
                compute_auroc(yt[keep], yp[keep])
                if (np.sum(keep) > 0 and np.unique(yt[keep]).size >= 2)
                else float("nan")
            )

            table4_rows.append(
                {
                    "section": "conformal",
                    "condition": f"{mode} ({scope})",
                    "n_samples": int(yt.size),
                    "auroc": compute_auroc(yt, yp),
                    "auroc_ci_low": float("nan"),
                    "auroc_ci_high": float("nan"),
                    "ap": compute_ap(yt, yp),
                    "pixel_f1": float("nan"),
                    "ece": ece,
                    "brier": brier,
                    "aurc": aurc,
                    "coverage_at_5pct_risk": cov5,
                    "empirical_coverage": emp_cov,
                    "abstain_rate": abst_rate,
                    "selective_auroc": sel_auc,
                    "notes": f"Conformal alpha={conformal_alpha}, scope={scope}{table4_suffix}",
                }
            )

            if scope == "Clean+Mixed":
                rc = compute_risk_coverage_curve(yt, yp, confidence=conf)
                conformal_curves_export[mode] = {
                    "coverage": rc["coverage"].tolist(),
                    "risk": rc["risk"].tolist(),
                    "aurc": aurc,
                    "coverage_at_5pct_risk": cov5,
                    "ece": ece,
                    "brier": brier,
                    "empirical_coverage": emp_cov,
                    "abstain_rate": abst_rate,
                }

    pd.DataFrame(table4_rows).to_csv(output_dir / "table4_robustness_conformal.csv", index=False)

    # ------------------------------------------------------------------
    # Persist canonical Stage 2 & Stage 5 models + qualitative samples
    # ------------------------------------------------------------------
    scorer_path = models_dir / "patch_scorer.pkl"
    scorer_p_path = models_dir / f"patch_scorer_p{default_patch}.pkl"
    cal_path = models_dir / "stage5_calibrator.pkl"
    can_scorer.save(scorer_path)
    can_scorer.save(scorer_p_path)
    can_cal.save(cal_path)

    meta_payload = {
        "source": "train_and_ablate",
        "seed": int(canonical_artifacts["seed"]),
        "patch_size": int(default_patch),
        "model_type": default_model_type,
        "training_device": str(getattr(can_scorer, "training_device", resolved_device)),
        "scorer_backend": str(getattr(can_scorer, "backend_name", default_model_type)),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "tau": float(can_tau),
        "pooling_method": default_pool_method,
        "topk_alpha": float(default_alpha),
        "blur_ksize": int(default_blur_ksize),
        "mean_weight": float(default_mean_weight),
        "min_component_area": int(config.get("stage4_localization", {}).get("min_component_area", 32)),
        "channels": main_channel_names,
        "active_channels": list(main_channels),
        "pipeline_mode": main_note,
        "n_features": int(can_scorer.n_features_in_ or 0),
        "c4_cache_used": bool("c4" in main_channels),
        "c5_cache_used": bool("c5" in main_channels),
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(meta_payload, indent=2), encoding="utf-8"
    )

    if qualitative_records:
        qual_order = [
            k
            for k in ("Unaltered", "AI-Edited (<=5%)", "AI-Edited (>10%)", "Traditionally Edited")
            if k in qualitative_records
        ]
        np.savez_compressed(
            output_dir / "qualitative_samples.npz",
            categories=np.asarray(qual_order, dtype=str),
            rgbs=np.stack([qualitative_records[k]["rgb"] for k in qual_order], axis=0),
            gt_masks=np.stack([qualitative_records[k]["gt_mask"] for k in qual_order], axis=0),
            heatmaps=np.stack([qualitative_records[k]["heatmap"] for k in qual_order], axis=0),
            binary_masks=np.stack([qualitative_records[k]["binary_mask"] for k in qual_order], axis=0),
            calibrated_probs=np.asarray([qualitative_records[k]["calibrated_prob"] for k in qual_order], dtype=np.float32),
            anomaly_scores=np.asarray([qualitative_records[k]["anomaly_score"] for k in qual_order], dtype=np.float32),
            triage_labels=np.asarray([qualitative_records[k]["triage_label"] for k in qual_order], dtype=str),
            abstain_flags=np.asarray([qualitative_records[k]["abstain_flag"] for k in qual_order], dtype=bool),
            area_bins=np.asarray([qualitative_records[k]["area_bin"] for k in qual_order], dtype=str),
            mask_area_ratios=np.asarray([qualitative_records[k]["mask_area_ratio"] for k in qual_order], dtype=np.float32),
            sample_ids=np.asarray([qualitative_records[k]["sample_id"] for k in qual_order], dtype=str),
        )

    # Full JSON bundle
    results_json = _json_sanitize(
        {
            "metadata": {
                "project": config.get("project", {}).get("name", "LENS-Forensics"),
                "seeds": [int(s) for s in seeds],
                "num_total_records": len(records),
                "patch_size": default_patch,
                "boundary_ring_radius": default_ring_r,
                "model_type": default_model_type,
                "resolved_device": resolved_device,
                "gpu_name": gpu_name,
                "gpu_vram_gb": gpu_vram_gb,
                "pooling_method": default_pool_method,
                "topk_alpha": default_alpha,
                "blur_ksize": default_blur_ksize,
                "mean_weight": default_mean_weight,
                "main_channels": list(main_channels),
                "main_note": main_note,
                "conformal_alpha": conformal_alpha,
                "bootstrap_resamples": bootstrap_resamples,
                "c4_available": c4_all_available,
                "c5_available": c5_all_available,
                "baseline_availability": baseline_available,
            },
            "table1_mask_area": table1_rows,
            "table2_dilution": table2_rows,
            "table3_ablation": table3_rows,
            "table4_robustness_conformal": table4_rows,
            "triage_e7_details": {
                "classes": TRIAGE_CLASSES,
                "balanced_accuracy_with_sparsity": bal_acc_sp,
                "macro_f1_with_sparsity": macro_f1_sp,
                "per_class_f1_with_sparsity": {
                    cls_name: float(f1_v)
                    for cls_name, f1_v in zip(TRIAGE_CLASSES, per_cls_f1_sp)
                },
                "confusion_matrix_with_sparsity": cm_sp.tolist(),
                "balanced_accuracy_global_only": bal_acc_gl,
                "macro_f1_global_only": macro_f1_gl,
            },
            "conformal_curves": conformal_curves_export,
        }
    )
    (output_dir / "ablation_results.json").write_text(
        json.dumps(results_json, indent=2), encoding="utf-8"
    )
    return results_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-seed LENS training, ablations, baselines, and robustness evaluation."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config (defaults to configs/default.yaml).")
    parser.add_argument("--manifest", type=Path, default=None, help="Dataset manifest JSON (records loaded directly, e.g. the OpenSDID cache manifest).")
    parser.add_argument(
        "--path-prefix",
        default="",
        help="With --manifest: replace the leading /content/drive/MyDrive with this local path (e.g. a Drive mirror directory).",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Directory with controlled/AutoSplice/CocoGlide data.")
    parser.add_argument("--features-dir", type=Path, default=None, help="Directory containing cached GPU .npz features.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for JSON, CSVs, and fitted models.")
    parser.add_argument("--run-local-benchmark", action="store_true", help="Run on deterministic local camera benchmark.")
    parser.add_argument("--n-sources", type=int, default=40, help="Number of base source photos for local camera benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override random seeds (default from config).")
    parser.add_argument("--bootstrap-resamples", type=int, default=None, help="Override bootstrap resample count.")
    parser.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Compute device (default from config: auto).")
    parser.add_argument("--model-type", default=None, choices=["lightgbm", "logreg", "mlp"], help="Override Stage 2 patch scorer model.")
    parser.add_argument("--extract-gpu", action="store_true", help="Extract C4 (SD-VAE), C5 (DINOv2), AEROBLADE & CLIP on CUDA GPU.")
    parser.add_argument("--gpu-batch-size", type=int, default=None, help="GPU batch size (default 4 for 8 GB RTX 4070).")
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode (n_sources=24, bootstrap=200).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else cfg.get("project", {}).get("seeds", [42, 123, 2026]))]
    boot_n = int(
        args.bootstrap_resamples
        if args.bootstrap_resamples is not None
        else (200 if args.quick else cfg.get("evaluation", {}).get("bootstrap_resamples", 1000))
    )

    if args.manifest is not None and not args.run_local_benchmark:
        records = _load_records_from_manifest(args.manifest, path_prefix=args.path_prefix)
    elif args.dataset_dir is not None and not args.run_local_benchmark:
        records = _load_records_from_dataset_dir(args.dataset_dir)
    else:
        n_sources = 24 if args.quick else int(args.n_sources)
        records = build_local_camera_benchmark(n_sources=n_sources, seed=seeds[0])

    feat_dir = args.features_dir
    if feat_dir is None and (PROJECT_ROOT / "data" / "features").is_dir():
        feat_dir = PROJECT_ROOT / "data" / "features"

    results = run_experiments(
        config=cfg,
        records=records,
        seeds=seeds,
        output_dir=args.output_dir,
        features_dir=feat_dir,
        bootstrap_resamples=boot_n,
        quick_mode=bool(args.quick),
        device=args.device,
        model_type_override=args.model_type,
        extract_gpu=bool(args.extract_gpu),
        gpu_batch_size=args.gpu_batch_size,
    )

    t3 = results["table3_ablation"]
    lat_row = next((r for r in t3 if r["ablation_group"] == "latency_e10" and r["variant"] == "Stage0+C1+C2+C3"), None)
    lat_str = (
        f"{lat_row['latency_ms_mean']:.2f} +/- {lat_row['latency_ms_std']:.2f} ms"
        if lat_row and lat_row["latency_ms_mean"] is not None
        else "N/A"
    )
    print(f"[LENS] Completed {len(seeds)} seeds -> {args.output_dir} | CPU Stage0+C1-C3 latency: {lat_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
