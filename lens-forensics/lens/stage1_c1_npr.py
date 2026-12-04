"""Stage 1 Channel C1: Vectorized 2x2 Neighboring Pixel Relationships (NPR)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from lens import extract_patches_grid, prepare_image_no_resample

_VALID_PATCH_SIZES = (4, 8, 16)
_RGB_NAMES = ("r", "g", "b")
_SIGNAL_NAMES = ("dh", "dv", "res2x2")
_STAT_NAMES = ("mean", "std", "skew", "kurtosis")

FEATURE_NAMES: List[str] = [
    f"{sig}_{ch}_{stat}"
    for stat in _STAT_NAMES
    for sig in _SIGNAL_NAMES
    for ch in _RGB_NAMES
] + [f"eh_ev_ratio_{ch}" for ch in _RGB_NAMES] + [f"eh_ev_log_{ch}" for ch in _RGB_NAMES]


def extract_c1_npr(image: np.ndarray, patch_size: int = 8) -> Dict[str, Any]:
    """Extract vectorized per-patch 2x2 NPR difference moments and Eh/Ev ratios.

    Supports patch_size in {4, 8, 16} at native/prepared resolution without resizing.
    Uniform constant patches produce strictly finite float32 arrays (zero NaN/Inf).
    """
    if patch_size not in _VALID_PATCH_SIZES:
        raise ValueError(f"patch_size must be one of {_VALID_PATCH_SIZES}, got {patch_size}")

    rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=patch_size)
    arr = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    h, w, _ = arr.shape

    stacked = np.zeros((h, w, 9), dtype=np.float32)
    stacked[:, :-1, 0:3] = arr[:, 1:, :] - arr[:, :-1, :]
    stacked[:-1, :, 3:6] = arr[1:, :, :] - arr[:-1, :, :]
    stacked[0::2, 1::2, 6:9] = arr[0::2, 1::2, :] - arr[0::2, 0::2, :]
    stacked[1::2, 0::2, 6:9] = arr[1::2, 0::2, :] - arr[0::2, 0::2, :]
    stacked[1::2, 1::2, 6:9] = arr[1::2, 1::2, :] - arr[0::2, 0::2, :]

    patches, grid_shape = extract_patches_grid(stacked, patch_size=patch_size)

    n_patches = patches.shape[0]
    m_pix = patch_size * patch_size
    inv_m = np.float32(1.0 / m_pix)
    flat = patches.reshape(n_patches, m_pix, 9)

    mean = np.mean(flat, axis=1)
    centered = flat - mean[:, None, :]
    sq = centered * centered
    var = np.mean(sq, axis=1)
    std = np.sqrt(var)

    valid = var > 1e-12
    safe_var = np.where(valid, var, 1.0)
    m3 = np.einsum("nmk,nmk->nk", sq, centered) * inv_m
    m4 = np.einsum("nmk,nmk->nk", sq, sq) * inv_m

    skew = np.where(valid, m3 / (safe_var * np.sqrt(safe_var)), 0.0)
    kurt = np.where(valid, m4 / (safe_var * safe_var) - 3.0, 0.0)

    eps = np.float32(1e-6)
    eh = np.einsum("nmk,nmk->nk", flat[:, :, 0:3], flat[:, :, 0:3])
    ev = np.einsum("nmk,nmk->nk", flat[:, :, 3:6], flat[:, :, 3:6])
    eh_ev_ratio = (eh + eps) / (ev + eps)
    eh_ev_log = np.log(eh_ev_ratio)

    features = np.concatenate([mean, std, skew, kurt, eh_ev_ratio, eh_ev_log], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return {
        "features": features,
        "grid_shape": grid_shape,
        "feature_names": list(FEATURE_NAMES),
        "channel": "c1_npr",
    }
