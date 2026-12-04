"""Stage 1 Channel C2: Vectorized 2D DCT spectral ratios, parity index, and QF-normalized Haar energies."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from lens import extract_patches_grid, prepare_image_no_resample

_VALID_PATCH_SIZES = (4, 8, 16)
_YCC_NAMES = ("y", "cr", "cb")
_DCT_STAT_NAMES = (
    "r_low",
    "r_mid",
    "r_high",
    "e_hi_mid",
    "parity_idx",
    "hi_even_frac",
    "nyquist_ratio",
    "log_e_ac",
)
_HAAR_STAT_NAMES = ("haar_lh", "haar_hl", "haar_hh", "haar_hh_log")

FEATURE_NAMES: List[str] = [
    f"dct_{stat}_{ch}" for stat in _DCT_STAT_NAMES for ch in _YCC_NAMES
] + [
    f"{stat}_{ch}" for stat in _HAAR_STAT_NAMES for ch in _YCC_NAMES
]


def _make_dct_basis(k: int) -> np.ndarray:
    """Construct orthonormal K x K 1D DCT-II basis matrix."""
    u = np.arange(k, dtype=np.float64)[:, None]
    x = np.arange(k, dtype=np.float64)[None, :]
    alpha = np.where(u == 0, np.sqrt(1.0 / k), np.sqrt(2.0 / k))
    basis = alpha * np.cos(np.pi * (2.0 * x + 1.0) * u / (2.0 * k))
    return basis.astype(np.float32)


def _make_frequency_masks(k: int) -> Tuple[np.ndarray, ...]:
    """Precompute radial DCT band masks and high-frequency checkerboard parity masks."""
    u, v = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    radial = u + v
    if k == 4:
        low_mask = (radial >= 1) & (radial <= 2)
        mid_mask = (radial >= 3) & (radial <= 4)
        high_mask = radial >= 5
    else:
        low_mask = (radial >= 1) & (radial <= 4)
        mid_mask = (radial >= 5) & (radial <= 8)
        high_mask = radial >= 9

    even_parity = ((u + v) % 2) == 0
    hi_even_mask = high_mask & even_parity
    hi_odd_mask = high_mask & (~even_parity)
    return low_mask, mid_mask, high_mask, hi_even_mask, hi_odd_mask


_DCT_BASES: Dict[int, np.ndarray] = {4: _make_dct_basis(4), 8: _make_dct_basis(8)}
_FREQ_MASKS: Dict[int, Tuple[np.ndarray, ...]] = {
    4: _make_frequency_masks(4),
    8: _make_frequency_masks(8),
}


def _compute_dct_descriptors(blocks: np.ndarray, k: int) -> np.ndarray:
    """Compute vectorized 2D DCT spectral descriptors for (B, K, K, 3) blocks."""
    basis = _DCT_BASES[k]
    low_mask, mid_mask, high_mask, hi_even_mask, hi_odd_mask = _FREQ_MASKS[k]

    dct = np.einsum("ui,bijc,vj->buvc", basis, blocks, basis, optimize=True)
    power = dct * dct

    e_low = np.sum(power[:, low_mask, :], axis=1)
    e_mid = np.sum(power[:, mid_mask, :], axis=1)
    e_high = np.sum(power[:, high_mask, :], axis=1)
    e_ac = e_low + e_mid + e_high

    valid_ac = e_ac > 1e-12
    safe_ac = np.where(valid_ac, e_ac, 1.0)

    r_low = np.where(valid_ac, e_low / safe_ac, 0.0)
    r_mid = np.where(valid_ac, e_mid / safe_ac, 0.0)
    r_high = np.where(valid_ac, e_high / safe_ac, 0.0)
    e_hi_mid = np.where(
        valid_ac,
        np.clip((e_high + 1e-7) / (e_mid + 1e-7), 0.0, 1e4),
        0.0,
    )

    e_hi_even = np.sum(power[:, hi_even_mask, :], axis=1)
    e_hi_odd = np.sum(power[:, hi_odd_mask, :], axis=1)
    parity_idx = np.where(
        e_high > 1e-12,
        (e_hi_even - e_hi_odd) / np.maximum(e_high, 1e-12),
        0.0,
    )
    hi_even_frac = np.where(valid_ac, e_hi_even / safe_ac, 0.0)
    nyquist_ratio = np.where(valid_ac, power[:, k - 1, k - 1, :] / safe_ac, 0.0)
    log_e_ac = np.log1p(np.maximum(e_ac, 0.0))

    return np.concatenate(
        [
            r_low,
            r_mid,
            r_high,
            e_hi_mid,
            parity_idx,
            hi_even_frac,
            nyquist_ratio,
            log_e_ac,
        ],
        axis=1,
    )


def extract_c2_frequency(
    image: np.ndarray,
    patch_size: int = 8,
    jpeg_qf: float = 95.0,
) -> Dict[str, Any]:
    """Extract vectorized per-patch 2D DCT and QF-normalized Haar DWT descriptors.

    Uses 4x4 DCT for patch_size=4, 8x8 DCT for patch_size=8, and averages four
    8x8 sub-block DCT descriptor vectors for patch_size=16.
    """
    if patch_size not in _VALID_PATCH_SIZES:
        raise ValueError(f"patch_size must be one of {_VALID_PATCH_SIZES}, got {patch_size}")

    rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=patch_size)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32) / 255.0

    patches, grid_shape = extract_patches_grid(ycrcb, patch_size=patch_size)
    n_patches = patches.shape[0]

    if patch_size == 16:
        blocks = (
            patches.reshape(n_patches, 2, 8, 2, 8, 3)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(n_patches * 4, 8, 8, 3)
        )
        dct_desc = _compute_dct_descriptors(blocks, k=8).reshape(n_patches, 4, -1).mean(axis=1)
    else:
        dct_desc = _compute_dct_descriptors(patches, k=patch_size)

    # Pure-NumPy orthonormal 2D Haar DWT per patch normalized by Stage 0 JPEG QF scale.
    scale = np.float32(max(float(jpeg_qf), 10.0) / 100.0)
    a = patches[:, 0::2, 0::2, :]
    b = patches[:, 0::2, 1::2, :]
    c = patches[:, 1::2, 0::2, :]
    d = patches[:, 1::2, 1::2, :]

    lh = 0.5 * (a - b + c - d)
    hl = 0.5 * (a + b - c - d)
    hh = 0.5 * (a - b - c + d)

    e_lh = np.mean(lh * lh, axis=(1, 2)) / scale
    e_hl = np.mean(hl * hl, axis=(1, 2)) / scale
    e_hh = np.mean(hh * hh, axis=(1, 2)) / scale
    hh_log = np.log1p(np.maximum(e_hh, 0.0))

    features = np.concatenate([dct_desc, e_lh, e_hl, e_hh, hh_log], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return {
        "features": features,
        "grid_shape": grid_shape,
        "feature_names": list(FEATURE_NAMES),
        "channel": "c2_frequency",
    }
