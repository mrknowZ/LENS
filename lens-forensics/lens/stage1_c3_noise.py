"""Stage 1 Channel C3: Vectorized 3x3 SRM high-pass residual noise statistics."""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np

from lens import extract_patches_grid, prepare_image_no_resample

_VALID_PATCH_SIZES = (4, 8, 16)
_KERNEL_NAMES = ("srm_2nd_hv", "srm_kv", "srm_edge")
_STAT_NAMES = ("variance", "kurtosis", "lag1_autocorr_h", "lag1_autocorr_v", "spectral_flatness")

# Three standard zero-sum 3x3 SRM high-pass residual kernels (Fridrich & Kodovsky).
_SRM_KERNELS: List[np.ndarray] = [
    np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32) / 4.0,
    np.array([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=np.float32) / 4.0,
    np.array([[1.0, -2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 2.0, -1.0]], dtype=np.float32) / 4.0,
]

FEATURE_NAMES: List[str] = [
    f"{k_name}_{stat}" for stat in _STAT_NAMES for k_name in _KERNEL_NAMES
]


def extract_c3_noise(image: np.ndarray, patch_size: int = 8) -> Dict[str, Any]:
    """Extract vectorized per-patch SRM residual variance, kurtosis, autocorr, and SFM.

    Computes 3 SRM 3x3 residuals on luminance via cv2.filter2D and evaluates patch
    moments, lag-1 autocorrelations, and 2D FFT spectral flatness via np.fft.rfft2.
    Constant/flat patches yield strictly finite zeros with no NaN or Inf.
    """
    if patch_size not in _VALID_PATCH_SIZES:
        raise ValueError(f"patch_size must be one of {_VALID_PATCH_SIZES}, got {patch_size}")

    rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=patch_size)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * np.float32(1.0 / 255.0)

    residuals = np.stack(
        [cv2.filter2D(luma, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101) for kernel in _SRM_KERNELS],
        axis=-1,
    )

    patches, grid_shape = extract_patches_grid(residuals, patch_size=patch_size)
    n_patches = patches.shape[0]
    inv_m = np.float32(1.0 / (patch_size * patch_size))

    # Transpose to (N, 3, p, p) contiguous so 2D rfft2 operates on contiguous inner axes.
    p_nchw = np.ascontiguousarray(patches.transpose(0, 3, 1, 2))
    mean = np.mean(p_nchw, axis=(2, 3), keepdims=True)
    centered = p_nchw - mean
    sq = centered * centered
    var = np.mean(sq, axis=(2, 3))
    m4 = np.einsum("nchw,nchw->nc", sq, sq) * inv_m

    valid_var = var > 1e-12
    safe_var = np.where(valid_var, var, 1.0)
    kurtosis = np.where(valid_var, m4 / (safe_var * safe_var) - 3.0, 0.0)

    # Horizontal lag-1 autocorrelation
    ch0 = centered[:, :, :, :-1]
    ch1 = centered[:, :, :, 1:]
    cov_h = np.einsum("nchw,nchw->nc", ch0, ch1)
    den_h = np.sqrt(
        np.einsum("nchw,nchw->nc", ch0, ch0) * np.einsum("nchw,nchw->nc", ch1, ch1)
    )
    ac_h = np.where(den_h > 1e-12, cov_h / np.maximum(den_h, 1e-12), 0.0)

    # Vertical lag-1 autocorrelation
    cv0 = centered[:, :, :-1, :]
    cv1 = centered[:, :, 1:, :]
    cov_v = np.einsum("nchw,nchw->nc", cv0, cv1)
    den_v = np.sqrt(
        np.einsum("nchw,nchw->nc", cv0, cv0) * np.einsum("nchw,nchw->nc", cv1, cv1)
    )
    ac_v = np.where(den_v > 1e-12, cov_v / np.maximum(den_v, 1e-12), 0.0)

    # 2D FFT spectral flatness (geometric mean / arithmetic mean of AC power spectrum)
    fft_coeffs = np.fft.rfft2(centered, axes=(-2, -1))
    power_ac = (
        fft_coeffs.real.astype(np.float32) ** 2 + fft_coeffs.imag.astype(np.float32) ** 2
    ).reshape(n_patches, 3, -1)[:, :, 1:]
    arith_mean = np.mean(power_ac, axis=2)
    geom_mean = np.exp(np.mean(np.log(power_ac + np.float32(1e-12)), axis=2))
    sfm = np.where(
        arith_mean > 1e-11,
        np.clip(geom_mean / np.maximum(arith_mean, 1e-11), 0.0, 1.0),
        0.0,
    )

    features = np.concatenate([var, kurtosis, ac_h, ac_v, sfm], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return {
        "features": features,
        "grid_shape": grid_shape,
        "feature_names": list(FEATURE_NAMES),
        "channel": "c3_noise",
    }
