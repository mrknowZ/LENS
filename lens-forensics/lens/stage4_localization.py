"""Stage 4: RGB-guided boundary-snapping localization and component pruning."""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

from lens import load_rgb_image


def _box_mean(arr: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    return cv2.boxFilter(arr, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)


def _gray_guided_filter(
    guide: np.ndarray, src: np.ndarray, radius: int, eps: float
) -> np.ndarray:
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = _box_mean(guide, ksize)
    mean_p = _box_mean(src, ksize)
    mean_ip = _box_mean(guide * src, ksize)
    cov_ip = mean_ip - mean_i * mean_p
    var_i = _box_mean(guide * guide, ksize) - mean_i * mean_i

    a = cov_ip / np.maximum(var_i + float(eps), 1e-12)
    b = mean_p - a * mean_i
    mean_a = _box_mean(a, ksize)
    mean_b = _box_mean(b, ksize)
    return mean_a * guide + mean_b


def rgb_guided_filter(
    guide_rgb: np.ndarray,
    src: np.ndarray,
    radius: int = 8,
    eps: float = 0.01,
) -> np.ndarray:
    """Fast exact multi-channel RGB Guided Image Filter (He et al. 2013).

    Implemented purely with ``cv2.boxFilter`` and NumPy (zero dependency on
    ``opencv-contrib-python``). Output is clipped to ``[0.0, 1.0]`` float32.
    """
    p = np.asarray(src, dtype=np.float32)
    if p.ndim == 3 and p.shape[2] == 1:
        p = p[:, :, 0]
    if p.ndim != 2:
        raise ValueError(f"Expected 2D src map, got shape {p.shape}")

    if int(radius) <= 0:
        return np.clip(p, 0.0, 1.0).astype(np.float32)

    guide = np.asarray(guide_rgb)
    is_u8 = guide.dtype == np.uint8
    guide_f = guide.astype(np.float32)
    if is_u8 or (guide_f.size > 0 and float(np.max(guide_f)) > 1.5):
        guide_f = guide_f / 255.0

    if guide_f.shape[:2] != p.shape:
        raise ValueError(
            f"guide_rgb spatial shape {guide_f.shape[:2]} must match src shape {p.shape}"
        )

    r = int(radius)
    eps_val = max(float(eps), 1e-8)

    if guide_f.ndim == 2 or (guide_f.ndim == 3 and guide_f.shape[2] == 1):
        g2d = guide_f[:, :, 0] if guide_f.ndim == 3 else guide_f
        q = _gray_guided_filter(g2d, p, r, eps_val)
        return np.clip(q, 0.0, 1.0).astype(np.float32)

    if guide_f.ndim != 3 or guide_f.shape[2] < 3:
        raise ValueError(f"Expected HxW or HxWx3 guide image, got shape {guide_f.shape}")

    h, w = p.shape
    ksize = (2 * r + 1, 2 * r + 1)

    # Split into contiguous planar float32 channels and reuse scratch buffers to minimize allocations
    ch0, ch1, ch2 = cv2.split(guide_f[:, :, :3])
    ir = np.ascontiguousarray(ch0, dtype=np.float32)
    ig = np.ascontiguousarray(ch1, dtype=np.float32)
    ib = np.ascontiguousarray(ch2, dtype=np.float32)
    p_f = np.ascontiguousarray(p, dtype=np.float32)

    mr = _box_mean(ir, ksize)
    mg = _box_mean(ig, ksize)
    mb = _box_mean(ib, ksize)
    mp = _box_mean(p_f, ksize)

    t1 = np.empty((h, w), dtype=np.float32)
    t2 = np.empty((h, w), dtype=np.float32)

    np.multiply(ir, p_f, out=t1)
    cov_rp = _box_mean(t1, ksize)
    np.multiply(mr, mp, out=t2)
    cov_rp -= t2

    np.multiply(ig, p_f, out=t1)
    cov_gp = _box_mean(t1, ksize)
    np.multiply(mg, mp, out=t2)
    cov_gp -= t2

    np.multiply(ib, p_f, out=t1)
    cov_bp = _box_mean(t1, ksize)
    np.multiply(mb, mp, out=t2)
    cov_bp -= t2

    # 3x3 symmetric covariance entries Sigma_k + eps * I_3
    np.multiply(ir, ir, out=t1)
    var_rr = _box_mean(t1, ksize)
    np.multiply(mr, mr, out=t2)
    var_rr -= t2
    var_rr += eps_val

    np.multiply(ir, ig, out=t1)
    var_rg = _box_mean(t1, ksize)
    np.multiply(mr, mg, out=t2)
    var_rg -= t2

    np.multiply(ir, ib, out=t1)
    var_rb = _box_mean(t1, ksize)
    np.multiply(mr, mb, out=t2)
    var_rb -= t2

    np.multiply(ig, ig, out=t1)
    var_gg = _box_mean(t1, ksize)
    np.multiply(mg, mg, out=t2)
    var_gg -= t2
    var_gg += eps_val

    np.multiply(ig, ib, out=t1)
    var_gb = _box_mean(t1, ksize)
    np.multiply(mg, mb, out=t2)
    var_gb -= t2

    np.multiply(ib, ib, out=t1)
    var_bb = _box_mean(t1, ksize)
    np.multiply(mb, mb, out=t2)
    var_bb -= t2
    var_bb += eps_val

    # Cofactors of the 3x3 symmetric matrix
    c00 = var_gg * var_bb
    np.multiply(var_gb, var_gb, out=t1)
    c00 -= t1

    c01 = var_rb * var_gb
    np.multiply(var_rg, var_bb, out=t1)
    c01 -= t1

    c02 = var_rg * var_gb
    np.multiply(var_rb, var_gg, out=t1)
    c02 -= t1

    c11 = var_rr * var_bb
    np.multiply(var_rb, var_rb, out=t1)
    c11 -= t1

    c12 = var_rg * var_rb
    np.multiply(var_rr, var_gb, out=t1)
    c12 -= t1

    c22 = var_rr * var_gg
    np.multiply(var_rg, var_rg, out=t1)
    c22 -= t1

    det = var_rr * c00
    np.multiply(var_rg, c01, out=t1)
    det += t1
    np.multiply(var_rb, c02, out=t1)
    det += t1
    np.maximum(det, 1e-12, out=det)
    inv_det = np.divide(1.0, det, out=det)

    ar = c00 * cov_rp
    np.multiply(c01, cov_gp, out=t1)
    ar += t1
    np.multiply(c02, cov_bp, out=t1)
    ar += t1
    ar *= inv_det

    ag = c01 * cov_rp
    np.multiply(c11, cov_gp, out=t1)
    ag += t1
    np.multiply(c12, cov_bp, out=t1)
    ag += t1
    ag *= inv_det

    ab = c02 * cov_rp
    np.multiply(c12, cov_gp, out=t1)
    ab += t1
    np.multiply(c22, cov_bp, out=t1)
    ab += t1
    ab *= inv_det

    b = mp
    np.multiply(ar, mr, out=t1)
    b -= t1
    np.multiply(ag, mg, out=t1)
    b -= t1
    np.multiply(ab, mb, out=t1)
    b -= t1

    ma_r = _box_mean(ar, ksize)
    ma_g = _box_mean(ag, ksize)
    ma_b = _box_mean(ab, ksize)
    q = _box_mean(b, ksize)

    np.multiply(ma_r, ir, out=t1)
    q += t1
    np.multiply(ma_g, ig, out=t1)
    q += t1
    np.multiply(ma_b, ib, out=t1)
    q += t1
    return np.clip(q, 0.0, 1.0, out=q).astype(np.float32)


def localize_edits(
    score_map: np.ndarray,
    rgb_image: np.ndarray,
    tau: float = 0.5,
    guided_filter_radius: int = 8,
    guided_filter_eps: float = 0.01,
    min_component_area: int = 32,
) -> Dict[str, Any]:
    """Upsample patch scores, snap contours via RGB guided filter, and prune components."""
    rgb = load_rgb_image(rgb_image)
    h, w = rgb.shape[:2]

    smap = np.asarray(score_map, dtype=np.float32)
    if smap.ndim != 2:
        raise ValueError(f"Expected 2D score_map (Gh, Gw), got shape {smap.shape}")
    smap = np.nan_to_num(smap, nan=0.0, posinf=1.0, neginf=0.0)

    upsampled = cv2.resize(smap, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap = rgb_guided_filter(
        guide_rgb=rgb,
        src=upsampled,
        radius=guided_filter_radius,
        eps=guided_filter_eps,
    )
    heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

    raw_mask = (heatmap >= float(tau)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )

    binary_mask = np.zeros((h, w), dtype=np.uint8)
    kept_components = 0
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_ids = np.where(areas >= int(min_component_area))[0] + 1
        if valid_ids.size > 0:
            keep_lut = np.zeros(num_labels, dtype=np.uint8)
            keep_lut[valid_ids] = 1
            binary_mask = keep_lut[labels]
            kept_components = int(valid_ids.size)

    edited_area_ratio = float(binary_mask.mean()) if binary_mask.size > 0 else 0.0
    return {
        "heatmap": heatmap,
        "binary_mask": binary_mask,
        "num_components": kept_components,
        "edited_area_ratio": edited_area_ratio,
    }
