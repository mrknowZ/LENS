"""Deterministic forensic image degradation transforms (zero 224x224 downsampling)."""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np

from data_pipeline.datasets import load_rgb_image


def apply_jpeg_compression(image: np.ndarray, qf: int) -> np.ndarray:
    """Apply deterministic JPEG compression at quality factor qf in [1, 100]."""
    rgb = load_rgb_image(image)
    quality = int(round(qf))
    if quality < 1 or quality > 100:
        raise ValueError(f"JPEG quality factor must be in [1, 100], got {qf}")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to JPEG-encode image at qf={quality}")
    decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise RuntimeError(f"Failed to JPEG-decode image at qf={quality}")
    return np.ascontiguousarray(cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB))


def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply deterministic Gaussian blur at native resolution."""
    rgb = load_rgb_image(image)
    sig = float(sigma)
    if sig < 0.0:
        raise ValueError(f"Gaussian blur sigma must be >= 0, got {sigma}")
    if sig == 0.0:
        return rgb.copy()

    ksize = max(3, int(2 * round(3.0 * sig) + 1))
    blurred = cv2.GaussianBlur(
        rgb,
        (ksize, ksize),
        sigmaX=sig,
        sigmaY=sig,
        borderType=cv2.BORDER_REFLECT_101,
    )
    return np.ascontiguousarray(blurred)


def apply_sensor_noise(
    image: np.ndarray,
    sigma: float = 8.0,
    seed: int = 42,
) -> np.ndarray:
    """Add deterministic zero-mean Gaussian sensor noise clipped to uint8 [0, 255]."""
    rgb = load_rgb_image(image)
    sig = float(sigma)
    if sig < 0.0:
        raise ValueError(f"Sensor noise sigma must be >= 0, got {sigma}")
    if sig == 0.0:
        return rgb.copy()

    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, sig, size=rgb.shape).astype(np.float32)
    noisy = np.clip(np.round(rgb.astype(np.float32) + noise), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(noisy)


def apply_illumination_shift(
    image: np.ndarray,
    brightness: float = 20.0,
    contrast: float = 1.15,
) -> np.ndarray:
    """Apply deterministic affine brightness/contrast illumination shift."""
    rgb = load_rgb_image(image)
    shifted = np.clip(
        np.round(float(contrast) * rgb.astype(np.float32) + float(brightness)),
        0.0,
        255.0,
    ).astype(np.uint8)
    return np.ascontiguousarray(shifted)


def apply_mask_occlusion(
    image: np.ndarray,
    mask: np.ndarray,
    occlusion_fraction: float = 0.5,
    seed: int = 42,
    fill_value: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Place a deterministic rectangular occlusion overlapping the edited mask.

    Occludes approximately ``occlusion_fraction`` of positive mask pixels and
    zeroes out the occluded region in the returned mask copy.
    """
    rgb = load_rgb_image(image)
    mask_out = np.array(mask, copy=True)
    if mask_out.ndim == 3:
        mask_bool = np.max(mask_out, axis=-1) > 0
    elif mask_out.ndim == 2:
        mask_bool = mask_out > 0
    else:
        raise ValueError(f"Expected 2D or 3D mask, got shape {mask_out.shape}")

    if mask_bool.shape[:2] != rgb.shape[:2]:
        raise ValueError(
            f"Mask spatial shape {mask_bool.shape[:2]} does not match image {rgb.shape[:2]}"
        )

    frac = float(np.clip(occlusion_fraction, 0.0, 1.0))
    if frac <= 0.0:
        return rgb.copy(), mask_out

    rng = np.random.default_rng(int(seed))
    h, w = rgb.shape[:2]
    out_img = rgb.copy()

    pos_count = int(mask_bool.sum())
    if pos_count == 0:
        # Place a deterministic central/offset box on unaltered controls without modifying empty mask.
        bh = max(8, int(round(0.15 * h)))
        bw = max(8, int(round(0.15 * w)))
        y0 = int(rng.integers(0, max(1, h - bh + 1)))
        x0 = int(rng.integers(0, max(1, w - bw + 1)))
        out_img[y0 : y0 + bh, x0 : x0 + bw] = int(np.clip(fill_value, 0, 255))
        return np.ascontiguousarray(out_img), mask_out

    if frac >= 1.0:
        ys, xs = np.where(mask_bool)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        out_img[y0:y1, x0:x1] = int(np.clip(fill_value, 0, 255))
        mask_out[y0:y1, x0:x1] = 0
        return np.ascontiguousarray(out_img), np.ascontiguousarray(mask_out)

    ys, xs = np.where(mask_bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = mask_bool[y0:y1, x0:x1]
    target_pixels = max(1, int(round(frac * pos_count)))

    direction = int(rng.integers(0, 4))
    if direction in (0, 1):
        row_counts = sub.sum(axis=1)
        if direction == 0:
            cum = np.cumsum(row_counts)
            idx = int(np.searchsorted(cum, target_pixels, side="left"))
            ry0, ry1 = y0, min(y1, y0 + idx + 1)
        else:
            cum = np.cumsum(row_counts[::-1])
            idx = int(np.searchsorted(cum, target_pixels, side="left"))
            ry0, ry1 = max(y0, y1 - idx - 1), y1
        rx0, rx1 = x0, x1
    else:
        col_counts = sub.sum(axis=0)
        if direction == 2:
            cum = np.cumsum(col_counts)
            idx = int(np.searchsorted(cum, target_pixels, side="left"))
            rx0, rx1 = x0, min(x1, x0 + idx + 1)
        else:
            cum = np.cumsum(col_counts[::-1])
            idx = int(np.searchsorted(cum, target_pixels, side="left"))
            rx0, rx1 = max(x0, x1 - idx - 1), x1
        ry0, ry1 = y0, y1

    out_img[ry0:ry1, rx0:rx1] = int(np.clip(fill_value, 0, 255))
    mask_out[ry0:ry1, rx0:rx1] = 0
    return np.ascontiguousarray(out_img), np.ascontiguousarray(mask_out)


def apply_rotation(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    angle: float = 5.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Rotate image (and optional mask with INTER_NEAREST) without downsampling."""
    rgb = load_rgb_image(image)
    ang = float(angle)
    mask_copy = None if mask is None else np.array(mask, copy=True)

    mod360 = ang % 360.0
    if abs(mod360) < 1e-6:
        return rgb.copy(), mask_copy

    # Exact lossless rotation for 90-degree multiples.
    nearest_90 = round(ang / 90.0) * 90.0
    if abs(ang - nearest_90) < 1e-6:
        k = int(round(ang / 90.0)) % 4
        rot_img = np.ascontiguousarray(np.rot90(rgb, k=k))
        rot_mask = None if mask_copy is None else np.ascontiguousarray(np.rot90(mask_copy, k=k))
        return rot_img, rot_mask

    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, ang, 1.0)
    rot_img = cv2.warpAffine(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    rot_mask: Optional[np.ndarray] = None
    if mask_copy is not None:
        rot_mask = cv2.warpAffine(
            mask_copy,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        rot_mask = np.ascontiguousarray(rot_mask)
    return np.ascontiguousarray(rot_img), rot_mask


def apply_degradation(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    kind: str = "jpeg",
    param: Any = 75,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Unified deterministic degradation dispatcher returning (degraded_image, degraded_mask)."""
    rgb = load_rgb_image(image)
    mask_copy = None if mask is None else np.array(mask, copy=True)
    mode = kind.strip().lower()

    if mode in {"none", "clean", "identity"}:
        return rgb.copy(), mask_copy
    if mode in {"jpeg", "jpg", "jpeg_compression"}:
        return apply_jpeg_compression(rgb, qf=int(param)), mask_copy
    if mode in {"blur", "gaussian", "gaussian_blur"}:
        return apply_gaussian_blur(rgb, sigma=float(param)), mask_copy
    if mode in {"noise", "sensor_noise", "gaussian_noise"}:
        return apply_sensor_noise(rgb, sigma=float(param), seed=seed), mask_copy
    if mode in {"illumination", "illumination_shift", "brightness_contrast"}:
        if isinstance(param, dict):
            brightness = float(param.get("brightness", 20.0))
            contrast = float(param.get("contrast", 1.15))
        elif isinstance(param, (tuple, list)) and len(param) == 2:
            brightness = float(param[0])
            contrast = float(param[1])
        else:
            brightness = float(param)
            contrast = 1.15
        return apply_illumination_shift(rgb, brightness=brightness, contrast=contrast), mask_copy
    if mode in {"occlusion", "mask_occlusion"}:
        if mask_copy is None:
            empty_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            occ_img, _ = apply_mask_occlusion(
                rgb, empty_mask, occlusion_fraction=float(param), seed=seed
            )
            return occ_img, None
        return apply_mask_occlusion(rgb, mask_copy, occlusion_fraction=float(param), seed=seed)
    if mode in {"rotation", "rotate"}:
        return apply_rotation(rgb, mask=mask_copy, angle=float(param))

    raise ValueError(
        f"Unsupported degradation kind={kind!r}. Expected one of: "
        "'none', 'jpeg', 'blur', 'noise', 'illumination', 'occlusion', 'rotation'."
    )
