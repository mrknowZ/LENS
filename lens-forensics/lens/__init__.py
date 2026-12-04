"""LENS: Localized Evidence for Small-Area AI Edits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"

AREA_BIN_LABELS = [
    ("0-1%", 0.00, 0.01),
    ("1-2.5%", 0.01, 0.025),
    ("2.5-5%", 0.025, 0.05),
    ("5-10%", 0.05, 0.10),
    ("10-20%", 0.10, 0.20),
    (">20%", 0.20, 1.01),
]


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the YAML configuration dictionary for LENS."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_rgb_image(image_or_path: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Load an image as uint8 RGB ndarray without resizing or resampling."""
    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 or HxW image array, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    if isinstance(image_or_path, Image.Image):
        img = ImageOps.exif_transpose(image_or_path).convert("RGB")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    path = Path(image_or_path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def prepare_image_no_resample(
    image: np.ndarray,
    target_size: Optional[int] = 512,
    patch_size: int = 8,
    mode: str = "center_pad_or_crop",
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Prepare image at native or center-padded/cropped 512x512 without interpolation.

    Never resizes/resamples pixels (preserving sub-pixel upsampling and high-frequency traces).
    Returns (prepared_rgb, original_hw).
    """
    rgb = load_rgb_image(image)
    h, w = rgb.shape[:2]

    if target_size is not None and mode == "center_pad_or_crop":
        if h > target_size:
            top = (h - target_size) // 2
            rgb = rgb[top : top + target_size, :, :]
        elif h < target_size:
            pad_top = (target_size - h) // 2
            pad_bot = target_size - h - pad_top
            rgb = np.pad(rgb, ((pad_top, pad_bot), (0, 0), (0, 0)), mode="reflect" if h > 1 else "edge")

        h_cur, w_cur = rgb.shape[:2]
        if w_cur > target_size:
            left = (w_cur - target_size) // 2
            rgb = rgb[:, left : left + target_size, :]
        elif w_cur < target_size:
            pad_left = (target_size - w_cur) // 2
            pad_right = target_size - w_cur - pad_left
            rgb = np.pad(rgb, ((0, 0), (pad_left, pad_right), (0, 0)), mode="reflect" if w_cur > 1 else "edge")

    h_out, w_out = rgb.shape[:2]
    pad_h = (patch_size - (h_out % patch_size)) % patch_size
    pad_w = (patch_size - (w_out % patch_size)) % patch_size
    if pad_h > 0 or pad_w > 0:
        rgb = np.pad(
            rgb,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="reflect" if min(h_out, w_out) > 1 else "edge",
        )

    return np.ascontiguousarray(rgb), (h, w)


def extract_patches_grid(arr: np.ndarray, patch_size: int = 8) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Slice an HxW or HxWxC array into non-overlapping patches (N, p, p[, C])."""
    h, w = arr.shape[:2]
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"Array dimensions ({h}, {w}) must be divisible by patch_size={patch_size}"
        )
    gh, gw = h // patch_size, w // patch_size
    if arr.ndim == 2:
        patches = (
            arr.reshape(gh, patch_size, gw, patch_size)
            .transpose(0, 2, 1, 3)
            .reshape(gh * gw, patch_size, patch_size)
        )
    elif arr.ndim == 3:
        c = arr.shape[2]
        patches = (
            arr.reshape(gh, patch_size, gw, patch_size, c)
            .transpose(0, 2, 1, 3, 4)
            .reshape(gh * gw, patch_size, patch_size, c)
        )
    else:
        raise ValueError(f"Unsupported array ndim={arr.ndim}")
    return np.ascontiguousarray(patches), (gh, gw)
