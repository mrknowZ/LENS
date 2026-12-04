"""Controlled SD-inpainting data generator with strict 1%-10% mask-area constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from data_pipeline.datasets import (
    IMAGE_EXTENSIONS,
    assign_area_bin,
    compute_mask_area_ratio,
    load_rgb_image,
)

try:
    from lens import prepare_image_no_resample
except ImportError:
    def prepare_image_no_resample(
        image: np.ndarray,
        target_size: Optional[int] = 512,
        patch_size: int = 8,
        mode: str = "center_pad_or_crop",
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Center-crop or reflect-pad image to target_size without interpolation."""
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
            rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect" if min(h_out, w_out) > 1 else "edge")
        return np.ascontiguousarray(rgb), (h, w)


SHAPE_CHOICES = ("polygon", "ellipse", "rectangle", "object", "face", "license_plate", "mixed")


def _resolve_rng(rng: Optional[Union[int, np.random.Generator]]) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng(42)
    return np.random.default_rng(int(rng))


def _draw_shape_at_scale(
    height: int,
    width: int,
    shape_kind: str,
    cx: int,
    cy: int,
    target_pixels: float,
    aspect: float,
    angle_deg: float,
    poly_angles: Optional[np.ndarray],
    poly_radii_rel: Optional[np.ndarray],
    scale: float,
) -> np.ndarray:
    """Rasterize a single binary shape candidate at the given scale factor."""
    mask = np.zeros((height, width), dtype=np.uint8)
    scaled_area = max(4.0, target_pixels * (scale ** 2))

    if shape_kind in {"rectangle", "license_plate"}:
        box_h = max(2, int(round(np.sqrt(scaled_area / max(aspect, 1e-3)))))
        box_w = max(2, int(round(box_h * aspect)))
        rect = ((float(cx), float(cy)), (float(box_w), float(box_h)), float(angle_deg))
        pts = np.int32(np.round(cv2.boxPoints(rect)))
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [pts], 1)
    elif shape_kind in {"ellipse", "face"}:
        ry = max(2, int(round(np.sqrt(scaled_area / (np.pi * max(aspect, 1e-3))))))
        rx = max(2, int(round(ry * aspect)))
        cv2.ellipse(mask, (cx, cy), (rx, ry), float(angle_deg), 0.0, 360.0, 1, thickness=-1)
    else:
        # Irregular organic polygon ("polygon" / "object")
        assert poly_angles is not None and poly_radii_rel is not None
        r_base = np.sqrt(scaled_area / np.pi)
        radii = np.maximum(2.0, r_base * poly_radii_rel)
        xs = np.clip(np.round(cx + radii * np.cos(poly_angles)), 0, width - 1).astype(np.int32)
        ys = np.clip(np.round(cy + radii * np.sin(poly_angles)), 0, height - 1).astype(np.int32)
        pts = np.stack([xs, ys], axis=1).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _enforce_exact_pixel_bounds(mask: np.ndarray, min_pixels: int, max_pixels: int) -> np.ndarray:
    """Adjust mask boundary deterministically if discrete rasterization missed pixel bounds."""
    out = mask.copy()
    cur = int(out.sum())
    kernel = np.ones((3, 3), dtype=np.uint8)

    while cur < min_pixels:
        dilated = cv2.dilate(out, kernel, iterations=1)
        candidates = np.argwhere((dilated > 0) & (out == 0))
        if len(candidates) == 0:
            candidates = np.argwhere(out == 0)
        needed = min_pixels - cur
        take = candidates[:needed]
        out[take[:, 0], take[:, 1]] = 1
        cur = int(out.sum())

    while cur > max_pixels:
        eroded = cv2.erode(out, kernel, iterations=1)
        candidates = np.argwhere((out > 0) & (eroded == 0))
        if len(candidates) == 0:
            candidates = np.argwhere(out > 0)
        excess = cur - max_pixels
        drop = candidates[:excess]
        out[drop[:, 0], drop[:, 1]] = 0
        cur = int(out.sum())
    return out


def generate_constrained_mask(
    height: int,
    width: int,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.10,
    shape_type: str = "mixed",
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """Generate a binary {0, 1} mask strictly constrained to [min_area_ratio, max_area_ratio]."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Height and width must be positive, got {(height, width)}")
    if not (0.0 < min_area_ratio <= max_area_ratio <= 1.0):
        raise ValueError(
            f"Require 0 < min_area_ratio <= max_area_ratio <= 1.0, got {(min_area_ratio, max_area_ratio)}"
        )

    total_pixels = int(height) * int(width)
    min_pixels = int(np.ceil(min_area_ratio * total_pixels))
    max_pixels = int(np.floor(max_area_ratio * total_pixels))
    if min_pixels > max_pixels:
        raise ValueError(
            f"No integer pixel count satisfies [{min_area_ratio}, {max_area_ratio}] on {height}x{width}"
        )

    gen = _resolve_rng(rng)
    shape_choice = shape_type.lower()
    if shape_choice == "mixed":
        shape_choice = str(gen.choice(["polygon", "ellipse", "rectangle", "face", "license_plate"]))
    elif shape_choice not in SHAPE_CHOICES:
        raise ValueError(f"Unsupported shape_type={shape_type!r}; choose from {SHAPE_CHOICES}")

    target_ratio = float(gen.uniform(min_area_ratio, max_area_ratio))
    target_pixels = float(np.clip(round(target_ratio * total_pixels), min_pixels, max_pixels))

    if shape_choice == "license_plate":
        aspect = float(gen.uniform(2.2, 4.2))
        angle_deg = float(gen.uniform(-12.0, 12.0))
    elif shape_choice == "face":
        aspect = float(gen.uniform(0.68, 0.88))
        angle_deg = float(gen.uniform(-18.0, 18.0))
    elif shape_choice == "rectangle":
        aspect = float(gen.uniform(0.55, 1.85))
        angle_deg = float(gen.uniform(-25.0, 25.0))
    else:
        aspect = float(gen.uniform(0.55, 1.85))
        angle_deg = float(gen.uniform(0.0, 180.0))

    poly_angles: Optional[np.ndarray] = None
    poly_radii_rel: Optional[np.ndarray] = None
    if shape_choice in {"polygon", "object"}:
        n_verts = int(gen.integers(7, 13))
        poly_angles = np.sort(gen.uniform(0.0, 2.0 * np.pi, size=n_verts))
        poly_radii_rel = gen.uniform(0.70, 1.25, size=n_verts)

    # Keep shape center away from image edges so clipping does not collapse area.
    est_r = int(np.sqrt(target_pixels / np.pi))
    margin_x = min(width // 3, max(4, est_r))
    margin_y = min(height // 3, max(4, est_r))
    cx = int(gen.integers(margin_x, max(margin_x + 1, width - margin_x)))
    cy = int(gen.integers(margin_y, max(margin_y + 1, height - margin_y)))

    # Binary search on scale to match target_pixels cleanly before boundary fallback.
    lo_s, hi_s = 0.3, 2.5
    best_mask: Optional[np.ndarray] = None
    best_err = float("inf")
    for _ in range(16):
        mid_s = 0.5 * (lo_s + hi_s)
        cand = _draw_shape_at_scale(
            height, width, shape_choice, cx, cy, target_pixels, aspect, angle_deg, poly_angles, poly_radii_rel, mid_s
        )
        area = int(cand.sum())
        err = abs(area - target_pixels)
        if err < best_err:
            best_err = err
            best_mask = cand
        if min_pixels <= area <= max_pixels:
            best_mask = cand
            break
        if area < target_pixels:
            lo_s = mid_s
        else:
            hi_s = mid_s

    assert best_mask is not None
    area = int(best_mask.sum())
    if area < min_pixels or area > max_pixels:
        best_mask = _enforce_exact_pixel_bounds(best_mask, min_pixels, max_pixels)

    return np.ascontiguousarray(best_mask.astype(np.uint8))


def load_inpaint_pipeline(
    model_id: str = "runwayml/stable-diffusion-inpainting",
    device: Optional[str] = None,
    torch_dtype: Optional[str] = None,
) -> Tuple[Any, str]:
    """Lazily import diffusers + torch and load StableDiffusionInpaintPipeline."""
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise ImportError(
            "Controlled SD inpainting requires 'torch' and 'diffusers' (plus 'transformers' & 'accelerate'). "
            "Run this script on a GPU environment (e.g. Google Colab T4) or install GPU dependencies. "
            "Mask generation via generate_constrained_mask() remains usable on CPU."
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch_dtype == "float16" or (torch_dtype is None and resolved_device.startswith("cuda")):
        dtype = torch.float16
    else:
        dtype = torch.float32

    pipe = StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(resolved_device)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe, resolved_device


def generate_controlled_edits(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    num_samples: int = 50,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.10,
    shape_type: str = "mixed",
    model_id: str = "runwayml/stable-diffusion-inpainting",
    prompts: Optional[Sequence[str]] = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 42,
    device: Optional[str] = None,
    composite_outside_mask: bool = True,
) -> List[Dict[str, Any]]:
    """Generate 512x512 controlled SD-inpainting (real_img, edited_img, binary_mask, metadata_json) triplets."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    if not in_root.is_dir():
        raise FileNotFoundError(f"Input clean COCO directory not found: {in_root}")

    image_paths = sorted(
        p for p in in_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found under {in_root}")

    pipe, resolved_device = load_inpaint_pipeline(model_id=model_id, device=device)
    import torch

    (out_root / "real").mkdir(parents=True, exist_ok=True)
    (out_root / "edited").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    (out_root / "metadata").mkdir(parents=True, exist_ok=True)

    default_prompts = list(prompts) if prompts else [
        "a realistic object seamlessly blending into the photograph, natural lighting, high detail",
        "a realistic sign or vehicle detail matching the surrounding camera exposure and grain",
        "a realistic person or face with natural skin texture and ambient shadows",
    ]
    rng = np.random.default_rng(int(seed))
    metadata_records: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(image_paths[: int(num_samples)]):
        real_rgb, _ = prepare_image_no_resample(load_rgb_image(img_path), target_size=512, patch_size=8)
        h, w = real_rgb.shape[:2]
        mask = generate_constrained_mask(
            h, w, min_area_ratio=min_area_ratio, max_area_ratio=max_area_ratio, shape_type=shape_type, rng=rng
        )
        ratio = compute_mask_area_ratio(mask)
        area_bin = assign_area_bin(ratio, label=1)

        prompt = default_prompts[idx % len(default_prompts)]
        sample_seed = int(seed) + idx
        generator = torch.Generator(device=resolved_device).manual_seed(sample_seed)

        pil_img = Image.fromarray(real_rgb)
        pil_mask = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        result = pipe(
            prompt=prompt,
            image=pil_img,
            mask_image=pil_mask,
            height=h,
            width=w,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        ).images[0]
        inpainted = np.asarray(result.convert("RGB"), dtype=np.uint8)

        if composite_outside_mask:
            edited_rgb = np.where(mask[..., None] > 0, inpainted, real_rgb)
        else:
            edited_rgb = inpainted

        source_id = img_path.stem
        sample_id = f"{source_id}_sd_edit_{idx:04d}"
        real_out = out_root / "real" / f"{sample_id}.png"
        edited_out = out_root / "edited" / f"{sample_id}.png"
        mask_out = out_root / "masks" / f"{sample_id}.png"
        meta_out = out_root / "metadata" / f"{sample_id}.json"

        Image.fromarray(real_rgb).save(real_out)
        Image.fromarray(edited_rgb).save(edited_out)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_out)

        meta = {
            "sample_id": sample_id,
            "source_image_id": source_id,
            "real_img": str(real_out),
            "edited_img": str(edited_out),
            "binary_mask": str(mask_out),
            "label": 1,
            "triage_class": "AI-Edited",
            "mask_area_ratio": float(ratio),
            "area_bin": area_bin,
            "shape_type": shape_type,
            "prompt": prompt,
            "generator": model_id,
            "seed": sample_seed,
        }
        with meta_out.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        metadata_records.append(meta)

    with (out_root / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata_records, fh, indent=2)
    return metadata_records


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate controlled 512x512 Stable Diffusion inpainting edits (1%-10% mask area)."
    )
    parser.add_argument("--input-dir", required=True, help="Directory of clean COCO source images.")
    parser.add_argument("--output-dir", required=True, help="Destination directory for triplets & metadata.")
    parser.add_argument("--num-samples", type=int, default=50, help="Maximum number of samples to generate.")
    parser.add_argument("--min-area-ratio", type=float, default=0.01, help="Minimum edited mask fraction.")
    parser.add_argument("--max-area-ratio", type=float, default=0.10, help="Maximum edited mask fraction.")
    parser.add_argument("--shape-type", default="mixed", choices=SHAPE_CHOICES, help="Mask shape family.")
    parser.add_argument(
        "--model-id",
        default="runwayml/stable-diffusion-inpainting",
        help="Diffusers StableDiffusionInpaintPipeline model identifier.",
    )
    parser.add_argument("--prompt", default=None, help="Optional single inpainting prompt.")
    parser.add_argument("--steps", type=int, default=30, help="Diffusion inference steps.")
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="Classifier-free guidance scale.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default=None, help="Device override (e.g., cuda, cpu).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    prompts = [args.prompt] if args.prompt else None
    try:
        records = generate_controlled_edits(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            min_area_ratio=args.min_area_ratio,
            max_area_ratio=args.max_area_ratio,
            shape_type=args.shape_type,
            model_id=args.model_id,
            prompts=prompts,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            device=args.device,
        )
    except ImportError as exc:
        raise SystemExit(f"[generate_controlled_edits] {exc}") from exc
    print(f"Generated {len(records)} controlled edit triplets in {args.output_dir}")


if __name__ == "__main__":
    main()
