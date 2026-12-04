"""Batch CPU feature extraction for LENS Stage 0 covariates and Stage 1 C1-C3."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from lens import load_config, load_rgb_image, prepare_image_no_resample
from lens.stage0_covariates import extract_stage0_covariates
from lens.stage1_c1_npr import extract_c1_npr
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage1_c3_noise import extract_c3_noise

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _align_mask_no_resample(
    mask: np.ndarray,
    target_size: Optional[int],
    patch_size: int,
) -> np.ndarray:
    """Apply the exact same crop/pad geometry as prepare_image_no_resample without interpolation."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = (arr > 0).astype(np.uint8)
    h, w = arr.shape

    if target_size is not None:
        if h > target_size:
            top = (h - target_size) // 2
            arr = arr[top : top + target_size, :]
        elif h < target_size:
            pad_top = (target_size - h) // 2
            pad_bot = target_size - h - pad_top
            arr = np.pad(arr, ((pad_top, pad_bot), (0, 0)), mode="constant", constant_values=0)

        h_cur, w_cur = arr.shape
        if w_cur > target_size:
            left = (w_cur - target_size) // 2
            arr = arr[:, left : left + target_size]
        elif w_cur < target_size:
            pad_left = (target_size - w_cur) // 2
            pad_right = target_size - w_cur - pad_left
            arr = np.pad(arr, ((0, 0), (pad_left, pad_right)), mode="constant", constant_values=0)

    h_out, w_out = arr.shape
    pad_h = (patch_size - (h_out % patch_size)) % patch_size
    pad_w = (patch_size - (w_out % patch_size)) % patch_size
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return np.ascontiguousarray(arr)


def _discover_inputs(
    input_dir: Optional[Path] = None,
    manifest_csv: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Collect image items from an input folder or manifest CSV."""
    items: List[Dict[str, Any]] = []
    if input_dir is not None:
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        paths = sorted(
            p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        for idx, p in enumerate(paths):
            rel = p.relative_to(input_dir).with_suffix("")
            sample_id = rel.as_posix().replace("/", "_")
            items.append(
                {
                    "sample_id": sample_id or f"sample_{idx:05d}",
                    "image_path": p,
                    "label": -1,
                    "mask_path": None,
                }
            )
        return items

    if manifest_csv is not None:
        if not manifest_csv.exists():
            raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
        base_dir = manifest_csv.parent
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                raw_path = (
                    row.get("image_path")
                    or row.get("filepath")
                    or row.get("path")
                    or row.get("edited_path")
                )
                if not raw_path:
                    raise ValueError(f"Manifest row {idx} missing image_path/filepath/path column")
                img_path = Path(raw_path)
                if not img_path.is_absolute() and not img_path.exists():
                    img_path = base_dir / img_path

                raw_mask = row.get("mask_path")
                mask_path: Optional[Path] = None
                if raw_mask:
                    mask_path = Path(raw_mask)
                    if not mask_path.is_absolute() and not mask_path.exists():
                        mask_path = base_dir / mask_path

                raw_label = row.get("label")
                label = int(raw_label) if raw_label not in (None, "", "None") else -1
                sample_id = str(row.get("sample_id") or img_path.stem or f"sample_{idx:05d}")
                items.append(
                    {
                        "sample_id": sample_id,
                        "image_path": img_path,
                        "label": label,
                        "mask_path": mask_path,
                    }
                )
        return items

    raise ValueError("Either input_dir or manifest_csv must be provided")


def extract_features_batch(
    items: Sequence[Dict[str, Any]],
    output_dir: Path,
    config: Dict[str, Any],
    patch_size: int = 8,
    target_size: Optional[int] = 512,
) -> Dict[str, Any]:
    """Extract Stage 0 + Stage 1 C1-C3 features for a sequence of image records."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError("No images found to process")

    c1_list: List[np.ndarray] = []
    c2_list: List[np.ndarray] = []
    c3_list: List[np.ndarray] = []
    cov_list: List[np.ndarray] = []
    grid_shapes: List[Tuple[int, int]] = []
    sample_ids: List[str] = []
    labels: List[int] = []
    masks: List[np.ndarray] = []
    latencies_ms: List[float] = []
    per_sample_meta: List[Dict[str, Any]] = []
    c1_names: List[str] = []
    c2_names: List[str] = []
    c3_names: List[str] = []
    warning_count = 0

    for item in items:
        img_path = Path(item["image_path"])
        sample_id = str(item["sample_id"])
        label = int(item.get("label", -1))
        mask_path = item.get("mask_path")

        t_start = time.perf_counter()
        cov = extract_stage0_covariates(img_path, config=config)
        rgb_raw = load_rgb_image(img_path)
        rgb_prep, _ = prepare_image_no_resample(
            rgb_raw,
            target_size=target_size,
            patch_size=patch_size,
        )

        r1 = extract_c1_npr(rgb_prep, patch_size=patch_size)
        r2 = extract_c2_frequency(rgb_prep, patch_size=patch_size, jpeg_qf=cov.jpeg_qf)
        r3 = extract_c3_noise(rgb_prep, patch_size=patch_size)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        h_prep, w_prep = rgb_prep.shape[:2]
        if mask_path is not None and Path(mask_path).exists():
            with Image.open(mask_path) as m_img:
                m_img = ImageOps.exif_transpose(m_img).convert("L")
                mask_arr = _align_mask_no_resample(
                    np.asarray(m_img, dtype=np.uint8),
                    target_size=target_size,
                    patch_size=patch_size,
                )
        else:
            mask_arr = np.zeros((h_prep, w_prep), dtype=np.uint8)

        c1_list.append(r1["features"])
        c2_list.append(r2["features"])
        c3_list.append(r3["features"])
        cov_list.append(cov.to_vector())
        grid_shapes.append(tuple(r1["grid_shape"]))
        sample_ids.append(sample_id)
        labels.append(label)
        masks.append(mask_arr)
        latencies_ms.append(float(elapsed_ms))

        if not c1_names:
            c1_names = list(r1["feature_names"])
            c2_names = list(r2["feature_names"])
            c3_names = list(r3["feature_names"])

        if cov.quality_warning:
            warning_count += 1

        per_sample_meta.append(
            {
                "sample_id": sample_id,
                "image_path": str(img_path),
                "label": label,
                "grid_shape": list(r1["grid_shape"]),
                "latency_ms": round(elapsed_ms, 3),
                "covariates": cov.to_dict(),
            }
        )

    unique_grids = set(grid_shapes)
    if len(unique_grids) == 1:
        npz_path = output_dir / "cpu_features.npz"
        np.savez_compressed(
            npz_path,
            c1_npr=np.stack(c1_list, axis=0).astype(np.float32),
            c2_frequency=np.stack(c2_list, axis=0).astype(np.float32),
            c3_noise=np.stack(c3_list, axis=0).astype(np.float32),
            covariates=np.stack(cov_list, axis=0).astype(np.float32),
            grid_shape=np.asarray(grid_shapes[0], dtype=np.int32),
            sample_ids=np.asarray(sample_ids, dtype=str),
            labels=np.asarray(labels, dtype=np.int32),
            masks=np.stack(masks, axis=0).astype(np.uint8),
            c1_feature_names=np.asarray(c1_names, dtype=str),
            c2_feature_names=np.asarray(c2_names, dtype=str),
            c3_feature_names=np.asarray(c3_names, dtype=str),
        )
        saved_archives = [str(npz_path)]
    else:
        per_sample_dir = output_dir / "per_sample"
        per_sample_dir.mkdir(parents=True, exist_ok=True)
        saved_archives = []
        for idx, sid in enumerate(sample_ids):
            safe_sid = sid.replace("/", "_").replace("\\", "_")
            sample_npz = per_sample_dir / f"{safe_sid}.npz"
            np.savez_compressed(
                sample_npz,
                c1_npr=c1_list[idx].astype(np.float32),
                c2_frequency=c2_list[idx].astype(np.float32),
                c3_noise=c3_list[idx].astype(np.float32),
                covariates=cov_list[idx].astype(np.float32),
                grid_shape=np.asarray(grid_shapes[idx], dtype=np.int32),
                sample_ids=np.asarray([sid], dtype=str),
                labels=np.asarray([labels[idx]], dtype=np.int32),
                masks=masks[idx].astype(np.uint8),
            )
            saved_archives.append(str(sample_npz))

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    summary: Dict[str, Any] = {
        "num_images": len(items),
        "patch_size": int(patch_size),
        "target_size": int(target_size) if target_size is not None else None,
        "grid_shape": list(grid_shapes[0]) if len(unique_grids) == 1 else "variable",
        "feature_dims": {
            "c1_npr": int(c1_list[0].shape[1]),
            "c2_frequency": int(c2_list[0].shape[1]),
            "c3_noise": int(c3_list[0].shape[1]),
            "covariates": 4,
        },
        "latency_ms": {
            "mean": float(np.mean(lat_arr)),
            "std": float(np.std(lat_arr)),
            "min": float(np.min(lat_arr)),
            "max": float(np.max(lat_arr)),
            "p95": float(np.percentile(lat_arr, 95)),
        },
        "quality_warnings_count": int(warning_count),
        "archives": saved_archives,
        "per_sample": per_sample_meta,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for CPU feature extraction."""
    parser = argparse.ArgumentParser(
        description="Extract LENS Stage 0 covariates and Stage 1 CPU channels (C1-C3)."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input-dir", type=Path, help="Folder of images to scan recursively.")
    src_group.add_argument(
        "--manifest-csv",
        type=Path,
        help="CSV manifest with image_path and optional sample_id, label, mask_path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/features"),
        help="Directory for compressed .npz archive(s) and summary.json.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        choices=[4, 8, 16],
        help="Patch size p in {4, 8, 16} (defaults to config stage1_channels.patch_size).",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=None,
        help="Center crop/pad size without resampling (0 for native; defaults to config project.image_size).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    patch_size = int(
        args.patch_size
        if args.patch_size is not None
        else cfg.get("stage1_channels", {}).get("patch_size", 8)
    )
    if args.target_size is None:
        raw_target = cfg.get("project", {}).get("image_size", 512)
        target_size: Optional[int] = int(raw_target) if raw_target else None
    elif args.target_size <= 0:
        target_size = None
    else:
        target_size = int(args.target_size)

    items = _discover_inputs(input_dir=args.input_dir, manifest_csv=args.manifest_csv)
    summary = extract_features_batch(
        items=items,
        output_dir=args.output_dir,
        config=cfg,
        patch_size=patch_size,
        target_size=target_size,
    )
    lat = summary["latency_ms"]
    print(
        f"Extracted {summary['num_images']} images (patch_size={patch_size}) "
        f"| mean={lat['mean']:.2f}ms std={lat['std']:.2f}ms -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
