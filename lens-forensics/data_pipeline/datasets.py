"""Dataset schemas, loaders, leakage-free splitting, and local camera benchmark."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from lens import AREA_BIN_LABELS, load_rgb_image
except ImportError:  # Allows standalone CPU use before pyyaml is installed
    AREA_BIN_LABELS = [
        ("0-1%", 0.00, 0.01),
        ("1-2.5%", 0.01, 0.025),
        ("2.5-5%", 0.025, 0.05),
        ("5-10%", 0.05, 0.10),
        ("10-20%", 0.10, 0.20),
        (">20%", 0.20, 1.01),
    ]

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


VALID_TRIAGE_CLASSES = (
    "Unaltered",
    "Fully AI-Generated",
    "AI-Edited",
    "Traditionally Edited",
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class SampleRecord:
    """Single forensic sample record with strict source_image_id lineage."""

    sample_id: str
    source_image_id: str
    image_path: Optional[str]
    mask_path: Optional[str]
    label: int
    triage_class: str
    mask_area_ratio: float
    area_bin: str
    generator: str
    dataset_name: str
    split: Optional[str] = None
    image_array: Optional[np.ndarray] = None
    mask_array: Optional[np.ndarray] = None

    def load_image(self) -> np.ndarray:
        """Load uint8 RGB image array without resampling."""
        if self.image_array is not None:
            return load_rgb_image(self.image_array)
        if self.image_path is None:
            raise ValueError(f"Sample {self.sample_id} has neither image_array nor image_path")
        return load_rgb_image(self.image_path)

    def load_mask(self, shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Load binary uint8 mask array in {0, 1}."""
        if self.mask_array is not None:
            return _to_binary_mask(self.mask_array)
        if self.mask_path is not None and Path(self.mask_path).exists():
            return _load_binary_mask_from_path(self.mask_path)
        if shape is not None:
            fill_val = 1 if self.triage_class == "Fully AI-Generated" else 0
            return np.full(shape, fill_val, dtype=np.uint8)
        if self.image_array is not None:
            h, w = self.image_array.shape[:2]
            fill_val = 1 if self.triage_class == "Fully AI-Generated" else 0
            return np.full((h, w), fill_val, dtype=np.uint8)
        if self.image_path is not None:
            img = self.load_image()
            fill_val = 1 if self.triage_class == "Fully AI-Generated" else 0
            return np.full(img.shape[:2], fill_val, dtype=np.uint8)
        raise ValueError(f"Cannot resolve mask for sample {self.sample_id}")

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Serialize record metadata without raw image/mask arrays."""
        return {
            "sample_id": self.sample_id,
            "source_image_id": self.source_image_id,
            "image_path": self.image_path,
            "mask_path": self.mask_path,
            "label": int(self.label),
            "triage_class": self.triage_class,
            "mask_area_ratio": float(self.mask_area_ratio),
            "area_bin": self.area_bin,
            "generator": self.generator,
            "dataset_name": self.dataset_name,
            "split": self.split,
        }


def _to_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Convert bool/uint8/float mask to contiguous uint8 array in {0, 1}."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = np.max(arr, axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D mask, got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    if np.issubdtype(arr.dtype, np.bool_):
        binary = arr
    elif np.issubdtype(arr.dtype, np.floating):
        thresh = 0.5 if float(np.nanmax(arr)) <= 1.0 else 127.5
        binary = arr > thresh
    else:
        max_val = int(np.max(arr))
        binary = (arr > 0) if max_val <= 10 else (arr >= 128)
    return np.ascontiguousarray(binary.astype(np.uint8))


def _load_binary_mask_from_path(mask_path: Union[str, Path]) -> np.ndarray:
    """Read a mask image from disk without resizing and binarize to {0, 1}."""
    with Image.open(mask_path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        arr = np.asarray(img, dtype=np.uint8)
    return _to_binary_mask(arr)


def compute_mask_area_ratio(mask: Optional[np.ndarray]) -> float:
    """Compute fraction of pixels marked as edited in [0.0, 1.0]."""
    if mask is None:
        return 0.0
    arr = np.asarray(mask)
    if arr.size == 0:
        return 0.0
    binary = _to_binary_mask(arr)
    return float(np.clip(np.mean(binary, dtype=np.float64), 0.0, 1.0))


def assign_area_bin(mask_area_ratio: float, label: Optional[int] = None) -> str:
    """Map mask_area_ratio to the 6 bins in lens.AREA_BIN_LABELS (or 'none' when unaltered)."""
    ratio = float(mask_area_ratio)
    if np.isnan(ratio):
        ratio = 0.0
    ratio = float(np.clip(ratio, 0.0, 1.0))

    if label == 0 and ratio <= 0.0:
        return "none"

    for bin_name, low, high in AREA_BIN_LABELS:
        if low <= ratio < high:
            return bin_name
    return AREA_BIN_LABELS[-1][0]


def split_by_source_image_id(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.6,
    cal_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[SampleRecord]]:
    """Split records into train/cal/test grouped strictly by source_image_id."""
    total_ratio = float(train_ratio + cal_ratio + test_ratio)
    if total_ratio <= 0.0:
        raise ValueError("Split ratios must sum to a positive value")
    ratios = np.array([train_ratio, cal_ratio, test_ratio], dtype=np.float64) / total_ratio
    if np.any(ratios < 0.0):
        raise ValueError("Split ratios must be non-negative")

    grouped: Dict[str, List[SampleRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.source_image_id, []).append(rec)

    source_ids = sorted(grouped.keys())
    n_groups = len(source_ids)
    splits: Dict[str, List[SampleRecord]] = {"train": [], "cal": [], "test": []}
    if n_groups == 0:
        return splits

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_groups)
    shuffled_ids = [source_ids[i] for i in perm]

    counts = np.floor(ratios * n_groups).astype(int)
    remainder = n_groups - int(counts.sum())
    if remainder > 0:
        fracs = (ratios * n_groups) - counts
        order = np.argsort(-fracs, kind="stable")
        for idx in order[:remainder]:
            counts[idx] += 1

    # Ensure every positive-ratio split gets at least 1 group when enough groups exist.
    active = [i for i, r in enumerate(ratios) if r > 0.0]
    if n_groups >= len(active):
        for idx in active:
            if counts[idx] == 0:
                donor = int(np.argmax(counts))
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[idx] += 1

    n_train, n_cal, _ = int(counts[0]), int(counts[1]), int(counts[2])
    split_assignments = {
        "train": shuffled_ids[:n_train],
        "cal": shuffled_ids[n_train : n_train + n_cal],
        "test": shuffled_ids[n_train + n_cal :],
    }

    for split_name, group_ids in split_assignments.items():
        for sid in group_ids:
            for rec in grouped[sid]:
                splits[split_name].append(replace(rec, split=split_name))

    # Runtime zero-leakage assertion.
    seen: Dict[str, set[str]] = {
        name: {r.source_image_id for r in items} for name, items in splits.items()
    }
    if (seen["train"] & seen["cal"]) or (seen["train"] & seen["test"]) or (seen["cal"] & seen["test"]):
        raise AssertionError("source_image_id leakage detected across splits")
    return splits


def _decode_hf_image(val: Any) -> Optional[np.ndarray]:
    """Decode a PIL/bytes/dict/ndarray image object to uint8 RGB."""
    if val is None:
        return None
    if isinstance(val, dict) and "bytes" in val and val["bytes"] is not None:
        from io import BytesIO

        with Image.open(BytesIO(val["bytes"])) as img:
            return load_rgb_image(img)
    if isinstance(val, dict) and "path" in val and val["path"]:
        return load_rgb_image(val["path"])
    if isinstance(val, (bytes, bytearray)):
        from io import BytesIO

        with Image.open(BytesIO(val)) as img:
            return load_rgb_image(img)
    return load_rgb_image(val)


def _decode_hf_mask(val: Any) -> Optional[np.ndarray]:
    """Decode a PIL/bytes/dict/ndarray mask object to binary {0, 1} uint8."""
    if val is None:
        return None
    if isinstance(val, dict) and "bytes" in val and val["bytes"] is not None:
        from io import BytesIO

        with Image.open(BytesIO(val["bytes"])) as img:
            arr = np.asarray(ImageOps.exif_transpose(img).convert("L"), dtype=np.uint8)
        return _to_binary_mask(arr)
    if isinstance(val, dict) and "path" in val and val["path"]:
        return _load_binary_mask_from_path(val["path"])
    if isinstance(val, Image.Image):
        arr = np.asarray(ImageOps.exif_transpose(val).convert("L"), dtype=np.uint8)
        return _to_binary_mask(arr)
    return _to_binary_mask(np.asarray(val))


def load_opensdid_stream(
    dataset_id: str = "nebula/OpenSDI_test",
    max_samples: int = 500,
    split: str = "sd15",
    cache_dir: Optional[Union[str, Path]] = None,
    include_arrays: bool = True,
    token: Optional[str] = None,
    config_name: Optional[str] = None,
    balance_classes: bool = True,
    seed: int = 42,
) -> List[SampleRecord]:
    """Stream samples from Hugging Face OpenSDID without downloading the full dataset."""
    try:
        import datasets as hf_datasets
    except ImportError as exc:
        raise ImportError(
            "Hugging Face 'datasets' package is required for load_opensdid_stream(). "
            "Install it with `pip install datasets`."
        ) from exc

    resolved_split = split
    shard_urls: List[str] = []
    try:
        avail_splits = hf_datasets.get_dataset_split_names(
            dataset_id, config_name=config_name, token=token
        )
        if avail_splits and resolved_split not in avail_splits:
            resolved_split = "sd15" if "sd15" in avail_splits else str(avail_splits[0])
    except Exception:
        pass

    if balance_classes and hasattr(hf_datasets, "load_dataset_builder") and hasattr(hf_datasets, "interleave_datasets"):
        try:
            builder_kwargs: Dict[str, Any] = {}
            if config_name is not None:
                builder_kwargs["name"] = config_name
            if token is not None:
                builder_kwargs["token"] = token
            builder = hf_datasets.load_dataset_builder(dataset_id, **builder_kwargs)
            df_map = getattr(builder.config, "data_files", None)
            if isinstance(df_map, dict) and resolved_split in df_map:
                shard_urls = [str(u) for u in df_map[resolved_split]]
        except Exception:
            shard_urls = []

    if balance_classes and len(shard_urls) >= 4:
        # Interleave evenly spaced shards across the dataset so real, partial-edited, and full-AI shards
        # are sampled immediately without scanning thousands of contiguous rows.
        n_sh = len(shard_urls)
        if n_sh >= 6:
            pick_indices = sorted(
                set([0, n_sh // 6, n_sh // 3, n_sh // 2, (2 * n_sh) // 3, (5 * n_sh) // 6, n_sh - 1])
            )
        else:
            pick_indices = sorted(
                set([0, n_sh // 3, n_sh // 2, (2 * n_sh) // 3, (5 * n_sh) // 6])
            )
        pq_kwargs: Dict[str, Any] = {"split": "train", "streaming": True}
        if token is not None:
            pq_kwargs["token"] = token
        sub_streams = [
            hf_datasets.load_dataset("parquet", data_files=shard_urls[i], **pq_kwargs)
            for i in pick_indices
        ]
        stream = hf_datasets.interleave_datasets(sub_streams, stopping_strategy="all_exhausted")
    else:
        load_kwargs: Dict[str, Any] = {"split": resolved_split, "streaming": True}
        if config_name is not None:
            load_kwargs["name"] = config_name
        if token is not None:
            load_kwargs["token"] = token
        stream = hf_datasets.load_dataset(dataset_id, **load_kwargs)
        if balance_classes and hasattr(stream, "shuffle"):
            stream = stream.shuffle(seed=int(seed), buffer_size=64)

    out_dir = Path(cache_dir) if cache_dir is not None else None
    if out_dir is not None:
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    target_real = max(1, int(max_samples) // 3)
    target_partial = max(1, int(max_samples) // 2)
    target_entire = max(1, int(max_samples) - target_real - target_partial)
    counts = {"Unaltered": 0, "AI-Edited": 0, "Fully AI-Generated": 0}
    quotas = {
        "Unaltered": target_real,
        "AI-Edited": target_partial,
        "Fully AI-Generated": target_entire,
    }

    records: List[SampleRecord] = []
    max_scan = max(int(max_samples) * 25, 25000) if balance_classes else int(max_samples)
    for idx, row in enumerate(stream):
        if len(records) >= max_samples or idx >= max_scan:
            break

        raw_label = row.get("label", row.get("is_fake", None))
        mask_val = row.get("mask") if "mask" in row else row.get("gt_mask")
        raw_id = row.get("id", row.get("key", row.get("sample_id", f"opensdid_{idx:06d}")))
        key_str = str(raw_id)

        # Quick pre-filter before heavy mask decoding so balanced sampling skips saturated classes fast.
        if balance_classes and raw_label is not None:
            is_real_row = (
                int(raw_label) == 0
                if isinstance(raw_label, (int, float, bool))
                else str(raw_label).lower() in {"real", "authentic", "unaltered", "0"}
            )
            if is_real_row and counts["Unaltered"] >= quotas["Unaltered"]:
                continue
            if not is_real_row and mask_val is not None and counts["AI-Edited"] >= quotas["AI-Edited"]:
                continue
            if not is_real_row and mask_val is None and counts["Fully AI-Generated"] >= quotas["Fully AI-Generated"]:
                continue

        img_val = next(
            (row[k] for k in ("image", "edited_image", "img") if k in row and row[k] is not None),
            None,
        )
        rgb = _decode_hf_image(img_val)
        if rgb is None:
            continue

        mask = _decode_hf_mask(mask_val)
        if mask is not None and mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        if mask is None:
            ratio = 1.0 if raw_label == 1 else 0.0
            mask = np.full(rgb.shape[:2], 1 if ratio >= 0.99 else 0, dtype=np.uint8)
        else:
            ratio = compute_mask_area_ratio(mask)

        if raw_label is not None:
            label = int(raw_label > 0) if isinstance(raw_label, (int, float, bool)) else (
                0 if str(raw_label).lower() in {"real", "authentic", "unaltered", "0"} else 1
            )
            if label == 1 and ratio == 0.0 and mask_val is None:
                ratio = 1.0
                mask = np.ones(rgb.shape[:2], dtype=np.uint8)
        else:
            label = 1 if ratio > 0.0 else 0

        if label == 0:
            triage_class = "Unaltered"
            ratio = 0.0
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        elif ratio >= 0.99:
            triage_class = "Fully AI-Generated"
        else:
            triage_class = "AI-Edited"

        if balance_classes and counts[triage_class] >= quotas[triage_class]:
            continue
        counts[triage_class] += 1

        sample_id = key_str.replace("/", "_").replace("\\", "_")
        source_id = str(
            row.get(
                "source_image_id",
                row.get("source_id", row.get("orig_id", row.get("image_id", Path(key_str).stem))),
            )
        )
        generator = str(
            row.get("generator", row.get("model", row.get("method", resolved_split if label == 1 else "camera")))
        )

        img_path: Optional[str] = None
        mask_path: Optional[str] = None
        if out_dir is not None:
            safe_id = sample_id
            ip = out_dir / "images" / f"{safe_id}.png"
            mp = out_dir / "masks" / f"{safe_id}.png"
            Image.fromarray(rgb).save(ip)
            Image.fromarray((mask * 255).astype(np.uint8)).save(mp)
            img_path = str(ip)
            mask_path = str(mp)

        records.append(
            SampleRecord(
                sample_id=sample_id,
                source_image_id=source_id,
                image_path=img_path,
                mask_path=mask_path,
                label=label,
                triage_class=triage_class,
                mask_area_ratio=float(ratio),
                area_bin=assign_area_bin(ratio, label=label),
                generator=generator,
                dataset_name="opensdid",
                split=resolved_split,
                image_array=rgb if include_arrays else None,
                mask_array=mask if include_arrays else None,
            )
        )
    return records


def _resolve_existing_path(root: Path, candidate: Optional[str]) -> Optional[Path]:
    """Resolve an image/mask path from JSON metadata relative to root."""
    if not candidate:
        return None
    p = Path(candidate)
    if p.exists():
        return p
    rel = root / candidate
    if rel.exists():
        return rel
    return None


def _find_matching_file(directory: Path, stem: str) -> Optional[Path]:
    """Find an image/mask file in directory matching stem or stripped suffix."""
    if not directory.exists():
        return None
    for ext in IMAGE_EXTENSIONS:
        cand = directory / f"{stem}{ext}"
        if cand.exists():
            return cand
    for item in directory.iterdir():
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS and item.stem == stem:
            return item
    return None


def _strip_edit_suffix(stem: str) -> str:
    """Normalize filenames like '0001_edited' or '0001_mask' back to source stem."""
    for suffix in ("_edited", "_forged", "_fake", "_manipulated", "_mask", "_gt", "_real", "_authentic"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _load_triplet_metadata_records(
    root: Path,
    dataset_name: str,
    default_generator: str,
    include_arrays: bool = False,
) -> Optional[List[SampleRecord]]:
    """Load (real_img, edited_img, binary_mask, metadata_json) triplets if present."""
    meta_files: List[Path] = []
    if (root / "metadata.json").exists():
        meta_files = [root / "metadata.json"]
    elif (root / "manifest.json").exists():
        meta_files = [root / "manifest.json"]
    elif (root / "metadata").is_dir():
        meta_files = sorted((root / "metadata").glob("*.json"))
    else:
        direct_jsons = sorted(
            p for p in root.glob("*metadata*.json") if p.is_file()
        )
        if direct_jsons:
            meta_files = direct_jsons
        else:
            # Per-sample subdirectories containing metadata.json
            sub_jsons = sorted(p / "metadata.json" for p in root.iterdir() if p.is_dir() and (p / "metadata.json").exists())
            meta_files = sub_jsons

    if not meta_files:
        return None

    entries: List[Dict[str, Any]] = []
    for mf in meta_files:
        with mf.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    item.setdefault("_meta_dir", str(mf.parent))
                    entries.append(item)
        elif isinstance(payload, dict):
            if "samples" in payload and isinstance(payload["samples"], list):
                for item in payload["samples"]:
                    if isinstance(item, dict):
                        item.setdefault("_meta_dir", str(mf.parent))
                        entries.append(item)
            else:
                payload.setdefault("_meta_dir", str(mf.parent))
                entries.append(payload)

    if not entries:
        return None

    records: List[SampleRecord] = []
    seen_real_ids: set[str] = set()
    for idx, meta in enumerate(entries):
        base_dir = Path(meta.pop("_meta_dir", str(root)))
        source_id = str(meta.get("source_image_id", meta.get("source_id", f"{dataset_name}_src_{idx:05d}")))
        sample_id = str(meta.get("sample_id", f"{source_id}_edit_{idx:05d}"))
        generator = str(meta.get("generator", default_generator))

        real_p = _resolve_existing_path(
            base_dir,
            meta.get("real_img") or meta.get("real_path") or meta.get("authentic_path"),
        ) or _resolve_existing_path(
            root,
            meta.get("real_img") or meta.get("real_path") or meta.get("authentic_path"),
        )
        edited_p = _resolve_existing_path(
            base_dir,
            meta.get("edited_img") or meta.get("edited_path") or meta.get("image_path"),
        ) or _resolve_existing_path(
            root,
            meta.get("edited_img") or meta.get("edited_path") or meta.get("image_path"),
        )
        mask_p = _resolve_existing_path(
            base_dir,
            meta.get("binary_mask") or meta.get("mask_path"),
        ) or _resolve_existing_path(
            root,
            meta.get("binary_mask") or meta.get("mask_path"),
        )

        if real_p is not None and source_id not in seen_real_ids:
            seen_real_ids.add(source_id)
            real_arr = load_rgb_image(real_p) if include_arrays else None
            real_mask = np.zeros(real_arr.shape[:2], dtype=np.uint8) if real_arr is not None else None
            records.append(
                SampleRecord(
                    sample_id=f"{source_id}_real",
                    source_image_id=source_id,
                    image_path=str(real_p),
                    mask_path=None,
                    label=0,
                    triage_class="Unaltered",
                    mask_area_ratio=0.0,
                    area_bin=assign_area_bin(0.0, label=0),
                    generator="camera",
                    dataset_name=dataset_name,
                    image_array=real_arr,
                    mask_array=real_mask,
                )
            )

        if edited_p is not None:
            mask_arr = _load_binary_mask_from_path(mask_p) if mask_p is not None else None
            ratio = (
                compute_mask_area_ratio(mask_arr)
                if mask_arr is not None
                else float(meta.get("mask_area_ratio", 0.0))
            )
            label = int(meta.get("label", 1 if ratio > 0.0 else 0))
            triage = meta.get("triage_class")
            if triage not in VALID_TRIAGE_CLASSES:
                if label == 0:
                    triage = "Traditionally Edited" if ratio > 0.0 else "Unaltered"
                else:
                    triage = "Fully AI-Generated" if ratio >= 0.99 else "AI-Edited"
            img_arr = load_rgb_image(edited_p) if include_arrays else None
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    source_image_id=source_id,
                    image_path=str(edited_p),
                    mask_path=str(mask_p) if mask_p is not None else None,
                    label=label,
                    triage_class=triage,
                    mask_area_ratio=float(ratio),
                    area_bin=assign_area_bin(ratio, label=label),
                    generator=generator,
                    dataset_name=dataset_name,
                    image_array=img_arr,
                    mask_array=mask_arr if include_arrays else None,
                )
            )
    return records


def load_controlled_edits(
    root_dir: Union[str, Path],
    include_arrays: bool = False,
) -> List[SampleRecord]:
    """Load controlled (real_img, edited_img, binary_mask, metadata_json) triplets."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Controlled edits directory not found: {root}")

    triplet_records = _load_triplet_metadata_records(
        root, dataset_name="controlled_edits", default_generator="sd_inpaint", include_arrays=include_arrays
    )
    if triplet_records is not None:
        return triplet_records

    # Directory fallback: real/ + edited/ + masks/
    real_dir = next((root / d for d in ("real", "authentic") if (root / d).is_dir()), None)
    edited_dir = next((root / d for d in ("edited", "manipulated", "forged") if (root / d).is_dir()), None)
    mask_dir = next((root / d for d in ("masks", "mask") if (root / d).is_dir()), None)

    records: List[SampleRecord] = []
    seen_sources: set[str] = set()
    if real_dir is not None:
        for rp in sorted(p for p in real_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            sid = _strip_edit_suffix(rp.stem)
            seen_sources.add(sid)
            arr = load_rgb_image(rp) if include_arrays else None
            records.append(
                SampleRecord(
                    sample_id=f"{sid}_real",
                    source_image_id=sid,
                    image_path=str(rp),
                    mask_path=None,
                    label=0,
                    triage_class="Unaltered",
                    mask_area_ratio=0.0,
                    area_bin=assign_area_bin(0.0, label=0),
                    generator="camera",
                    dataset_name="controlled_edits",
                    image_array=arr,
                    mask_array=np.zeros(arr.shape[:2], dtype=np.uint8) if arr is not None else None,
                )
            )

    if edited_dir is not None:
        for ep in sorted(p for p in edited_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            sid = _strip_edit_suffix(ep.stem)
            mp = _find_matching_file(mask_dir, ep.stem) if mask_dir is not None else None
            if mp is None and mask_dir is not None:
                mp = _find_matching_file(mask_dir, sid)
            mask_arr = _load_binary_mask_from_path(mp) if mp is not None else None
            ratio = compute_mask_area_ratio(mask_arr) if mask_arr is not None else 0.05
            triage = "Fully AI-Generated" if ratio >= 0.99 else "AI-Edited"
            arr = load_rgb_image(ep) if include_arrays else None
            records.append(
                SampleRecord(
                    sample_id=f"{ep.stem}_edited",
                    source_image_id=sid,
                    image_path=str(ep),
                    mask_path=str(mp) if mp is not None else None,
                    label=1,
                    triage_class=triage,
                    mask_area_ratio=float(ratio),
                    area_bin=assign_area_bin(ratio, label=1),
                    generator="sd_inpaint",
                    dataset_name="controlled_edits",
                    image_array=arr,
                    mask_array=mask_arr if include_arrays else None,
                )
            )
    return records


def load_autosplice(
    root_dir: Union[str, Path],
    jpeg_quality: Optional[int] = None,
    include_arrays: bool = False,
) -> List[SampleRecord]:
    """Load AutoSplice authentic/manipulated/mask triplets across JPEG compression tiers."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"AutoSplice directory not found: {root}")

    triplet_records = _load_triplet_metadata_records(
        root, dataset_name="autosplice", default_generator="dalle2", include_arrays=include_arrays
    )
    if triplet_records is not None:
        return triplet_records

    candidate_roots: List[Tuple[Path, str]] = []
    if jpeg_quality is not None:
        q_dir = root / f"JPEG-{int(jpeg_quality)}"
        if q_dir.is_dir():
            candidate_roots.append((q_dir, f"jpeg{int(jpeg_quality)}"))
    else:
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and sub.name.upper().startswith("JPEG-"):
                candidate_roots.append((sub, sub.name.lower().replace("-", "")))
    if not candidate_roots:
        candidate_roots = [(root, "native")]

    records: List[SampleRecord] = []
    for sub_root, q_tag in candidate_roots:
        auth_dir = next((sub_root / d for d in ("authentic", "real") if (sub_root / d).is_dir()), None)
        manip_dir = next((sub_root / d for d in ("manipulated", "edited", "forged") if (sub_root / d).is_dir()), None)
        mask_dir = next((sub_root / d for d in ("masks", "mask") if (sub_root / d).is_dir()), None)

        if auth_dir is not None:
            for ap in sorted(p for p in auth_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
                sid = _strip_edit_suffix(ap.stem)
                arr = load_rgb_image(ap) if include_arrays else None
                records.append(
                    SampleRecord(
                        sample_id=f"autosplice_{q_tag}_{ap.stem}_real",
                        source_image_id=sid,
                        image_path=str(ap),
                        mask_path=None,
                        label=0,
                        triage_class="Unaltered",
                        mask_area_ratio=0.0,
                        area_bin=assign_area_bin(0.0, label=0),
                        generator="camera",
                        dataset_name="autosplice",
                        image_array=arr,
                        mask_array=np.zeros(arr.shape[:2], dtype=np.uint8) if arr is not None else None,
                    )
                )

        if manip_dir is not None:
            for mp_img in sorted(p for p in manip_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
                sid = _strip_edit_suffix(mp_img.stem)
                mask_p = _find_matching_file(mask_dir, mp_img.stem) if mask_dir is not None else None
                if mask_p is None and mask_dir is not None:
                    mask_p = _find_matching_file(mask_dir, sid)
                mask_arr = _load_binary_mask_from_path(mask_p) if mask_p is not None else None
                ratio = compute_mask_area_ratio(mask_arr) if mask_arr is not None else 0.10
                triage = "Fully AI-Generated" if ratio >= 0.99 else "AI-Edited"
                arr = load_rgb_image(mp_img) if include_arrays else None
                records.append(
                    SampleRecord(
                        sample_id=f"autosplice_{q_tag}_{mp_img.stem}_edited",
                        source_image_id=sid,
                        image_path=str(mp_img),
                        mask_path=str(mask_p) if mask_p is not None else None,
                        label=1,
                        triage_class=triage,
                        mask_area_ratio=float(ratio),
                        area_bin=assign_area_bin(ratio, label=1),
                        generator="dalle2",
                        dataset_name="autosplice",
                        image_array=arr,
                        mask_array=mask_arr if include_arrays else None,
                    )
                )
    return records


def load_cocoglide(
    root_dir: Union[str, Path],
    include_arrays: bool = False,
) -> List[SampleRecord]:
    """Load CocoGlide images, masks, and metadata/triplets."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"CocoGlide directory not found: {root}")

    triplet_records = _load_triplet_metadata_records(
        root, dataset_name="cocoglide", default_generator="glide", include_arrays=include_arrays
    )
    if triplet_records is not None:
        return triplet_records

    meta_csv = root / "metadata.csv"
    records: List[SampleRecord] = []
    if meta_csv.exists():
        with meta_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                img_rel = row.get("image") or row.get("image_path") or row.get("key") or row.get("id")
                mask_rel = row.get("mask") or row.get("mask_path")
                img_p = _resolve_existing_path(root, img_rel) or _resolve_existing_path(root / "images", img_rel)
                if img_p is None and img_rel:
                    img_p = _find_matching_file(root / "images", Path(img_rel).stem)
                if img_p is None:
                    continue
                mask_p = _resolve_existing_path(root, mask_rel) or _resolve_existing_path(root / "masks", mask_rel)
                if mask_p is None:
                    mask_p = _find_matching_file(root / "masks", img_p.stem)

                mask_arr = _load_binary_mask_from_path(mask_p) if mask_p is not None else None
                ratio = compute_mask_area_ratio(mask_arr) if mask_arr is not None else 0.0
                raw_label = row.get("label")
                label = int(raw_label) if raw_label not in (None, "") else (1 if ratio > 0.0 else 0)
                if label == 0:
                    triage = "Unaltered"
                    ratio = 0.0
                else:
                    triage = "Fully AI-Generated" if ratio >= 0.99 else "AI-Edited"
                sid = str(row.get("source_image_id") or _strip_edit_suffix(img_p.stem))
                sample_id = str(row.get("id") or row.get("key") or f"cocoglide_{idx:05d}")
                arr = load_rgb_image(img_p) if include_arrays else None
                records.append(
                    SampleRecord(
                        sample_id=sample_id,
                        source_image_id=sid,
                        image_path=str(img_p),
                        mask_path=str(mask_p) if mask_p is not None else None,
                        label=label,
                        triage_class=triage,
                        mask_area_ratio=float(ratio),
                        area_bin=assign_area_bin(ratio, label=label),
                        generator="glide" if label == 1 else "camera",
                        dataset_name="cocoglide",
                        image_array=arr,
                        mask_array=mask_arr if include_arrays else None,
                    )
                )
        return records

    img_dir = root / "images" if (root / "images").is_dir() else root
    mask_dir = root / "masks" if (root / "masks").is_dir() else None
    for idx, ip in enumerate(sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)):
        mp = _find_matching_file(mask_dir, ip.stem) if mask_dir is not None else None
        mask_arr = _load_binary_mask_from_path(mp) if mp is not None else None
        ratio = compute_mask_area_ratio(mask_arr) if mask_arr is not None else 0.0
        label = 1 if ratio > 0.0 else 0
        triage = "Unaltered" if label == 0 else ("Fully AI-Generated" if ratio >= 0.99 else "AI-Edited")
        sid = _strip_edit_suffix(ip.stem)
        arr = load_rgb_image(ip) if include_arrays else None
        records.append(
            SampleRecord(
                sample_id=f"cocoglide_{idx:05d}_{ip.stem}",
                source_image_id=sid,
                image_path=str(ip),
                mask_path=str(mp) if mp is not None else None,
                label=label,
                triage_class=triage,
                mask_area_ratio=float(ratio),
                area_bin=assign_area_bin(ratio, label=label),
                generator="glide" if label == 1 else "camera",
                dataset_name="cocoglide",
                image_array=arr,
                mask_array=mask_arr if include_arrays else None,
            )
        )
    return records


def _generate_fbm_field(h: int, w: int, rng: np.random.Generator, exponent: float = 1.35) -> np.ndarray:
    """Generate a smooth 1/f^alpha natural-statistics random field normalized to [0, 1]."""
    white = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    spec = np.fft.rfft2(white)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    freq = np.sqrt(fx * fx + fy * fy).astype(np.float32)
    scale = np.power(np.maximum(freq, 1.0 / max(h, w)), -exponent).astype(np.float32)
    scale[0, 0] = 0.0
    field = np.fft.irfft2(spec * scale, s=(h, w)).astype(np.float32)
    fmin, fmax = float(field.min()), float(field.max())
    if fmax - fmin < 1e-8:
        return np.full((h, w), 0.5, dtype=np.float32)
    return (field - fmin) / (fmax - fmin)


def _simulate_camera_bayer_photograph(
    h: int,
    w: int,
    rng: np.random.Generator,
    noise_sigma: Optional[float] = None,
) -> np.ndarray:
    """Create a synthetic natural-statistics photograph passed through a Bayer CFA + demosaicing."""
    exp_lum = float(rng.uniform(1.25, 1.55))
    sig = float(noise_sigma) if noise_sigma is not None else float(rng.uniform(1.2, 3.2))
    lum = _generate_fbm_field(h, w, rng, exponent=exp_lum)
    chroma_a = _generate_fbm_field(h, w, rng, exponent=1.8)
    chroma_b = _generate_fbm_field(h, w, rng, exponent=1.8)

    base_tint = rng.uniform(0.25, 0.75, size=(1, 1, 3)).astype(np.float32)
    scene = np.empty((h, w, 3), dtype=np.float32)
    scene[..., 0] = 0.65 * lum + 0.25 * chroma_a + 0.10 * base_tint[..., 0]
    scene[..., 1] = 0.70 * lum + 0.15 * (1.0 - chroma_a) + 0.15 * base_tint[..., 1]
    scene[..., 2] = 0.65 * lum + 0.25 * chroma_b + 0.10 * base_tint[..., 2]

    # Add anti-aliased multi-scale scene objects/contours for natural edge statistics.
    canvas = np.clip(scene * 220.0 + 18.0, 0.0, 255.0).astype(np.uint8)
    n_shapes = int(rng.integers(4, 8))
    for _ in range(n_shapes):
        cx = int(rng.integers(w // 8, max(w // 8 + 1, 7 * w // 8)))
        cy = int(rng.integers(h // 8, max(h // 8 + 1, 7 * h // 8)))
        ax1 = int(rng.integers(max(12, w // 16), max(16, w // 5)))
        ax2 = int(rng.integers(max(12, h // 16), max(16, h // 5)))
        angle = float(rng.uniform(0.0, 180.0))
        color = tuple(int(c) for c in rng.integers(35, 220, size=3))
        cv2.ellipse(canvas, (cx, cy), (ax1, ax2), angle, 0.0, 360.0, color, thickness=-1, lineType=cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.65).astype(np.float32)

    # Fine organic micro-texture + camera shot noise BEFORE Bayer sampling.
    micro = rng.normal(0.0, sig, size=(h, w, 3)).astype(np.float32)
    raw_rgb = np.clip(canvas + micro, 0.0, 255.0).astype(np.uint8)

    # Bayer BGGR CFA mosaic followed by OpenCV bilinear/edge demosaicing.
    bayer = np.empty((h, w), dtype=np.uint8)
    bayer[0::2, 0::2] = raw_rgb[0::2, 0::2, 2]  # B
    bayer[0::2, 1::2] = raw_rgb[0::2, 1::2, 1]  # G
    bayer[1::2, 0::2] = raw_rgb[1::2, 0::2, 1]  # G
    bayer[1::2, 1::2] = raw_rgb[1::2, 1::2, 0]  # R
    demosaiced_bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerBG2BGR)
    return cv2.cvtColor(demosaiced_bgr, cv2.COLOR_BGR2RGB)


def _synthesize_generative_content(
    base_rgb: np.ndarray,
    rng: np.random.Generator,
    full_scene: bool = False,
) -> np.ndarray:
    """Synthesize AI-style pixels exhibiting 2x2 latent upsampling & spectral rolloff without Bayer CFA."""
    h, w = base_rgb.shape[:2]
    half_h, half_w = max(8, h // 2), max(8, w // 2)

    if full_scene:
        lum = _generate_fbm_field(half_h, half_w, rng, exponent=1.5)
        ch_a = _generate_fbm_field(half_h, half_w, rng, exponent=1.9)
        ch_b = _generate_fbm_field(half_h, half_w, rng, exponent=1.9)
        low = np.stack(
            [
                0.65 * lum + 0.30 * ch_a,
                0.70 * lum + 0.25 * (1.0 - ch_a),
                0.65 * lum + 0.30 * ch_b,
            ],
            axis=-1,
        )
        low = np.clip(low * 215.0 + 20.0, 0.0, 255.0).astype(np.float32)
    else:
        # Match local scene color statistics while synthesizing new latent content.
        low = cv2.resize(base_rgb, (half_w, half_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        synth_detail = _generate_fbm_field(half_h, half_w, rng, exponent=1.45) - 0.5
        tint = rng.uniform(-18.0, 18.0, size=(1, 1, 3)).astype(np.float32)
        low = np.clip(low + synth_detail[..., None] * 42.0 + tint, 0.0, 255.0)

    # 2x transposed-convolution-like upsampling + latent decoder 2x2 checkerboard trace.
    up = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    yy, xx = np.ogrid[:h, :w]
    checker_2x2 = ((yy % 2) * 2 - 1) * ((xx % 2) * 2 - 1)  # +1 / -1 2x2 grid
    horiz_2x = ((xx % 2) * 2 - 1)
    checker_field = (1.9 * checker_2x2 + 1.1 * horiz_2x).astype(np.float32)[..., None]

    # Spatially correlated latent noise (distinct from uncorrelated/CFA camera shot noise).
    low_noise = rng.normal(0.0, 2.2, size=(half_h, half_w, 3)).astype(np.float32)
    corr_noise = cv2.resize(low_noise, (w, h), interpolation=cv2.INTER_LINEAR)
    synth = up + checker_field + corr_noise
    return np.clip(np.round(synth), 0.0, 255.0).astype(np.uint8)


def _make_target_area_mask(
    h: int,
    w: int,
    target_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a deterministic contiguous ellipse/polygon mask matching target_ratio."""
    target_pixels = max(16, min(h * w, int(round(target_ratio * h * w))))
    aspect = float(rng.uniform(0.7, 1.4))
    ry = max(4, int(round(np.sqrt(target_pixels / (np.pi * aspect)))))
    rx = max(4, int(round(ry * aspect)))
    ry = min(ry, max(4, h // 2 - 4))
    rx = min(rx, max(4, w // 2 - 4))

    cx = int(rng.integers(rx + 2, max(rx + 3, w - rx - 2)))
    cy = int(rng.integers(ry + 2, max(ry + 3, h - ry - 2)))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), float(rng.uniform(0.0, 180.0)), 0.0, 360.0, 1, thickness=-1)
    return mask


def build_local_camera_benchmark(
    output_dir: Optional[Union[str, Path]] = None,
    n_sources: int = 24,
    seed: int = 42,
    image_size: int = 512,
    real_images_dir: Optional[Union[str, Path]] = None,
    keep_arrays: bool = True,
) -> List[SampleRecord]:
    """Build a deterministic pixel-level camera + manipulation benchmark across all 4 triage classes and 6 area bins."""
    rng = np.random.default_rng(int(seed))
    out_root = Path(output_dir) if output_dir is not None else None
    if out_root is not None:
        (out_root / "images").mkdir(parents=True, exist_ok=True)
        (out_root / "masks").mkdir(parents=True, exist_ok=True)

    disk_real_paths: List[Path] = []
    if real_images_dir is not None and Path(real_images_dir).is_dir():
        disk_real_paths = sorted(
            p for p in Path(real_images_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    # Generate authentic base photographs first so traditional splicing uses genuine authentic donor regions.
    base_photos: List[np.ndarray] = []
    for idx in range(n_sources):
        if idx < len(disk_real_paths):
            loaded = load_rgb_image(disk_real_paths[idx])
            # Center crop or reflect-pad without resampling to (image_size, image_size).
            lh, lw = loaded.shape[:2]
            if lh >= image_size and lw >= image_size:
                top = (lh - image_size) // 2
                left = (lw - image_size) // 2
                photo = np.ascontiguousarray(loaded[top : top + image_size, left : left + image_size])
            else:
                photo = _simulate_camera_bayer_photograph(image_size, image_size, rng)
            base_photos.append(photo)
        else:
            base_photos.append(_simulate_camera_bayer_photograph(image_size, image_size, rng))

    bin_targets = [
        ("b0", 0.006),  # 0-1%
        ("b1", 0.017),  # 1-2.5%
        ("b2", 0.036),  # 2.5-5%
        ("b3", 0.072),  # 5-10%
        ("b4", 0.145),  # 10-20%
        ("b5", 0.280),  # >20%
    ]

    records: List[SampleRecord] = []

    def _save_and_record(
        sample_id: str,
        source_image_id: str,
        image_arr: np.ndarray,
        mask_arr: np.ndarray,
        label: int,
        triage_class: str,
        generator: str,
    ) -> None:
        ratio = compute_mask_area_ratio(mask_arr)
        area_bin = assign_area_bin(ratio, label=label)
        img_path: Optional[str] = None
        mask_path: Optional[str] = None
        if out_root is not None:
            ip = out_root / "images" / f"{sample_id}.png"
            mp = out_root / "masks" / f"{sample_id}.png"
            Image.fromarray(image_arr).save(ip)
            Image.fromarray((mask_arr * 255).astype(np.uint8)).save(mp)
            img_path = str(ip)
            mask_path = str(mp)
        records.append(
            SampleRecord(
                sample_id=sample_id,
                source_image_id=source_image_id,
                image_path=img_path,
                mask_path=mask_path,
                label=label,
                triage_class=triage_class,
                mask_area_ratio=float(ratio),
                area_bin=area_bin,
                generator=generator,
                dataset_name="local_camera_benchmark",
                image_array=image_arr if keep_arrays else None,
                mask_array=mask_arr if keep_arrays else None,
            )
        )

    for idx in range(n_sources):
        src_id = f"cam_src_{idx:03d}"
        real_img = base_photos[idx]
        zero_mask = np.zeros((image_size, image_size), dtype=np.uint8)

        # 1. Unaltered authentic photograph
        _save_and_record(
            sample_id=f"{src_id}_unaltered",
            source_image_id=src_id,
            image_arr=real_img.copy(),
            mask_arr=zero_mask,
            label=0,
            triage_class="Unaltered",
            generator="camera_bayer",
        )

        # 2. Traditionally Edited (authentic donor region spliced with local brightness/smoothing, zero generative upsampling)
        donor = base_photos[(idx + 1) % n_sources]
        trad_mask = _make_target_area_mask(image_size, image_size, float(rng.uniform(0.03, 0.14)), rng)
        donor_adjusted = np.clip(donor.astype(np.float32) * 1.04 + 4.0, 0.0, 255.0).astype(np.uint8)
        donor_adjusted = cv2.medianBlur(donor_adjusted, 3)
        trad_img = np.where(trad_mask[..., None] > 0, donor_adjusted, real_img)
        _save_and_record(
            sample_id=f"{src_id}_trad_splice",
            source_image_id=src_id,
            image_arr=np.ascontiguousarray(trad_img),
            mask_arr=trad_mask,
            label=0,
            triage_class="Traditionally Edited",
            generator="traditional_splice",
        )

        # 3-8. Localized AI-Edited samples across all 6 mask-area bins (0-1% .. >20%)
        for tag, target_r in bin_targets:
            edit_mask = _make_target_area_mask(image_size, image_size, target_r, rng)
            ai_patch_content = _synthesize_generative_content(real_img, rng, full_scene=False)
            ai_edited_img = np.where(edit_mask[..., None] > 0, ai_patch_content, real_img)
            actual_bin = assign_area_bin(compute_mask_area_ratio(edit_mask), label=1)
            safe_bin = actual_bin.replace("%", "pct").replace(">", "gt")
            _save_and_record(
                sample_id=f"{src_id}_ai_edit_{tag}_{safe_bin}",
                source_image_id=src_id,
                image_arr=np.ascontiguousarray(ai_edited_img),
                mask_arr=edit_mask,
                label=1,
                triage_class="AI-Edited",
                generator="synthetic_latent_inpaint",
            )

        # 5. Fully AI-Generated (100% synthetic scene without Bayer CFA)
        full_ai_img = _synthesize_generative_content(real_img, rng, full_scene=True)
        full_mask = np.ones((image_size, image_size), dtype=np.uint8)
        _save_and_record(
            sample_id=f"{src_id}_fully_ai",
            source_image_id=src_id,
            image_arr=full_ai_img,
            mask_arr=full_mask,
            label=1,
            triage_class="Fully AI-Generated",
            generator="synthetic_latent_full",
        )

    if out_root is not None:
        meta_path = out_root / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump([r.to_metadata_dict() for r in records], fh, indent=2)

    return records
