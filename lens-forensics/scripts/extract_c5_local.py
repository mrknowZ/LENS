"""Re-extract C5 DINOv2 patch features locally (replaces the corrupted Drive-exported cache).

Reuses the reference statistics fitted on the Colab train-authentic split
(data/features/dino_ref_stats.npz) — identical zero-leakage protocol — and runs the
frozen DINOv2 ViT-B/14 extractor on the local CUDA GPU over the manifest records
(streamed from the mounted Google Drive).

Usage:
    python -m scripts.extract_c5_local --path-prefix "G:\\My Drive" [--limit 800]
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lens.stage1_c5_dino import (
    DINOv2PatchControl,
    FEATURE_NAMES as C5_FEATURE_NAMES,
    load_cached_c5_features,
    save_c5_features_npz,
)
from lens import load_rgb_image, prepare_image_no_resample
from scripts.train_and_ablate import _load_records_from_manifest

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PARTS_DIR = FEATURES_DIR / "c5_parts"


def load_image_with_retry(rec, attempts: int = 4):
    """Load a record image with retries (Google Drive File Stream can drop reads transiently)."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return prepare_image_no_resample(load_rgb_image(rec.load_image()), target_size=512, patch_size=8)[0]
        except OSError as exc:  # includes DriveFS [Errno 22] Invalid argument
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to load {rec.sample_id} after {attempts} attempts: {last_exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Local C5 DINOv2 re-extraction from Drive-mounted images.")
    parser.add_argument("--manifest", type=Path, default=FEATURES_DIR / "dataset_manifest.json")
    parser.add_argument("--path-prefix", default="G:\\My Drive")
    parser.add_argument("--limit", type=int, default=10**9)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--force", action="store_true", help="Re-extract even if a complete cache exists.")
    args = parser.parse_args()

    out_path = FEATURES_DIR / "c5_dino_features.npz"
    records = _load_records_from_manifest(args.manifest, path_prefix=args.path_prefix)[: args.limit]
    required_sids = {r.sample_id for r in records}

    if out_path.is_file() and not args.force:
        try:
            with np.load(out_path, allow_pickle=False) as z:
                cached = set(map(str, z["sample_ids"].tolist()))
            if required_sids.issubset(cached):
                print(f"[C5] Complete cache already present ({len(cached)} samples) — nothing to do.")
                return 0
        except Exception as exc:
            print(f"[C5] Existing cache unreadable ({exc}); re-extracting.")

    ref_stats_path = FEATURES_DIR / "dino_ref_stats.npz"
    if not ref_stats_path.is_file():
        raise FileNotFoundError(
            f"DINOv2 reference stats not found at {ref_stats_path}; they must be fitted on the "
            "train-authentic split before patch Mahalanobis features can be computed."
        )

    # Resume: collect sample_ids already extracted in prior part files.
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    done_sids: dict = {}
    for part in sorted(PARTS_DIR.glob("c5_part_*.npz")):
        with np.load(part, allow_pickle=False) as z:
            for sid, arr, gs in zip(
                z["sample_ids"].tolist(), z["features"], z["grid_shapes"].tolist()
            ):
                done_sids[str(sid)] = (np.asarray(arr, dtype=np.float32), tuple(int(g) for g in gs))
    if done_sids:
        print(f"[C5] Resuming: {len(done_sids)} samples already extracted in parts.")

    pending = [r for r in records if r.sample_id not in done_sids]
    if not pending:
        print("[C5] All samples already extracted in parts; merging only.")
    extractor = DINOv2PatchControl(device="cuda", ref_stats=ref_stats_path).load_model()
    print(f"[C5] DINOv2 loaded | ref stats: {ref_stats_path.name} | pending: {len(pending)}")

    t0 = time.perf_counter()
    extracted_this_run = 0
    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start : start + args.chunk_size]
        prep = [load_image_with_retry(rec) for rec in chunk]
        outs = extractor.extract_batch(prep, patch_size=8, batch_size=args.batch_size)
        part_feats, part_sids, part_grids = [], [], []
        for rec, res in zip(chunk, outs):
            if not res.get("available") or res.get("features") is None:
                raise RuntimeError(f"C5 extraction unavailable for {rec.sample_id}: {res.get('reason')}")
            if not np.all(np.isfinite(res["features"])):
                raise RuntimeError(f"Non-finite C5 features for {rec.sample_id}")
            part_feats.append(np.asarray(res["features"], dtype=np.float32))
            part_sids.append(rec.sample_id)
            part_grids.append(tuple(int(g) for g in res["grid_shape"]))
        # Persist each chunk immediately so a Drive/OS hiccup never loses GPU work.
        part_idx = (start // args.chunk_size) + len(done_sids) // max(args.chunk_size, 1) + 1
        np.savez_compressed(
            PARTS_DIR / f"c5_part_{part_idx:05d}.npz",
            sample_ids=np.asarray(part_sids, dtype=str),
            features=np.stack(part_feats).astype(np.float32),
            grid_shapes=np.asarray(part_grids, dtype=np.int32),
        )
        done_sids.update({sid: (f, g) for sid, f, g in zip(part_sids, part_feats, part_grids)})
        del prep, outs, part_feats
        gc.collect()
        extracted_this_run += len(chunk)
        rate = extracted_this_run / max(time.perf_counter() - t0, 1e-6)
        print(f"[C5] {len(done_sids)}/{len(records)} total ({rate:.1f} img/s this run)", flush=True)

    # Merge parts in manifest order.
    feats, sids, grids = [], [], []
    for rec in records:
        f, g = done_sids[rec.sample_id]
        feats.append(f)
        sids.append(rec.sample_id)
        grids.append(g)

    save_c5_features_npz(
        output_path=out_path,
        features=feats,
        sample_ids=sids,
        grid_shapes=grids,
        patch_size=8,
        feature_names=list(C5_FEATURE_NAMES),
        metadata={
            "labels": [r.label for r in records],
            "source_image_ids": [r.source_image_id for r in records],
            "splits": [r.split or "" for r in records],
            "area_bins": [r.area_bin for r in records],
            "mask_area_ratios": [r.mask_area_ratio for r in records],
            "dataset_names": [r.dataset_name for r in records],
            "triage_classes": [r.triage_class for r in records],
            "generators": [r.generator for r in records],
        },
    )
    verify = load_cached_c5_features(out_path, sample_id=sids[0])
    assert verify.get("available"), "post-save verification failed"
    print(
        f"[C5] Saved {out_path.name} in {time.perf_counter() - t0:.0f}s | "
        f"shape={np.asarray(feats).shape} | features={list(C5_FEATURE_NAMES)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
