"""Extend the original manifest from three pinned OpenSDI_train parquet shards."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests

from data_pipeline.datasets import _decode_hf_image, _decode_hf_mask, assign_area_bin
from scripts.train_and_ablate import _load_records_from_manifest


ROOT = Path("data/expanded")
REVISION = "73aee8053cf3b21eb2507db01c2c56ae749db60c"
ORIGINAL = Path("data/features/dataset_manifest.json")
# Number of new train, validation and test images per stratum.
QUOTAS = {
    12: ("partial/sd15/fake/", (1510, 294, 296)),
    35: ("partial/sd15/real/", (1247, 243, 244)),
    65: ("entire/sd15/fake/", (263, 52, 51)),
}


def fetch(index):
    path = ROOT / f"{index}.parquet"
    if path.exists():
        return path
    url = f"https://huggingface.co/datasets/nebula/OpenSDI_train/resolve/{REVISION}/data/sd15-{index:05}-of-00070.parquet"
    tmp = path.with_suffix(".part")
    offset = tmp.stat().st_size if tmp.exists() else 0
    with requests.get(url, headers={"Range": f"bytes={offset}-"}, stream=True, timeout=90) as response:
        response.raise_for_status()
        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Invalid download range")
        with tmp.open("ab") as out:
            for block in response.iter_content(1024 * 1024):
                out.write(block)
    pq.read_metadata(tmp)
    tmp.replace(path)
    return path


def digest(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def save_png(path, array):
    if not cv2.imwrite(str(path), array, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def main(prefix):
    ROOT.mkdir(exist_ok=True, parents=True)
    records = json.loads(ORIGINAL.read_text())
    sources = {int(row["source_image_id"]) for row in records}
    originals = _load_records_from_manifest(ORIGINAL, prefix)
    with ThreadPoolExecutor(4) as pool:
        hashes = set(pool.map(lambda rec: digest(rec.load_image()), originals))
    print("Original unique pixel hashes", len(hashes), flush=True)
    rng = random.Random(42)
    # Oversample small edits using masks only, before scoring any image.
    remaining = {"small": 830, "medium": 605, "large": 665}
    for index, (category, counts) in QUOTAS.items():
        splits = [split for split, count in zip(("train", "cal", "test"), counts) for _ in range(count)]
        rng.shuffle(splits)
        for batch in pq.ParquetFile(fetch(index)).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                key = row["key"]
                source = Path(key).stem
                if not key.startswith(category) or int(source) in sources:
                    continue
                rgb = _decode_hf_image(row["image"])
                fingerprint = digest(rgb)
                if fingerprint in hashes:
                    continue
                label = int(row["label"])
                partial = label and key.startswith("partial/")
                sid = key.replace("/", "_")
                image = ROOT / (sid + ".png")
                mask_path = None
                area = float(label)
                if partial:
                    mask = _decode_hf_mask(row["mask"])
                    if mask is None:
                        continue
                    if mask.shape != rgb.shape[:2]:
                        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                    area = float(mask.mean())
                    if not 0 < area < .99:
                        continue
                    group = "small" if area <= .05 else ("medium" if area <= .20 else "large")
                    if not remaining[group]:
                        continue
                    remaining[group] -= 1
                    mask_path = ROOT / (sid + ".mask.png")
                    save_png(mask_path, mask.astype(np.uint8) * 255)
                save_png(image, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                triage = "AI-Edited" if partial else ("Fully AI-Generated" if label else "Unaltered")
                records.append(dict(sample_id=sid, source_image_id=source, image_path=str(image),
                                    mask_path=str(mask_path) if mask_path else None, label=label,
                                    triage_class=triage, mask_area_ratio=area, area_bin=assign_area_bin(area, label=label),
                                    generator="sd15" if label else "camera", dataset_name="opensdid",
                                    split=splits.pop(), shard=index, key=key, sha256_rgb=fingerprint))
                sources.add(int(source))
                hashes.add(fingerprint)
                if not splits:
                    break
            if not splits:
                break
        if splits:
            raise ValueError(f"{category} short by {len(splits)}")
        print(category, len(records), flush=True)
    assert len({row["sample_id"] for row in records}) == len(records) == 5000
    assert Counter(row["split"] for row in records) == dict(train=3500, cal=750, test=750)
    print(Counter(row["area_bin"] for row in records))
    (ROOT / "manifest.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-prefix", default="")
    main(parser.parse_args().path_prefix)
