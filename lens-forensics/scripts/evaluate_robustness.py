"""Evaluate frozen OpenSDID image scores under paired JPEG and resize transforms."""

import argparse
import io
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageOps

CONDITIONS = ("clean", "jpeg90", "jpeg70", "jpeg50", "resize50", "resize25")
NAMES = ("C2", "CLIP", "DINO", "fusion")
ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("G:/My Drive")


def record_path(row, path_prefix=DRIVE):
    path = row["image_path"]
    colab = "/content/drive/MyDrive/"
    return Path(path_prefix) / path.removeprefix(colab) if path.startswith(colab) else Path(path)


def transform(data, condition):
    if condition == "clean":
        return data
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    with Image.open(io.BytesIO(data)) as image, io.BytesIO() as output:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if condition.startswith("jpeg"):
            rgb.save(output, "JPEG", quality=int(condition[4:]), subsampling=2, optimize=False)
        else:
            factor = int(condition[6:]) / 100
            size = tuple(max(1, round(length * factor)) for length in rgb.size)
            rgb.resize(size, Image.Resampling.BICUBIC).save(output, "PNG")
        return output.getvalue()


def check_transforms():
    image = Image.frombytes("RGB", (49, 36), np.random.default_rng(42).integers(
        0, 256, (36, 49, 3), dtype=np.uint8
    ).tobytes())
    with io.BytesIO() as output:
        image.save(output, "PNG")
        raw = output.getvalue()
    assert transform(raw, "clean") == raw
    sizes = []
    for condition in CONDITIONS[1:]:
        transformed = transform(raw, condition)
        assert transformed == transform(raw, condition)
        with Image.open(io.BytesIO(transformed)) as result:
            result.load()
            if condition.startswith("jpeg"):
                assert result.format == "JPEG" and result.size == image.size
                sizes.append(len(transformed))
            else:
                assert result.format == "PNG" and result.size == {
                    "resize50": (24, 18), "resize25": (12, 9)
                }[condition]
    assert sizes[0] > sizes[1] > sizes[2]


def main(path_prefix):
    import torch

    from app.demo import analyze, models
    from scripts.train_pilot_score_fusion import measure, source_groups, threshold_at_5pct

    check_transforms()
    torch.set_num_threads(4)
    output = ROOT / "outputs/robustness"
    output.mkdir(exist_ok=True)
    pilot = json.loads((ROOT / "outputs/pilot5000/metrics.json").read_text())
    manifest = json.loads((ROOT / "data/expanded/manifest.json").read_text())
    methods = {"C2": "C2", "fusion": "frozen_fusion"}
    thresholds = {name: pilot["methods"][method]["threshold"] for name, method in methods.items()}
    with np.load(ROOT / "outputs/gpu5000/scores.npz") as cache:
        source_groups(cache, manifest)
        test = cache["splits"] == "test"
        cal = cache["splits"] == "cal"
        ids, labels, areas = (cache[key][test] for key in ("ids", "labels", "areas"))
        clean_scores = np.column_stack([cache[name][test] for name in NAMES])
        for name, threshold in thresholds.items():
            assert threshold == threshold_at_5pct(cache["labels"][cal], cache[name][cal])
    assert len(ids) == 750 and len(set(ids)) == 750 and np.isfinite(clean_scores).all()
    rows = {row["sample_id"]: row for row in manifest}
    public_test_origin = np.array(['shard' not in rows[sample_id] for sample_id in ids])
    paths = [record_path(rows[sample_id], path_prefix) for sample_id in ids]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    def score(raw):
        result = analyze(raw, explain=False)
        return [result["components"][name] for name in NAMES[:-1]] + [result["score"]]

    parity = {}
    for index in (0, len(ids) // 2, len(ids) - 1):
        actual = score(paths[index].read_bytes())
        error = np.abs(actual - clean_scores[index])
        parity[ids[index]] = dict(zip(NAMES, error.tolist()))
        print("Clean parity", ids[index], parity[ids[index]], flush=True)
        # Batched fp16 cached embeddings can differ slightly from single-image inference.
        np.testing.assert_allclose(actual, clean_scores[index], atol=1e-3, rtol=0)
    assert models()[0] == "cuda"
    assert models()[3]["weights"] == pilot["frozen_fusion_weights"]

    checkpoint = output / "predictions.jsonl"
    done = {}
    expected = {(condition, sample_id) for condition in CONDITIONS[1:] for sample_id in ids}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            row = json.loads(line)
            key = row["condition"], row["id"]
            values = row["scores"]
            if key not in expected or key in done or len(values) != len(NAMES) or not np.isfinite(values).all():
                raise ValueError(f"Unexpected checkpoint row: {key}")
            done[key] = values
    print(f"RTX GPU, {len(done)}/{len(expected)} transformed scores cached", flush=True)

    start = monotonic()
    with checkpoint.open("a", encoding="utf-8", buffering=1) as stream:
        for sample_id, path in zip(ids, paths):
            missing = [condition for condition in CONDITIONS[1:] if (condition, sample_id) not in done]
            if not missing:
                continue
            raw = path.read_bytes()
            for condition in missing:
                values = score(transform(raw, condition))
                stream.write(json.dumps(dict(condition=condition, id=sample_id, scores=values), allow_nan=False) + "\n")
                done[condition, sample_id] = values
            if len(done) % 125 == 0:
                print(f"{len(done)}/{len(expected)} transformed scores in {monotonic() - start:.0f}s", flush=True)
    assert set(done) == expected
    scores = np.array([clean_scores, *[[done[condition, sample_id] for sample_id in ids]
                                        for condition in CONDITIONS[1:]]])
    np.testing.assert_allclose(scores[:, :, -1], scores[:, :, :-1] @ [
        pilot["frozen_fusion_weights"][name] for name in NAMES[:-1]
    ])
    subsets = {
        "all_test": np.ones(len(ids), dtype=bool),
        "test_at_most_5pct": (labels == 0) | ((areas > 0) & (areas <= .05)),
        "test_1_to_5pct": (labels == 0) | ((areas >= .01) & (areas <= .05)),
    }
    subsets.update({f'public_test_origin_{name}': use & public_test_origin
                    for name, use in tuple(subsets.items())})
    results = {}
    for condition, matrix in zip(CONDITIONS, scores):
        results[condition] = {}
        for name, method in methods.items():
            values = matrix[:, NAMES.index(name)]
            results[condition][method] = {
                subset: measure(labels[use], values[use], values[use] >= thresholds[name])
                for subset, use in subsets.items()
            }
    np.savez(output / "scores.npz", ids=ids, labels=labels, areas=areas,
             public_test_origin=public_test_origin, conditions=CONDITIONS, **dict(zip(NAMES, scores.transpose(2, 0, 1))))
    report = {
        "status": "Exploratory robustness comparison on the existing 750-image OpenSDID test split.",
        "clean_scores": "Cached outputs/gpu5000/scores.npz",
        "clean_parity_absolute_errors": parity,
        "threshold_rule": pilot["threshold_rule"],
        "thresholds": {methods[name]: value for name, value in thresholds.items()},
        "frozen_fusion_weights": pilot["frozen_fusion_weights"],
        "conditions": results,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote robustness evaluation to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-prefix", type=Path, default=DRIVE)
    main(parser.parse_args().path_prefix)

