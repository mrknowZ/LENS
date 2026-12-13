"""Train C2 and CLIP on the OpenSDID manifest and select fusion on calibration only."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lens import load_config, prepare_image_no_resample
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage2_patch_scorer import PatchScorer, build_patch_labels, sample_balanced_patch_indices
from scripts.train_and_ablate import (
    _align_mask_no_resample, _build_stage3_pooler, _fit_stage2_scorer,
    _load_records_from_manifest, extract_stage0_covariates,
)

DEFAULT_MANIFEST = Path("data/features/dataset_manifest.json")


def check_splits(records):
    sources = {}
    ids = set()
    for record in records:
        if record.split not in {"train", "cal", "test"} or record.sample_id in ids:
            raise ValueError(f"Invalid split or duplicate sample: {record.sample_id}")
        ids.add(record.sample_id)
        source = record.source_image_id.lstrip("0") or "0"
        if sources.setdefault(source, record.split) != record.split:
            raise ValueError(f"Source crosses splits: {source}")
    return len(sources)


def extract(record, config):
    rgb = record.load_image()
    # A 512px center crop can discard the entire edited region.
    prepared, _ = prepare_image_no_resample(rgb, target_size=None, patch_size=8)
    # The PNG mirror carries no JPEG tables. Reuse decoded pixels for blind QF.
    cov = extract_stage0_covariates(rgb if Path(record.image_path).suffix.lower() == ".png"
                                    else record.image_path, config=config)
    result = extract_c2_frequency(prepared, patch_size=8, jpeg_qf=cov.jpeg_qf)
    entry = dict(record=record, c2=result["features"], grid_shape=result["grid_shape"])
    if record.split == "train":
        mask = record.load_mask(shape=rgb.shape[:2])
        entry["mask"] = _align_mask_no_resample(mask, target_size=None, patch_size=8)
        if bool(entry["mask"].any()) != bool(record.label):
            raise ValueError(f"Mask and label disagree: {record.sample_id}")
    return entry


def fit_cached_c2(records, config, cache_dir, workers):
    cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_record(record):
        # Record metadata and Stage 0 settings determine reusable feature files.
        stamps = [Path(p).stat().st_mtime_ns for p in (record.image_path, record.mask_path) if p]
        key = json.dumps([record.sample_id, record.image_path, record.mask_path, stamps,
                          record.label, record.split, config.get("stage0_covariates")])
        path = cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".npz")
        if not path.exists():
            entry = extract(record, config)
            labels = np.empty(0, dtype=np.int8)
            if record.split == "train":
                labels = (build_patch_labels(entry["mask"]) if record.label
                          else np.zeros(len(entry["c2"]), dtype=np.int8)).astype(np.int8)
                assert len(labels) == len(entry["c2"])
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, c2=entry["c2"], grid_shape=entry["grid_shape"], labels=labels)
            temporary.replace(path)
        return path

    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=workers) as executor:
        paths = []
        for index, path in enumerate(executor.map(cache_record, records), 1):
            paths.append(path)
            if index % 100 == 0:
                print("Cached C2", index, flush=True)

    train_paths, train_labels = [], []
    for record, path in zip(records, paths):
        if record.split == "train" and record.triage_class in (
            "Unaltered", "AI-Edited", "Fully AI-Generated"
        ):
            with np.load(path) as cached:
                labels = cached["labels"]
            train_labels.append(labels[labels != -1])
            train_paths.append(path)

    budget, seed = 24576, 42
    if not config.get("stage2_scorer", {}).get("per_image_balanced_sampling", True):
        raise ValueError("Cached C2 training requires per-image balanced sampling")
    selected = sample_balanced_patch_indices(train_labels, max_patches=budget, seed=seed)
    if not selected.size:
        raise RuntimeError("No valid training patches remain after boundary-ring exclusion.")
    offsets = np.cumsum([0] + [len(labels) for labels in train_labels])
    chunks = np.searchsorted(offsets, selected, side="right") - 1
    y = np.empty(len(selected), dtype=np.int8)
    X = None
    for chunk in np.unique(chunks):
        take = chunks == chunk
        with np.load(train_paths[chunk]) as cached:
            labels = cached["labels"]
            rows = np.flatnonzero(labels != -1)[selected[take] - offsets[chunk]]
            features = cached["c2"]
            if X is None:
                X = np.empty((len(selected), features.shape[1]), dtype=np.float32)
            X[take] = features[rows]
            y[take] = labels[rows]

    scorer = PatchScorer(model_type="lightgbm", seed=seed, device="cpu", n_jobs=4)
    scorer.fit(X, y)
    return scorer, paths


def cached_scores(paths, scorer, pooler):
    for index, path in enumerate(paths):
        if index % 100 == 0:
            print("Scoring C2", index, flush=True)
        with np.load(path) as cached:
            patch_map = scorer.predict_patch_map(cached["c2"], tuple(cached["grid_shape"]))
        yield pooler.pool(patch_map, patch_size=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-prefix", default="")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--original-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--c2-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    features = Path("data/features")
    records = _load_records_from_manifest(args.manifest, args.path_prefix)
    config = load_config()
    report = {"sources": check_splits(records)}
    labels = np.array([r.label for r in records])
    areas = np.array([r.mask_area_ratio for r in records])
    splits = np.array([r.split for r in records])
    train = splits == "train"
    cal = splits == "cal"
    small = (labels == 0) | ((areas > 0) & (areas <= 0.05))
    pooler = _build_stage3_pooler(config, topk_alpha=0.25)
    groups = {split: splits == split for split in ("train", "cal", "test")}
    score_metadata = {}
    out = args.output_dir or Path("outputs/expanded" if args.c2_only else "outputs/fixed_split")
    if args.c2_only:
        original = _load_records_from_manifest(args.original_manifest, args.path_prefix)
        by_id = {r.sample_id: r for r in records}
        for r in original:
            current = by_id.get(r.sample_id)
            if current is None or (current.split, current.label, current.source_image_id) != (
                r.split, r.label, r.source_image_id
            ):
                raise ValueError(f"Original manifest membership changed: {r.sample_id}")
        original_ids = {r.sample_id for r in original if r.split == "test"}
        original_test = np.array([r.sample_id in original_ids for r in records])
        groups["test_original"] = original_test
        new_test = groups["test"] & ~original_test
        if new_test.any():
            groups["test_new"] = new_test
        score_metadata["original_test"] = original_test
        scorer, paths = fit_cached_c2(records, config, out / "c2_cache", args.workers)
        models = {"C2": np.fromiter(cached_scores(paths, scorer, pooler), dtype=float, count=len(records))}
        baseline_path = Path("outputs/fixed_split/c2.pkl")
        if new_test.any() and baseline_path.exists():
            baseline = PatchScorer.load(baseline_path)
            test_paths = [path for path, use in zip(paths, new_test) if use]
            score_metadata["baseline_new"] = np.fromiter(cached_scores(test_paths, baseline, pooler), dtype=float)
        weight = 1
    else:
        with np.load(features / "clip_embeddings.npz", allow_pickle=True) as cache:
            rows = {str(s): i for i, s in enumerate(cache["sample_ids"])}
            embeddings = cache["embeddings"][[rows[r.sample_id] for r in records]].astype(float)
        clip = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        clip.fit(embeddings[train], labels[train])
        clip_scores = clip.predict_proba(embeddings)[:, 1]
        entries = []
        for index, record in enumerate(records):
            if index % 100 == 0:
                print("Extracting C2", index, flush=True)
            entries.append(extract(record, config))
        scorer = _fit_stage2_scorer(
            [e for e in entries if e["record"].split == "train"], ["c2"], 8, 8,
            "lightgbm", seed=42, max_train_patches=24576, device="cpu", config=config,
        )
        frequency = np.array([
            pooler.pool(scorer.predict_patch_map(e["c2"], e["grid_shape"]), patch_size=8)
            for e in entries
        ])
        candidates = {w: w * frequency + (1 - w) * clip_scores for w in (1, .75, .5, .25, 0)}
        validation = cal & small
        weight = max(candidates, key=lambda w: roc_auc_score(labels[validation], candidates[w][validation]))
        models = {"C2": frequency, "CLIP": clip_scores, "selected": candidates[weight]}
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(clip, out / "clip.joblib")
    report.update(c2_weight=weight, backend=scorer.backend_name, pooling=config["stage3_pooling"])
    for split, members in groups.items():
        for name, subset in (("all", True), ("small", small), ("partial", areas < 1)):
            use = members & subset
            y = labels[use]
            metrics = {"positive": int(y.sum()), "negative": int((1-y).sum())}
            for model, scores in models.items():
                metrics[model] = dict(auc=float(roc_auc_score(y, scores[use])) if len(np.unique(y)) == 2 else None,
                                      ap=float(average_precision_score(y, scores[use])) if y.any() else None)
            report[f"{split}_{name}"] = metrics
    out.mkdir(parents=True, exist_ok=True)
    scorer.save(out / "c2.pkl")
    np.savez(out / "scores.npz", ids=[r.sample_id for r in records], labels=labels,
             splits=splits, areas=areas, **models, **score_metadata)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
