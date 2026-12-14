"""Fit and evaluate a score-only fusion on the cached OpenSDID expansion."""

import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.train_gpu_fusion import classification_metrics, interval


FEATURES = ("C2", "CLIP", "DINO")
METHODS = ("C2", "frozen_fusion", "pilot_fusion")
SPLITS = ("train", "cal", "test")
C_GRID = (.01, .1, 1., 10.)
DRAWS = 2000


def source_groups(data, manifest):
    rows = {row["sample_id"]: row for row in manifest}
    ids = data["ids"]
    if len(rows) != len(manifest) or len(set(ids)) != len(ids) or set(ids) != rows.keys():
        raise ValueError("Manifest and cache must contain identical unique sample IDs")
    registered = [rows[sample] for sample in ids]
    for key, field in (("labels", "label"), ("splits", "split"), ("areas", "mask_area_ratio")):
        np.testing.assert_array_equal(data[key], [row[field] for row in registered])
    source = np.array([int(row["source_image_id"]) for row in registered])
    splits = data["splits"]
    if set(splits) != set(SPLITS):
        raise ValueError("Expected train, cal, and test splits")
    groups = {split: set(source[splits == split]) for split in SPLITS}
    overlap = {f"{a}_{b}": len(groups[a] & groups[b]) for a, b in combinations(SPLITS, 2)}
    if any(overlap.values()):
        raise ValueError(f"Sources cross splits: {overlap}")
    return source, {"counts": {split: len(ids) for split, ids in groups.items()}, "overlap": overlap}


def threshold_at_5pct(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    negatives = np.count_nonzero(labels == 0)
    false_positives = np.rint(fpr * negatives).astype(int)
    eligible = np.flatnonzero(20 * false_positives <= negatives)
    threshold = thresholds[eligible[np.argmax(tpr[eligible])]]
    if np.isinf(threshold):
        threshold = np.nextafter(scores.max(), np.inf)
    assert 20 * np.count_nonzero((scores >= threshold) & (labels == 0)) <= negatives
    return float(threshold)


def measure(labels, score, predicted):
    return {
        **classification_metrics(labels, predicted),
        "auc": float(roc_auc_score(labels, score)),
    }


def bootstrap(labels, scores, thresholds, groups):
    rng = np.random.default_rng(42)
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = group_index.max() + 1
    predicted = scores >= thresholds
    draws = []
    while len(draws) < DRAWS:
        group_weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups))
        weights = group_weights[group_index]
        positive_weights = weights[labels == 1]
        negative_weights = weights[labels == 0]
        if positive_weights.sum() == 0 or negative_weights.sum() == 0:
            continue
        auc = [roc_auc_score(labels, score, sample_weight=weights) for score in scores.T]
        tpr = np.average(predicted[labels == 1], weights=positive_weights, axis=0)
        fpr = np.average(predicted[labels == 0], weights=negative_weights, axis=0)
        draws.append((auc, tpr, fpr))
    return np.array(draws)


def main():
    frozen = Path("outputs/gpu5000")
    output = Path("outputs/pilot5000")
    with np.load(frozen / "scores.npz") as data:
        manifest = json.loads(Path("data/expanded/manifest.json").read_text())
        sources, source_check = source_groups(data, manifest)
        labels, splits, areas = (data[key] for key in ("labels", "splits", "areas"))
        features = np.column_stack([data[name] for name in FEATURES])
        fusion = data["fusion"]
    weights = joblib.load(frozen / "models.joblib")["weights"]
    train, cal, test = (splits == split for split in SPLITS)
    selected = None
    candidates = []
    for c in C_GRID:
        candidate = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        candidate.fit(features[train], labels[train])
        auc = roc_auc_score(labels[cal], candidate.predict_proba(features[cal])[:, 1])
        if selected is None or auc > selected["validation_auc"]:
            model = candidate
            selected = {"C": c, "validation_auc": float(auc)}
        candidates.append({"C": c, "validation_auc": float(auc)})
    cal_scores = np.column_stack(
        [features[cal, 0], fusion[cal], model.predict_proba(features[cal])[:, 1]]
    )
    thresholds = np.array([threshold_at_5pct(labels[cal], score) for score in cal_scores.T])
    report = {
        "status": "Exploratory follow-up on a previously inspected test split.",
        "source_groups": source_check,
        "split_counts": {split: int(np.count_nonzero(splits == split)) for split in SPLITS},
        "c_grid": candidates,
        "selected": selected,
        "frozen_fusion_weights": weights,
        "threshold_rule": "Maximize validation recall with FP <= floor(validation negatives / 20). "
                          "Predict positive at score >= threshold. Break recall ties at the highest threshold.",
        "uncertainty": f"95% paired source-cluster percentile bootstrap intervals ({DRAWS} draws, seed 42), "
                       "conditional on the fitted models and validation thresholds.",
        "methods": {},
    }
    for i, name in enumerate(METHODS):
        report["methods"][name] = {
            "threshold": float(thresholds[i]),
            "validation": measure(labels[cal], cal_scores[:, i], cal_scores[:, i] >= thresholds[i]),
        }

    test_scores = np.column_stack(
        [features[test, 0], fusion[test], model.predict_proba(features[test])[:, 1]]
    )
    np.testing.assert_allclose(fusion[test], features[test] @ [weights[name] for name in FEATURES])
    small = (labels[test] == 0) | ((areas[test] > 0) & (areas[test] <= .05))
    for subset, use in (("all_test", np.ones_like(small)), ("test_at_most_5pct", small)):
        y, scores = labels[test][use], test_scores[use]
        draws = bootstrap(y, scores, thresholds, sources[test][use])
        metrics = [measure(y, score, score >= cutoff) for score, cutoff in zip(scores.T, thresholds)]
        for i, name in enumerate(METHODS):
            result = metrics[i].copy()
            for j, metric in enumerate(("auc", "tpr", "fpr")):
                result[f"{metric}_ci95"] = interval(draws[:, j, i])
                if i != 0:
                    result[f"{metric}_delta_vs_C2"] = result[metric] - metrics[0][metric]
                    result[f"{metric}_delta_vs_C2_ci95"] = interval(draws[:, j, i] - draws[:, j, 0])
                if i == 2:
                    result[f"{metric}_delta_vs_frozen_fusion"] = result[metric] - metrics[1][metric]
                    result[f"{metric}_delta_vs_frozen_fusion_ci95"] = interval(draws[:, j, i] - draws[:, j, 1])
            report["methods"][name][subset] = result
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURES, "threshold": float(thresholds[2]), **selected},
        output / "model.joblib",
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote fusion pilot to {output}", flush=True)


if __name__ == "__main__":
    # A tied negative score can make every observed threshold exceed the budget.
    assert threshold_at_5pct(np.array([1, 0, 0]), np.array([.5, .5, .1])) > .5
    main()
