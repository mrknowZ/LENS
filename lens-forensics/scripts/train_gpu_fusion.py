"""Fit CLIP and DINO probes and select a C2 fusion on calibration scores."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from scripts.evaluate_fixed_split import bootstrap_auc


NAMES = ("C2", "CLIP", "DINO", "fusion")
MATCH_TPR_NUMERATOR = 423
MATCH_TPR_DENOMINATOR = 444


def fit_probe(path, ids, labels, train):
    with np.load(path, allow_pickle=True) as data:
        embedding_ids = data["sample_ids"].astype(str)
        features = data["embeddings"]
    if features.ndim != 2 or len(features) != len(embedding_ids):
        raise ValueError(f"Invalid embeddings matrix: {path}")
    rows = {sample_id: index for index, sample_id in enumerate(embedding_ids)}
    if len(rows) != len(embedding_ids) or set(rows) != set(ids):
        raise ValueError(f"Missing, extra, or duplicate sample IDs: {path}")
    features = features[[rows[sample_id] for sample_id in ids]].astype(np.float64)
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) == 0):
        raise ValueError(f"Nonfinite or zero embeddings: {path}")
    probe = make_pipeline(Normalizer(), LogisticRegression(C=1, max_iter=3000))
    probe.fit(features[train], labels[train])
    return probe, probe.predict_proba(features)[:, 1]


def select_weights(scores, labels):
    candidates = (
        (a, b, 10 - a - b)
        for a in range(8, 0, -1)
        for b in range(9 - a, 0, -1)
    )
    return np.array(max(candidates, key=lambda w: roc_auc_score(labels, scores @ (np.array(w) / 10)))) / 10


def select_thresholds(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    youden = thresholds[np.argmax(tpr - fpr)]
    positives = np.sort(scores[labels == 1])
    # Use the highest threshold that reaches the target, including tied scores.
    required = (len(positives) * MATCH_TPR_NUMERATOR + MATCH_TPR_DENOMINATOR - 1) // MATCH_TPR_DENOMINATOR
    return {"youden": float(youden), "matched_tpr": float(positives[-required])}


def classification_metrics(labels, predicted):
    positive, negative = labels == 1, labels == 0
    tp, fp = int(predicted[positive].sum()), int(predicted[negative].sum())
    fn, tn = int(positive.sum()) - tp, int(negative.sum()) - fp
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(labels),
                f1=2 * tp / (2 * tp + fp + fn), tpr=tp / (tp + fn), fpr=fp / (fp + tn))


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def run(c2_path, feature_dir, output_dir):
    with np.load(c2_path) as data:
        metadata = {name: data[name] for name in ("ids", "labels", "areas", "splits")}
        c2 = data["C2"]
        if "original_test" in data:
            metadata["original_test"] = data["original_test"]
    ids = metadata["ids"].astype(str)
    labels, areas, splits = (metadata[name] for name in ("labels", "areas", "splits"))
    if (any(values.shape != (len(ids),) for values in (*metadata.values(), c2))
            or len(set(ids)) != len(ids) or not np.isfinite(c2).all() or not np.isfinite(areas).all()
            or not np.isin(splits, ["train", "cal", "test"]).all()):
        raise ValueError("Invalid C2 score IDs, scores, or splits")
    train, cal, test = (splits == split for split in ("train", "cal", "test"))
    small = (labels == 0) | ((areas > 0) & (areas <= .05))
    for use in (train, cal, test, test & small):
        if set(labels[use]) != {0, 1}:
            raise ValueError("Both classes are required in train, calibration, test, and small test")

    clip_model, clip = fit_probe(feature_dir / "clip.npz", ids, labels, train)
    dino_model, dino = fit_probe(feature_dir / "dino.npz", ids, labels, train)
    base = np.column_stack([c2, clip, dino])
    weights = select_weights(base[cal], labels[cal])
    scores = np.column_stack([base, base @ weights])
    report = {
        "fusion_weights": dict(zip(NAMES[:3], weights.tolist())),
        "target_validation_tpr": MATCH_TPR_NUMERATOR / MATCH_TPR_DENOMINATOR,
        "counts": {split: int((splits == split).sum()) for split in ("train", "cal", "test")},
        "models": {},
    }
    thresholds = {}
    predictions = {}
    for index, name in enumerate(NAMES):
        score = scores[:, index]
        thresholds[name] = select_thresholds(score[cal], labels[cal])
        metrics = {"validation_auc": float(roc_auc_score(labels[cal], score[cal])), "thresholds": {}}
        for rule, threshold in thresholds[name].items():
            predictions[name, rule] = score[test] >= threshold
            metrics["thresholds"][rule] = {
                "threshold": threshold if np.isfinite(threshold) else None,
                "validation": classification_metrics(labels[cal], score[cal] >= threshold),
                "test": classification_metrics(labels[test], predictions[name, rule]),
            }
        report["models"][name] = metrics

    for subset, use in (("all", test), ("small", test & small)):
        y = labels[use]
        draws = bootstrap_auc(scores[use], y)
        baseline_auc = roc_auc_score(y, scores[use, 0])
        for index, name in enumerate(NAMES):
            score = scores[use, index]
            auc = roc_auc_score(y, score)
            report["models"][name][subset] = dict(
                n=int(use.sum()), auc=float(auc), ap=float(average_precision_score(y, score)),
                auc_delta_vs_c2=float(auc - baseline_auc),
                auc_delta_ci95=interval(draws[:, index] - draws[:, 0]),
            )

    # Resampling shared negative rows is equivalent to resampling their paired differences.
    negative = labels[test] == 0
    rng = np.random.default_rng(42)
    for name in NAMES:
        for rule in thresholds[name]:
            delta = (predictions[name, rule][negative].astype(int)
                     - predictions["C2", rule][negative].astype(int))
            counts = np.bincount(delta + 1, minlength=3)
            draws = rng.multinomial(len(delta), counts / len(delta), size=5000)
            metrics = report["models"][name]["thresholds"][rule]["test"]
            metrics.update(fpr_delta_vs_c2=float(delta.mean()),
                           fpr_delta_ci95=interval((draws[:, 2] - draws[:, 0]) / len(delta)))

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(CLIP=clip_model, DINO=dino_model, weights=report["fusion_weights"],
                     thresholds=thresholds), output_dir / "models.joblib")
    np.savez(output_dir / "scores.npz", **metadata, **dict(zip(NAMES, scores.T)))
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote fusion evaluation to {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c2-scores", type=Path, default=Path("outputs/expanded/scores.npz"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features/gpu5000"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gpu5000"))
    args = parser.parse_args()
    run(args.c2_scores, args.feature_dir, args.output_dir)
