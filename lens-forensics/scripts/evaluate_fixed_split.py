"""Evaluate saved test scores at validation-selected thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def bootstrap_auc(scores, labels):
    """Resample positives and negatives separately, paired across models."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    rng = np.random.default_rng(42)
    order = np.argsort(neg, axis=0)
    left, right = [], []
    for i in range(scores.shape[1]):
        sorted_neg = neg[order[:, i], i]
        left.append(np.searchsorted(sorted_neg, pos[:, i], side="left"))
        right.append(np.searchsorted(sorted_neg, pos[:, i], side="right"))
    positive = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=5000)
    draws = np.empty((len(positive), scores.shape[1]))
    for start in range(0, len(draws), 128):
        stop = min(start + 128, len(draws))
        negative = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=stop - start)
        for i in range(scores.shape[1]):
            counts = np.pad(negative[:, order[:, i]].cumsum(axis=1), ((0, 0), (1, 0)))
            credit = (counts[:, left[i]] + counts[:, right[i]]) * 0.5
            draws[start:stop, i] = (positive[start:stop] * credit).sum(axis=1)
    return draws / (len(pos) * len(neg))


def compare_c2(paired, labels, areas):
    """Compare both versions on identical images for every bootstrap draw."""
    comparison = {}
    small = (labels == 0) | ((areas > 0) & (areas <= .05))
    for subset, use in (("all", np.ones(len(labels), dtype=bool)), ("small", small)):
        y = labels[use]
        if len(np.unique(y)) < 2:
            continue
        draws = bootstrap_auc(paired[use], y)
        expanded, previous = [float(roc_auc_score(y, x)) for x in paired[use].T]
        comparison[subset] = dict(
            expanded_auc=expanded, baseline_auc=previous, auc_delta=expanded - previous,
            auc_delta_ci95=np.quantile(draws[:, 0] - draws[:, 1], [.025, .975]).tolist(),
        )
    return comparison


def evaluate(folder, baseline_dir=None):
    report = {}
    with np.load(folder / "scores.npz") as data:
        cal, test = data["splits"] == "cal", data["splits"] == "test"
        labels, areas = data["labels"], data["areas"]
        names = [name for name in ("C2", "CLIP", "selected") if name in data]
        scores = np.column_stack([data[name] for name in names])
        groups = {"test": test}
        if "original_test" in data:
            original_test = data["original_test"]
            groups["test_original"] = original_test
            if (test & ~original_test).any():
                groups["test_new"] = test & ~original_test
        ids = data["ids"]
        if "baseline_new" in data:
            new = groups["test_new"]
            paired = np.column_stack([scores[new, names.index("C2")], data["baseline_new"]])
            report["new_test_c2_comparison"] = compare_c2(paired, labels[new], areas[new])
    for i, name in enumerate(names):
        fpr, tpr, thresholds = roc_curve(labels[cal], scores[cal, i])
        threshold = float(thresholds[np.argmax(tpr - fpr)])
        for group, use in groups.items():
            predictions = scores[use, i] >= threshold
            destination = report if group == "test" else report.setdefault(group, {})
            destination[name] = dict(threshold=threshold,
                                     accuracy=float(accuracy_score(labels[use], predictions)),
                                     f1=float(f1_score(labels[use], predictions, zero_division=0)))
    small = (labels == 0) | ((areas > 0) & (areas <= .05))
    for group, members in groups.items():
        destination = report if group == "test" else report[group]
        for subset, use in (("all", members), ("small", members & small)):
            if len(np.unique(labels[use])) < 2:
                destination[subset + "_auc_ci95"] = None
                continue
            draws = bootstrap_auc(scores[use], labels[use])
            intervals = {name: np.quantile(draws[:, i], [.025, .975]).tolist()
                         for i, name in enumerate(names)}
            if "selected" in names and "CLIP" in names:
                delta = draws[:, names.index("selected")] - draws[:, names.index("CLIP")]
                intervals["selected_minus_CLIP"] = np.quantile(delta, [.025, .975]).tolist()
            destination[subset + "_auc_ci95"] = intervals
    if baseline_dir is not None:
        original_test = groups.get("test_original", test)
        with np.load(baseline_dir / "scores.npz") as baseline:
            rows = {sample_id: index for index, (sample_id, split) in
                    enumerate(zip(baseline["ids"], baseline["splits"])) if split == "test"}
            if set(ids[original_test]) != set(rows):
                raise ValueError("Baseline test IDs differ from the original test IDs")
            aligned = [rows[sample_id] for sample_id in ids[original_test]]
            if not (np.array_equal(labels[original_test], baseline["labels"][aligned])
                    and np.array_equal(areas[original_test], baseline["areas"][aligned])):
                raise ValueError("Baseline test labels or areas differ from the original test")
            baseline_scores = baseline["C2"][aligned]
        paired = np.column_stack([scores[original_test, names.index("C2")], baseline_scores])
        report["original_test_c2_comparison"] = compare_c2(paired, labels[original_test], areas[original_test])
    (folder / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fixed_split"))
    parser.add_argument("--baseline-dir", type=Path)
    args = parser.parse_args()
    evaluate(args.output_dir, args.baseline_dir)
