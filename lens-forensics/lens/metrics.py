"""Evaluation metrics, calibration diagnostics, and statistical hypothesis tests."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def _to_1d_float(arr: Sequence[float]) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64).ravel()


def _to_1d_int(arr: Sequence[int]) -> np.ndarray:
    return np.asarray(arr, dtype=np.int64).ravel()


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is not None:
        return float(trap_fn(y, x))
    return float(np.trapz(y, x))


def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute ROC AUC; returns NaN if fewer than two classes are present."""
    yt = _to_1d_int(y_true)
    ys = _to_1d_float(y_score)
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")
    return float(roc_auc_score(yt, ys))


def compute_ap(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute Average Precision (PR-AUC); returns NaN if <2 classes."""
    yt = _to_1d_int(y_true)
    ys = _to_1d_float(y_score)
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")
    return float(average_precision_score(yt, ys))


def compute_tpr_at_fpr(
    y_true: Sequence[int],
    y_score: Sequence[float],
    target_fpr: float = 0.01,
) -> float:
    """Compute True Positive Rate interpolated at ``target_fpr``."""
    yt = _to_1d_int(y_true)
    ys = _to_1d_float(y_score)
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(yt, ys)
    if fpr[0] > 0.0:
        fpr = np.concatenate(([0.0], fpr))
        tpr = np.concatenate(([0.0], tpr))
    return float(np.clip(np.interp(float(target_fpr), fpr, tpr), 0.0, 1.0))


def compute_pixel_f1(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary pixel-level F1 (Dice) score."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 1.0
    return float(2.0 * tp / denom)


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary pixel-level Intersection-over-Union (Jaccard index)."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    inter = int(np.sum(pred & gt))
    union = int(np.sum(pred | gt))
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_boundary_tolerant_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_px: int = 4,
) -> float:
    """Compute F1 score allowing ``tolerance_px`` morphological contour tolerance."""
    if int(tolerance_px) <= 0:
        return compute_pixel_f1(pred_mask, gt_mask)

    pred = (np.asarray(pred_mask) > 0).astype(np.uint8)
    gt = (np.asarray(gt_mask) > 0).astype(np.uint8)
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    if pred_sum == 0 and gt_sum == 0:
        return 1.0
    if pred_sum == 0 or gt_sum == 0:
        return 0.0

    ksize = 2 * int(tolerance_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    gt_dil = cv2.dilate(gt, kernel, iterations=1) > 0
    pred_dil = cv2.dilate(pred, kernel, iterations=1) > 0

    precision = float(np.sum((pred > 0) & gt_dil) / pred_sum)
    recall = float(np.sum((gt > 0) & pred_dil) / gt_sum)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def compute_ece(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across ``n_bins`` probability bins in [0, 1]."""
    yt = _to_1d_float(y_true)
    yp = np.clip(_to_1d_float(y_prob), 0.0, 1.0)
    if yt.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(yt.size)
    for idx in range(int(n_bins)):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == 0:
            in_bin = (yp >= lo) & (yp <= hi)
        else:
            in_bin = (yp > lo) & (yp <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_prob = float(np.mean(yp[in_bin]))
            avg_acc = float(np.mean(yt[in_bin]))
            ece += (count / n) * abs(avg_acc - avg_prob)
    return float(ece)


def compute_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Compute Brier score (mean squared probability error)."""
    yt = _to_1d_float(y_true)
    yp = np.clip(_to_1d_float(y_prob), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    return float(np.mean((yp - yt) ** 2))


def compute_risk_coverage_curve(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    confidence: Optional[Sequence[float]] = None,
) -> Dict[str, np.ndarray]:
    """Compute selective risk-coverage curve sorted by decreasing confidence.

    Groups identical confidence values so ties are evaluated deterministically.
    Returns ``{"coverage": np.ndarray, "risk": np.ndarray, "thresholds": np.ndarray}``.
    """
    yt = _to_1d_int(y_true)
    yp = np.clip(_to_1d_float(y_prob), 0.0, 1.0)
    if yt.size == 0:
        empty = np.empty((0,), dtype=np.float64)
        return {"coverage": empty, "risk": empty, "thresholds": empty}

    if confidence is None:
        conf = np.maximum(yp, 1.0 - yp)
    else:
        conf = _to_1d_float(confidence)

    y_pred = (yp >= 0.5).astype(np.int64)
    errors = (y_pred != yt).astype(np.float64)

    order = np.argsort(-conf, kind="mergesort")
    conf_sorted = conf[order]
    err_sorted = errors[order]

    # Identify the last index of each unique descending confidence threshold.
    is_last_in_group = np.r_[conf_sorted[:-1] != conf_sorted[1:], True]
    group_ends = np.where(is_last_in_group)[0]
    cum_errors = np.cumsum(err_sorted)
    counts = (group_ends + 1).astype(np.float64)

    coverages = counts / float(yt.size)
    risks = cum_errors[group_ends] / counts
    thresholds = conf_sorted[group_ends]
    return {
        "coverage": coverages,
        "risk": risks,
        "thresholds": thresholds,
    }


def compute_aurc(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    confidence: Optional[Sequence[float]] = None,
) -> float:
    """Compute Area Under the Risk-Coverage curve (lower is better)."""
    curve = compute_risk_coverage_curve(y_true, y_prob, confidence=confidence)
    cov = curve["coverage"]
    risk = curve["risk"]
    if cov.size == 0:
        return 0.0
    cov_full = np.concatenate(([0.0], cov))
    risk_full = np.concatenate(([risk[0]], risk))
    return _trapezoid(risk_full, cov_full)


def compute_coverage_at_risk(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    confidence: Optional[Sequence[float]] = None,
    target_risk: float = 0.05,
) -> float:
    """Compute maximum selective coverage achieving empirical risk <= ``target_risk``."""
    curve = compute_risk_coverage_curve(y_true, y_prob, confidence=confidence)
    cov = curve["coverage"]
    risk = curve["risk"]
    if cov.size == 0:
        return 0.0
    valid = cov[risk <= float(target_risk) + 1e-12]
    if valid.size == 0:
        return 0.0
    return float(np.max(valid))


def compute_balanced_accuracy(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> float:
    """Compute macro-averaged recall (balanced accuracy)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.size == 0:
        return 0.0
    return float(balanced_accuracy_score(yt, yp))


def compute_confusion_matrix(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    """Compute confusion matrix."""
    return confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=labels)


def compute_gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] over non-negative values."""
    x = np.clip(np.asarray(values, dtype=np.float64).ravel(), 0.0, None)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    n = x.size
    if n <= 1:
        return 0.0
    total = float(np.sum(x))
    if total <= 1e-12:
        return 0.0
    x_sorted = np.sort(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * x_sorted) / (n * total))
    return float(np.clip(gini, 0.0, 1.0))


def compute_top_p_energy_fraction(values: np.ndarray, p: float = 0.01) -> float:
    """Compute fraction of total L1 energy concentrated in the top-p fraction of entries."""
    if not (0.0 < float(p) <= 1.0):
        raise ValueError(f"p must be in (0, 1], got {p}")
    x = np.clip(np.asarray(values, dtype=np.float64).ravel(), 0.0, None)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return 0.0
    total = float(np.sum(x))
    if total <= 1e-12:
        return 0.0
    k = max(1, int(np.ceil(float(p) * x.size)))
    top_energy = float(np.sum(np.sort(x)[-k:]))
    return float(np.clip(top_energy / total, 0.0, 1.0))


def bootstrap_ci(
    y_true: Sequence[Any],
    y_score: Sequence[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute non-parametric percentile bootstrap CI: ``(estimate, lower, upper)``."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    point = float(metric_fn(yt, ys))
    n = yt.shape[0]
    if n == 0 or int(n_resamples) <= 0:
        return (point, point, point)

    rng = np.random.default_rng(int(seed))
    vals: List[float] = []
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(yt[idx], ys[idx]))
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)

    if not vals:
        return (point, point, point)

    alpha_half = (1.0 - float(ci)) / 2.0
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.percentile(arr, 100.0 * alpha_half))
    hi = float(np.percentile(arr, 100.0 * (1.0 - alpha_half)))
    return (point, lo, hi)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute 1-based midranks for DeLong's fast O(N log N) algorithm (Sun & Xu 2014)."""
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = z.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and z[j + 1] == z[i]:
            j += 1
        mid = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = mid
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _fast_delong_components(
    pos_scores: np.ndarray, neg_scores: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return (auc, V10, V01) via Sun & Xu (2014) midrank decomposition."""
    m = pos_scores.size
    n = neg_scores.size
    tx = np.concatenate([pos_scores, neg_scores])
    tz = _compute_midrank(tx)
    tx_only = _compute_midrank(pos_scores)
    ty_only = _compute_midrank(neg_scores)
    v10 = (tz[:m] - tx_only) / float(n)
    v01 = 1.0 - (tz[m:] - ty_only) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def paired_delong_test(
    y_true: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> Dict[str, float]:
    """Exact paired two-sided DeLong test (Sun & Xu 2014) comparing two ROC AUCs."""
    yt = _to_1d_int(y_true)
    sa = _to_1d_float(scores_a)
    sb = _to_1d_float(scores_b)
    if not (yt.size == sa.size == sb.size):
        raise ValueError("y_true, scores_a, and scores_b must have identical lengths")

    pos_mask = yt == 1
    neg_mask = yt == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        auc_a = compute_auroc(yt, sa)
        auc_b = compute_auroc(yt, sb)
        diff = float(auc_a - auc_b) if (np.isfinite(auc_a) and np.isfinite(auc_b)) else float("nan")
        return {
            "auc_a": float(auc_a),
            "auc_b": float(auc_b),
            "diff": diff,
            "z_stat": 0.0,
            "p_value": 1.0,
        }

    auc_a, v10_a, v01_a = _fast_delong_components(sa[pos_mask], sa[neg_mask])
    auc_b, v10_b, v01_b = _fast_delong_components(sb[pos_mask], sb[neg_mask])

    sx = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    sy = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov_ab = sx / float(m) + sy / float(n)
    var_diff = float(cov_ab[0, 0] + cov_ab[1, 1] - 2.0 * cov_ab[0, 1])
    diff = float(auc_a - auc_b)

    if var_diff <= 1e-15:
        if abs(diff) <= 1e-12:
            z_stat = 0.0
            p_value = 1.0
        else:
            z_stat = float(np.sign(diff) * 1e6)
            p_value = 0.0
    else:
        z_stat = float(diff / np.sqrt(var_diff))
        p_value = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": diff,
        "z_stat": z_stat,
        "p_value": p_value,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = p_arr.size
    if m == 0:
        return []

    out = np.full(m, np.nan, dtype=np.float64)
    valid_idx = np.where(np.isfinite(p_arr))[0]
    if valid_idx.size == 0:
        return [float(v) for v in out]

    valid_p = np.clip(p_arr[valid_idx], 0.0, 1.0)
    k_valid = valid_p.size
    order = np.argsort(valid_p, kind="mergesort")
    adj_sorted = np.empty(k_valid, dtype=np.float64)
    prev = 0.0
    for rank, pos in enumerate(order):
        scaled = min(1.0, float(k_valid - rank) * float(valid_p[pos]))
        prev = max(prev, scaled)
        adj_sorted[rank] = prev

    adj_valid = np.empty(k_valid, dtype=np.float64)
    adj_valid[order] = adj_sorted
    out[valid_idx] = adj_valid
    return [float(v) for v in out]


def paired_wilcoxon_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test."""
    a = _to_1d_float(values_a)
    b = _to_1d_float(values_b)
    if a.size != b.size:
        raise ValueError("values_a and values_b must have identical lengths")
    if a.size == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "median_diff": 0.0,
            "mean_diff": 0.0,
        }

    diff = a - b
    if np.allclose(diff, 0.0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "median_diff": 0.0,
            "mean_diff": 0.0,
        }

    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }
