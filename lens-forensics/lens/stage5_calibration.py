"""Stage 5: Temperature scaling, quality-Mondrian conformal calibration, and 4-class triage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lens.metrics import compute_gini_coefficient, compute_top_p_energy_fraction
from lens.stage3_pooling import TopKPooling

TRIAGE_CLASSES: List[str] = [
    "Unaltered",
    "Fully AI-Generated",
    "AI-Edited",
    "Traditionally Edited",
]


def _scores_to_logits(scores: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(scores, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def extract_sparsity_features(
    score_map: np.ndarray,
    heatmap: Optional[np.ndarray] = None,
    topk_alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute spatial sparsity and summary statistics for Stage 5 forensic triage."""
    scores = np.nan_to_num(
        np.asarray(score_map, dtype=np.float64).ravel(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    if scores.size == 0:
        return {
            "gini": 0.0,
            "top1_energy_fraction": 0.0,
            "top5_energy_fraction": 0.0,
            "mean_score": 0.0,
            "max_score": 0.0,
            "topk_score": 0.0,
            "std_score": 0.0,
        }

    sparsity_src = (
        np.nan_to_num(
            np.asarray(heatmap, dtype=np.float64).ravel(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        if heatmap is not None
        else scores
    )

    k = max(1, int(np.ceil(float(topk_alpha) * scores.size)))
    topk_score = float(np.mean(np.sort(scores)[::-1][:k]))

    return {
        "gini": compute_gini_coefficient(sparsity_src),
        "top1_energy_fraction": compute_top_p_energy_fraction(sparsity_src, p=0.01),
        "top5_energy_fraction": compute_top_p_energy_fraction(sparsity_src, p=0.05),
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "topk_score": topk_score,
        "std_score": float(np.std(scores)),
    }


def _extract_covariate_values(
    covariates: Optional[Any],
    jpeg_qf: Optional[float],
    laplacian_var: Optional[float],
) -> Tuple[float, float]:
    qf = 95.0
    lvar = 100.0
    if covariates is not None:
        if isinstance(covariates, dict):
            if "jpeg_qf" in covariates and covariates["jpeg_qf"] is not None:
                qf = float(covariates["jpeg_qf"])
            if "laplacian_var" in covariates and covariates["laplacian_var"] is not None:
                lvar = float(covariates["laplacian_var"])
        else:
            if hasattr(covariates, "jpeg_qf") and covariates.jpeg_qf is not None:
                qf = float(covariates.jpeg_qf)
            if (
                hasattr(covariates, "laplacian_var")
                and covariates.laplacian_var is not None
            ):
                lvar = float(covariates.laplacian_var)
    if jpeg_qf is not None:
        qf = float(jpeg_qf)
    if laplacian_var is not None:
        lvar = float(laplacian_var)
    return qf, lvar


class Stage5Calibrator:
    """Temperature scaling, quality-Mondrian conformal calibration, abstention, and triage."""

    MIN_STRATUM_SAMPLES: int = 5

    def __init__(
        self,
        conformal_alpha: float = 0.05,
        qf_bins: Sequence[float] = (0, 60, 80, 101),
        min_jpeg_qf: float = 40.0,
        min_laplacian_var: float = 15.0,
        topk_alpha: float = 0.05,
        tau: float = 0.5,
        seed: int = 42,
    ) -> None:
        if not (0.0 < float(conformal_alpha) < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {conformal_alpha}")
        if len(qf_bins) < 2:
            raise ValueError(f"qf_bins must have at least 2 edges, got {qf_bins}")

        self.conformal_alpha: float = float(conformal_alpha)
        self.qf_bins: List[float] = [float(b) for b in qf_bins]
        self._qf_edges: np.ndarray = np.asarray(self.qf_bins[1:-1], dtype=np.float64)
        self.min_jpeg_qf: float = float(min_jpeg_qf)
        self.min_laplacian_var: float = float(min_laplacian_var)
        self.topk_alpha: float = float(topk_alpha)
        self.tau: float = float(tau)
        self.seed: int = int(seed)

        self.temperature_: float = 1.0
        self.bias_: float = 0.0
        self._cal_nonconf_global: Dict[int, np.ndarray] = {
            0: np.empty(0, dtype=np.float64),
            1: np.empty(0, dtype=np.float64),
        }
        self._cal_nonconf_mondrian: Dict[Tuple[int, int], np.ndarray] = {}

        self._triage_scaler: Optional[StandardScaler] = None
        self._triage_model: Optional[LogisticRegression] = None
        self._triage_uses_trad: bool = False
        self._is_fitted: bool = False

    def _get_qf_bin(self, jpeg_qf: float) -> int:
        if self._qf_edges.size == 0:
            return 0
        return int(np.digitize(float(jpeg_qf), self._qf_edges, right=False))

    def _fit_temperature_scaling(self, scores: np.ndarray, labels: np.ndarray) -> None:
        if np.unique(labels).size < 2:
            self.temperature_ = 1.0
            self.bias_ = 0.0
            return

        logits = _scores_to_logits(scores)

        def nll_objective(params: np.ndarray) -> float:
            temp, bias = float(params[0]), float(params[1])
            z = (logits - bias) / temp
            loss = np.mean(np.logaddexp(0.0, z) - labels * z)
            reg = 1e-3 * ((temp - 1.0) ** 2 + bias ** 2)
            return float(loss + reg)

        res = minimize(
            nll_objective,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.2, 10.0), (-5.0, 5.0)],
        )
        self.temperature_ = float(np.clip(res.x[0], 0.2, 10.0))
        self.bias_ = float(np.clip(res.x[1], -5.0, 5.0))

    def calibrate_score(self, score: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Apply fitted temperature scaling ``sigmoid((logit(score) - b) / T)``."""
        arr = np.asarray(score, dtype=np.float64)
        logits = _scores_to_logits(arr)
        probs = expit((logits - self.bias_) / self.temperature_)
        probs = np.clip(probs, 0.0, 1.0)
        if np.ndim(score) == 0:
            return float(probs)
        return probs

    @staticmethod
    def _build_triage_vector(
        calibrated_prob: float,
        sparsity: Dict[str, float],
        trad_score: Optional[float] = None,
        include_trad: bool = False,
    ) -> np.ndarray:
        vec = [
            float(calibrated_prob),
            float(sparsity["mean_score"]),
            float(sparsity["max_score"]),
            float(sparsity["topk_score"]),
            float(sparsity["std_score"]),
            float(sparsity["gini"]),
            float(sparsity["top1_energy_fraction"]),
            float(sparsity["top5_energy_fraction"]),
        ]
        if include_trad:
            vec.append(float(trad_score) if trad_score is not None else 0.0)
        return np.asarray(vec, dtype=np.float64)

    @staticmethod
    def _normalize_triage_label(label: Union[str, int]) -> str:
        if isinstance(label, (int, np.integer)):
            idx = int(label)
            if 0 <= idx < len(TRIAGE_CLASSES):
                return TRIAGE_CLASSES[idx]
            raise ValueError(f"Triage class index out of range: {idx}")
        text = str(label)
        if text not in TRIAGE_CLASSES:
            raise ValueError(f"Unknown triage label {text!r}; expected {TRIAGE_CLASSES}")
        return text

    def fit(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
        jpeg_qfs: Optional[Sequence[float]] = None,
        score_maps: Optional[Sequence[np.ndarray]] = None,
        sparsity_features: Optional[Sequence[Dict[str, float]]] = None,
        triage_labels: Optional[Sequence[Union[str, int]]] = None,
        trad_scores: Optional[Sequence[float]] = None,
    ) -> "Stage5Calibrator":
        """Fit temperature scaling, Mondrian conformal strata, and optional triage model."""
        scores_arr = np.asarray(scores, dtype=np.float64).ravel()
        labels_arr = np.asarray(labels, dtype=np.int64).ravel()
        if scores_arr.size == 0 or scores_arr.size != labels_arr.size:
            raise ValueError("scores and labels must be non-empty and equal length")

        if jpeg_qfs is None:
            qf_arr = np.full(scores_arr.size, 95.0, dtype=np.float64)
        else:
            qf_arr = np.asarray(jpeg_qfs, dtype=np.float64).ravel()
            if qf_arr.size != scores_arr.size:
                raise ValueError("jpeg_qfs length must match scores")

        self._fit_temperature_scaling(scores_arr, labels_arr.astype(np.float64))
        cal_probs = np.asarray(self.calibrate_score(scores_arr), dtype=np.float64)

        self._cal_nonconf_global = {}
        self._cal_nonconf_mondrian = {}
        bin_indices = np.array([self._get_qf_bin(qf) for qf in qf_arr], dtype=np.int64)

        for cls_id in (0, 1):
            cls_mask = labels_arr == cls_id
            nonconf = cal_probs[cls_mask] if cls_id == 0 else (1.0 - cal_probs[cls_mask])
            self._cal_nonconf_global[cls_id] = nonconf.astype(np.float64)
            for b in np.unique(bin_indices):
                stratum_mask = cls_mask & (bin_indices == b)
                if np.any(stratum_mask):
                    s_nc = (
                        cal_probs[stratum_mask]
                        if cls_id == 0
                        else (1.0 - cal_probs[stratum_mask])
                    )
                    self._cal_nonconf_mondrian[(cls_id, int(b))] = s_nc.astype(np.float64)

        # Optional supervised 4-class forensic triage model
        self._triage_scaler = None
        self._triage_model = None
        self._triage_uses_trad = trad_scores is not None

        if triage_labels is not None and (
            score_maps is not None or sparsity_features is not None
        ):
            norm_triage = np.array(
                [self._normalize_triage_label(lbl) for lbl in triage_labels],
                dtype=object,
            )
            if norm_triage.size != scores_arr.size:
                raise ValueError("triage_labels length must match scores")

            triage_rows: List[np.ndarray] = []
            for i in range(scores_arr.size):
                if sparsity_features is not None:
                    sp = sparsity_features[i]
                else:
                    assert score_maps is not None
                    sp = extract_sparsity_features(
                        score_maps[i], topk_alpha=self.topk_alpha
                    )
                t_val = float(trad_scores[i]) if trad_scores is not None else None
                triage_rows.append(
                    self._build_triage_vector(
                        cal_probs[i],
                        sp,
                        trad_score=t_val,
                        include_trad=self._triage_uses_trad,
                    )
                )

            x_triage = np.vstack(triage_rows)
            if np.unique(norm_triage).size >= 2:
                self._triage_scaler = StandardScaler()
                x_scaled = self._triage_scaler.fit_transform(x_triage)
                self._triage_model = LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=self.seed,
                )
                self._triage_model.fit(x_scaled, norm_triage)

        self._is_fitted = True
        return self

    @staticmethod
    def _conformal_p_value(nonconf_val: float, cal_pool: np.ndarray) -> float:
        if cal_pool.size == 0:
            return 1.0
        count_ge = int(np.sum(cal_pool >= nonconf_val))
        return float((1 + count_ge) / (1 + cal_pool.size))

    def _compute_conformal_p_values(
        self, calibrated_prob: float, qf_bin: int, mondrian: bool
    ) -> Tuple[float, float]:
        if not self._is_fitted:
            p0 = float(np.clip(1.0 - calibrated_prob, 1e-4, 1.0))
            p1 = float(np.clip(calibrated_prob, 1e-4, 1.0))
            return p0, p1

        nc_0 = float(calibrated_prob)
        nc_1 = float(1.0 - calibrated_prob)

        if mondrian:
            pool_0 = self._cal_nonconf_mondrian.get((0, qf_bin), np.empty(0))
            if pool_0.size < self.MIN_STRATUM_SAMPLES:
                pool_0 = self._cal_nonconf_global[0]
            pool_1 = self._cal_nonconf_mondrian.get((1, qf_bin), np.empty(0))
            if pool_1.size < self.MIN_STRATUM_SAMPLES:
                pool_1 = self._cal_nonconf_global[1]
        else:
            pool_0 = self._cal_nonconf_global[0]
            pool_1 = self._cal_nonconf_global[1]

        return (
            self._conformal_p_value(nc_0, pool_0),
            self._conformal_p_value(nc_1, pool_1),
        )

    @staticmethod
    def _heuristic_triage(
        calibrated_prob: float,
        sparsity: Dict[str, float],
        trad_score: Optional[float] = None,
    ) -> Tuple[str, Dict[str, float]]:
        p = float(calibrated_prob)
        m = float(sparsity["mean_score"])
        tk = float(sparsity["topk_score"])
        g = float(sparsity["gini"])
        t1 = float(sparsity["top1_energy_fraction"])
        trad = float(trad_score) if trad_score is not None else 0.0

        # Low AI evidence (including authentic-on-authentic copy-paste controls)
        ai_evidence = max(p, 0.85 * tk)
        is_ai_positive = (p >= 0.5) or (tk >= 0.55)

        if not is_ai_positive:
            if trad_score is not None and trad >= 0.5:
                logits = np.array([0.5, -2.0, -1.5, 2.5], dtype=np.float64)
            else:
                margin = max(0.5, 3.0 * (0.5 - ai_evidence))
                logits = np.array([margin, -2.0, -1.5, -1.8 + 1.5 * trad], dtype=np.float64)
        else:
            # Separate widespread generation vs localized AI editing via sparsity
            is_widespread = (m >= 0.40) and (g < 0.35) and (t1 < 0.10)
            if is_widespread:
                logits = np.array([-2.0, 2.5 + 1.5 * m, 0.2, -2.0], dtype=np.float64)
            else:
                logits = np.array([-2.0, 0.2, 2.5 + 1.5 * g, -1.8], dtype=np.float64)

        shifted = logits - np.max(logits)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l)
        prob_dict = {cls_name: float(probs[idx]) for idx, cls_name in enumerate(TRIAGE_CLASSES)}
        best_label = max(prob_dict, key=prob_dict.__getitem__)
        return best_label, prob_dict

    def _predict_triage(
        self,
        calibrated_prob: float,
        sparsity: Dict[str, float],
        trad_score: Optional[float] = None,
    ) -> Tuple[str, Dict[str, float]]:
        if self._triage_model is not None and self._triage_scaler is not None:
            x = self._build_triage_vector(
                calibrated_prob,
                sparsity,
                trad_score=trad_score,
                include_trad=self._triage_uses_trad,
            ).reshape(1, -1)
            x_scaled = self._triage_scaler.transform(x)
            model_probs = self._triage_model.predict_proba(x_scaled)[0]
            prob_dict = {name: 0.0 for name in TRIAGE_CLASSES}
            for cls_name, pr in zip(self._triage_model.classes_, model_probs):
                prob_dict[str(cls_name)] = float(pr)
            total = sum(prob_dict.values())
            if total > 0.0:
                prob_dict = {k: v / total for k, v in prob_dict.items()}
            best_label = max(prob_dict, key=prob_dict.__getitem__)
            return best_label, prob_dict

        return self._heuristic_triage(
            calibrated_prob=calibrated_prob,
            sparsity=sparsity,
            trad_score=trad_score,
        )

    def predict_one(
        self,
        anomaly_score: Optional[Union[float, np.ndarray]] = None,
        score_map: Optional[np.ndarray] = None,
        covariates: Optional[Any] = None,
        jpeg_qf: Optional[float] = None,
        laplacian_var: Optional[float] = None,
        heatmap: Optional[np.ndarray] = None,
        trad_score: Optional[float] = None,
        mondrian: bool = True,
    ) -> Dict[str, Any]:
        """Run Stage 5 calibration, Mondrian conformal abstention, and 4-class triage."""
        if isinstance(anomaly_score, np.ndarray) and score_map is None:
            score_map = anomaly_score
            anomaly_score = None

        if anomaly_score is None:
            if score_map is None:
                raise ValueError("Either anomaly_score or score_map must be provided")
            score_val = TopKPooling(alpha=self.topk_alpha).pool(score_map)
        else:
            score_val = float(anomaly_score)

        if score_map is not None:
            sparsity = extract_sparsity_features(
                score_map, heatmap=heatmap, topk_alpha=self.topk_alpha
            )
        else:
            sparsity = {
                "gini": 0.0,
                "top1_energy_fraction": 0.01,
                "top5_energy_fraction": 0.05,
                "mean_score": score_val,
                "max_score": score_val,
                "topk_score": score_val,
                "std_score": 0.0,
            }

        qf_val, lvar_val = _extract_covariate_values(covariates, jpeg_qf, laplacian_var)
        qf_bin = self._get_qf_bin(qf_val)
        calibrated_prob = float(self.calibrate_score(score_val))

        p_authentic, p_edited = self._compute_conformal_p_values(
            calibrated_prob=calibrated_prob, qf_bin=qf_bin, mondrian=mondrian
        )
        conformal_set = [
            cls_id
            for cls_id, pv in ((0, p_authentic), (1, p_edited))
            if pv > self.conformal_alpha
        ]
        if len(conformal_set) == 0:
            raw_conf = float(max(p_authentic, p_edited))
        else:
            raw_conf = float(1.0 - min(p_authentic, p_edited))

        low_qf = qf_val < self.min_jpeg_qf
        low_blur = lvar_val < self.min_laplacian_var
        if mondrian and (low_qf or low_blur):
            conformal_confidence = float(0.25 * raw_conf)
        else:
            conformal_confidence = raw_conf

        if low_qf and low_blur:
            abstain_flag = True
            abstain_reason: Optional[str] = (
                f"Inconclusive — Degraded Input "
                f"(Low JPEG QF={qf_val:.1f}, Blurred Laplacian Var={lvar_val:.1f})"
            )
        elif low_qf:
            abstain_flag = True
            abstain_reason = (
                f"Inconclusive — Degraded Input (Low JPEG QF={qf_val:.1f})"
            )
        elif low_blur:
            abstain_flag = True
            abstain_reason = (
                f"Inconclusive — Blurred Input (Laplacian Var={lvar_val:.1f})"
            )
        elif len(conformal_set) == 2:
            abstain_flag = True
            abstain_reason = "Inconclusive — Conformal Ambiguity"
        elif len(conformal_set) == 0:
            abstain_flag = True
            abstain_reason = "Inconclusive — Conformal Empty Set"
        else:
            abstain_flag = False
            abstain_reason = None

        triage_label, triage_probs = self._predict_triage(
            calibrated_prob=calibrated_prob,
            sparsity=sparsity,
            trad_score=trad_score,
        )

        conformal_p_value = float(p_edited if calibrated_prob >= 0.5 else p_authentic)

        return {
            "anomaly_score": score_val,
            "calibrated_prob": calibrated_prob,
            "p_authentic": p_authentic,
            "p_edited": p_edited,
            "conformal_p_value": conformal_p_value,
            "conformal_set": conformal_set,
            "conformal_confidence": conformal_confidence,
            "abstain_flag": abstain_flag,
            "abstain_reason": abstain_reason,
            "triage_label": triage_label,
            "triage_probabilities": triage_probs,
            "sparsity": sparsity,
            "qf_bin": qf_bin,
        }

    def predict_batch(
        self,
        anomaly_scores: Sequence[float],
        score_maps: Optional[Sequence[np.ndarray]] = None,
        covariates_list: Optional[Sequence[Any]] = None,
        jpeg_qfs: Optional[Sequence[float]] = None,
        laplacian_vars: Optional[Sequence[float]] = None,
        heatmaps: Optional[Sequence[np.ndarray]] = None,
        trad_scores: Optional[Sequence[float]] = None,
        mondrian: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run ``predict_one`` across a batch of images."""
        n = len(anomaly_scores)
        results: List[Dict[str, Any]] = []
        for i in range(n):
            results.append(
                self.predict_one(
                    anomaly_score=anomaly_scores[i],
                    score_map=score_maps[i] if score_maps is not None else None,
                    covariates=covariates_list[i] if covariates_list is not None else None,
                    jpeg_qf=jpeg_qfs[i] if jpeg_qfs is not None else None,
                    laplacian_var=(
                        laplacian_vars[i] if laplacian_vars is not None else None
                    ),
                    heatmap=heatmaps[i] if heatmaps is not None else None,
                    trad_score=trad_scores[i] if trad_scores is not None else None,
                    mondrian=mondrian,
                )
            )
        return results

    def save(self, path: Union[str, Path]) -> Path:
        """Persist Stage5Calibrator artifact with joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Stage5Calibrator":
        """Load persisted Stage5Calibrator artifact."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected Stage5Calibrator instance in {path}, got {type(obj)}"
            )
        return obj
