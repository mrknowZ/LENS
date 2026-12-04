"""Baseline forensic detectors and stratified 6-bin evaluation utilities."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from data_pipeline.datasets import SampleRecord, assign_area_bin, load_rgb_image

try:
    from lens import AREA_BIN_LABELS
    from lens.metrics import (
        compute_ap,
        compute_auroc,
        compute_iou,
        compute_pixel_f1,
        compute_tpr_at_fpr,
    )
except ImportError:
    AREA_BIN_LABELS = [
        ("0-1%", 0.00, 0.01),
        ("1-2.5%", 0.01, 0.025),
        ("2.5-5%", 0.025, 0.05),
        ("5-10%", 0.05, 0.10),
        ("10-20%", 0.10, 0.20),
        (">20%", 0.20, 1.01),
    ]

    def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
        yt = np.asarray(y_true, dtype=np.int64).ravel()
        ys = np.asarray(y_score, dtype=np.float64).ravel()
        if yt.size == 0 or np.unique(yt).size < 2:
            return float("nan")
        return float(roc_auc_score(yt, ys))

    def compute_ap(y_true: Sequence[int], y_score: Sequence[float]) -> float:
        yt = np.asarray(y_true, dtype=np.int64).ravel()
        ys = np.asarray(y_score, dtype=np.float64).ravel()
        if yt.size == 0 or np.unique(yt).size < 2:
            return float("nan")
        return float(average_precision_score(yt, ys))

    def compute_tpr_at_fpr(
        y_true: Sequence[int],
        y_score: Sequence[float],
        target_fpr: float = 0.01,
    ) -> float:
        yt = np.asarray(y_true, dtype=np.int64).ravel()
        ys = np.asarray(y_score, dtype=np.float64).ravel()
        if yt.size == 0 or np.unique(yt).size < 2:
            return float("nan")
        fpr, tpr, _ = roc_curve(yt, ys)
        if fpr[0] > 0.0:
            fpr = np.concatenate(([0.0], fpr))
            tpr = np.concatenate(([0.0], tpr))
        return float(np.clip(np.interp(float(target_fpr), fpr, tpr), 0.0, 1.0))

    def compute_pixel_f1(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        pred = np.asarray(pred_mask) > 0
        gt = np.asarray(gt_mask) > 0
        tp = int(np.sum(pred & gt))
        fp = int(np.sum(pred & ~gt))
        fn = int(np.sum(~pred & gt))
        denom = 2 * tp + fp + fn
        return 1.0 if denom == 0 else float(2.0 * tp / denom)

    def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        pred = np.asarray(pred_mask) > 0
        gt = np.asarray(gt_mask) > 0
        inter = int(np.sum(pred & gt))
        union = int(np.sum(pred | gt))
        return 1.0 if union == 0 else float(inter / union)


def _record_field(rec: Union[SampleRecord, Dict[str, Any]], key: str, default: Any = None) -> Any:
    if isinstance(rec, dict):
        return rec.get(key, default)
    return getattr(rec, key, default)


def _record_gt_mask(rec: Union[SampleRecord, Dict[str, Any]], target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if isinstance(rec, SampleRecord):
        try:
            return rec.load_mask(shape=target_hw)
        except Exception:
            return None
    mask = rec.get("mask_array")
    if mask is not None:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = np.max(arr, axis=-1)
        return (arr > 0).astype(np.uint8)
    mp = rec.get("mask_path")
    if mp and Path(mp).exists():
        with Image.open(mp) as img:
            arr = np.asarray(img.convert("L"), dtype=np.uint8)
        return (arr > 127).astype(np.uint8)
    return None


def _binarize_pred_mask(pred: np.ndarray, target_hw: Tuple[int, int], threshold: float) -> np.ndarray:
    arr = np.asarray(pred)
    if arr.ndim == 3:
        arr = np.max(arr, axis=-1)
    if arr.shape[:2] != target_hw:
        import cv2

        interp = cv2.INTER_NEAREST if np.issubdtype(arr.dtype, np.bool_) or arr.max() <= 1 else cv2.INTER_LINEAR
        arr = cv2.resize(arr.astype(np.float32), (target_hw[1], target_hw[0]), interpolation=interp)
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        return (arr >= float(threshold)).astype(np.uint8)
    max_val = float(np.max(arr)) if arr.size else 0.0
    if max_val <= 1.0:
        return (arr > 0).astype(np.uint8)
    return (arr >= float(threshold) * 255.0).astype(np.uint8)


def stratify_baseline_results(
    records: Sequence[Union[SampleRecord, Dict[str, Any]]],
    image_scores: Sequence[float],
    pred_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Stratify image-level AUROC/AP and pixel-level F1/IoU across the 6 mask-area bins."""
    n = len(records)
    scores = np.asarray(image_scores, dtype=np.float64).ravel()
    if scores.shape[0] != n:
        raise ValueError(f"Expected {n} image_scores, got {scores.shape[0]}")
    if pred_masks is not None and len(pred_masks) != n:
        raise ValueError(f"Expected {n} pred_masks, got {len(pred_masks)}")

    labels = np.array([int(_record_field(r, "label", 0)) for r in records], dtype=np.int64)
    area_bins: List[str] = []
    for r, lbl in zip(records, labels):
        ab = _record_field(r, "area_bin", None)
        ratio = float(_record_field(r, "mask_area_ratio", 0.0))
        if not ab or (lbl == 1 and ab == "none"):
            ab = assign_area_bin(ratio, label=int(lbl))
        area_bins.append(str(ab))

    neg_idx = np.where(labels == 0)[0]
    pos_idx = np.where(labels == 1)[0]

    def _compute_pixel_metrics(indices: Sequence[int]) -> Tuple[Optional[float], Optional[float]]:
        if pred_masks is None:
            return None, None
        f1s: List[float] = []
        ious: List[float] = []
        for idx in indices:
            pm = pred_masks[idx]
            if pm is None:
                continue
            pm_arr = np.asarray(pm)
            gt = _record_gt_mask(records[idx], pm_arr.shape[:2])
            if gt is None:
                continue
            pm_bin = _binarize_pred_mask(pm_arr, gt.shape[:2], threshold=threshold)
            f1s.append(compute_pixel_f1(pm_bin, gt))
            ious.append(compute_iou(pm_bin, gt))
        if not f1s:
            return None, None
        return float(np.mean(f1s)), float(np.mean(ious))

    overall_f1, overall_iou = _compute_pixel_metrics(pos_idx.tolist())
    overall = {
        "n_samples": int(n),
        "n_pos": int(pos_idx.size),
        "n_neg": int(neg_idx.size),
        "auroc": compute_auroc(labels, scores),
        "ap": compute_ap(labels, scores),
        "tpr_at_1pct_fpr": compute_tpr_at_fpr(labels, scores, target_fpr=0.01),
        "pixel_f1": overall_f1,
        "pixel_iou": overall_iou,
    }

    bin_names = [b[0] for b in AREA_BIN_LABELS]
    bins_out: Dict[str, Dict[str, Any]] = {}
    for b_name in bin_names:
        b_pos = np.array([i for i in pos_idx if area_bins[i] == b_name], dtype=np.int64)
        if b_pos.size > 0 and neg_idx.size > 0:
            sel = np.concatenate([neg_idx, b_pos])
            y_bin = labels[sel]
            s_bin = scores[sel]
            auroc_val = compute_auroc(y_bin, s_bin)
            ap_val = compute_ap(y_bin, s_bin)
            tpr_val = compute_tpr_at_fpr(y_bin, s_bin, target_fpr=0.01)
        else:
            auroc_val = float("nan")
            ap_val = float("nan")
            tpr_val = float("nan")
        b_f1, b_iou = _compute_pixel_metrics(b_pos.tolist())
        bins_out[b_name] = {
            "n_pos": int(b_pos.size),
            "n_neg": int(neg_idx.size),
            "auroc": auroc_val,
            "ap": ap_val,
            "tpr_at_1pct_fpr": tpr_val,
            "pixel_f1": b_f1,
            "pixel_iou": b_iou,
        }

    return {"overall": overall, "bins": bins_out}


class FrozenCLIPProbe:
    """Global frozen CLIP vision tower + L2-regularized logistic regression probe (UnivFD-style baseline)."""

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        C: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
        allow_model_load: bool = False,
    ) -> None:
        self.model_name = str(model_name)
        self.pretrained = str(pretrained)
        self.C = float(C)
        self.seed = int(seed)
        self.device = device
        self.allow_model_load = bool(allow_model_load)

        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=1000,
            random_state=self.seed,
        )
        self.is_fitted = False
        self._clip_backend: Optional[str] = None
        self._model: Any = None
        self._preprocess: Any = None
        self._resolved_device: Optional[str] = None

    def _ensure_clip_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.allow_model_load:
            raise RuntimeError(
                "FrozenCLIPProbe model loading is disabled (allow_model_load=False). "
                "Provide precomputed `.npz` CLIP embeddings or pass allow_model_load=True on a GPU environment."
            )
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for live CLIP embedding extraction. "
                "Supply cached `.npz` embeddings or install torch + open-clip-torch / transformers."
            ) from exc

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._resolved_device = dev

        # Prefer open_clip; fallback to Hugging Face transformers CLIPVisionModel.
        try:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained
            )
            model = model.to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._model = model
            self._preprocess = preprocess
            self._clip_backend = "open_clip"
            return
        except ImportError:
            pass

        try:
            from transformers import CLIPImageProcessor, CLIPVisionModel

            hf_id = (
                "openai/clip-vit-large-patch14"
                if "L-14" in self.model_name
                else "openai/clip-vit-base-patch32"
            )
            processor = CLIPImageProcessor.from_pretrained(hf_id)
            model = CLIPVisionModel.from_pretrained(hf_id).to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._model = model
            self._preprocess = processor
            self._clip_backend = "transformers"
        except ImportError as exc:
            raise ImportError(
                "Either 'open_clip' (open-clip-torch) or 'transformers' is required for live CLIP extraction."
            ) from exc

    @staticmethod
    def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings (N, D), got shape {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def extract_embeddings(
        self,
        records_or_images: Sequence[Union[SampleRecord, np.ndarray, str, Path, Image.Image]],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Extract L2-normalized frozen CLIP vision embeddings (N, D)."""
        self._ensure_clip_loaded()
        import torch

        pil_images: List[Image.Image] = []
        for item in records_or_images:
            if isinstance(item, SampleRecord):
                pil_images.append(Image.fromarray(item.load_image()))
            elif isinstance(item, Image.Image):
                pil_images.append(item.convert("RGB"))
            else:
                pil_images.append(Image.fromarray(load_rgb_image(item)))

        if not pil_images:
            return np.zeros((0, 0), dtype=np.float32)

        feats_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(pil_images), max(1, int(batch_size))):
                batch_imgs = pil_images[start : start + int(batch_size)]
                if self._clip_backend == "open_clip":
                    tensors = torch.stack([self._preprocess(im) for im in batch_imgs]).to(
                        self._resolved_device
                    )
                    emb = self._model.encode_image(tensors)
                else:
                    inputs = self._preprocess(images=batch_imgs, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(self._resolved_device)
                    outputs = self._model(pixel_values=pixel_values)
                    emb = outputs.pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                feats_list.append(emb.detach().cpu().numpy().astype(np.float32))

        return np.ascontiguousarray(np.vstack(feats_list), dtype=np.float32)

    @staticmethod
    def save_embeddings_npz(
        npz_path: Union[str, Path],
        embeddings: np.ndarray,
        sample_ids: Optional[Sequence[str]] = None,
        labels: Optional[Sequence[int]] = None,
    ) -> Path:
        """Save CLIP embeddings to a compressed .npz archive."""
        out = Path(npz_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"embeddings": np.asarray(embeddings, dtype=np.float32)}
        if sample_ids is not None:
            payload["sample_ids"] = np.asarray(list(sample_ids), dtype=str)
        if labels is not None:
            payload["labels"] = np.asarray(list(labels), dtype=np.int64)
        np.savez_compressed(out, **payload)
        return out

    @staticmethod
    def load_embeddings_npz(
        npz_path: Union[str, Path],
        sample_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, Optional[List[str]], Optional[np.ndarray]]:
        """Load cached CLIP embeddings from .npz, optionally aligning by sample_ids."""
        path = Path(npz_path)
        if not path.exists():
            raise FileNotFoundError(f"CLIP embedding cache not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            key = "embeddings" if "embeddings" in archive else "features"
            if key not in archive:
                raise KeyError(f"Expected 'embeddings' or 'features' in {path}, found {list(archive.keys())}")
            emb = np.asarray(archive[key], dtype=np.float32)
            cached_ids = [str(x) for x in archive["sample_ids"].tolist()] if "sample_ids" in archive else None
            cached_labels = np.asarray(archive["labels"], dtype=np.int64) if "labels" in archive else None

        if sample_ids is not None and cached_ids is not None:
            index_map = {sid: i for i, sid in enumerate(cached_ids)}
            order = []
            for sid in sample_ids:
                if sid not in index_map:
                    raise KeyError(f"sample_id '{sid}' not found in CLIP cache {path}")
                order.append(index_map[sid])
            emb = emb[order]
            cached_ids = [cached_ids[i] for i in order]
            if cached_labels is not None:
                cached_labels = cached_labels[order]

        return emb, cached_ids, cached_labels

    def fit(self, embeddings: np.ndarray, labels: Sequence[int]) -> "FrozenCLIPProbe":
        """Fit L2-regularized logistic regression probe on L2-normalized CLIP embeddings."""
        X = self._l2_normalize(embeddings)
        y = np.asarray(labels, dtype=np.int64).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched samples: embeddings={X.shape[0]}, labels={y.shape[0]}")
        if np.unique(y).size < 2:
            raise ValueError("FrozenCLIPProbe.fit requires at least 2 classes in training labels")
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict probability of AI-edited/synthetic class (label=1)."""
        if not self.is_fitted:
            raise RuntimeError("FrozenCLIPProbe must be fitted before calling predict_proba()")
        X = self._l2_normalize(embeddings)
        X_scaled = self.scaler.transform(X)
        return np.asarray(self.clf.predict_proba(X_scaled)[:, 1], dtype=np.float32)

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(
                {
                    "model_name": self.model_name,
                    "pretrained": self.pretrained,
                    "C": self.C,
                    "seed": self.seed,
                    "scaler": self.scaler,
                    "clf": self.clf,
                    "is_fitted": self.is_fitted,
                },
                fh,
            )
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FrozenCLIPProbe":
        with Path(path).open("rb") as fh:
            payload = pickle.load(fh)
        obj = cls(
            model_name=payload["model_name"],
            pretrained=payload["pretrained"],
            C=payload["C"],
            seed=payload["seed"],
        )
        obj.scaler = payload["scaler"]
        obj.clf = payload["clf"]
        obj.is_fitted = bool(payload["is_fitted"])
        return obj

    def evaluate(
        self,
        records: Sequence[SampleRecord],
        train_records: Optional[Sequence[SampleRecord]] = None,
        cache_path: Optional[Union[str, Path]] = None,
        embeddings: Optional[np.ndarray] = None,
        train_embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run stratified 6-bin evaluation from cached/live CLIP embeddings without fabricating scores."""
        test_sids = [r.sample_id for r in records]
        eval_emb = embeddings
        if eval_emb is None and cache_path is not None and Path(cache_path).exists():
            try:
                eval_emb, _, _ = self.load_embeddings_npz(cache_path, sample_ids=test_sids)
            except (KeyError, FileNotFoundError):
                # Cache exists but does not cover these sample_ids (e.g. local
                # benchmark samples vs an OpenSDID cache). Degrade gracefully:
                # fall through to the unavailable / live-extraction branches.
                eval_emb = None
        if eval_emb is None:
            if not self.allow_model_load:
                return {
                    "available": False,
                    "method": "clip_probe",
                    "reason": "No cached CLIP .npz embeddings provided and allow_model_load=False.",
                    "scores": None,
                    "stratified": None,
                }
            try:
                eval_emb = self.extract_embeddings(records)
            except Exception as exc:
                return {
                    "available": False,
                    "method": "clip_probe",
                    "reason": f"CLIP live extraction unavailable: {exc}",
                    "scores": None,
                    "stratified": None,
                }

        if not self.is_fitted:
            tr_emb = train_embeddings
            if tr_emb is None and train_records is not None:
                tr_sids = [r.sample_id for r in train_records]
                if cache_path is not None and Path(cache_path).exists():
                    try:
                        tr_emb, _, _ = self.load_embeddings_npz(cache_path, sample_ids=tr_sids)
                    except (KeyError, FileNotFoundError):
                        tr_emb = None
                if tr_emb is None and self.allow_model_load:
                    tr_emb = self.extract_embeddings(train_records)
            if tr_emb is not None and train_records is not None:
                self.fit(tr_emb, [r.label for r in train_records])
            else:
                return {
                    "available": False,
                    "method": "clip_probe",
                    "reason": "FrozenCLIPProbe is unfitted; call fit() or pass train_records/train_embeddings.",
                    "scores": None,
                    "stratified": None,
                }

        scores = self.predict_proba(eval_emb)
        stratified = stratify_baseline_results(records, scores, pred_masks=None)
        return {
            "available": True,
            "method": "clip_probe",
            "backend": self._clip_backend or "cached_npz",
            "scores": scores,
            "stratified": stratified,
        }


__all__ = [
    "FrozenCLIPProbe",
    "stratify_baseline_results",
]
