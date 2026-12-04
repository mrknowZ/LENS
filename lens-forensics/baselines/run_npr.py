"""NPR (CVPR 2024) baseline: 2x2 Neighboring Pixel Relationships with global average pooling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from baselines import stratify_baseline_results
from data_pipeline.datasets import (
    SampleRecord,
    build_local_camera_benchmark,
    load_autosplice,
    load_cocoglide,
    load_controlled_edits,
    split_by_source_image_id,
)


def compute_npr_residual_map(image: np.ndarray) -> np.ndarray:
    """Compute full-resolution 2x2 Neighboring Pixel Relationship residual map (H, W, 3) float32."""
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape[:2]
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    sub = arr[:h_even, :w_even]
    anchors = sub[0::2, 0::2]
    upsampled = np.repeat(np.repeat(anchors, 2, axis=0), 2, axis=1)
    residual = np.zeros_like(arr, dtype=np.float32)
    residual[:h_even, :w_even] = sub - upsampled
    return np.ascontiguousarray(residual, dtype=np.float32)


def extract_global_npr_features(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute global-average-pooled 2x2 NPR feature vector and spatial residual energy map."""
    arr = np.asarray(image, dtype=np.float32)
    npr = compute_npr_residual_map(arr)
    abs_npr = np.abs(npr)
    sq_npr = npr * npr

    # Global Average Pooling over 2x2 sublattice offsets (0,0), (0,1), (1,0), (1,1).
    h_even = arr.shape[0] - (arr.shape[0] % 2)
    w_even = arr.shape[1] - (arr.shape[1] % 2)
    sub = abs_npr[:h_even, :w_even]
    p01 = sub[0::2, 1::2]
    p10 = sub[1::2, 0::2]
    p11 = sub[1::2, 1::2]

    dh = np.abs(arr[:, 1:, :] - arr[:, :-1, :])
    dv = np.abs(arr[1:, :, :] - arr[:-1, :, :])

    feat_parts: List[float] = []
    # Per-channel global mean & std of 2x2 NPR residuals
    for c in range(3):
        feat_parts.append(float(np.mean(abs_npr[:, :, c])))
        feat_parts.append(float(np.std(npr[:, :, c])))
        feat_parts.append(float(np.mean(p01[:, :, c])))
        feat_parts.append(float(np.mean(p10[:, :, c])))
        feat_parts.append(float(np.mean(p11[:, :, c])))
        feat_parts.append(float(np.mean(dh[:, :, c])))
        feat_parts.append(float(np.mean(dv[:, :, c])))

    # Cross-sublattice checkerboard ratio (diag (1,1) vs orthogonal neighbors)
    mean_p11 = float(np.mean(p11)) + 1e-6
    mean_ortho = 0.5 * (float(np.mean(p01)) + float(np.mean(p10))) + 1e-6
    feat_parts.append(float(np.log(mean_p11 / mean_ortho)))
    feat_parts.append(float(np.log((float(np.mean(dh)) + 1e-6) / (float(np.mean(dv)) + 1e-6))))

    spatial_energy = np.mean(sq_npr, axis=-1)
    return np.asarray(feat_parts, dtype=np.float32), np.ascontiguousarray(spatial_energy, dtype=np.float32)


def _spatial_energy_to_prob_mask(energy_map: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """Smooth 2x2 NPR residual energy and convert to relative anomaly map [0, 1]."""
    k = max(3, int(patch_size) | 1)
    smoothed = cv2.boxFilter(energy_map.astype(np.float32), ddepth=-1, ksize=(k, k))
    med = float(np.median(smoothed))
    mad = float(np.median(np.abs(smoothed - med))) * 1.4826
    z = (smoothed - med) / max(mad, 1e-4)
    prob = 1.0 / (1.0 + np.exp(-np.clip(z - 1.5, -20.0, 20.0)))
    return np.ascontiguousarray(prob, dtype=np.float32)


class NPRBaseline:
    """NPR (CVPR 2024) 2x2 Neighboring Pixel Relationships global-average-pooled baseline."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        allow_model_load: bool = False,
        C: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.allow_model_load = bool(allow_model_load)
        self.C = float(C)
        self.seed = int(seed)
        self.device = device

        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=1000,
            random_state=self.seed,
        )
        self.is_fitted = False
        self._torch_model: Any = None
        self._resolved_device: Optional[str] = None

    def _load_pretrained_resnet_if_requested(self) -> bool:
        if self.weights_path is None:
            return False
        if not self.allow_model_load:
            raise RuntimeError(
                "Pretrained NPR ResNet weights path provided but allow_model_load=False."
            )
        if not self.weights_path.exists():
            raise FileNotFoundError(f"NPR checkpoint not found: {self.weights_path}")
        try:
            import torch
            import torchvision.models as tv_models
        except ImportError as exc:
            raise ImportError(
                "PyTorch and torchvision are required to run pretrained ResNet NPR checkpoints."
            ) from exc

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._resolved_device = dev
        ckpt = torch.load(self.weights_path, map_location=dev)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

        model = tv_models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=False)
        model = model.to(dev).eval()
        self._torch_model = model
        return True

    def _score_with_torch_resnet(self, records: Sequence[SampleRecord]) -> np.ndarray:
        import torch

        mean = torch.tensor([0.485, 0.456, 0.406], device=self._resolved_device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self._resolved_device).view(1, 3, 1, 1)
        scores: List[float] = []
        with torch.no_grad():
            for rec in records:
                rgb = rec.load_image()
                npr = compute_npr_residual_map(rgb) / 255.0
                tensor = torch.from_numpy(npr.transpose(2, 0, 1)).unsqueeze(0).to(self._resolved_device)
                tensor = (tensor - mean) / std
                logits = self._torch_model(tensor)
                prob = float(torch.sigmoid(logits).squeeze().item())
                scores.append(prob)
        return np.asarray(scores, dtype=np.float32)

    def fit(self, records: Sequence[SampleRecord]) -> "NPRBaseline":
        """Fit linear head on globally average-pooled 2x2 NPR descriptors from train split."""
        feats = [extract_global_npr_features(r.load_image())[0] for r in records]
        X = np.vstack(feats).astype(np.float32)
        y = np.array([int(r.label) for r in records], dtype=np.int64)
        if np.unique(y).size < 2:
            raise ValueError("NPRBaseline.fit requires both authentic (0) and AI-edited (1) samples")
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def evaluate(
        self,
        records: Sequence[SampleRecord],
        train_records: Optional[Sequence[SampleRecord]] = None,
        cache_path: Optional[Union[str, Path]] = None,
        return_masks: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate global-average-pooled 2x2 NPR baseline across the 6 mask-area bins."""
        if not records:
            return {
                "available": False,
                "method": "npr",
                "backend": None,
                "reason": "No records provided.",
                "scores": None,
                "pred_masks": None,
                "stratified": None,
            }

        # 1. Precomputed .npz archive if provided.
        if cache_path is not None and Path(cache_path).exists():
            with np.load(cache_path, allow_pickle=False) as archive:
                sids = [r.sample_id for r in records]
                cached_ids = (
                    [str(x) for x in archive["sample_ids"].tolist()] if "sample_ids" in archive else None
                )
                order = list(range(len(records)))
                if cached_ids is not None:
                    idx_map = {sid: i for i, sid in enumerate(cached_ids)}
                    order = [idx_map[sid] for sid in sids]
                scores = np.asarray(archive["scores"], dtype=np.float32)[order]
                pred_masks = (
                    [np.asarray(archive["pred_masks"][i], dtype=np.float32) for i in order]
                    if (return_masks and "pred_masks" in archive)
                    else None
                )
                stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks)
                return {
                    "available": True,
                    "method": "npr",
                    "backend": "cached_npr_npz",
                    "scores": scores,
                    "pred_masks": pred_masks,
                    "stratified": stratified,
                }

        # 2. Pretrained ResNet NPR weights if provided.
        if self.weights_path is not None:
            if not self.allow_model_load:
                return {
                    "available": False,
                    "method": "npr",
                    "backend": None,
                    "reason": "Pretrained NPR weights provided but allow_model_load=False.",
                    "scores": None,
                    "pred_masks": None,
                    "stratified": None,
                }
            self._load_pretrained_resnet_if_requested()
            scores = self._score_with_torch_resnet(records)
            pred_masks = (
                [_spatial_energy_to_prob_mask(extract_global_npr_features(r.load_image())[1]) for r in records]
                if return_masks
                else None
            )
            stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks)
            return {
                "available": True,
                "method": "npr",
                "backend": "pretrained_resnet_npr",
                "scores": scores,
                "pred_masks": pred_masks,
                "stratified": stratified,
            }

        # 3. CPU global-average-pooled 2x2 NPR feature baseline.
        if not self.is_fitted and train_records is not None:
            self.fit(train_records)

        feats_list: List[np.ndarray] = []
        masks_list: List[np.ndarray] = []
        for rec in records:
            vec, energy = extract_global_npr_features(rec.load_image())
            feats_list.append(vec)
            if return_masks:
                masks_list.append(_spatial_energy_to_prob_mask(energy))

        X = np.vstack(feats_list).astype(np.float32)
        if self.is_fitted:
            X_scaled = self.scaler.transform(X)
            scores = np.asarray(self.clf.predict_proba(X_scaled)[:, 1], dtype=np.float32)
            backend = "cpu_gap_npr_logreg"
        else:
            # Unsupervised global-average-pooled 2x2 residual mean energy (columns 0, 3, 6 are channel |npr| means).
            scores = np.asarray(np.mean(X[:, [0, 3, 6]], axis=1), dtype=np.float32)
            backend = "cpu_gap_npr_unsupervised"

        pred_masks_out = masks_list if return_masks else None
        stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks_out)
        return {
            "available": True,
            "method": "npr",
            "backend": backend,
            "scores": scores,
            "pred_masks": pred_masks_out,
            "stratified": stratified,
        }


def run_npr(
    records: Sequence[SampleRecord],
    train_records: Optional[Sequence[SampleRecord]] = None,
    cache_path: Optional[Union[str, Path]] = None,
    weights_path: Optional[Union[str, Path]] = None,
    allow_model_load: bool = False,
    seed: int = 42,
    device: Optional[str] = None,
    return_masks: bool = True,
) -> Dict[str, Any]:
    """Run NPR (CVPR 2024) global-average-pooled 2x2 baseline across 6 mask-area bins."""
    runner = NPRBaseline(
        weights_path=weights_path,
        allow_model_load=allow_model_load,
        seed=seed,
        device=device,
    )
    return runner.evaluate(
        records,
        train_records=train_records,
        cache_path=cache_path,
        return_masks=return_masks,
    )


def _load_records_from_cli(args: argparse.Namespace) -> List[SampleRecord]:
    if args.dataset_kind == "local_benchmark":
        return build_local_camera_benchmark(n_sources=args.n_sources, seed=args.seed)
    if args.dataset_dir is None:
        raise ValueError("--dataset-dir is required when --dataset-kind is not 'local_benchmark'")
    if args.dataset_kind == "controlled":
        return load_controlled_edits(args.dataset_dir, include_arrays=False)
    if args.dataset_kind == "autosplice":
        return load_autosplice(args.dataset_dir, include_arrays=False)
    return load_cocoglide(args.dataset_dir, include_arrays=False)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NPR (CVPR 2024) baseline evaluation.")
    parser.add_argument(
        "--dataset-kind",
        default="local_benchmark",
        choices=("local_benchmark", "controlled", "autosplice", "cocoglide"),
    )
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--cache-npz", default=None)
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--n-sources", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    all_records = _load_records_from_cli(args)
    splits = split_by_source_image_id(all_records, seed=args.seed)
    result = run_npr(
        records=splits["test"],
        train_records=splits["train"],
        cache_path=args.cache_npz,
        weights_path=args.weights_path,
        allow_model_load=args.run_gpu,
        seed=args.seed,
        device=args.device,
        return_masks=True,
    )
    printable = {
        "available": result["available"],
        "method": result["method"],
        "backend": result.get("backend"),
        "reason": result.get("reason"),
        "stratified": result.get("stratified"),
    }
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(printable, fh, indent=2)
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
