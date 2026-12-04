"""AEROBLADE (CVPR 2024) baseline: frozen SD1.5/SD2.1 VAE reconstruction LPIPS scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from baselines import stratify_baseline_results
from data_pipeline.datasets import (
    SampleRecord,
    build_local_camera_benchmark,
    load_autosplice,
    load_cocoglide,
    load_controlled_edits,
)

DEFAULT_VAE_MODELS: Tuple[str, str] = (
    "stabilityai/sd-vae-ft-mse",
    "sd2-community/stable-diffusion-2-1-base",
)


def _load_standalone_aeroblade_npz(
    npz_path: Union[str, Path],
    sample_ids: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Load standalone AEROBLADE .npz cache (scores/error_maps) if not a C4 feature archive."""
    path = Path(npz_path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.keys())
        if "features" in keys and "feature_names" in keys:
            return None  # Let lens.stage1_c4_vae handle C4 archives.
        if "scores" not in keys and "error_maps" not in keys and "lpips_maps" not in keys:
            return None

        cached_ids = (
            [str(x) for x in archive["sample_ids"].tolist()] if "sample_ids" in keys else None
        )
        order = list(range(len(sample_ids)))
        if cached_ids is not None:
            idx_map = {sid: i for i, sid in enumerate(cached_ids)}
            order = []
            for sid in sample_ids:
                if sid not in idx_map:
                    return None
                order.append(idx_map[sid])

        scores = np.asarray(archive["scores"], dtype=np.float32)[order] if "scores" in keys else None
        map_key = "error_maps" if "error_maps" in keys else ("lpips_maps" if "lpips_maps" in keys else None)
        maps = np.asarray(archive[map_key], dtype=np.float32)[order] if map_key is not None else None
        return {"scores": scores, "maps": maps}


def _extract_c4_min_lpips_map(c4_res: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Extract 2D patch grid of min_vae_lpips from a C4 feature result."""
    feats = np.asarray(c4_res["features"], dtype=np.float32)
    names = list(c4_res["feature_names"])
    grid_shape = tuple(int(x) for x in c4_res["grid_shape"])
    if "min_vae_lpips" in names:
        col_idx = names.index("min_vae_lpips")
        grid = feats[:, col_idx].reshape(grid_shape)
    else:
        lpips_cols = [i for i, n in enumerate(names) if "lpips_mean" in n]
        if not lpips_cols:
            lpips_cols = [0]
        grid = np.min(feats[:, lpips_cols], axis=1).reshape(grid_shape)
    return np.ascontiguousarray(grid, dtype=np.float32), grid_shape


def _pool_error_map(
    min_lpips_grid: np.ndarray,
    pooling: str = "mean",
    topk_alpha: float = 0.05,
) -> float:
    """Compute image-level AEROBLADE score (higher = lower reconstruction error = more synthetic)."""
    neg_err = -np.asarray(min_lpips_grid, dtype=np.float64).ravel()
    if neg_err.size == 0:
        return 0.0
    mode = pooling.lower()
    if mode == "mean":
        return float(np.mean(neg_err))
    if mode == "max":
        return float(np.max(neg_err))
    if mode == "topk":
        k = max(1, int(np.ceil(float(topk_alpha) * neg_err.size)))
        top_vals = np.partition(neg_err, -k)[-k:]
        return float(np.mean(top_vals))
    raise ValueError(f"Unsupported pooling={pooling!r}; choose 'mean', 'max', or 'topk'")


def _upsample_anomaly_mask(
    min_lpips_grid: np.ndarray,
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Convert patch-level -LPIPS error grid into an upsampled [0, 1] spatial anomaly map."""
    neg_err = -np.asarray(min_lpips_grid, dtype=np.float32)
    med = float(np.median(neg_err))
    mad = float(np.median(np.abs(neg_err - med))) * 1.4826
    z = (neg_err - med) / max(mad, 1e-4)
    prob_grid = 1.0 / (1.0 + np.exp(-np.clip(z - 1.5, -20.0, 20.0)))
    upsampled = cv2.resize(
        prob_grid.astype(np.float32),
        (int(target_hw[1]), int(target_hw[0])),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.ascontiguousarray(np.clip(upsampled, 0.0, 1.0), dtype=np.float32)


class AEROBLADEBaseline:
    """AEROBLADE (CVPR 2024) frozen multi-VAE LPIPS reconstruction distance baseline."""

    def __init__(
        self,
        vae_models: Sequence[str] = DEFAULT_VAE_MODELS,
        patch_size: int = 8,
        pooling: str = "mean",
        topk_alpha: float = 0.05,
        allow_model_load: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.vae_models = tuple(vae_models)
        self.patch_size = int(patch_size)
        self.pooling = str(pooling)
        self.topk_alpha = float(topk_alpha)
        self.allow_model_load = bool(allow_model_load)
        self.device = device
        self._extractor: Any = None

    def _get_or_load_extractor(self) -> Any:
        if self._extractor is not None:
            return self._extractor
        from lens.stage1_c4_vae import VAEFeatureExtractor

        self._extractor = VAEFeatureExtractor(
            vae_models=self.vae_models,
            device=self.device,
        )
        return self._extractor

    def evaluate(
        self,
        records: Sequence[SampleRecord],
        cache_path: Optional[Union[str, Path]] = None,
        return_masks: bool = True,
    ) -> Dict[str, Any]:
        """Score records using cached .npz maps or live GPU SD1.5/SD2.1 VAEs + LPIPS."""
        if not records:
            return {
                "available": False,
                "method": "aeroblade",
                "backend": None,
                "reason": "No records provided.",
                "scores": None,
                "pred_masks": None,
                "stratified": None,
            }

        sample_ids = [r.sample_id for r in records]

        # 1. Standalone precomputed AEROBLADE .npz archive.
        if cache_path is not None:
            standalone = _load_standalone_aeroblade_npz(cache_path, sample_ids)
            if standalone is not None:
                maps = standalone["maps"]
                scores = standalone["scores"]
                pred_masks: Optional[List[Optional[np.ndarray]]] = None
                if scores is None and maps is not None:
                    scores = np.array(
                        [_pool_error_map(m, pooling=self.pooling, topk_alpha=self.topk_alpha) for m in maps],
                        dtype=np.float32,
                    )
                if return_masks and maps is not None:
                    pred_masks = []
                    for rec, m in zip(records, maps):
                        hw = rec.load_image().shape[:2] if (rec.image_array is not None or rec.image_path) else m.shape[:2]
                        pred_masks.append(_upsample_anomaly_mask(m, hw))
                assert scores is not None
                stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks)
                return {
                    "available": True,
                    "method": "aeroblade",
                    "backend": "cached_aeroblade_npz",
                    "pooling": self.pooling,
                    "scores": np.asarray(scores, dtype=np.float32),
                    "pred_masks": pred_masks,
                    "stratified": stratified,
                }

        # 2. C4 VAE .npz cache or live GPU VAE extraction via lens.stage1_c4_vae.
        try:
            from lens.stage1_c4_vae import extract_c4_vae
        except ImportError as exc:
            return {
                "available": False,
                "method": "aeroblade",
                "backend": None,
                "reason": f"Failed to import lens.stage1_c4_vae: {exc}",
                "scores": None,
                "pred_masks": None,
                "stratified": None,
            }

        scores_list: List[float] = []
        masks_list: List[Optional[np.ndarray]] = []
        backend_source: Optional[str] = None
        vae_arg: Any = self.vae_models
        if self.allow_model_load and cache_path is None:
            try:
                vae_arg = self._get_or_load_extractor()
            except Exception as exc:
                return {
                    "available": False,
                    "method": "aeroblade",
                    "backend": None,
                    "reason": f"AEROBLADE GPU VAE initialization failed: {exc}",
                    "scores": None,
                    "pred_masks": None,
                    "stratified": None,
                }

        for rec in records:
            img = rec.load_image() if (rec.image_array is not None or rec.image_path is not None) else None
            c4_res = extract_c4_vae(
                image=img,
                patch_size=self.patch_size,
                vae_models=vae_arg,
                cache_path=cache_path,
                sample_id=rec.sample_id,
                allow_model_load=self.allow_model_load,
                device=self.device,
            )
            if not c4_res.get("available"):
                return {
                    "available": False,
                    "method": "aeroblade",
                    "backend": None,
                    "reason": c4_res.get("reason", "AEROBLADE C4 VAE unavailable"),
                    "scores": None,
                    "pred_masks": None,
                    "stratified": None,
                }
            backend_source = str(c4_res.get("source") or "vae_lpips")
            min_lpips_grid, _ = _extract_c4_min_lpips_map(c4_res)
            scores_list.append(
                _pool_error_map(min_lpips_grid, pooling=self.pooling, topk_alpha=self.topk_alpha)
            )
            if return_masks:
                target_hw = img.shape[:2] if img is not None else (
                    min_lpips_grid.shape[0] * self.patch_size,
                    min_lpips_grid.shape[1] * self.patch_size,
                )
                masks_list.append(_upsample_anomaly_mask(min_lpips_grid, target_hw))

        scores_arr = np.asarray(scores_list, dtype=np.float32)
        pred_masks_out = masks_list if return_masks else None
        stratified = stratify_baseline_results(records, scores_arr, pred_masks=pred_masks_out)
        return {
            "available": True,
            "method": "aeroblade",
            "backend": backend_source or "vae_lpips",
            "pooling": self.pooling,
            "scores": scores_arr,
            "pred_masks": pred_masks_out,
            "stratified": stratified,
        }


def run_aeroblade(
    records: Sequence[SampleRecord],
    cache_path: Optional[Union[str, Path]] = None,
    allow_model_load: bool = False,
    patch_size: int = 8,
    pooling: str = "mean",
    topk_alpha: float = 0.05,
    device: Optional[str] = None,
    return_masks: bool = True,
) -> Dict[str, Any]:
    """Run AEROBLADE baseline evaluation across 6 mask-area bins."""
    runner = AEROBLADEBaseline(
        patch_size=patch_size,
        pooling=pooling,
        topk_alpha=topk_alpha,
        allow_model_load=allow_model_load,
        device=device,
    )
    return runner.evaluate(records, cache_path=cache_path, return_masks=return_masks)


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
    parser = argparse.ArgumentParser(description="Run AEROBLADE (CVPR 2024) baseline evaluation.")
    parser.add_argument(
        "--dataset-kind",
        default="local_benchmark",
        choices=("local_benchmark", "controlled", "autosplice", "cocoglide"),
    )
    parser.add_argument("--dataset-dir", default=None, help="Root dataset directory.")
    parser.add_argument("--cache-npz", default=None, help="Path to precomputed C4/AEROBLADE .npz cache.")
    parser.add_argument("--run-gpu", action="store_true", help="Allow loading SD1.5/SD2.1 VAE + LPIPS on GPU.")
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--pooling", default="mean", choices=("mean", "max", "topk"))
    parser.add_argument("--topk-alpha", type=float, default=0.05)
    parser.add_argument("--n-sources", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    records = _load_records_from_cli(args)
    result = run_aeroblade(
        records=records,
        cache_path=args.cache_npz,
        allow_model_load=args.run_gpu,
        patch_size=args.patch_size,
        pooling=args.pooling,
        topk_alpha=args.topk_alpha,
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
