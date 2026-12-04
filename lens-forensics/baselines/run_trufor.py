"""TruFor (CVPR 2023) wrapper and Noiseprint-style SRM residual anomaly fallback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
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

# 3 classic 3x3 SRM high-pass residual kernels (2nd-order H, 2nd-order V, and KV filter).
_SRM_KERNELS: Tuple[np.ndarray, ...] = (
    np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32) / 2.0,
    np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32) / 2.0,
    np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0,
)


def compute_noiseprint_srm_anomaly(
    image: np.ndarray,
    patch_size: int = 16,
) -> Tuple[float, np.ndarray]:
    """Compute Noiseprint-style SRM high-pass residual self-consistency anomaly score & map."""
    rgb = np.asarray(image, dtype=np.uint8)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    p = max(4, int(patch_size))
    pad_h = (p - (h % p)) % p
    pad_w = (p - (w % p)) % p
    if pad_h > 0 or pad_w > 0:
        gray_pad = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="reflect" if min(h, w) > 1 else "edge")
    else:
        gray_pad = gray

    hp, wp = gray_pad.shape
    gh, gw = hp // p, wp // p

    patch_stats: List[np.ndarray] = []
    for kernel in _SRM_KERNELS:
        res = cv2.filter2D(gray_pad, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
        patches = res.reshape(gh, p, gw, p).transpose(0, 2, 1, 3).reshape(gh * gw, p, p)
        var = np.var(patches, axis=(1, 2))
        log_var = np.log1p(np.maximum(var, 0.0))

        # Horizontal lag-1 residual autocorrelation per patch
        p_l = patches[:, :, :-1]
        p_r = patches[:, :, 1:]
        num = np.mean(p_l * p_r, axis=(1, 2))
        den = np.sqrt(np.mean(p_l * p_l, axis=(1, 2)) * np.mean(p_r * p_r, axis=(1, 2))) + 1e-6
        lag1 = num / den

        patch_stats.append(log_var)
        patch_stats.append(lag1)

    feat_mat = np.stack(patch_stats, axis=1)  # (gh*gw, 6)
    med = np.median(feat_mat, axis=0, keepdims=True)
    mad = np.median(np.abs(feat_mat - med), axis=0, keepdims=True) * 1.4826
    z_mat = (feat_mat - med) / np.maximum(mad, 1e-3)
    patch_dist = np.sqrt(np.mean(z_mat * z_mat, axis=1))

    # Map local noiseprint divergence to [0, 1] probability map and upsample cleanly.
    prob_grid = 1.0 / (1.0 + np.exp(-np.clip(patch_dist - 2.2, -20.0, 20.0)))
    grid_2d = prob_grid.reshape(gh, gw).astype(np.float32)
    full_map = cv2.resize(grid_2d, (wp, hp), interpolation=cv2.INTER_LINEAR)[:h, :w]
    full_map = np.ascontiguousarray(np.clip(full_map, 0.0, 1.0), dtype=np.float32)

    # TruFor-style spatial integrity summary: top-5% localized anomaly contrast.
    sorted_vals = np.sort(prob_grid)
    k = max(1, int(np.ceil(0.05 * sorted_vals.size)))
    image_score = float(np.mean(sorted_vals[-k:]))
    return image_score, full_map


class TruForBaseline:
    """TruFor (CVPR 2023) baseline supporting official weights, cached .npz, and SRM fallback."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        trufor_repo_dir: Optional[Union[str, Path]] = None,
        allow_model_load: bool = False,
        patch_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.trufor_repo_dir = Path(trufor_repo_dir) if trufor_repo_dir is not None else None
        self.allow_model_load = bool(allow_model_load)
        self.patch_size = int(patch_size)
        self.device = device
        self._official_model: Any = None
        self._resolved_device: Optional[str] = None

    def _try_load_official_trufor(self) -> Tuple[bool, Optional[str]]:
        """Load official TruFor PyTorch checkpoint if repo + weights + torch are present."""
        if self.weights_path is None:
            return False, None
        if not self.allow_model_load:
            return False, "Official TruFor weights path supplied, but allow_model_load=False."
        if not self.weights_path.exists():
            return False, f"Official TruFor checkpoint not found: {self.weights_path}"

        try:
            import torch
        except ImportError as exc:
            return False, f"PyTorch unavailable for official TruFor checkpoint: {exc}"

        if self.trufor_repo_dir is not None and self.trufor_repo_dir.is_dir():
            repo_str = str(self.trufor_repo_dir)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        # Official GRIP-UNINA TruFor repository exposes `models.cmnext` / `config`.
        try:
            from models.cmnext import CMNeXt  # type: ignore
            from config import _C as trufor_cfg  # type: ignore
        except ImportError as exc:
            return False, (
                f"Official TruFor model definition not importable ({exc}). "
                "Pass --trufor-repo-dir pointing to GRIP-UNINA/TruFor or supply --cache-npz."
            )

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._resolved_device = dev
        ckpt = torch.load(self.weights_path, map_location=dev)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model = CMNeXt(trufor_cfg)
        model.load_state_dict(state, strict=False)
        self._official_model = model.to(dev).eval()
        return True, None

    def _run_official_trufor(
        self,
        records: Sequence[SampleRecord],
        return_masks: bool,
    ) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
        import torch

        scores: List[float] = []
        masks: List[np.ndarray] = []
        with torch.no_grad():
            for rec in records:
                rgb = rec.load_image()
                ten = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                ten = ten.to(self._resolved_device)
                out = self._official_model(ten)
                if isinstance(out, (tuple, list)):
                    pred_map = torch.sigmoid(out[0]).squeeze().detach().cpu().numpy().astype(np.float32)
                    det = float(torch.sigmoid(out[2]).squeeze().item()) if len(out) > 2 else float(np.max(pred_map))
                else:
                    pred_map = torch.sigmoid(out).squeeze().detach().cpu().numpy().astype(np.float32)
                    det = float(np.max(pred_map))
                scores.append(det)
                if return_masks:
                    masks.append(np.ascontiguousarray(pred_map, dtype=np.float32))
        return np.asarray(scores, dtype=np.float32), (masks if return_masks else None)

    def evaluate(
        self,
        records: Sequence[SampleRecord],
        cache_path: Optional[Union[str, Path]] = None,
        return_masks: bool = True,
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Run TruFor official weights, .npz cached TruFor maps, or Noiseprint-style SRM fallback."""
        if not records:
            return {
                "available": False,
                "method": "trufor",
                "backend": None,
                "reason": "No records provided.",
                "scores": None,
                "pred_masks": None,
                "stratified": None,
            }

        # 1. Precomputed official TruFor .npz cache.
        if cache_path is not None and Path(cache_path).exists():
            with np.load(cache_path, allow_pickle=False) as archive:
                keys = set(archive.keys())
                sids = [r.sample_id for r in records]
                cached_ids = (
                    [str(x) for x in archive["sample_ids"].tolist()] if "sample_ids" in keys else None
                )
                order = list(range(len(records)))
                if cached_ids is not None:
                    idx_map = {sid: i for i, sid in enumerate(cached_ids)}
                    order = [idx_map[sid] for sid in sids]

                score_key = "scores" if "scores" in keys else ("integrity_scores" if "integrity_scores" in keys else None)
                map_key = "anomaly_maps" if "anomaly_maps" in keys else ("pred_masks" if "pred_masks" in keys else None)
                if score_key is None and map_key is None:
                    return {
                        "available": False,
                        "method": "trufor",
                        "backend": None,
                        "reason": f"TruFor .npz cache missing scores/anomaly_maps keys: {sorted(keys)}",
                        "scores": None,
                        "pred_masks": None,
                        "stratified": None,
                    }

                maps = [np.asarray(archive[map_key][i], dtype=np.float32) for i in order] if map_key else None
                if score_key is not None:
                    scores = np.asarray(archive[score_key], dtype=np.float32)[order]
                else:
                    assert maps is not None
                    scores = np.array([float(np.percentile(m, 95)) for m in maps], dtype=np.float32)

                pred_masks_out = maps if return_masks else None
                stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks_out)
                return {
                    "available": True,
                    "method": "trufor",
                    "backend": "trufor_cached_npz",
                    "is_official_trufor": True,
                    "scores": scores,
                    "pred_masks": pred_masks_out,
                    "stratified": stratified,
                }

        # 2. Official TruFor PyTorch checkpoint when weights + repo available.
        if self.weights_path is not None:
            loaded, fail_reason = self._try_load_official_trufor()
            if loaded:
                scores, pred_masks_out = self._run_official_trufor(records, return_masks=return_masks)
                stratified = stratify_baseline_results(records, scores, pred_masks=pred_masks_out)
                return {
                    "available": True,
                    "method": "trufor",
                    "backend": "trufor_official_weights",
                    "is_official_trufor": True,
                    "scores": scores,
                    "pred_masks": pred_masks_out,
                    "stratified": stratified,
                }
            if not allow_fallback:
                return {
                    "available": False,
                    "method": "trufor",
                    "backend": None,
                    "reason": fail_reason,
                    "scores": None,
                    "pred_masks": None,
                    "stratified": None,
                }

        if not allow_fallback:
            return {
                "available": False,
                "method": "trufor",
                "backend": None,
                "reason": "No TruFor .npz cache or official checkpoint provided and allow_fallback=False.",
                "scores": None,
                "pred_masks": None,
                "stratified": None,
            }

        # 3. CPU Noiseprint-style SRM high-pass residual anomaly map fallback wrapper.
        scores_list: List[float] = []
        masks_list: List[np.ndarray] = []
        for rec in records:
            img = rec.load_image()
            s, amap = compute_noiseprint_srm_anomaly(img, patch_size=self.patch_size)
            scores_list.append(s)
            if return_masks:
                masks_list.append(amap)

        scores_arr = np.asarray(scores_list, dtype=np.float32)
        pred_masks_out = masks_list if return_masks else None
        stratified = stratify_baseline_results(records, scores_arr, pred_masks=pred_masks_out)
        return {
            "available": True,
            "method": "trufor",
            "backend": "noiseprint_srm_fallback",
            "is_official_trufor": False,
            "note": (
                "Using CPU Noiseprint-style SRM high-pass residual anomaly fallback; "
                "provide --weights-path or --cache-npz for official TruFor weights."
            ),
            "scores": scores_arr,
            "pred_masks": pred_masks_out,
            "stratified": stratified,
        }


def run_trufor(
    records: Sequence[SampleRecord],
    cache_path: Optional[Union[str, Path]] = None,
    weights_path: Optional[Union[str, Path]] = None,
    trufor_repo_dir: Optional[Union[str, Path]] = None,
    allow_model_load: bool = False,
    allow_fallback: bool = True,
    patch_size: int = 16,
    device: Optional[str] = None,
    return_masks: bool = True,
) -> Dict[str, Any]:
    """Run TruFor baseline (official weights / .npz cache / Noiseprint-style SRM fallback)."""
    runner = TruForBaseline(
        weights_path=weights_path,
        trufor_repo_dir=trufor_repo_dir,
        allow_model_load=allow_model_load,
        patch_size=patch_size,
        device=device,
    )
    return runner.evaluate(
        records,
        cache_path=cache_path,
        return_masks=return_masks,
        allow_fallback=allow_fallback,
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
    parser = argparse.ArgumentParser(description="Run TruFor (CVPR 2023) baseline evaluation.")
    parser.add_argument(
        "--dataset-kind",
        default="local_benchmark",
        choices=("local_benchmark", "controlled", "autosplice", "cocoglide"),
    )
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--cache-npz", default=None, help="Path to cached official TruFor .npz maps.")
    parser.add_argument("--weights-path", default=None, help="Path to official TruFor checkpoint.")
    parser.add_argument("--trufor-repo-dir", default=None, help="Path to GRIP-UNINA/TruFor codebase.")
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--no-fallback", action="store_true", help="Disable Noiseprint-SRM CPU fallback.")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--n-sources", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    records = _load_records_from_cli(args)
    result = run_trufor(
        records=records,
        cache_path=args.cache_npz,
        weights_path=args.weights_path,
        trufor_repo_dir=args.trufor_repo_dir,
        allow_model_load=args.run_gpu,
        allow_fallback=not args.no_fallback,
        patch_size=args.patch_size,
        device=args.device,
        return_masks=True,
    )
    printable = {
        "available": result["available"],
        "method": result["method"],
        "backend": result.get("backend"),
        "is_official_trufor": result.get("is_official_trufor"),
        "note": result.get("note"),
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
