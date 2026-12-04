"""Stage 1 Channel C5: Frozen DINOv2 Patch Control (Mahalanobis & Local Consistency).

Rules enforced:
- Never fabricate/mock DINOv2 token features or Mahalanobis distances when PyTorch /
  Transformers or model weights are unavailable.
- Never resize/downsample forensic inputs to 224x224; run DINOv2 ViT-B/14 at 518/native
  resolution (symmetric reflect-padding to the next multiple of 14, e.g. 512 -> 518) with
  `interpolate_pos_encoding=True`, then interpolate ONLY the output patch-grid map from
  `(Th, Tw)` to `(Gh, Gw)`.
- Support both (a) precomputed `.npz` feature caches in `data/features/` for CPU-side
  experiments and (b) live GPU/PyTorch extraction when `allow_model_load=True`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from sklearn.covariance import LedoitWolf

from lens import load_rgb_image, prepare_image_no_resample

logger = logging.getLogger(__name__)

CHANNEL_NAME = "c5_dino"
DEFAULT_DINO_MODEL = "facebook/dinov2-base"
DINO_PATCH_SIZE = 14
FEATURE_NAMES: List[str] = [
    "dino_mahalanobis",
    "dino_mahalanobis_z",
    "dino_cosine_dist",
    "dino_local_cosine_dist",
    "dino_token_norm_z",
]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_NPZ_ARCHIVE_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}
_EXTRACTOR_CACHE: Dict[Tuple[str, str], "DINOv2PatchControl"] = {}


def _validate_patch_size(patch_size: int) -> int:
    p = int(patch_size)
    if p <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    return p


def _expected_grid_shape(
    image: Optional[Union[np.ndarray, str, Path]],
    patch_size: int,
) -> Optional[Tuple[int, int]]:
    if image is None:
        return None
    rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=patch_size)
    h, w = rgb.shape[:2]
    return (int(h // patch_size), int(w // patch_size))


def _unavailable_response(
    reason: str,
    grid_shape: Optional[Tuple[int, int]] = None,
    feature_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    return {
        "available": False,
        "features": None,
        "grid_shape": grid_shape,
        "feature_names": list(feature_names) if feature_names is not None else list(FEATURE_NAMES),
        "channel": CHANNEL_NAME,
        "source": None,
        "reason": str(reason),
    }


def _try_import_dino_deps() -> Tuple[Any, Any]:
    """Lazily import torch and transformers.AutoModel."""
    try:
        import torch  # type: ignore
        from transformers import AutoModel  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch and transformers are required for live C5 DINOv2 extraction "
            f"(missing: {exc}). Install GPU dependencies or supply a precomputed .npz cache."
        ) from exc
    return torch, AutoModel


def _reflect_pad_to_multiple(rgb: np.ndarray, multiple: int = DINO_PATCH_SIZE) -> np.ndarray:
    """Symmetrically reflect-pad an HxWx3 image to multiples of 14 without resampling."""
    h, w = rgb.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return np.ascontiguousarray(rgb)
    top = pad_h // 2
    bot = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    mode = "reflect" if min(h, w) > 1 else "edge"
    padded = np.pad(rgb, ((top, bot), (left, right), (0, 0)), mode=mode)
    return np.ascontiguousarray(padded)


def fit_dino_mahalanobis_stats(
    authentic_tokens: np.ndarray,
    reg: float = 1e-3,
    method: str = "ridge",
) -> Dict[str, Any]:
    """Fit authentic DINOv2 patch mean vector and regularized precision matrix.

    Args:
        authentic_tokens: Array of shape `(M, D)` containing authentic patch embeddings.
        reg: Ridge regularization added to the covariance diagonal (`cov + reg * I`).
        method: `"ridge"` (default) or `"ledoit_wolf"` (Ledoit-Wolf shrinkage + ridge floor).
    """
    tokens = np.asarray(authentic_tokens, dtype=np.float64)
    if tokens.ndim != 2 or tokens.shape[0] < 2 or tokens.shape[1] < 1:
        raise ValueError(
            f"authentic_tokens must have shape (M>=2, D>=1), got {tokens.shape}"
        )
    if not np.all(np.isfinite(tokens)):
        tokens = np.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0)

    dim = tokens.shape[1]
    reg_eff = max(float(reg), 1e-6)
    mean = np.mean(tokens, axis=0)

    if method == "ledoit_wolf":
        lw = LedoitWolf(assume_centered=False).fit(tokens)
        cov_reg = np.asarray(lw.covariance_, dtype=np.float64) + reg_eff * np.eye(dim, dtype=np.float64)
    elif method == "ridge":
        centered = tokens - mean
        cov = (centered.T @ centered) / float(max(tokens.shape[0] - 1, 1))
        cov_reg = cov + reg_eff * np.eye(dim, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported covariance estimation method '{method}'")

    cov_reg = 0.5 * (cov_reg + cov_reg.T)
    precision = np.linalg.inv(cov_reg)
    precision = 0.5 * (precision + precision.T)

    return {
        "mean": mean.astype(np.float32),
        "precision": precision.astype(np.float32),
        "cov": cov_reg.astype(np.float32),
        "reg": float(reg_eff),
        "n_tokens": int(tokens.shape[0]),
        "dim": int(dim),
        "method": str(method),
    }


def save_dino_ref_stats(stats: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Save fitted DINOv2 Mahalanobis reference statistics to a compressed `.npz` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        mean=np.asarray(stats["mean"], dtype=np.float32),
        precision=np.asarray(stats["precision"], dtype=np.float32),
        reg=np.asarray(float(stats.get("reg", 1e-3)), dtype=np.float32),
        n_tokens=np.asarray(int(stats.get("n_tokens", 0)), dtype=np.int64),
        dim=np.asarray(int(stats.get("dim", len(stats["mean"]))), dtype=np.int32),
        method=np.asarray(str(stats.get("method", "ridge"))),
    )
    return out_path


def load_dino_ref_stats(path: Union[str, Path]) -> Dict[str, Any]:
    """Load fitted DINOv2 Mahalanobis reference statistics from `.npz`."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"DINOv2 reference stats file not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        mean = np.asarray(data["mean"], dtype=np.float32)
        precision = np.asarray(data["precision"], dtype=np.float32)
        return {
            "mean": mean,
            "precision": precision,
            "reg": float(data["reg"]) if "reg" in data.files else 1e-3,
            "n_tokens": int(data["n_tokens"]) if "n_tokens" in data.files else 0,
            "dim": int(data["dim"]) if "dim" in data.files else int(mean.shape[0]),
            "method": str(data["method"]) if "method" in data.files else "ridge",
        }


def compute_c5_features_from_token_grid(
    token_grid: np.ndarray,
    ref_stats: Dict[str, Any],
    target_grid_shape: Tuple[int, int],
) -> np.ndarray:
    """Compute `(Gh * Gw, 5)` C5 features from `(Th, Tw, D)` DINOv2 patch tokens.

    Computes Mahalanobis distance, spatial z-score, global centroid cosine distance,
    3x3 local neighborhood cosine distance, and L2 norm z-score at `(Th, Tw)`, then
    interpolates ONLY the 5-channel output grid map to `(Gh, Gw)`.
    """
    tokens_3d = np.asarray(token_grid, dtype=np.float64)
    if tokens_3d.ndim != 3:
        raise ValueError(f"Expected (Th, Tw, D) token_grid, got shape {tokens_3d.shape}")

    th, tw, dim = tokens_3d.shape
    mean = np.asarray(ref_stats["mean"], dtype=np.float64)
    precision = np.asarray(ref_stats["precision"], dtype=np.float64)
    if mean.shape != (dim,) or precision.shape != (dim, dim):
        raise ValueError(
            f"ref_stats dimension mismatch: tokens dim={dim}, mean={mean.shape}, precision={precision.shape}"
        )

    flat = tokens_3d.reshape(th * tw, dim)
    diff = flat - mean[None, :]
    maha_sq = np.einsum("nd,dd,nd->n", diff, precision, diff, optimize=True)
    maha = np.sqrt(np.maximum(maha_sq, 0.0))

    maha_std = float(np.std(maha))
    maha_z = (maha - float(np.mean(maha))) / (maha_std + 1e-6) if maha_std > 1e-8 else np.zeros_like(maha)

    tok_norms = np.linalg.norm(flat, axis=1)
    norm_std = float(np.std(tok_norms))
    token_norm_z = (
        (tok_norms - float(np.mean(tok_norms))) / (norm_std + 1e-6)
        if norm_std > 1e-8
        else np.zeros_like(tok_norms)
    )

    flat_unit = flat / np.maximum(tok_norms[:, None], 1e-8)
    mean_norm = float(np.linalg.norm(mean))
    if mean_norm > 1e-8:
        mean_unit = mean / mean_norm
        cosine_dist = 1.0 - (flat_unit @ mean_unit)
    else:
        cosine_dist = np.zeros(th * tw, dtype=np.float64)

    # 3x3 local neighborhood cosine distance (excluding self) on (Th, Tw) grid.
    unit_grid = flat_unit.reshape(th, tw, dim)
    if th == 1 and tw == 1:
        local_cos_grid = np.zeros((1, 1), dtype=np.float64)
    else:
        padded_u = np.pad(unit_grid, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        ones_grid = np.ones((th, tw), dtype=np.float64)
        padded_cnt = np.pad(ones_grid, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)

        nbr_sum = np.zeros_like(unit_grid)
        nbr_cnt = np.zeros((th, tw), dtype=np.float64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys, xs = 1 + dy, 1 + dx
                nbr_sum += padded_u[ys : ys + th, xs : xs + tw, :]
                nbr_cnt += padded_cnt[ys : ys + th, xs : xs + tw]

        nbr_mean = nbr_sum / np.maximum(nbr_cnt[:, :, None], 1.0)
        nbr_norms = np.linalg.norm(nbr_mean, axis=-1, keepdims=True)
        nbr_unit = nbr_mean / np.maximum(nbr_norms, 1e-8)
        local_cos_grid = 1.0 - np.sum(unit_grid * nbr_unit, axis=-1)

    map_th_tw = np.stack(
        [
            maha.reshape(th, tw),
            maha_z.reshape(th, tw),
            cosine_dist.reshape(th, tw),
            local_cos_grid,
            token_norm_z.reshape(th, tw),
        ],
        axis=-1,
    ).astype(np.float32)

    gh, gw = int(target_grid_shape[0]), int(target_grid_shape[1])
    if (th, tw) != (gh, gw):
        map_gh_gw = cv2.resize(map_th_tw, (gw, gh), interpolation=cv2.INTER_LINEAR)
    else:
        map_gh_gw = map_th_tw

    out = map_gh_gw.reshape(gh * gw, len(FEATURE_NAMES)).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


class DINOv2PatchControl:
    """Frozen DINOv2 ViT-B/14 patch feature & Mahalanobis anomaly extractor."""

    def __init__(
        self,
        model_name: str = DEFAULT_DINO_MODEL,
        device: Optional[str] = None,
        ref_stats: Optional[Union[str, Path, Dict[str, Any]]] = None,
        dino_patch_size: int = DINO_PATCH_SIZE,
    ) -> None:
        self.model_name = str(model_name)
        self.requested_device = device
        self.dino_patch_size = int(dino_patch_size)

        self.device: Optional[str] = None
        self.model: Any = None
        self._loaded: bool = False
        self.ref_stats: Optional[Dict[str, Any]] = None

        if ref_stats is not None:
            self.set_reference_stats(ref_stats)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def set_reference_stats(self, ref_stats: Union[str, Path, Dict[str, Any]]) -> None:
        if isinstance(ref_stats, dict):
            self.ref_stats = ref_stats
        else:
            self.ref_stats = load_dino_ref_stats(ref_stats)

    def load_model(self) -> "DINOv2PatchControl":
        """Lazily load frozen DINOv2 ViT-B/14 onto the target device."""
        if self._loaded:
            return self
        torch, AutoModel = _try_import_dino_deps()

        resolved_device = self.requested_device
        if resolved_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        model = AutoModel.from_pretrained(self.model_name)
        model.eval()
        model.requires_grad_(False)
        model.to(resolved_device)

        self.device = str(resolved_device)
        self.model = model
        self._loaded = True
        return self

    def _prepare_dino_tensor_batch(
        self,
        prepared_rgbs: Sequence[np.ndarray],
    ) -> Tuple[Any, int, int]:
        """Reflect-pad to multiples of 14 (e.g. 512->518) and normalize without resizing."""
        import torch  # type: ignore

        padded_list = [_reflect_pad_to_multiple(rgb, self.dino_patch_size) for rgb in prepared_rgbs]
        h_dino, w_dino = padded_list[0].shape[:2]
        th = h_dino // self.dino_patch_size
        tw = w_dino // self.dino_patch_size

        batch = np.stack(padded_list, axis=0).astype(np.float32) / 255.0
        batch = (batch - _IMAGENET_MEAN[None, None, None, :]) / _IMAGENET_STD[None, None, None, :]
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)
        return tensor, th, tw

    def extract_patch_tokens_batch(
        self,
        images: Sequence[Union[np.ndarray, str, Path]],
        batch_size: int = 8,
    ) -> List[np.ndarray]:
        """Extract raw `(Th, Tw, D)` DINOv2 patch token grids at 518/native resolution."""
        self.load_model()
        import torch  # type: ignore

        if not images:
            return []

        prepared: List[Tuple[int, np.ndarray]] = []
        for idx, item in enumerate(images):
            rgb = load_rgb_image(item)
            padded = _reflect_pad_to_multiple(rgb, self.dino_patch_size)
            prepared.append((idx, padded))

        groups: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = {}
        for idx, padded in prepared:
            groups.setdefault(padded.shape[:2], []).append((idx, padded))

        outputs: List[Optional[np.ndarray]] = [None] * len(images)
        bs = max(1, int(batch_size))
        with torch.inference_mode():
            for (h_dino, w_dino), items in groups.items():
                th = h_dino // self.dino_patch_size
                tw = w_dino // self.dino_patch_size
                n_expected = th * tw
                for start in range(0, len(items), bs):
                    chunk = items[start : start + bs]
                    tensor, _, _ = self._prepare_dino_tensor_batch([x[1] for x in chunk])
                    try:
                        out = self.model(pixel_values=tensor, interpolate_pos_encoding=True)
                    except TypeError:  # pragma: no cover - fallback for older model signatures
                        out = self.model(pixel_values=tensor)
                    # Slice trailing spatial patch tokens (skips CLS and any register tokens).
                    patch_tokens = out.last_hidden_state[:, -n_expected:, :].float().cpu().numpy()
                    for local_i, (orig_idx, _) in enumerate(chunk):
                        outputs[orig_idx] = np.ascontiguousarray(
                            patch_tokens[local_i].reshape(th, tw, -1),
                            dtype=np.float32,
                        )

        return [out for out in outputs if out is not None]

    def extract_patch_tokens(self, image: Union[np.ndarray, str, Path]) -> np.ndarray:
        """Extract raw `(Th, Tw, D)` DINOv2 patch tokens for a single image."""
        return self.extract_patch_tokens_batch([image], batch_size=1)[0]

    def fit_reference_stats(
        self,
        authentic_images: Sequence[Union[np.ndarray, str, Path]],
        reg: float = 1e-3,
        method: str = "ridge",
        batch_size: int = 8,
        max_tokens: int = 50000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Extract patch tokens from authentic training images and fit Mahalanobis stats."""
        token_grids = self.extract_patch_tokens_batch(authentic_images, batch_size=batch_size)
        if not token_grids:
            raise ValueError("authentic_images must be non-empty to fit DINOv2 reference stats")
        all_tokens = np.concatenate([tg.reshape(-1, tg.shape[-1]) for tg in token_grids], axis=0)
        if max_tokens > 0 and all_tokens.shape[0] > max_tokens:
            rng = np.random.default_rng(seed)
            sel = rng.choice(all_tokens.shape[0], size=max_tokens, replace=False)
            all_tokens = all_tokens[sel]
        stats = fit_dino_mahalanobis_stats(all_tokens, reg=reg, method=method)
        self.ref_stats = stats
        return stats

    def extract_image_features(
        self,
        image: Union[np.ndarray, str, Path],
        patch_size: int = 8,
        ref_stats: Optional[Union[str, Path, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Extract C5 Mahalanobis & consistency features for a single image."""
        return self.extract_batch([image], patch_size=patch_size, batch_size=1, ref_stats=ref_stats)[0]

    def extract_batch(
        self,
        images: Sequence[Union[np.ndarray, str, Path]],
        patch_size: int = 8,
        batch_size: int = 8,
        ref_stats: Optional[Union[str, Path, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Extract C5 patch features across a batch of images at 518/native resolution."""
        p = _validate_patch_size(patch_size)
        active_stats = self.ref_stats
        if ref_stats is not None:
            active_stats = ref_stats if isinstance(ref_stats, dict) else load_dino_ref_stats(ref_stats)
        if active_stats is None:
            raise RuntimeError(
                "Reference Mahalanobis stats are required before extracting C5 features. "
                "Call fit_reference_stats(...) or pass ref_stats_path."
            )

        if not images:
            return []

        target_grids: List[Tuple[int, int]] = []
        loaded_rgbs: List[np.ndarray] = []
        for item in images:
            rgb = load_rgb_image(item)
            prep, _ = prepare_image_no_resample(rgb, target_size=None, patch_size=p)
            loaded_rgbs.append(prep)
            target_grids.append((prep.shape[0] // p, prep.shape[1] // p))

        token_grids = self.extract_patch_tokens_batch(loaded_rgbs, batch_size=batch_size)
        results: List[Dict[str, Any]] = []
        for tg, grid_shape in zip(token_grids, target_grids):
            feats = compute_c5_features_from_token_grid(tg, active_stats, grid_shape)
            results.append(
                {
                    "available": True,
                    "features": feats,
                    "grid_shape": grid_shape,
                    "feature_names": list(FEATURE_NAMES),
                    "channel": CHANNEL_NAME,
                    "source": "gpu_model",
                    "reason": None,
                }
            )
        return results


def _resolve_cache_file(cache_path: Union[str, Path], sample_id: Optional[str]) -> Optional[Path]:
    path = Path(cache_path)
    if path.is_file():
        return path
    if path.is_dir():
        if sample_id is not None:
            per_sample = path / f"{sample_id}.npz"
            if per_sample.is_file():
                return per_sample
        default_file = path / "c5_dino_features.npz"
        if default_file.is_file():
            return default_file
    return None


def _load_archive_cached(npz_file: Path) -> Dict[str, Any]:
    resolved = str(npz_file.resolve())
    mtime_ns = npz_file.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns)
    if cache_key in _NPZ_ARCHIVE_CACHE:
        return _NPZ_ARCHIVE_CACHE[cache_key]

    stale_keys = [k for k in _NPZ_ARCHIVE_CACHE if k[0] == resolved]
    for k in stale_keys:
        _NPZ_ARCHIVE_CACHE.pop(k, None)
    if len(_NPZ_ARCHIVE_CACHE) >= 4:
        _NPZ_ARCHIVE_CACHE.pop(next(iter(_NPZ_ARCHIVE_CACHE)))

    with np.load(npz_file, allow_pickle=False) as data:
        payload: Dict[str, Any] = {k: data[k] for k in data.files}

    if "sample_ids" in payload:
        sids = [str(s) for s in payload["sample_ids"].tolist()]
        payload["_sample_id_list"] = sids
        payload["_sample_index"] = {sid: idx for idx, sid in enumerate(sids)}
    _NPZ_ARCHIVE_CACHE[cache_key] = payload
    return payload


def save_c5_features_npz(
    output_path: Union[str, Path],
    features: Union[np.ndarray, Sequence[np.ndarray], Sequence[Dict[str, Any]]],
    sample_ids: Sequence[str],
    grid_shapes: Optional[Union[Tuple[int, int], Sequence[Tuple[int, int]]]] = None,
    patch_size: int = 8,
    feature_names: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Sequence[Any]]] = None,
) -> Path:
    """Save extracted C5 patch features and metadata to a compressed `.npz` archive (no pickle)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sid_list = [str(s) for s in sample_ids]
    feat_names = list(feature_names) if feature_names is not None else list(FEATURE_NAMES)

    feat_arrays: List[np.ndarray] = []
    inferred_grids: List[Tuple[int, int]] = []

    if isinstance(features, np.ndarray):
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 2:
            feat_arrays = [arr]
        elif arr.ndim == 3:
            feat_arrays = [arr[i] for i in range(arr.shape[0])]
        else:
            raise ValueError(f"Expected 2D or 3D features array, got shape {arr.shape}")
    else:
        for item in features:
            if isinstance(item, dict):
                if not item.get("available", True) or item.get("features") is None:
                    raise ValueError("Cannot save unavailable/None C5 feature item into .npz archive")
                feat_arrays.append(np.asarray(item["features"], dtype=np.float32))
                if item.get("grid_shape") is not None:
                    gs = item["grid_shape"]
                    inferred_grids.append((int(gs[0]), int(gs[1])))
            else:
                feat_arrays.append(np.asarray(item, dtype=np.float32))

    if len(feat_arrays) != len(sid_list):
        raise ValueError(
            f"Length mismatch: got {len(feat_arrays)} feature tensors vs {len(sid_list)} sample_ids"
        )

    if grid_shapes is None:
        if len(inferred_grids) == len(feat_arrays):
            resolved_grids = inferred_grids
        else:
            resolved_grids = []
            for fa in feat_arrays:
                side = int(round(np.sqrt(fa.shape[0])))
                if side * side != fa.shape[0]:
                    raise ValueError("grid_shapes must be provided for non-square patch grids")
                resolved_grids.append((side, side))
    elif (
        isinstance(grid_shapes, (tuple, list))
        and len(grid_shapes) == 2
        and isinstance(grid_shapes[0], (int, np.integer))
    ):
        resolved_grids = [(int(grid_shapes[0]), int(grid_shapes[1]))] * len(feat_arrays)
    else:
        resolved_grids = [(int(g[0]), int(g[1])) for g in grid_shapes]  # type: ignore[index]

    if len(resolved_grids) != len(feat_arrays):
        raise ValueError("grid_shapes length must match number of samples")

    save_kwargs: Dict[str, Any] = {
        "channel": np.asarray(CHANNEL_NAME),
        "patch_size": np.asarray(int(patch_size), dtype=np.int32),
        "sample_ids": np.asarray(sid_list, dtype=str),
        "grid_shapes": np.asarray(resolved_grids, dtype=np.int32),
        "feature_names": np.asarray(feat_names, dtype=str),
    }

    uniform_shape = len({fa.shape for fa in feat_arrays}) <= 1
    if uniform_shape and feat_arrays:
        save_kwargs["heterogeneous"] = np.asarray(False)
        save_kwargs["features"] = np.stack(feat_arrays, axis=0).astype(np.float32)
        save_kwargs["grid_shape"] = np.asarray(resolved_grids[0], dtype=np.int32)
    else:
        save_kwargs["heterogeneous"] = np.asarray(True)
        for idx, fa in enumerate(feat_arrays):
            save_kwargs[f"feat_{idx}"] = np.ascontiguousarray(fa, dtype=np.float32)

    if metadata:
        for key, values in metadata.items():
            arr_val = np.asarray(list(values))
            if arr_val.dtype == object:
                arr_val = np.asarray([str(v) for v in values], dtype=str)
            save_kwargs[f"meta_{key}"] = arr_val

    np.savez_compressed(out_path, **save_kwargs)
    return out_path


def load_cached_c5_features(
    npz_path: Union[str, Path],
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Load precomputed C5 features from `.npz` archive (by sample_id or whole batch)."""
    path = Path(npz_path)
    if not path.is_file():
        return _unavailable_response(f"C5 cache file not found: {path}")

    try:
        archive = _load_archive_cached(path)
    except Exception as exc:
        return _unavailable_response(f"Failed to read C5 cache '{path}': {exc}")

    feat_names = (
        [str(x) for x in archive["feature_names"].tolist()]
        if "feature_names" in archive
        else list(FEATURE_NAMES)
    )
    patch_size = int(archive["patch_size"]) if "patch_size" in archive else 8
    is_hetero = bool(archive["heterogeneous"]) if "heterogeneous" in archive else False

    def _get_item(idx: int) -> Tuple[np.ndarray, Tuple[int, int]]:
        if is_hetero:
            feat = np.asarray(archive[f"feat_{idx}"], dtype=np.float32)
        else:
            feats = archive["features"]
            feat = np.asarray(feats if feats.ndim == 2 else feats[idx], dtype=np.float32)
        if "grid_shapes" in archive:
            gs = archive["grid_shapes"][idx]
            grid = (int(gs[0]), int(gs[1]))
        elif "grid_shape" in archive:
            gs = archive["grid_shape"]
            grid = (int(gs[0]), int(gs[1]))
        else:
            side = int(round(np.sqrt(feat.shape[0])))
            grid = (side, side)
        return np.ascontiguousarray(np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)), grid

    sids: List[str] = archive.get("_sample_id_list", [])
    sid_index: Dict[str, int] = archive.get("_sample_index", {})

    if sample_id is not None:
        key = str(sample_id)
        if sids:
            if key not in sid_index:
                return _unavailable_response(
                    f"sample_id '{key}' not found in C5 cache '{path}'",
                    feature_names=feat_names,
                )
            idx = sid_index[key]
        else:
            idx = 0
        feat, grid = _get_item(idx)
        return {
            "available": True,
            "features": feat,
            "grid_shape": grid,
            "feature_names": feat_names,
            "channel": CHANNEL_NAME,
            "patch_size": patch_size,
            "sample_id": key,
            "source": "cache",
            "reason": None,
        }

    if not sids or len(sids) == 1:
        feat, grid = _get_item(0)
        return {
            "available": True,
            "features": feat,
            "grid_shape": grid,
            "feature_names": feat_names,
            "channel": CHANNEL_NAME,
            "patch_size": patch_size,
            "sample_id": sids[0] if sids else None,
            "source": "cache",
            "reason": None,
        }

    if is_hetero:
        all_feats = [_get_item(i)[0] for i in range(len(sids))]
        all_grids = [_get_item(i)[1] for i in range(len(sids))]
    else:
        all_feats = np.asarray(archive["features"], dtype=np.float32)
        all_grids = [
            (int(g[0]), int(g[1]))
            for g in (archive["grid_shapes"] if "grid_shapes" in archive else [archive["grid_shape"]] * len(sids))
        ]
    return {
        "available": True,
        "features": all_feats,
        "sample_ids": sids,
        "grid_shape": all_grids[0] if len(set(all_grids)) == 1 else None,
        "grid_shapes": all_grids,
        "feature_names": feat_names,
        "channel": CHANNEL_NAME,
        "patch_size": patch_size,
        "source": "cache",
        "reason": None,
    }


def _adapt_cached_grid(
    features: np.ndarray,
    cached_grid: Tuple[int, int],
    target_grid: Tuple[int, int],
) -> Optional[np.ndarray]:
    if cached_grid == target_grid:
        return features
    ch, cw = cached_grid
    th, tw = target_grid
    if ch < th or cw < tw or ch % th != 0 or cw % tw != 0:
        return None
    fh, fw = ch // th, cw // tw
    grid_4d = features.reshape(ch, cw, -1).reshape(th, fh, tw, fw, -1)
    pooled = grid_4d.mean(axis=(1, 3)).astype(np.float32)
    return np.ascontiguousarray(pooled.reshape(th * tw, -1), dtype=np.float32)


def _get_cached_dino(model_name: str, device: Optional[str]) -> DINOv2PatchControl:
    dev_key = str(device) if device is not None else "auto"
    key = (str(model_name), dev_key)
    if key not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[key] = DINOv2PatchControl(model_name=model_name, device=device)
    return _EXTRACTOR_CACHE[key]


def extract_c5_dino(
    image: Optional[Union[np.ndarray, str, Path]] = None,
    patch_size: int = 8,
    ref_stats_path: Optional[Union[str, Path, Dict[str, Any]]] = None,
    cache_path: Optional[Union[str, Path]] = None,
    sample_id: Optional[str] = None,
    allow_model_load: bool = False,
    device: Optional[str] = None,
    dino_model: Optional[Union[str, DINOv2PatchControl]] = None,
) -> Dict[str, Any]:
    """Extract Stage 1 C5 DINOv2 patch Mahalanobis features from `.npz` cache or live GPU model.

    Rule compliance:
    - Never fabricates mock/synthetic DINOv2 scores.
    - Checks `.npz` cache first when `cache_path` is provided.
    - Runs PyTorch/Transformers DINOv2 extraction only when `allow_model_load=True` (or when
      a preloaded `DINOv2PatchControl` instance is passed via `dino_model`) and `ref_stats`
      are provided.
    - Otherwise returns `{"available": False, "features": None, ...}` cleanly.
    """
    p = _validate_patch_size(patch_size)
    expected_grid = _expected_grid_shape(image, p)

    # (a) Try precomputed `.npz` cache first.
    if cache_path is not None:
        npz_file = _resolve_cache_file(cache_path, sample_id)
        if npz_file is not None:
            cached = load_cached_c5_features(npz_file, sample_id=sample_id)
            if cached.get("available"):
                feats = cached["features"]
                if isinstance(feats, np.ndarray) and feats.ndim == 2:
                    c_grid = cached["grid_shape"]
                    if expected_grid is None or c_grid == expected_grid:
                        return cached
                    adapted = _adapt_cached_grid(feats, c_grid, expected_grid)
                    if adapted is not None:
                        cached["features"] = adapted
                        cached["grid_shape"] = expected_grid
                        cached["patch_size"] = p
                        return cached
                    if not allow_model_load:
                        return _unavailable_response(
                            f"Cached C5 grid_shape {c_grid} incompatible with requested {expected_grid}",
                            grid_shape=expected_grid,
                            feature_names=cached["feature_names"],
                        )
                elif sample_id is None and not allow_model_load:
                    return _unavailable_response(
                        f"sample_id is required to index multi-sample C5 cache '{npz_file}'",
                        grid_shape=expected_grid,
                    )
            elif not allow_model_load:
                return _unavailable_response(
                    cached.get("reason", "C5 cache lookup failed"),
                    grid_shape=expected_grid,
                )
        elif not allow_model_load:
            return _unavailable_response(
                f"No C5 .npz cache found at '{cache_path}' and allow_model_load=False",
                grid_shape=expected_grid,
            )

    # (b) Live PyTorch / Transformers DINOv2 extraction when explicitly allowed (or preloaded).
    if isinstance(dino_model, DINOv2PatchControl):
        if not dino_model.is_loaded and not allow_model_load:
            return _unavailable_response(
                "Provided DINOv2PatchControl is not loaded and allow_model_load=False",
                grid_shape=expected_grid,
            )
        if image is None:
            return _unavailable_response(
                "image must be provided for live C5 DINOv2 extraction",
                grid_shape=None,
            )
        try:
            return dino_model.extract_image_features(image, patch_size=p, ref_stats=ref_stats_path)
        except Exception as exc:
            return _unavailable_response(
                f"C5 DINOv2 extraction failed: {exc}",
                grid_shape=expected_grid,
            )

    if not allow_model_load:
        return _unavailable_response(
            "C5 DINOv2 features unavailable: no cache hit and allow_model_load=False",
            grid_shape=expected_grid,
        )

    if image is None:
        return _unavailable_response(
            "image must be provided for live C5 DINOv2 extraction when allow_model_load=True",
            grid_shape=None,
        )

    if ref_stats_path is None:
        return _unavailable_response(
            "ref_stats_path (authentic Mahalanobis reference stats) is required for live C5 extraction",
            grid_shape=expected_grid,
        )

    model_id = str(dino_model) if isinstance(dino_model, str) else DEFAULT_DINO_MODEL
    try:
        extractor = _get_cached_dino(model_id, device=device)
        return extractor.extract_image_features(image, patch_size=p, ref_stats=ref_stats_path)
    except Exception as exc:
        logger.debug("C5 DINOv2 model loading/extraction unavailable: %s", exc)
        return _unavailable_response(
            f"C5 DINOv2 GPU extraction unavailable: {exc}",
            grid_shape=expected_grid,
        )
