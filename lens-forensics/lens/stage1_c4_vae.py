"""Stage 1 Channel C4: Frozen SD1.5 / SD2.1 VAE Patch Reconstruction Error (LPIPS + L1).

Rules enforced:
- Never fabricate/mock VAE reconstruction or LPIPS scores when PyTorch/Diffusers/LPIPS
  or model weights are unavailable.
- Never resize forensic inputs to 224x224; operate at native or 512x512 resolution
  (reflect-padding temporally to a multiple of 8 for the VAE bottleneck if needed, then
  cropping back before non-overlapping p x p patch pooling).
- Support both (a) precomputed `.npz` feature caches in `data/features/` for CPU-side
  Stage 2-5 experiments and (b) actual GPU/PyTorch extraction when `allow_model_load=True`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lens import load_rgb_image, prepare_image_no_resample

logger = logging.getLogger(__name__)

CHANNEL_NAME = "c4_vae"
DEFAULT_VAE_MODELS: Tuple[str, str] = (
    "stabilityai/sd-vae-ft-mse",
    "sd2-community/stable-diffusion-2-1-base",
)
_LEGACY_VAE_FALLBACKS: Dict[str, str] = {
    "stabilityai/stable-diffusion-2-1-base": "sd2-community/stable-diffusion-2-1-base",
}
FEATURE_NAMES: List[str] = [
    "sd15_lpips_mean",
    "sd15_lpips_max",
    "sd15_l1_err",
    "sd21_lpips_mean",
    "sd21_lpips_max",
    "sd21_l1_err",
    "min_vae_lpips",
    "min_vae_l1",
]
VALID_PATCH_SIZES = (4, 8, 16)

# Lightweight mtime-validated cache of loaded `.npz` archives to keep batch CPU lookups fast.
_NPZ_ARCHIVE_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}
_EXTRACTOR_CACHE: Dict[Tuple[Tuple[str, ...], str, str], "VAEFeatureExtractor"] = {}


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


def _try_import_gpu_deps() -> Tuple[Any, Any, Any]:
    """Lazily import torch, diffusers.AutoencoderKL, and lpips."""
    try:
        import torch  # type: ignore
        from diffusers import AutoencoderKL  # type: ignore
        import lpips  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch, diffusers, and lpips are required for live C4 VAE extraction "
            f"(missing: {exc}). Install GPU dependencies or supply a precomputed .npz cache."
        ) from exc
    return torch, AutoencoderKL, lpips


def _build_feature_names(vae_models: Sequence[str]) -> List[str]:
    if len(vae_models) == 2:
        return list(FEATURE_NAMES)
    names: List[str] = []
    for idx, _ in enumerate(vae_models):
        prefix = f"vae{idx}"
        names.extend([f"{prefix}_lpips_mean", f"{prefix}_lpips_max", f"{prefix}_l1_err"])
    names.extend(["min_vae_lpips", "min_vae_l1"])
    return names


def _load_autoencoder(AutoencoderKL: Any, model_id: str, torch_dtype: Any) -> Any:
    """Load an AutoencoderKL either from root repo or `subfolder='vae'`."""
    candidates = [model_id]
    if model_id in _LEGACY_VAE_FALLBACKS:
        candidates.append(_LEGACY_VAE_FALLBACKS[model_id])
    last_exc: Optional[Exception] = None
    for cand_id in candidates:
        prefer_root = "vae" in cand_id.lower() and "stable-diffusion" not in cand_id.lower()
        attempts = (
            [{"torch_dtype": torch_dtype}, {"subfolder": "vae", "torch_dtype": torch_dtype}]
            if prefer_root
            else [{"subfolder": "vae", "torch_dtype": torch_dtype}, {"torch_dtype": torch_dtype}]
        )
        for kwargs in attempts:
            try:
                return AutoencoderKL.from_pretrained(cand_id, **kwargs)
            except Exception as exc:  # pragma: no cover - depends on HF repo layout / network
                last_exc = exc
    raise RuntimeError(f"Failed to load AutoencoderKL '{model_id}': {last_exc}") from last_exc


class VAEFeatureExtractor:
    """Lazy-loading frozen SD1.5 / SD2.1 VAE + spatial AlexNet LPIPS patch extractor."""

    def __init__(
        self,
        vae_models: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        lpips_net: str = "alex",
    ) -> None:
        models = list(vae_models) if vae_models is not None else list(DEFAULT_VAE_MODELS)
        if not models:
            raise ValueError("vae_models must contain at least one Diffusers VAE identifier")
        self.vae_models: List[str] = models
        self.requested_device = device
        self.requested_dtype = dtype
        self.lpips_net = lpips_net
        self.feature_names = _build_feature_names(self.vae_models)

        self.device: Optional[str] = None
        self.vaes: List[Any] = []
        self.lpips_fn: Any = None
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_models(self) -> "VAEFeatureExtractor":
        """Load frozen VAE weights and spatial LPIPS metric onto the target device."""
        if self._loaded:
            return self
        torch, AutoencoderKL, lpips = _try_import_gpu_deps()

        resolved_device = self.requested_device
        if resolved_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.requested_dtype == "float16":
            vae_dtype = torch.float16
        elif self.requested_dtype == "float32":
            vae_dtype = torch.float32
        else:
            vae_dtype = torch.float16 if str(resolved_device).startswith("cuda") else torch.float32

        loaded_vaes: List[Any] = []
        for model_id in self.vae_models:
            vae = _load_autoencoder(AutoencoderKL, model_id, vae_dtype)
            vae.eval()
            vae.requires_grad_(False)
            vae.to(resolved_device)
            loaded_vaes.append(vae)

        lpips_fn = lpips.LPIPS(net=self.lpips_net, spatial=True)
        lpips_fn.eval()
        lpips_fn.requires_grad_(False)
        lpips_fn.to(resolved_device, dtype=torch.float32)

        self.device = str(resolved_device)
        self.vaes = loaded_vaes
        self.lpips_fn = lpips_fn
        self._loaded = True
        return self

    def _compute_batch_same_shape(
        self,
        prepared_rgbs: Sequence[np.ndarray],
        patch_size: int,
    ) -> List[Dict[str, Any]]:
        """Run frozen VAE reconstruction + spatial LPIPS on a batch sharing `(H_pad, W_pad)`."""
        self.load_models()
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        h_pad, w_pad = prepared_rgbs[0].shape[:2]
        gh, gw = h_pad // patch_size, w_pad // patch_size

        # SD-VAE requires spatial sizes divisible by 8; pad temporarily if patch_size == 4 & h_pad % 8 != 0.
        pad_h_vae = (8 - (h_pad % 8)) % 8
        pad_w_vae = (8 - (w_pad % 8)) % 8

        batch_arr = np.stack(prepared_rgbs, axis=0)  # (B, H_pad, W_pad, 3) uint8
        if pad_h_vae > 0 or pad_w_vae > 0:
            pad_mode = "reflect" if min(h_pad, w_pad) > 1 else "edge"
            batch_vae = np.pad(
                batch_arr,
                ((0, 0), (0, pad_h_vae), (0, pad_w_vae), (0, 0)),
                mode=pad_mode,
            )
        else:
            batch_vae = batch_arr

        x_vae_f32 = (
            torch.from_numpy(batch_vae)
            .permute(0, 3, 1, 2)
            .to(device=self.device, dtype=torch.float32)
            / 127.5
            - 1.0
        )
        x_crop_f32 = x_vae_f32[:, :, :h_pad, :w_pad]

        per_model_lpips_mean: List[np.ndarray] = []
        per_model_lpips_max: List[np.ndarray] = []
        per_model_l1: List[np.ndarray] = []

        with torch.inference_mode():
            for vae in self.vaes:
                vae_dtype = next(vae.parameters()).dtype
                x_in = x_vae_f32.to(dtype=vae_dtype)
                posterior = vae.encode(x_in).latent_dist
                z = posterior.mean
                recon = vae.decode(z).sample.clamp(-1.0, 1.0)
                recon_crop = recon.float()[:, :, :h_pad, :w_pad]

                # Spatial LPIPS map: (B, 1, H_pad, W_pad) in float32 without 224x224 resize.
                lpips_map = self.lpips_fn(x_crop_f32, recon_crop).float()
                # Pixel-space L1 error normalized to [0, 1] RGB range.
                l1_map = (x_crop_f32 - recon_crop).abs().mul(0.5).mean(dim=1, keepdim=True)

                lpips_mean_grid = F.avg_pool2d(lpips_map, kernel_size=patch_size, stride=patch_size)
                lpips_max_grid = F.max_pool2d(lpips_map, kernel_size=patch_size, stride=patch_size)
                l1_mean_grid = F.avg_pool2d(l1_map, kernel_size=patch_size, stride=patch_size)

                bsz = lpips_mean_grid.shape[0]
                per_model_lpips_mean.append(lpips_mean_grid.reshape(bsz, gh * gw).cpu().numpy())
                per_model_lpips_max.append(lpips_max_grid.reshape(bsz, gh * gw).cpu().numpy())
                per_model_l1.append(l1_mean_grid.reshape(bsz, gh * gw).cpu().numpy())

        cols_per_sample: List[np.ndarray] = []
        for m_idx in range(len(self.vaes)):
            cols_per_sample.append(per_model_lpips_mean[m_idx])
            cols_per_sample.append(per_model_lpips_max[m_idx])
            cols_per_sample.append(per_model_l1[m_idx])

        min_lpips = np.min(np.stack(per_model_lpips_mean, axis=0), axis=0)
        min_l1 = np.min(np.stack(per_model_l1, axis=0), axis=0)
        cols_per_sample.extend([min_lpips, min_l1])

        # Shape: (B, N, D) float32
        stacked = np.stack(cols_per_sample, axis=-1).astype(np.float32)
        stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)

        results: List[Dict[str, Any]] = []
        for idx in range(stacked.shape[0]):
            results.append(
                {
                    "available": True,
                    "features": np.ascontiguousarray(stacked[idx], dtype=np.float32),
                    "grid_shape": (int(gh), int(gw)),
                    "feature_names": list(self.feature_names),
                    "channel": CHANNEL_NAME,
                    "source": "gpu_model",
                    "reason": None,
                }
            )
        return results

    def extract_image_features(
        self,
        image: Union[np.ndarray, str, Path],
        patch_size: int = 8,
    ) -> Dict[str, Any]:
        """Extract C4 patch reconstruction features for a single image without resizing."""
        p = _validate_patch_size(patch_size)
        rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=p)
        return self._compute_batch_same_shape([rgb], patch_size=p)[0]

    def extract_batch(
        self,
        images: Sequence[Union[np.ndarray, str, Path]],
        patch_size: int = 8,
        batch_size: int = 8,
    ) -> List[Dict[str, Any]]:
        """Extract C4 patch reconstruction features across a sequence of images."""
        p = _validate_patch_size(patch_size)
        if not images:
            return []

        prepared: List[Tuple[int, np.ndarray]] = []
        for idx, item in enumerate(images):
            rgb = load_rgb_image(item)
            prep, _ = prepare_image_no_resample(rgb, target_size=None, patch_size=p)
            prepared.append((idx, prep))

        # Group by exact padded spatial shape so batches tensorize cleanly without resizing.
        groups: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = {}
        for idx, prep in prepared:
            groups.setdefault(prep.shape[:2], []).append((idx, prep))

        outputs: List[Optional[Dict[str, Any]]] = [None] * len(images)
        bs = max(1, int(batch_size))
        for _, items in groups.items():
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                chunk_res = self._compute_batch_same_shape([x[1] for x in chunk], patch_size=p)
                for (orig_idx, _), res in zip(chunk, chunk_res):
                    outputs[orig_idx] = res

        return [out for out in outputs if out is not None]


def _resolve_cache_file(cache_path: Union[str, Path], sample_id: Optional[str]) -> Optional[Path]:
    path = Path(cache_path)
    if path.is_file():
        return path
    if path.is_dir():
        if sample_id is not None:
            per_sample = path / f"{sample_id}.npz"
            if per_sample.is_file():
                return per_sample
        default_file = path / "c4_vae_features.npz"
        if default_file.is_file():
            return default_file
    return None


def _load_archive_cached(npz_file: Path) -> Dict[str, Any]:
    resolved = str(npz_file.resolve())
    mtime_ns = npz_file.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns)
    if cache_key in _NPZ_ARCHIVE_CACHE:
        return _NPZ_ARCHIVE_CACHE[cache_key]

    # Evict stale mtime entries for same path.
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


def save_c4_features_npz(
    output_path: Union[str, Path],
    features: Union[np.ndarray, Sequence[np.ndarray], Sequence[Dict[str, Any]]],
    sample_ids: Sequence[str],
    grid_shapes: Optional[Union[Tuple[int, int], Sequence[Tuple[int, int]]]] = None,
    patch_size: int = 8,
    feature_names: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Sequence[Any]]] = None,
) -> Path:
    """Save extracted C4 patch features and metadata to a compressed `.npz` archive (no pickle)."""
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
                    raise ValueError("Cannot save unavailable/None C4 feature item into .npz archive")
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


def load_cached_c4_features(
    npz_path: Union[str, Path],
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Load precomputed C4 features from `.npz` archive (by sample_id or whole batch)."""
    path = Path(npz_path)
    if not path.is_file():
        return _unavailable_response(f"C4 cache file not found: {path}")

    try:
        archive = _load_archive_cached(path)
    except Exception as exc:
        return _unavailable_response(f"Failed to read C4 cache '{path}': {exc}")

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
                    f"sample_id '{key}' not found in C4 cache '{path}'",
                    feature_names=feat_names,
                )
            idx = sid_index[key]
        else:
            # Single-sample .npz without sample_ids array.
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

    # sample_id is None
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

    # Multi-sample archive requested as batch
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
    feature_names: Sequence[str],
) -> Optional[np.ndarray]:
    """Pool cached C4 patch grid to a coarser integer-factor grid (e.g., p=8 -> p=16)."""
    if cached_grid == target_grid:
        return features
    ch, cw = cached_grid
    th, tw = target_grid
    if ch < th or cw < tw or ch % th != 0 or cw % tw != 0:
        return None
    fh, fw = ch // th, cw // tw
    grid_3d = features.reshape(ch, cw, -1).reshape(th, fh, tw, fw, -1)
    out = np.empty((th, tw, features.shape[1]), dtype=np.float32)
    for col_idx, col_name in enumerate(feature_names):
        if col_name.endswith("_max"):
            out[:, :, col_idx] = grid_3d[:, :, :, :, col_idx].max(axis=(1, 3))
        else:
            out[:, :, col_idx] = grid_3d[:, :, :, :, col_idx].mean(axis=(1, 3))
    return np.ascontiguousarray(out.reshape(th * tw, -1), dtype=np.float32)


def _get_cached_extractor(
    vae_models: Optional[Sequence[str]],
    device: Optional[str],
) -> VAEFeatureExtractor:
    models = tuple(vae_models) if vae_models is not None else DEFAULT_VAE_MODELS
    dev_key = str(device) if device is not None else "auto"
    key = (models, dev_key, "auto")
    if key not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[key] = VAEFeatureExtractor(vae_models=models, device=device)
    return _EXTRACTOR_CACHE[key]


def extract_c4_vae(
    image: Optional[Union[np.ndarray, str, Path]] = None,
    patch_size: int = 8,
    vae_models: Optional[Union[Sequence[str], VAEFeatureExtractor]] = None,
    cache_path: Optional[Union[str, Path]] = None,
    sample_id: Optional[str] = None,
    allow_model_load: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract Stage 1 C4 VAE reconstruction features from `.npz` cache or live GPU models.

    Rule compliance:
    - Never fabricates mock/synthetic VAE scores.
    - Checks `.npz` cache first when `cache_path` is provided.
    - Runs PyTorch/Diffusers/LPIPS extraction only when `allow_model_load=True` (or when a
      preloaded `VAEFeatureExtractor` instance is passed via `vae_models`).
    - Otherwise returns `{"available": False, "features": None, ...}` cleanly.
    """
    p = _validate_patch_size(patch_size)
    expected_grid = _expected_grid_shape(image, p)

    # (a) Try precomputed `.npz` cache first.
    if cache_path is not None:
        npz_file = _resolve_cache_file(cache_path, sample_id)
        if npz_file is not None:
            cached = load_cached_c4_features(npz_file, sample_id=sample_id)
            if cached.get("available"):
                feats = cached["features"]
                if isinstance(feats, np.ndarray) and feats.ndim == 2:
                    c_grid = cached["grid_shape"]
                    if expected_grid is None or c_grid == expected_grid:
                        return cached
                    adapted = _adapt_cached_grid(
                        feats, c_grid, expected_grid, cached["feature_names"]
                    )
                    if adapted is not None:
                        cached["features"] = adapted
                        cached["grid_shape"] = expected_grid
                        cached["patch_size"] = p
                        return cached
                    if not allow_model_load:
                        return _unavailable_response(
                            f"Cached C4 grid_shape {c_grid} incompatible with requested {expected_grid}",
                            grid_shape=expected_grid,
                            feature_names=cached["feature_names"],
                        )
                elif sample_id is None and not allow_model_load:
                    return _unavailable_response(
                        f"sample_id is required to index multi-sample C4 cache '{npz_file}'",
                        grid_shape=expected_grid,
                    )
            elif not allow_model_load:
                return _unavailable_response(
                    cached.get("reason", "C4 cache lookup failed"),
                    grid_shape=expected_grid,
                )
        elif not allow_model_load:
            return _unavailable_response(
                f"No C4 .npz cache found at '{cache_path}' and allow_model_load=False",
                grid_shape=expected_grid,
            )

    # (b) Live PyTorch / Diffusers / LPIPS extraction when explicitly allowed (or preloaded).
    if isinstance(vae_models, VAEFeatureExtractor):
        if not vae_models.is_loaded and not allow_model_load:
            return _unavailable_response(
                "Provided VAEFeatureExtractor is not loaded and allow_model_load=False",
                grid_shape=expected_grid,
                feature_names=vae_models.feature_names,
            )
        if image is None:
            return _unavailable_response(
                "image must be provided for live C4 VAE extraction",
                grid_shape=None,
                feature_names=vae_models.feature_names,
            )
        try:
            return vae_models.extract_image_features(image, patch_size=p)
        except Exception as exc:
            return _unavailable_response(
                f"C4 VAE extraction failed: {exc}",
                grid_shape=expected_grid,
                feature_names=vae_models.feature_names,
            )

    if not allow_model_load:
        return _unavailable_response(
            "C4 VAE features unavailable: no cache hit and allow_model_load=False",
            grid_shape=expected_grid,
        )

    if image is None:
        return _unavailable_response(
            "image must be provided for live C4 VAE extraction when allow_model_load=True",
            grid_shape=None,
        )

    model_ids = list(vae_models) if vae_models is not None else list(DEFAULT_VAE_MODELS)
    try:
        extractor = _get_cached_extractor(model_ids, device=device)
        return extractor.extract_image_features(image, patch_size=p)
    except Exception as exc:
        logger.debug("C4 VAE model loading/extraction unavailable: %s", exc)
        return _unavailable_response(
            f"C4 VAE GPU extraction unavailable: {exc}",
            grid_shape=expected_grid,
            feature_names=_build_feature_names(model_ids),
        )
