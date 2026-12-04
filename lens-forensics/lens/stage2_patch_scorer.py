"""Stage 2: Boundary-ring-excluded patch labeling and local patch scorers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union
import warnings

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from lens import extract_patches_grid


def _to_binary_2d_mask(mask: np.ndarray) -> np.ndarray:
    """Convert an HxW or HxWxC mask array to a 2D boolean array."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            arr = np.any(arr > 0, axis=2)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D mask array, got shape {arr.shape}")
    return arr > 0


def compute_boundary_ring_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Compute exact morphological boundary ring: dilate(M, r) XOR erode(M, r).

    Uses a circular structuring element (cv2.MORPH_ELLIPSE) of radius ``r``.
    Returns an all-False boolean mask when ``radius <= 0``.
    """
    mask_bool = _to_binary_2d_mask(mask)
    if int(radius) <= 0:
        return np.zeros(mask_bool.shape, dtype=bool)

    r = int(radius)
    ksize = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask_u8 = mask_bool.astype(np.uint8)
    dilated = cv2.dilate(mask_u8, kernel, iterations=1) > 0
    eroded = cv2.erode(mask_u8, kernel, iterations=1) > 0
    return np.logical_xor(dilated, eroded)


def build_patch_labels(
    mask: np.ndarray,
    patch_size: int = 8,
    boundary_ring_radius: int = 8,
    pos_threshold: float = 0.5,
    return_grid: bool = False,
) -> np.ndarray:
    """Assign patch-level training labels with boundary-ring exclusion.

    Each patch receives:
      - ``1`` if edited fraction >= ``pos_threshold`` (and > 0) and not intersecting the boundary ring
      - ``0`` if edited fraction == 0.0 and not intersecting the boundary ring
      - ``-1`` (excluded) if intersecting the boundary ring or partially ambiguous
        (``0 < frac < pos_threshold``)

    Returns a 1D ``int64`` array of shape ``(Gh * Gw,)`` by default (or ``(Gh, Gw)``
    when ``return_grid=True``).
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if not (0.0 <= pos_threshold <= 1.0):
        raise ValueError(f"pos_threshold must be in [0, 1], got {pos_threshold}")

    mask_bool = _to_binary_2d_mask(mask)
    ring_bool = compute_boundary_ring_mask(mask_bool, radius=boundary_ring_radius)

    h, w = mask_bool.shape
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size

    mask_u8 = mask_bool.astype(np.uint8)
    ring_u8 = ring_bool.astype(np.uint8)
    if pad_h > 0 or pad_w > 0:
        pad_mode = "reflect" if min(h, w) > 1 else "edge"
        mask_u8 = np.pad(mask_u8, ((0, pad_h), (0, pad_w)), mode=pad_mode)
        ring_u8 = np.pad(ring_u8, ((0, pad_h), (0, pad_w)), mode=pad_mode)

    mask_patches, (gh, gw) = extract_patches_grid(mask_u8, patch_size=patch_size)
    ring_patches, _ = extract_patches_grid(ring_u8, patch_size=patch_size)

    n_patches = mask_patches.shape[0]
    edited_frac = mask_patches.reshape(n_patches, -1).mean(axis=1)
    intersects_ring = ring_patches.reshape(n_patches, -1).any(axis=1)

    labels = np.full(n_patches, -1, dtype=np.int64)
    clean = ~intersects_ring
    labels[clean & (edited_frac == 0.0)] = 0
    labels[clean & (edited_frac > 0.0) & (edited_frac >= pos_threshold)] = 1

    if return_grid:
        return labels.reshape(gh, gw)
    return labels


def _allocate_balanced_indices(
    pools: list[np.ndarray],
    budget: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Allocate a total patch budget evenly across non-empty per-image pools via water-filling."""
    if budget <= 0 or not pools:
        return []

    selected: list[np.ndarray] = []
    remaining: list[np.ndarray] = [p for p in pools if p.size > 0]
    rem_budget = int(budget)

    while remaining and rem_budget > 0:
        n_rem = len(remaining)
        base_quota = rem_budget // n_rem
        if base_quota == 0:
            chosen_imgs = rng.choice(n_rem, size=rem_budget, replace=False)
            for idx in chosen_imgs:
                pool = remaining[int(idx)]
                selected.append(rng.choice(pool, size=1, replace=False))
            break

        next_remaining: list[np.ndarray] = []
        exhausted_any = False
        for pool in remaining:
            if pool.size <= base_quota:
                selected.append(pool)
                rem_budget -= int(pool.size)
                exhausted_any = True
            else:
                next_remaining.append(pool)

        if not exhausted_any:
            # All remaining pools exceed base_quota, so base_quota + 1 never exceeds pool size.
            remainder = rem_budget % n_rem
            extra_set = (
                set(int(i) for i in rng.choice(n_rem, size=remainder, replace=False))
                if remainder > 0
                else set()
            )
            for idx, pool in enumerate(remaining):
                take = base_quota + (1 if idx in extra_set else 0)
                selected.append(rng.choice(pool, size=take, replace=False))
            break

        remaining = next_remaining

    return selected


def sample_balanced_patch_indices(
    valid_label_arrays: Sequence[np.ndarray],
    max_patches: int = 24576,
    seed: int = 42,
) -> np.ndarray:
    """Sample up to ``max_patches`` 1D int64 indices balanced per image and class.

    Each positive-containing image receives an equal positive-patch quota with unused
    quota from sparse-mask images redistributed evenly via water-filling, preventing
    full-AI images from drowning out small-area edits. Negative patches are balanced
    symmetrically across negative-containing images.
    """
    max_p = int(max_patches)
    if max_p <= 0 or len(valid_label_arrays) == 0:
        return np.empty(0, dtype=np.int64)

    arrays = [np.asarray(arr).reshape(-1) for arr in valid_label_arrays]
    total = int(sum(arr.size for arr in arrays))
    if total == 0:
        return np.empty(0, dtype=np.int64)
    if total <= max_p:
        return np.arange(total, dtype=np.int64)

    pos_pools: list[np.ndarray] = []
    neg_pools: list[np.ndarray] = []
    offset = 0
    total_pos = 0
    total_neg = 0
    for arr in arrays:
        if arr.size == 0:
            continue
        pos_local = np.where(arr == 1)[0]
        if pos_local.size > 0:
            pos_pools.append((offset + pos_local).astype(np.int64, copy=False))
            total_pos += int(pos_local.size)
        neg_local = np.where(arr == 0)[0]
        if neg_local.size > 0:
            neg_pools.append((offset + neg_local).astype(np.int64, copy=False))
            total_neg += int(neg_local.size)
        offset += int(arr.size)

    if total_pos == 0 and total_neg == 0:
        return np.empty(0, dtype=np.int64)

    if total_pos == 0:
        pos_budget = 0
        neg_budget = min(total_neg, max_p)
    elif total_neg == 0:
        neg_budget = 0
        pos_budget = min(total_pos, max_p)
    else:
        half = max_p // 2
        if total_pos < half:
            pos_budget = total_pos
            neg_budget = min(total_neg, max_p - pos_budget)
        elif total_neg < (max_p - half):
            neg_budget = total_neg
            pos_budget = min(total_pos, max_p - neg_budget)
        else:
            pos_budget = half
            neg_budget = max_p - half

    rng = np.random.default_rng(int(seed))
    chosen_parts = _allocate_balanced_indices(pos_pools, pos_budget, rng)
    chosen_parts.extend(_allocate_balanced_indices(neg_pools, neg_budget, rng))

    if not chosen_parts:
        return np.empty(0, dtype=np.int64)

    sel = np.concatenate(chosen_parts).astype(np.int64, copy=False)
    rng.shuffle(sel)
    return sel


class _TorchPatchMLP:
    """Picklable PyTorch 3-hidden-layer MLP classifier supporting CUDA GPU & CPU."""

    def __init__(
        self,
        in_features: int,
        hidden_layers: Tuple[int, ...] = (128, 64, 32),
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        dropout: float = 0.2,
        epochs: int = 60,
        batch_size: int = 1024,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.in_features = int(in_features)
        self.hidden_layers = tuple(int(h) for h in hidden_layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.requested_device = str(device)
        self.training_device: str = "cpu"
        self.state_dict_cpu: Optional[dict[str, Any]] = None
        self._net: Any = None
        self._runtime_device: Optional[str] = None
        self.classes_ = np.array([0, 1], dtype=np.int64)

    @staticmethod
    def resolve_device(requested: str = "auto") -> str:
        import torch

        req = str(requested).strip().lower()
        if req == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if req.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return req

    def _build_net(self) -> Any:
        import torch.nn as nn

        layers: list[Any] = []
        dim = self.in_features
        for idx, h in enumerate(self.hidden_layers):
            layers.append(nn.Linear(dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            if self.dropout > 0.0 and idx < len(self.hidden_layers) - 1:
                layers.append(nn.Dropout(self.dropout))
            dim = h
        layers.append(nn.Linear(dim, 1))
        return nn.Sequential(*layers)

    def _ensure_net_loaded(self) -> Tuple[Any, str]:
        import torch

        target_dev = self.resolve_device(self.requested_device)
        if self._net is None:
            self._net = self._build_net()
            if self.state_dict_cpu is not None:
                self._net.load_state_dict(self.state_dict_cpu)
            self._net.to(target_dev)
            self._net.eval()
            self._runtime_device = target_dev
        elif self._runtime_device != target_dev:
            self._net.to(target_dev)
            self._net.eval()
            self._runtime_device = target_dev
        return self._net, target_dev

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_TorchPatchMLP":
        import torch
        import torch.nn as nn
        from sklearn.model_selection import StratifiedShuffleSplit

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        dev = self.resolve_device(self.requested_device)
        if dev.startswith("cuda") and torch.cuda.is_available():
            gpu_idx = torch.cuda.current_device()
            self.training_device = f"{dev} ({torch.cuda.get_device_name(gpu_idx)})"
        else:
            self.training_device = "cpu"

        net = self._build_net().to(dev)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)

        counts = np.bincount(y_np.astype(np.int64), minlength=2)
        use_val = len(y_np) >= 200 and int(counts.min()) >= 20
        if use_val:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=self.seed)
            tr_idx, va_idx = next(sss.split(X_np, y_np.astype(np.int64)))
            X_tr, y_tr = X_np[tr_idx], y_np[tr_idx]
            X_va, y_va = X_np[va_idx], y_np[va_idx]
        else:
            X_tr, y_tr = X_np, y_np
            X_va, y_va = None, None

        tr_pos = float(np.sum(y_tr == 1.0))
        tr_neg = float(np.sum(y_tr == 0.0))
        pos_w_val = min(50.0, tr_neg / max(tr_pos, 1.0))
        pos_weight = torch.tensor([pos_w_val], dtype=torch.float32, device=dev)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        x_tr_t = torch.from_numpy(X_tr).to(dev, non_blocking=False)
        y_tr_t = torch.from_numpy(y_tr).to(dev, non_blocking=False)
        if X_va is not None and y_va is not None:
            x_va_t = torch.from_numpy(X_va).to(dev, non_blocking=False)
            y_va_t = torch.from_numpy(y_va).to(dev, non_blocking=False)
        else:
            x_va_t, y_va_t = None, None

        bs = max(32, min(self.batch_size, len(X_tr)))
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        best_val = float("inf")
        best_state: Optional[dict[str, Any]] = None
        patience = 10
        no_improve = 0

        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(x_tr_t.shape[0], generator=gen).to(dev)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, x_tr_t.shape[0], bs):
                idx = perm[start : start + bs]
                xb = x_tr_t[idx]
                yb = y_tr_t[idx]
                optimizer.zero_grad(set_to_none=True)
                logits = net(xb).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().item())
                n_batches += 1
            scheduler.step()

            if x_va_t is not None and y_va_t is not None:
                net.eval()
                with torch.no_grad():
                    val_logits = net(x_va_t).squeeze(-1)
                    val_loss = float(criterion(val_logits, y_va_t).item())
                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break
            else:
                avg_loss = epoch_loss / max(n_batches, 1)
                if avg_loss < best_val - 1e-5:
                    best_val = avg_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        self.state_dict_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.to(dev)
        net.eval()
        self._net = net
        self._runtime_device = dev
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        net, dev = self._ensure_net_loaded()
        X_np = np.asarray(X, dtype=np.float32)
        if X_np.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        probs_list: list[np.ndarray] = []
        bs = max(1024, self.batch_size * 4)
        net.eval()
        with torch.no_grad():
            for start in range(0, X_np.shape[0], bs):
                xb = torch.from_numpy(X_np[start : start + bs]).to(dev)
                p1 = torch.sigmoid(net(xb).squeeze(-1)).detach().cpu().numpy().astype(np.float32)
                probs_list.append(p1)
        pos = np.concatenate(probs_list, axis=0)
        neg = 1.0 - pos
        return np.stack([neg, pos], axis=1).astype(np.float32)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_net"] = None
        state["_runtime_device"] = None
        return state


class PatchScorer:
    """Stage 2 patch-level forensic anomaly classifier with feature standardization."""

    SUPPORTED_MODELS = ("lightgbm", "logreg", "mlp")

    def __init__(
        self,
        model_type: str = "lightgbm",
        seed: int = 42,
        device: str = "auto",
        **kwargs: Any,
    ) -> None:
        mtype = model_type.lower().strip()
        if mtype not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model_type={model_type!r}. Choose from {self.SUPPORTED_MODELS}."
            )
        self.model_type: str = mtype
        self.seed: int = int(seed)
        self.device: str = str(device)
        self.kwargs: dict[str, Any] = dict(kwargs)
        self.scaler = StandardScaler()
        self.model: Any = None
        self._is_fitted: bool = False
        self._constant_prob: Optional[float] = None
        self.n_features_in_: Optional[int] = None
        self.training_device: str = "cpu"
        self.backend_name: str = mtype

    def _build_model(self, n_samples: int, min_class_count: int, n_features: int) -> Any:
        if self.model_type == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError as exc:
                raise ImportError(
                    "lightgbm is required for PatchScorer(model_type='lightgbm'). "
                    "Install it via `pip install lightgbm`."
                ) from exc

            params = {
                "n_estimators": 150,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": 6,
                "min_child_samples": 40,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 0.0,
                "class_weight": "balanced",
                "random_state": self.seed,
                "n_jobs": 1,
                "verbose": -1,
            }
            params.update(self.kwargs)
            self.training_device = "cpu"
            self.backend_name = "lightgbm"
            return lgb.LGBMClassifier(**params)

        if self.model_type == "logreg":
            params = {
                "C": 1.0,
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": self.seed,
            }
            params.update(self.kwargs)
            self.training_device = "cpu"
            self.backend_name = "logreg"
            return LogisticRegression(**params)

        use_torch = bool(self.kwargs.get("use_torch", True))
        if use_torch:
            try:
                import torch  # noqa: F401

                hidden = tuple(self.kwargs.get("hidden_layer_sizes", (128, 64, 32)))
                epochs = int(self.kwargs.get("epochs", self.kwargs.get("max_iter", 60)))
                lr = float(self.kwargs.get("lr", self.kwargs.get("learning_rate_init", 1e-3)))
                wd = float(self.kwargs.get("weight_decay", self.kwargs.get("alpha", 5e-4)))
                dropout = float(self.kwargs.get("dropout", 0.2))
                batch_size = int(self.kwargs.get("batch_size", 1024))
                mlp = _TorchPatchMLP(
                    in_features=n_features,
                    hidden_layers=hidden,
                    lr=lr,
                    weight_decay=wd,
                    dropout=dropout,
                    epochs=epochs,
                    batch_size=batch_size,
                    seed=self.seed,
                    device=self.device,
                )
                resolved_dev = _TorchPatchMLP.resolve_device(self.device)
                self.backend_name = "pytorch_cuda_mlp" if resolved_dev.startswith("cuda") else "pytorch_cpu_mlp"
                return mlp
            except ImportError:
                pass

        # Fallback CPU 3-hidden-layer MLP when PyTorch is unavailable.
        sk_kwargs = {
            k: v
            for k, v in self.kwargs.items()
            if k not in ("use_torch", "epochs", "lr", "weight_decay", "dropout")
        }
        params = {
            "hidden_layer_sizes": (128, 64, 32),
            "activation": "relu",
            "alpha": float(self.kwargs.get("weight_decay", self.kwargs.get("alpha", 5e-4))),
            "learning_rate_init": 1e-3,
            "max_iter": 200,
            "early_stopping": n_samples >= 200 and min_class_count >= 20,
            "random_state": self.seed,
        }
        params.update(sk_kwargs)
        self.training_device = "cpu"
        self.backend_name = "sklearn_mlp"
        return MLPClassifier(**params)

    @staticmethod
    def _sanitize_features(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array (N, D), got shape {arr.shape}")
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _balance_mlp_samples(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Moderately upsample minority class for MLP stability on <=5% edit masks."""
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        if pos_idx.size == 0 or neg_idx.size == 0:
            return X, y
        minor_idx, major_idx = (
            (pos_idx, neg_idx) if pos_idx.size < neg_idx.size else (neg_idx, pos_idx)
        )
        target_minor = min(major_idx.size // 2, max(minor_idx.size, 256))
        if minor_idx.size >= target_minor:
            return X, y
        rng = np.random.default_rng(self.seed)
        extra_idx = rng.choice(minor_idx, size=target_minor - minor_idx.size, replace=True)
        keep_idx = np.concatenate([np.arange(len(y)), extra_idx])
        rng.shuffle(keep_idx)
        return X[keep_idx], y[keep_idx]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PatchScorer":
        """Fit patch scorer, automatically filtering out ``y == -1`` patches."""
        X_arr = self._sanitize_features(X)
        y_flat = np.asarray(y).reshape(-1)
        if X_arr.shape[0] != y_flat.shape[0]:
            raise ValueError(
                f"Feature rows ({X_arr.shape[0]}) and labels ({y_flat.shape[0]}) must match"
            )

        valid_mask = y_flat != -1
        X_valid = X_arr[valid_mask]
        y_valid = y_flat[valid_mask].astype(np.int64)
        if X_valid.shape[0] == 0:
            raise ValueError("No valid training patches remain after filtering out y == -1.")

        unique_labels = np.unique(y_valid)
        if not np.all(np.isin(unique_labels, [0, 1])):
            raise ValueError(f"Valid patch labels must be in {{0, 1}}, got {unique_labels}")

        self.n_features_in_ = int(X_valid.shape[1])
        X_scaled = self.scaler.fit_transform(X_valid)

        if unique_labels.size == 1:
            self._constant_prob = float(unique_labels[0])
            self.model = None
            self._is_fitted = True
            return self

        self._constant_prob = None
        if self.model_type == "mlp":
            X_fit, y_fit = self._balance_mlp_samples(X_scaled, y_valid)
        else:
            X_fit, y_fit = X_scaled, y_valid

        counts = np.bincount(y_fit, minlength=2)
        self.model = self._build_model(
            n_samples=len(y_fit),
            min_class_count=int(counts.min()),
            n_features=self.n_features_in_,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*does not have valid feature names.*",
                category=UserWarning,
            )
            self.model.fit(X_fit, y_fit)
        self.training_device = str(getattr(self.model, "training_device", self.training_device))
        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive-class probability per patch as ``(N,)`` float32 in ``[0, 1]``."""
        if not self._is_fitted:
            raise RuntimeError("PatchScorer must be fitted before calling predict_proba.")
        X_arr = self._sanitize_features(X)
        if X_arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)

        if self._constant_prob is not None:
            return np.full(X_arr.shape[0], self._constant_prob, dtype=np.float32)

        X_scaled = self.scaler.transform(X_arr)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*does not have valid feature names.*",
                category=UserWarning,
            )
            probs = self.model.predict_proba(X_scaled)
        classes = getattr(self.model, "classes_", np.array([0, 1]))
        if 1 in classes:
            pos_col = int(np.where(classes == 1)[0][0])
            scores = probs[:, pos_col]
        else:
            scores = np.zeros(X_arr.shape[0], dtype=np.float32)
        return np.clip(scores, 0.0, 1.0).astype(np.float32)

    def predict_patch_map(
        self, X: np.ndarray, grid_shape: Tuple[int, int]
    ) -> np.ndarray:
        """Predict spatial patch score map of shape ``(Gh, Gw)`` float32 in ``[0, 1]``."""
        gh, gw = int(grid_shape[0]), int(grid_shape[1])
        probs = self.predict_proba(X)
        if probs.shape[0] != gh * gw:
            raise ValueError(
                f"Expected {gh * gw} patch predictions for grid_shape={(gh, gw)}, "
                f"got {probs.shape[0]}"
            )
        return probs.reshape(gh, gw).astype(np.float32)

    def save(self, path: Union[str, Path]) -> Path:
        """Persist fitted PatchScorer to disk using joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PatchScorer":
        """Load a persisted PatchScorer from disk."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected PatchScorer instance in {path}, got {type(obj)}")
        return obj
