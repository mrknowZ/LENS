"""Stage 3: Anti-dilution patch-to-image pooling mechanisms."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from lens import extract_patches_grid, prepare_image_no_resample


def compute_patch_texture_weights(
    image: np.ndarray,
    patch_size: int = 8,
) -> np.ndarray:
    """Compute per-patch Sobel gradient energy weights ``(Gh, Gw)`` float32.

    A small positive floor is added so completely uniform regions receive equal
    non-zero weights instead of causing zero-division in weighted pooling.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    rgb, _ = prepare_image_no_resample(image, target_size=None, patch_size=patch_size)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = gx * gx + gy * gy

    patches, (gh, gw) = extract_patches_grid(grad_energy, patch_size=patch_size)
    mean_energy = patches.reshape(patches.shape[0], -1).mean(axis=1)
    weights = np.maximum(mean_energy, 0.0) + 1e-4
    return weights.reshape(gh, gw).astype(np.float32)


def _flatten_scores(score_map: np.ndarray) -> np.ndarray:
    scores = np.asarray(score_map, dtype=np.float64).ravel()
    return np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)


class _BasePooling:
    """Base interface for Stage 3 patch-to-image score poolers."""

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        raise NotImplementedError

    def __call__(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        return self.pool(score_map=score_map, image=image, patch_size=patch_size)


class MeanPooling(_BasePooling):
    """Global average pooling baseline (vulnerable to evidence dilution)."""

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        scores = _flatten_scores(score_map)
        if scores.size == 0:
            return 0.0
        return float(np.mean(scores))


class MaxPooling(_BasePooling):
    """Maximum patch score pooling."""

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        scores = _flatten_scores(score_map)
        if scores.size == 0:
            return 0.0
        return float(np.max(scores))


class TopKPooling(_BasePooling):
    """Order-statistic Top-k mean pooling for anti-dilution detection."""

    def __init__(self, alpha: float = 0.05) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        scores = _flatten_scores(score_map)
        n = scores.size
        if n == 0:
            return 0.0
        k = max(1, int(np.ceil(self.alpha * n)))
        sorted_scores = np.sort(scores)[::-1]
        return float(np.mean(sorted_scores[:k]))


class TextureWeightedTopKPooling(_BasePooling):
    """Top-k pooling weighted by per-patch Sobel gradient energy."""

    def __init__(self, alpha: float = 0.05) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        scores = _flatten_scores(score_map)
        n = scores.size
        if n == 0:
            return 0.0
        k = max(1, int(np.ceil(self.alpha * n)))
        top_idx = np.argsort(scores)[::-1][:k]

        if image is None:
            weights = np.ones(n, dtype=np.float64)
        else:
            w_grid = compute_patch_texture_weights(image, patch_size=patch_size)
            weights = w_grid.ravel().astype(np.float64)
            if weights.size != n:
                if score_map.ndim == 2:
                    w_resized = cv2.resize(
                        w_grid,
                        (score_map.shape[1], score_map.shape[0]),
                        interpolation=cv2.INTER_AREA,
                    )
                    weights = w_resized.ravel().astype(np.float64)
                else:
                    raise ValueError(
                        f"Texture weight count ({weights.size}) does not match "
                        f"score_map length ({n})"
                    )

        w_top = weights[top_idx]
        s_top = scores[top_idx]
        return float(np.sum(w_top * s_top) / (np.sum(w_top) + 1e-8))


class SmoothedTopKPooling(_BasePooling):
    """Spatially smoothed Top-k mean pooling to suppress isolated background spikes."""

    def __init__(
        self,
        alpha: float = 0.25,
        blur_ksize: int = 3,
        sigma: float = 1.0,
    ) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if int(blur_ksize) < 0:
            raise ValueError(f"blur_ksize must be non-negative, got {blur_ksize}")
        if float(sigma) < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        self.alpha = float(alpha)
        self.blur_ksize = int(blur_ksize)
        self.sigma = float(sigma)

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        arr = np.asarray(score_map, dtype=np.float64)
        if arr.size == 0:
            return 0.0
        # Sanitize NaNs/Infs before spatial smoothing so bad entries do not bleed into neighbors.
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.ndim == 2 and self.blur_ksize >= 3:
            k = self.blur_ksize if (self.blur_ksize % 2 == 1) else (self.blur_ksize + 1)
            arr = cv2.GaussianBlur(
                arr,
                (k, k),
                sigmaX=self.sigma,
                sigmaY=self.sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
        scores = _flatten_scores(arr)
        n = scores.size
        if n == 0:
            return 0.0
        k_top = max(1, int(np.ceil(self.alpha * n)))
        sorted_scores = np.sort(scores)[::-1]
        return float(np.mean(sorted_scores[:k_top]))


class HybridMeanTopKPooling(_BasePooling):
    """Convex combination of global MeanPooling and SmoothedTopKPooling."""

    def __init__(
        self,
        alpha: float = 0.25,
        mean_weight: float = 0.5,
        blur_ksize: int = 3,
        sigma: float = 1.0,
    ) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if not (0.0 <= float(mean_weight) <= 1.0):
            raise ValueError(f"mean_weight must be in [0, 1], got {mean_weight}")
        if int(blur_ksize) < 0:
            raise ValueError(f"blur_ksize must be non-negative, got {blur_ksize}")
        if float(sigma) < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        self.alpha = float(alpha)
        self.mean_weight = float(mean_weight)
        self.blur_ksize = int(blur_ksize)
        self.sigma = float(sigma)
        self._mean_pooler = MeanPooling()
        self._smoothed_pooler = SmoothedTopKPooling(
            alpha=self.alpha,
            blur_ksize=self.blur_ksize,
            sigma=self.sigma,
        )

    def pool(
        self,
        score_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        patch_size: int = 8,
    ) -> float:
        mean_score = self._mean_pooler.pool(score_map, image=image, patch_size=patch_size)
        topk_score = self._smoothed_pooler.pool(score_map, image=image, patch_size=patch_size)
        return float(self.mean_weight * mean_score + (1.0 - self.mean_weight) * topk_score)


def make_pooler(
    method: str = "topk",
    alpha: float = 0.05,
    blur_ksize: int = 3,
    mean_weight: float = 0.5,
    sigma: float = 1.0,
) -> _BasePooling:
    """Instantiate a Stage 3 patch-to-image pooler by method name."""
    key = method.lower().strip()
    if key == "mean":
        return MeanPooling()
    if key == "max":
        return MaxPooling()
    if key in ("topk", "top_k"):
        return TopKPooling(alpha=alpha)
    if key in ("texture_weighted_topk", "texture_topk"):
        return TextureWeightedTopKPooling(alpha=alpha)
    if key in ("smoothed_topk", "smoothed_top_k"):
        return SmoothedTopKPooling(alpha=alpha, blur_ksize=blur_ksize, sigma=sigma)
    if key in ("hybrid_mean_topk", "hybrid_mean_top_k", "hybrid"):
        return HybridMeanTopKPooling(
            alpha=alpha,
            mean_weight=mean_weight,
            blur_ksize=blur_ksize,
            sigma=sigma,
        )
    raise ValueError(
        f"Unknown pooling method={method!r}. "
        "Expected one of 'mean', 'max', 'topk', 'texture_weighted_topk', "
        "'smoothed_topk', 'hybrid_mean_topk'."
    )


def pool_patch_scores(
    score_map: np.ndarray,
    method: str = "topk",
    alpha: float = 0.05,
    image: Optional[np.ndarray] = None,
    patch_size: int = 8,
    blur_ksize: int = 3,
    mean_weight: float = 0.5,
    sigma: float = 1.0,
) -> float:
    """Pool a patch anomaly map into a scalar image-level anomaly score."""
    pooler = make_pooler(
        method=method,
        alpha=alpha,
        blur_ksize=blur_ksize,
        mean_weight=mean_weight,
        sigma=sigma,
    )
    return pooler.pool(score_map=score_map, image=image, patch_size=patch_size)
