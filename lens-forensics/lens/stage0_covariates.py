"""Stage 0: Intake forensic covariates and quality/provenance checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from lens import load_config, load_rgb_image

# Standard IJG/JPEG luminance quantization table in row-major raster order.
_STD_LUMA_QT = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float32,
)


def _build_ijg_tables() -> np.ndarray:
    """Precompute standard IJG luminance quantization tables for QF 1..100."""
    tables = np.empty((100, 64), dtype=np.float32)
    for q in range(1, 101):
        scale = 5000 // q if q < 50 else 200 - 2 * q
        qt = np.floor((_STD_LUMA_QT * scale + 50.0) / 100.0)
        tables[q - 1] = np.clip(qt, 1.0, 255.0)
    return tables


_IJG_TABLES = _build_ijg_tables()
_C2PA_MARKERS = (b"c2pa", b"jumb", b"jumd")
_EXIF_SOFTWARE_TAG = 0x0131  # 305


@dataclass
class Stage0Covariates:
    """Intake quality, provenance, and degradation covariates for an image."""

    has_exif: bool
    has_c2pa: bool
    exif_tags_count: int
    software_tag: Optional[str]
    jpeg_qf: float
    laplacian_var: float
    wavelet_noise_mad: float
    chroma_blockiness: float
    quality_warning: bool
    warning_reasons: List[str]

    def to_vector(self) -> np.ndarray:
        """Return numerical quality covariate vector (4,) float32."""
        return np.array(
            [
                float(self.jpeg_qf),
                float(self.laplacian_var),
                float(self.wavelet_noise_mad),
                float(self.chroma_blockiness),
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all covariates into a JSON-compatible dictionary."""
        return {
            "has_exif": bool(self.has_exif),
            "has_c2pa": bool(self.has_c2pa),
            "exif_tags_count": int(self.exif_tags_count),
            "software_tag": self.software_tag,
            "jpeg_qf": float(self.jpeg_qf),
            "laplacian_var": float(self.laplacian_var),
            "wavelet_noise_mad": float(self.wavelet_noise_mad),
            "chroma_blockiness": float(self.chroma_blockiness),
            "quality_warning": bool(self.quality_warning),
            "warning_reasons": list(self.warning_reasons),
        }


def _contains_c2pa_marker(payload: bytes) -> bool:
    """Return True if bytes contain C2PA or JUMBF box identifiers."""
    if not payload:
        return False
    lower = payload.lower()
    return any(marker in lower for marker in _C2PA_MARKERS)


def _scan_file_c2pa(path: Path, img: Image.Image) -> bool:
    """Inspect PIL metadata, APP segments, and file headers/trailers for C2PA/JUMBF."""
    for key, val in (getattr(img, "info", {}) or {}).items():
        key_bytes = str(key).encode("utf-8", errors="ignore")
        if isinstance(val, (bytes, bytearray)):
            val_bytes = bytes(val)
        else:
            val_bytes = str(val).encode("utf-8", errors="ignore")
        if _contains_c2pa_marker(key_bytes) or _contains_c2pa_marker(val_bytes):
            return True

    for marker_name, segment_bytes in getattr(img, "applist", []) or []:
        if str(marker_name).upper() == "APP11" and _contains_c2pa_marker(segment_bytes):
            return True
        if _contains_c2pa_marker(segment_bytes):
            return True

    try:
        raw = path.read_bytes()
    except OSError:
        return False

    if raw.startswith(b"\xff\xd8"):
        # For JPEG, inspect metadata before Start-Of-Scan (0xFFDA) and any trailer after EOI (0xFFD9)
        # to avoid false positives inside entropy-coded scan data.
        sos_idx = raw.find(b"\xff\xda")
        head = raw if sos_idx == -1 else raw[:sos_idx]
        if _contains_c2pa_marker(head):
            return True
        eoi_idx = raw.rfind(b"\xff\xd9")
        if eoi_idx != -1 and eoi_idx + 2 < len(raw):
            if _contains_c2pa_marker(raw[eoi_idx + 2 :]):
                return True
        return False

    return _contains_c2pa_marker(raw)


def _extract_pil_metadata(
    img: Image.Image, path: Optional[Path] = None
) -> Tuple[bool, bool, int, Optional[str], Optional[float]]:
    """Extract EXIF stats, C2PA flag, software tag, and header-based JPEG QF."""
    exif = img.getexif()
    exif_tags_count = int(len(exif)) if exif is not None else 0
    has_exif = exif_tags_count > 0

    software_raw = exif.get(_EXIF_SOFTWARE_TAG) if exif is not None else None
    if software_raw is None and getattr(img, "info", None):
        software_raw = img.info.get("Software") or img.info.get("software")
    software_tag: Optional[str] = None
    if software_raw is not None:
        cleaned = str(software_raw).strip("\x00 ").strip()
        if cleaned:
            software_tag = cleaned

    if path is not None:
        has_c2pa = _scan_file_c2pa(path, img)
    else:
        has_c2pa = False
        for key, val in (getattr(img, "info", {}) or {}).items():
            key_b = str(key).encode("utf-8", errors="ignore")
            val_b = val if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8", errors="ignore")
            if _contains_c2pa_marker(key_b) or _contains_c2pa_marker(bytes(val_b)):
                has_c2pa = True
                break

    qt_qf: Optional[float] = None
    quant = getattr(img, "quantization", None)
    if isinstance(quant, dict) and 0 in quant:
        obs = np.asarray(quant[0], dtype=np.float32)
        if obs.size == 64:
            if np.all(obs <= 1.0):
                qt_qf = 100.0
            else:
                mae = np.mean(np.abs(_IJG_TABLES - obs[None, :]), axis=1)
                qt_qf = float(np.argmin(mae) + 1)

    return has_exif, has_c2pa, exif_tags_count, software_tag, qt_qf


def _compute_blockiness_ratio(channel: np.ndarray) -> float:
    """Compute 8x8 block boundary gradient ratio vs interior gradients."""
    h, w = channel.shape
    bh = np.arange(7, w - 1, 8)
    bv = np.arange(7, h - 1, 8)
    if bh.size == 0 or bv.size == 0:
        return 1.0

    dh = np.abs(channel[:, 1:] - channel[:, :-1])
    dv = np.abs(channel[1:, :] - channel[:-1, :])

    mh = np.ones(dh.shape[1], dtype=bool)
    mh[bh] = False
    mv = np.ones(dv.shape[0], dtype=bool)
    mv[bv] = False
    if not np.any(mh) or not np.any(mv):
        return 1.0

    # Offset by 0.5 intensity units so smooth gradients and flat regions stay stable.
    rh = (float(np.mean(dh[:, bh])) + 0.5) / (float(np.mean(dh[:, mh])) + 0.5)
    rv = (float(np.mean(dv[bv, :])) + 0.5) / (float(np.mean(dv[mv, :])) + 0.5)
    return 0.5 * (rh + rv)


def _estimate_blind_jpeg_qf(luma: np.ndarray) -> float:
    """Estimate JPEG QF in [10, 100] monotonically from 8x8 block discontinuity."""
    ratio = _compute_blockiness_ratio(luma)
    excess = max(0.0, ratio - 1.0)
    qf = 10.0 + 90.0 / (1.0 + (excess / 0.56) ** 1.7)
    return float(np.clip(qf, 10.0, 100.0))


def _compute_haar_noise_mad(luma: np.ndarray) -> float:
    """Estimate noise floor sigma via orthonormal 2D Haar HH subband MAD / 0.6745."""
    h_even = (luma.shape[0] // 2) * 2
    w_even = (luma.shape[1] // 2) * 2
    if h_even < 2 or w_even < 2:
        return 0.0
    g = luma[:h_even, :w_even]
    hh = 0.5 * (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2])
    return float(np.median(np.abs(hh)) / 0.6745)


def extract_stage0_covariates(
    image_or_path: Union[str, Path, np.ndarray, Image.Image],
    config: Optional[Dict[str, Any]] = None,
) -> Stage0Covariates:
    """Extract Stage 0 metadata provenance and blind signal-quality covariates.

    Never downsamples or resizes the image to 224x224.
    """
    if config is None:
        config = load_config()
    s0_cfg = config.get("stage0_covariates", config) if isinstance(config, dict) else {}
    min_jpeg_qf = float(s0_cfg.get("min_jpeg_qf", 40.0))
    min_laplacian_var = float(s0_cfg.get("min_laplacian_var", 15.0))

    has_exif = False
    has_c2pa = False
    exif_tags_count = 0
    software_tag: Optional[str] = None
    qt_qf: Optional[float] = None

    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        with Image.open(path) as img:
            has_exif, has_c2pa, exif_tags_count, software_tag, qt_qf = _extract_pil_metadata(img, path=path)
            transposed = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.ascontiguousarray(np.asarray(transposed, dtype=np.uint8))
    elif isinstance(image_or_path, Image.Image):
        has_exif, has_c2pa, exif_tags_count, software_tag, qt_qf = _extract_pil_metadata(image_or_path)
        rgb = load_rgb_image(image_or_path)
    else:
        rgb = load_rgb_image(image_or_path)

    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    luma = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    jpeg_qf = qt_qf if qt_qf is not None else _estimate_blind_jpeg_qf(luma)
    laplacian_var = float(np.var(cv2.Laplacian(luma, cv2.CV_32F)))
    wavelet_noise_mad = _compute_haar_noise_mad(luma)
    cr_ratio = _compute_blockiness_ratio(cr)
    cb_ratio = _compute_blockiness_ratio(cb)
    chroma_blockiness = float(max(0.0, 0.5 * (cr_ratio + cb_ratio) - 1.0))

    warning_reasons: List[str] = []
    if jpeg_qf < min_jpeg_qf:
        warning_reasons.append(f"Low estimated JPEG QF ({jpeg_qf:.1f} < {min_jpeg_qf:.1f})")
    if laplacian_var < min_laplacian_var:
        warning_reasons.append(
            f"Low Laplacian variance / blur ({laplacian_var:.2f} < {min_laplacian_var:.2f})"
        )

    return Stage0Covariates(
        has_exif=has_exif,
        has_c2pa=has_c2pa,
        exif_tags_count=exif_tags_count,
        software_tag=software_tag,
        jpeg_qf=float(np.nan_to_num(jpeg_qf, nan=50.0, posinf=100.0, neginf=10.0)),
        laplacian_var=float(np.nan_to_num(laplacian_var, nan=0.0, posinf=1e6, neginf=0.0)),
        wavelet_noise_mad=float(np.nan_to_num(wavelet_noise_mad, nan=0.0, posinf=255.0, neginf=0.0)),
        chroma_blockiness=float(np.nan_to_num(chroma_blockiness, nan=0.0, posinf=100.0, neginf=0.0)),
        quality_warning=len(warning_reasons) > 0,
        warning_reasons=warning_reasons,
    )
