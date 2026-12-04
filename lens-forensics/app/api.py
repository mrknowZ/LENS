"""FastAPI live inference server for LENS-Forensics."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile

from app import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_MODELS_DIR,
    load_or_bootstrap_artifacts,
    run_forensic_analysis,
    strip_internal_arrays,
)
from lens import load_config


def _get_models_dir() -> Path:
    env_dir = os.environ.get("LENS_MODELS_DIR")
    return Path(env_dir) if env_dir else DEFAULT_MODELS_DIR


def _get_c4_cache_path() -> Optional[Path]:
    env_c4 = os.environ.get("LENS_C4_CACHE_PATH")
    if env_c4:
        return Path(env_c4)
    default_c4 = DEFAULT_FEATURES_DIR / "c4_vae_features.npz"
    return default_c4 if default_c4.exists() else None


@asynccontextmanager
async def _lifespan(_: FastAPI):
    cfg = load_config()
    default_p = int(cfg.get("stage1_channels", {}).get("patch_size", 8))
    load_or_bootstrap_artifacts(models_dir=_get_models_dir(), patch_size=default_p, config=cfg)
    yield


app = FastAPI(
    title="LENS-Forensics API",
    description=(
        "Localized Evidence for Small-Area AI Edits: CPU-fast Stage 0-5 forensic "
        "screening, RGB-guided localization, and quality-Mondrian conformal triage."
    ),
    version="1.0.0",
    lifespan=_lifespan,
)


def _parse_optional_float(
    query_val: Optional[float],
    form_val: Any,
    name: str,
    low: Optional[float] = None,
    high: Optional[float] = None,
) -> Optional[float]:
    raw = query_val if query_val is not None else form_val
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid float for '{name}': {raw!r}") from exc
    if low is not None and val < low:
        raise HTTPException(status_code=422, detail=f"'{name}' must be >= {low}, got {val}")
    if high is not None and val > high:
        raise HTTPException(status_code=422, detail=f"'{name}' must be <= {high}, got {val}")
    return val


def _parse_optional_int(
    query_val: Optional[int],
    form_val: Any,
    name: str,
    allowed: Optional[tuple[int, ...]] = None,
    low: Optional[int] = None,
) -> Optional[int]:
    raw = query_val if query_val is not None else form_val
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = int(float(raw))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid integer for '{name}': {raw!r}") from exc
    if allowed is not None and val not in allowed:
        raise HTTPException(status_code=422, detail=f"'{name}' must be in {allowed}, got {val}")
    if low is not None and val < low:
        raise HTTPException(status_code=422, detail=f"'{name}' must be >= {low}, got {val}")
    return val


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service health, loaded Stage 2/5 model info, and enabled CPU channels."""
    cfg = load_config()
    default_p = int(cfg.get("stage1_channels", {}).get("patch_size", 8))
    artifacts = load_or_bootstrap_artifacts(
        models_dir=_get_models_dir(), patch_size=default_p, config=cfg
    )
    meta = artifacts["metadata"]
    c4_path = _get_c4_cache_path()
    return {
        "status": "ok",
        "project": cfg.get("project", {}).get("name", "LENS-Forensics"),
        "cpu_channels_enabled": list(
            cfg.get("stage1_channels", {}).get(
                "enabled_cpu", ["c1_npr", "c2_frequency", "c3_noise"]
            )
        ),
        "c4_cache_available": bool(c4_path is not None and c4_path.exists()),
        "model_info": {
            "loaded_from_disk": bool(artifacts.get("loaded_from_disk", False)),
            "source": meta.get("source", "unknown"),
            "model_type": meta.get("model_type", "lightgbm"),
            "patch_size": int(meta.get("patch_size", default_p)),
            "default_tau": float(meta.get("tau", 0.5)),
            "default_topk_alpha": float(meta.get("topk_alpha", 0.05)),
            "n_features": meta.get("n_features"),
        },
    }


@app.post("/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    tau: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    topk_alpha: Optional[float] = Query(default=None, gt=0.0, le=1.0),
    patch_size: Optional[int] = Query(default=None),
    min_component_area: Optional[int] = Query(default=None, ge=0),
    sample_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Run full Stage 0 -> Stage 5 forensic analysis on an uploaded image."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    form_data = await request.form()
    tau_val = _parse_optional_float(tau, form_data.get("tau"), "tau", low=0.0, high=1.0)
    alpha_val = _parse_optional_float(
        topk_alpha, form_data.get("topk_alpha"), "topk_alpha", low=1e-4, high=1.0
    )
    patch_val = _parse_optional_int(
        patch_size, form_data.get("patch_size"), "patch_size", allowed=(4, 8, 16)
    )
    min_area_val = _parse_optional_int(
        min_component_area,
        form_data.get("min_component_area"),
        "min_component_area",
        low=0,
    )
    sid_val = sample_id or (str(form_data.get("sample_id")) if form_data.get("sample_id") else None)

    try:
        cfg = load_config()
        result = run_forensic_analysis(
            image_input=raw_bytes,
            filename=file.filename,
            tau=tau_val,
            topk_alpha=alpha_val,
            patch_size=patch_val,
            min_component_area=min_area_val,
            models_dir=_get_models_dir(),
            config=cfg,
            c4_cache_path=_get_c4_cache_path(),
            sample_id=sid_val,
            include_base64=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or parameter: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forensic pipeline error: {exc}") from exc

    return strip_internal_arrays(result)
