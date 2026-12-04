"""Data loading, controlled edit generation, and evaluation degradation transforms."""

from __future__ import annotations

import importlib
from typing import Any

from data_pipeline.datasets import (
    SampleRecord,
    VALID_TRIAGE_CLASSES,
    assign_area_bin,
    build_local_camera_benchmark,
    compute_mask_area_ratio,
    load_autosplice,
    load_cocoglide,
    load_controlled_edits,
    load_opensdid_stream,
    split_by_source_image_id,
)
from data_pipeline.degradations import (
    apply_degradation,
    apply_gaussian_blur,
    apply_illumination_shift,
    apply_jpeg_compression,
    apply_mask_occlusion,
    apply_rotation,
    apply_sensor_noise,
)


def __getattr__(name: str) -> Any:
    if name in {"generate_constrained_mask", "generate_controlled_edits"}:
        _gce = importlib.import_module("data_pipeline.generate_controlled_edits")
        return getattr(_gce, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SampleRecord",
    "VALID_TRIAGE_CLASSES",
    "assign_area_bin",
    "build_local_camera_benchmark",
    "compute_mask_area_ratio",
    "load_autosplice",
    "load_cocoglide",
    "load_controlled_edits",
    "load_opensdid_stream",
    "split_by_source_image_id",
    "generate_constrained_mask",
    "generate_controlled_edits",
    "apply_degradation",
    "apply_gaussian_blur",
    "apply_illumination_shift",
    "apply_jpeg_compression",
    "apply_mask_occlusion",
    "apply_rotation",
    "apply_sensor_noise",
]
