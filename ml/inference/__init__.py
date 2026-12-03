"""Public inference API for URBANMIND (with lazy heavy-ML imports)."""

from __future__ import annotations

from typing import Any

from ml.inference.qc import LIMITATIONS_NOTE
from ml.preprocessing.exceptions import (
    GeospatialValidationError,
    PairAlignmentError,
    PreprocessingError,
)
from ml.preprocessing.validators import (
    RasterMetadata,
    ValidationLimits,
    validate_client_filename,
    validate_geotiff,
)

__all__ = [
    "AreaMetrics",
    "GeospatialValidationError",
    "InferenceConfig",
    "InferenceResult",
    "LIMITATIONS_NOTE",
    "MaskBundle",
    "PairAlignmentError",
    "PolygonFeature",
    "PreprocessingError",
    "QCThresholds",
    "QCWarning",
    "RasterMetadata",
    "ValidationLimits",
    "apply_optional_ndvi_filter",
    "build_pair_masks",
    "build_qc_report",
    "compute_area_metrics",
    "extract_polygons",
    "load_model_from_card",
    "load_verified_model_card",
    "make_blend_window",
    "predict_tiled_probability",
    "remove_small_regions",
    "run_inference",
    "save_mask_rasters",
    "save_prediction_geotiffs",
    "validate_client_filename",
    "validate_geotiff",
    "write_qc_json",
]


def __getattr__(name: str) -> Any:  # noqa: PLR0911
    """Lazily expose heavy PyTorch/Geo inference symbols without slowing down validation."""
    if name in {"make_blend_window", "predict_tiled_probability"}:
        from ml.inference import blending

        return getattr(blending, name)
    if name in {"MaskBundle", "build_pair_masks", "save_mask_rasters"}:
        from ml.inference import masking

        return getattr(masking, name)
    if name in {"AreaMetrics", "compute_area_metrics"}:
        from ml.inference import measurement

        return getattr(measurement, name)
    if name in {
        "InferenceConfig",
        "InferenceResult",
        "load_model_from_card",
        "load_verified_model_card",
        "run_inference",
    }:
        from ml.inference import pipeline

        return getattr(pipeline, name)
    if name in {
        "PolygonFeature",
        "apply_optional_ndvi_filter",
        "extract_polygons",
        "remove_small_regions",
        "save_prediction_geotiffs",
    }:
        from ml.inference import postprocessing

        return getattr(postprocessing, name)
    if name in {"QCThresholds", "QCWarning", "build_qc_report", "write_qc_json"}:
        from ml.inference import qc

        return getattr(qc, name)
    raise AttributeError(f"module 'ml.inference' has no attribute {name!r}")
