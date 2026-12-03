"""Isolated worker subprocess entrypoint for GeoTIFF parsing and ML inference."""

from __future__ import annotations

import json
import resource
import sys
from datetime import date
from pathlib import Path
from typing import Any

from ml.inference import (
    PreprocessingError,
    ValidationLimits,
    validate_geotiff,
)


def _apply_resource_limits(cpu_seconds: int, max_file_bytes: int) -> None:
    """Apply POSIX CPU and output file size limits inside the child process."""
    if cpu_seconds > 0:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    if max_file_bytes > 0:
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))


def _handle_validate(payload: dict[str, Any]) -> dict[str, Any]:
    limits_raw = payload.get("limits", {})
    limits = ValidationLimits(
        max_file_size_bytes=int(limits_raw.get("max_file_size_bytes", 512 * 1024 * 1024)),
        max_width=int(limits_raw.get("max_width", 20_000)),
        max_height=int(limits_raw.get("max_height", 20_000)),
        max_bands=int(limits_raw.get("max_bands", 16)),
        max_decompression_ratio=float(limits_raw.get("max_decompression_ratio", 100.0)),
    )
    meta = validate_geotiff(
        Path(payload["path"]),
        limits=limits,
        content_type=payload.get("content_type"),
        base_dir=Path(payload["base_dir"]) if payload.get("base_dir") else None,
    )
    return {
        "width": meta.width,
        "height": meta.height,
        "band_count": meta.band_count,
        "dtype": meta.dtype,
        "crs": meta.crs,
        "resolution_x": meta.resolution_x,
        "resolution_y": meta.resolution_y,
        "bounds": list(meta.bounds),
        "nodata_value": meta.nodata_value,
        "acquisition_date": meta.acquisition_date.isoformat() if meta.acquisition_date else None,
        "file_size_bytes": meta.file_size_bytes,
    }


def _handle_infer(payload: dict[str, Any]) -> dict[str, Any]:
    from ml.inference import InferenceConfig, run_inference

    cfg_raw = payload["config"]
    cfg = InferenceConfig(
        model_name=str(cfg_raw["model_name"]),
        model_version=str(cfg_raw["model_version"]),
        normalization_mode=str(cfg_raw["normalization_mode"]),
        bands=tuple(cfg_raw["bands"]),
        threshold=float(cfg_raw["threshold"]),
        min_overlap_ratio=float(cfg_raw.get("min_overlap_ratio", 0.60)),
        min_resolution_m=cfg_raw.get("min_resolution_m"),
        max_resolution_m=cfg_raw.get("max_resolution_m"),
        min_region_pixels=int(cfg_raw.get("min_region_pixels", 4)),
        min_polygon_area_ha=float(cfg_raw.get("min_polygon_area_ha", 0.01)),
        simplify_tolerance_m=float(cfg_raw.get("simplify_tolerance_m", 2.0)),
        ndvi_filter_enabled=bool(cfg_raw.get("ndvi_filter_enabled", False)),
    )
    limits_raw = payload.get("limits", {})
    limits = ValidationLimits(
        max_file_size_bytes=int(limits_raw.get("max_file_size_bytes", 512 * 1024 * 1024)),
        max_width=int(limits_raw.get("max_width", 20_000)),
        max_height=int(limits_raw.get("max_height", 20_000)),
        max_bands=int(limits_raw.get("max_bands", 16)),
        max_decompression_ratio=float(limits_raw.get("max_decompression_ratio", 100.0)),
    )
    date_a = (
        date.fromisoformat(payload["acquisition_date_a"])
        if payload.get("acquisition_date_a")
        else None
    )
    date_b = (
        date.fromisoformat(payload["acquisition_date_b"])
        if payload.get("acquisition_date_b")
        else None
    )

    result = run_inference(
        Path(payload["image_a_path"]),
        Path(payload["image_b_path"]),
        Path(payload["output_dir"]),
        config=cfg,
        model_card_path=Path(payload["model_card_path"]),
        scl_a_path=Path(payload["scl_a_path"]) if payload.get("scl_a_path") else None,
        scl_b_path=Path(payload["scl_b_path"]) if payload.get("scl_b_path") else None,
        acquisition_date_a=date_a,
        acquisition_date_b=date_b,
        limits=limits,
    )

    return {
        "changed_ha": result.area_metrics.changed_ha,
        "valid_area_ha": result.area_metrics.valid_area_ha,
        "percent_change": result.area_metrics.percent_change,
        "mean_changed_probability": result.area_metrics.mean_changed_probability,
        "mean_valid_probability": result.area_metrics.mean_valid_probability,
        "prob_raster_path": str(result.probability_tif_path),
        "binary_raster_path": str(result.binary_tif_path),
        "qc_json_path": str(result.qc_json_path),
        "warnings": result.qc_report.get("warnings", []),
        "polygons": [
            {
                "geometry_geojson": json.dumps(poly.geometry_geojson),
                "geometry_wkt": poly.geometry_wkt,
                "area_ha": poly.area_ha,
                "mean_probability": poly.mean_probability,
            }
            for poly in result.polygons
        ],
    }


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
        _apply_resource_limits(
            int(request.get("cpu_seconds", 240)),
            int(request.get("max_file_bytes", 1024 * 1024 * 1024)),
        )
        action = request["action"]
        if action == "validate":
            data = _handle_validate(request["payload"])
        elif action == "infer":
            data = _handle_infer(request["payload"])
        else:
            raise ValueError(f"Unknown worker action: {action}")
        sys.stdout.write(json.dumps({"ok": True, "data": data}))
        return 0
    except PreprocessingError as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "code": "validation_failed",
                    "message": exc.message,
                    "hint": exc.hint,
                }
            )
        )
        return 1
    except Exception as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "code": "worker_error",
                    "message": f"Restricted raster worker failed ({type(exc).__name__}).",
                    "hint": "Verify input rasters and model card configuration.",
                }
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
