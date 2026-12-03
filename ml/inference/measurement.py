"""Metric UTM area and model-predicted probability calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from affine import Affine
from pyproj import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject

from ml.preprocessing.alignment import resolve_metric_crs


@dataclass(frozen=True)
class AreaMetrics:
    """Measured area and model-predicted probability summary."""

    metric_crs: str
    changed_m2: float
    valid_area_m2: float
    changed_ha: float
    valid_area_ha: float
    percent_change: float
    mean_changed_probability: float | None
    mean_valid_probability: float | None


def compute_area_metrics(
    binary_mask: np.ndarray,
    prob_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    src_crs: str,
    src_transform: Affine,
    bounds: tuple[float, float, float, float],
) -> AreaMetrics:
    """Compute changed_ha and percent_change strictly in a projected metric UTM CRS."""
    crs_obj = CRS.from_user_input(src_crs)
    metric_crs = resolve_metric_crs(src_crs, bounds)
    height, width = binary_mask.shape

    if crs_obj.is_projected and crs_obj == metric_crs:
        unit_factor = crs_obj.axis_info[0].unit_conversion_factor or 1.0
        pixel_area_m2 = abs(float(src_transform.a) * float(src_transform.e)) * (unit_factor**2)
        valid_metric = valid_mask.astype(bool)
        changed_metric = (binary_mask > 0) & valid_metric
    else:
        dst_transform, dst_width, dst_height = calculate_default_transform(
            crs_obj,
            metric_crs,
            width,
            height,
            *bounds,
        )
        unit_factor = metric_crs.axis_info[0].unit_conversion_factor or 1.0
        pixel_area_m2 = abs(float(dst_transform.a) * float(dst_transform.e)) * (unit_factor**2)

        valid_u8 = np.zeros((dst_height, dst_width), dtype=np.uint8)
        changed_u8 = np.zeros((dst_height, dst_width), dtype=np.uint8)

        reproject(
            source=valid_mask.astype(np.uint8),
            destination=valid_u8,
            src_transform=src_transform,
            src_crs=crs_obj,
            dst_transform=dst_transform,
            dst_crs=metric_crs,
            resampling=Resampling.nearest,
        )
        reproject(
            source=((binary_mask > 0) & valid_mask).astype(np.uint8),
            destination=changed_u8,
            src_transform=src_transform,
            src_crs=crs_obj,
            dst_transform=dst_transform,
            dst_crs=metric_crs,
            resampling=Resampling.nearest,
        )
        valid_metric = valid_u8 > 0
        changed_metric = (changed_u8 > 0) & valid_metric

    valid_pixel_count = int(np.count_nonzero(valid_metric))
    changed_pixel_count = int(np.count_nonzero(changed_metric))

    valid_area_m2 = float(valid_pixel_count * pixel_area_m2)
    changed_m2 = float(changed_pixel_count * pixel_area_m2)
    valid_area_ha = valid_area_m2 / 10_000.0
    changed_ha = changed_m2 / 10_000.0
    percent_change = (changed_area_m2_ratio(changed_m2, valid_area_m2)) * 100.0

    valid_probs = prob_map[valid_mask & np.isfinite(prob_map)]
    changed_probs = prob_map[(binary_mask > 0) & valid_mask & np.isfinite(prob_map)]

    mean_valid_prob = float(np.mean(valid_probs)) if valid_probs.size > 0 else None
    mean_changed_prob = float(np.mean(changed_probs)) if changed_probs.size > 0 else None

    return AreaMetrics(
        metric_crs=metric_crs.to_string(),
        changed_m2=changed_m2,
        valid_area_m2=valid_area_m2,
        changed_ha=changed_ha,
        valid_area_ha=valid_area_ha,
        percent_change=percent_change,
        mean_changed_probability=mean_changed_prob,
        mean_valid_probability=mean_valid_prob,
    )


def changed_area_m2_ratio(changed_m2: float, valid_area_m2: float) -> float:
    """Return changed / valid_area with zero-denominator guard."""
    if valid_area_m2 <= 0.0:
        return 0.0
    return changed_m2 / valid_area_m2
