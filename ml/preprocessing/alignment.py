"""Strict geospatial pair validation, overlap checking, and reprojection alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import box

from ml.preprocessing.exceptions import PairAlignmentError
from ml.preprocessing.validators import RasterMetadata, ValidationLimits, validate_geotiff

RESAMPLING_MODES: dict[str, Resampling] = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
}


@dataclass(frozen=True)
class AlignmentConfig:
    """Rules and tolerances for aligning Image B onto Image A's grid."""

    min_overlap_ratio: float = 0.60
    expected_bands: int | None = None
    min_resolution_m: float | None = None
    max_resolution_m: float | None = None
    max_shift_m: float | None = None
    resampling: str = "bilinear"


@dataclass(frozen=True)
class AlignmentReport:
    """Summary of pair compatibility and alignment output."""

    crs: str
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    resolution_m: tuple[float, float]
    overlap_ratio_a: float
    overlap_ratio_b: float
    overlap_area_m2: float
    reprojected: bool


def resolve_metric_crs(crs_str: str, bounds: tuple[float, float, float, float]) -> CRS:
    """Return a projected metric CRS (choosing UTM when input CRS is geographic)."""
    crs = CRS.from_user_input(crs_str)
    if crs.is_projected:
        return crs

    lon = (bounds[0] + bounds[2]) / 2.0
    lat = (bounds[1] + bounds[3]) / 2.0
    if crs.to_epsg() != 4326:
        to_wgs84 = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
        lon, lat = to_wgs84.transform(lon, lat)

    utm_zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    utm_zone = max(1, min(60, utm_zone))
    epsg = (32600 if lat >= 0.0 else 32700) + utm_zone
    return CRS.from_epsg(epsg)


def _bounds_in_crs(
    bounds: tuple[float, float, float, float],
    src_crs: CRS,
    dst_crs: CRS,
) -> tuple[float, float, float, float]:
    """Transform bounding box to dst_crs."""
    if src_crs == dst_crs:
        return bounds
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def _transform_coords(coords: np.ndarray) -> np.ndarray:
        tx, ty = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((tx, ty))

    geom = shapely.transform(box(*bounds), _transform_coords)
    minx, miny, maxx, maxy = geom.bounds
    return (float(minx), float(miny), float(maxx), float(maxy))


def _resolution_in_meters(meta: RasterMetadata, metric_crs: CRS) -> tuple[float, float]:
    """Estimate pixel resolution (x, y) in meters without computing area in degrees."""
    src_crs = CRS.from_user_input(meta.crs)
    if src_crs.is_projected and src_crs == metric_crs:
        unit_factor = src_crs.axis_info[0].unit_conversion_factor or 1.0
        return (meta.resolution_x * unit_factor, meta.resolution_y * unit_factor)

    with rasterio.io.MemoryFile() as _:
        dst_transform, dst_width, dst_height = calculate_default_transform(
            src_crs,
            metric_crs,
            meta.width,
            meta.height,
            *meta.bounds,
        )
    if dst_width <= 0 or dst_height <= 0:
        raise PairAlignmentError(
            "Unable to project raster resolution into metric CRS.",
            hint="Verify both GeoTIFFs have valid spatial bounds and CRS.",
        )
    return (abs(float(dst_transform.a)), abs(float(dst_transform.e)))


def _check_model_compatibility(
    meta_a: RasterMetadata,
    meta_b: RasterMetadata,
    res_a_m: tuple[float, float],
    res_b_m: tuple[float, float],
    cfg: AlignmentConfig,
) -> None:
    """Validate band counts and ground resolution against target configuration."""
    if meta_a.band_count != meta_b.band_count:
        raise PairAlignmentError(
            f"Band count mismatch between Image A ({meta_a.band_count}) "
            f"and Image B ({meta_b.band_count}).",
            hint="Both images must contain the same spectral bands in the same order.",
        )

    if cfg.expected_bands is not None and meta_a.band_count != cfg.expected_bands:
        raise PairAlignmentError(
            f"Images have {meta_a.band_count} bands, but selected configuration expects "
            f"{cfg.expected_bands}.",
            hint="Select a compatible model or provide imagery matching the expected bands.",
        )

    for label, (rx, ry) in (("Image A", res_a_m), ("Image B", res_b_m)):
        avg_res = (rx + ry) / 2.0
        if cfg.min_resolution_m is not None and avg_res < cfg.min_resolution_m:
            raise PairAlignmentError(
                f"{label} resolution ({avg_res:.2f} m) is finer than minimum allowed "
                f"{cfg.min_resolution_m:.2f} m.",
                hint="Choose a high-resolution model for sub-meter imagery.",
            )
        if cfg.max_resolution_m is not None and avg_res > cfg.max_resolution_m:
            raise PairAlignmentError(
                f"{label} resolution ({avg_res:.2f} m) is coarser than maximum allowed "
                f"{cfg.max_resolution_m:.2f} m.",
                hint="Use imagery within the model's supported ground resolution range.",
            )


def align_image_pair(
    image_a_path: Path,
    image_b_path: Path,
    output_b_path: Path,
    *,
    config: AlignmentConfig | None = None,
    limits: ValidationLimits | None = None,
) -> AlignmentReport:
    """Validate overlap/compatibility and reproject Image B onto Image A's exact grid."""
    cfg = config or AlignmentConfig()
    if cfg.resampling not in RESAMPLING_MODES:
        raise PairAlignmentError(
            f"Unsupported resampling mode '{cfg.resampling}'.",
            hint="Use one of: nearest, bilinear, cubic.",
        )

    meta_a = validate_geotiff(image_a_path, limits=limits)
    meta_b = validate_geotiff(image_b_path, limits=limits)

    crs_a = CRS.from_user_input(meta_a.crs)
    crs_b = CRS.from_user_input(meta_b.crs)
    metric_crs = resolve_metric_crs(meta_a.crs, meta_a.bounds)

    res_a_m = _resolution_in_meters(meta_a, metric_crs)
    res_b_m = _resolution_in_meters(meta_b, metric_crs)
    _check_model_compatibility(meta_a, meta_b, res_a_m, res_b_m, cfg)

    bounds_a_m = _bounds_in_crs(meta_a.bounds, crs_a, metric_crs)
    bounds_b_m = _bounds_in_crs(meta_b.bounds, crs_b, metric_crs)

    poly_a = box(*bounds_a_m)
    poly_b = box(*bounds_b_m)
    area_a = poly_a.area
    area_b = poly_b.area
    if area_a <= 0 or area_b <= 0:
        raise PairAlignmentError(
            "Image footprint has zero spatial area.",
            hint="Verify georeferencing bounds for both images.",
        )

    intersection_area = poly_a.intersection(poly_b).area
    overlap_ratio_a = intersection_area / area_a
    overlap_ratio_b = intersection_area / area_b
    min_overlap = min(overlap_ratio_a, overlap_ratio_b)

    if intersection_area <= 0.0:
        raise PairAlignmentError(
            "Image A and Image B do not spatially overlap (0% overlap).",
            hint="Upload two GeoTIFFs covering the same geographic area.",
        )

    if min_overlap < cfg.min_overlap_ratio:
        raise PairAlignmentError(
            f"Spatial overlap ({min_overlap * 100:.1f}%) is below required threshold "
            f"({cfg.min_overlap_ratio * 100:.1f}%).",
            hint="Ensure both images cover substantially the same region.",
        )

    if cfg.max_shift_m is not None:
        centroid_shift = poly_a.centroid.distance(poly_b.centroid)
        if centroid_shift > cfg.max_shift_m:
            raise PairAlignmentError(
                f"Center shift ({centroid_shift:.1f} m) exceeds configured limit "
                f"({cfg.max_shift_m:.1f} m).",
                hint="Check registration/georeferencing of both scenes.",
            )

    resampling_enum = RESAMPLING_MODES[cfg.resampling]
    output_b_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(image_a_path) as src_a, rasterio.open(image_b_path) as src_b:
        reprojected = (
            src_a.crs != src_b.crs
            or src_a.transform != src_b.transform
            or src_a.width != src_b.width
            or src_a.height != src_b.height
        )

        dst_nodata = src_b.nodata if src_b.nodata is not None else src_a.nodata
        profile = src_a.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            driver="GTiff",
            dtype=src_b.dtypes[0],
            count=src_b.count,
            crs=src_a.crs,
            transform=src_a.transform,
            width=src_a.width,
            height=src_a.height,
            nodata=dst_nodata,
            compress="lzw",
            tiled=src_a.width >= 256 and src_a.height >= 256,
        )
        if profile["tiled"]:
            profile.update(blockxsize=256, blockysize=256)

        with rasterio.open(output_b_path, "w", **profile) as dst:
            for band_idx in range(1, src_b.count + 1):
                dst_arr = np.empty((src_a.height, src_a.width), dtype=src_b.dtypes[0])
                reproject(
                    source=rasterio.band(src_b, band_idx),
                    destination=dst_arr,
                    src_transform=src_b.transform,
                    src_crs=src_b.crs,
                    src_nodata=src_b.nodata,
                    dst_transform=src_a.transform,
                    dst_crs=src_a.crs,
                    dst_nodata=dst_nodata,
                    resampling=resampling_enum,
                )
                dst.write(dst_arr, band_idx)

    return AlignmentReport(
        crs=meta_a.crs,
        width=meta_a.width,
        height=meta_a.height,
        transform=meta_a.transform,
        resolution_m=res_a_m,
        overlap_ratio_a=float(overlap_ratio_a),
        overlap_ratio_b=float(overlap_ratio_b),
        overlap_area_m2=float(intersection_area),
        reprojected=reprojected,
    )
