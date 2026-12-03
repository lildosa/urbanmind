"""Postprocessing: region filtering, optional NDVI filter, GeoTIFFs, and GeoJSON polygons."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
import shapely
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask, shapes
from shapely.geometry import mapping, shape

from ml.preprocessing.alignment import resolve_metric_crs


@dataclass(frozen=True)
class PolygonFeature:
    """Extracted and validated change polygon."""

    geometry_geojson: dict[str, Any]
    geometry_wkt: str
    area_ha: float
    mean_probability: float


def remove_small_regions(binary_mask: np.ndarray, *, min_pixels: int) -> np.ndarray:
    """Remove 8-connected foreground components smaller than min_pixels."""
    if min_pixels <= 1:
        return (binary_mask > 0).astype(np.uint8)

    src = (binary_mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(src, connectivity=8)
    cleaned = np.zeros_like(src, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_pixels:
            cleaned[labels == label_id] = 1
    return cleaned


def apply_optional_ndvi_filter(
    binary_mask: np.ndarray,
    image_a_path: Path,
    aligned_b_path: Path,
    *,
    red_band_index: int = 3,
    nir_band_index: int = 4,
    min_ndvi_drop: float = 0.15,
) -> np.ndarray:
    """Optional vegetation-loss filter (off by default): keep pixels where NDVI dropped."""
    with rasterio.open(image_a_path) as src_a, rasterio.open(aligned_b_path) as src_b:
        if src_a.count < max(red_band_index, nir_band_index):
            return binary_mask
        red_a = src_a.read(red_band_index).astype(np.float32)
        nir_a = src_a.read(nir_band_index).astype(np.float32)
        red_b = src_b.read(red_band_index).astype(np.float32)
        nir_b = src_b.read(nir_band_index).astype(np.float32)

    ndvi_a = (nir_a - red_a) / (nir_a + red_a + 1e-6)
    ndvi_b = (nir_b - red_b) / (nir_b + red_b + 1e-6)
    ndvi_drop = ndvi_a - ndvi_b
    return ((binary_mask > 0) & (ndvi_drop >= min_ndvi_drop)).astype(np.uint8)


def save_prediction_geotiffs(
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    valid_mask: np.ndarray,
    reference_path: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save probability.tif and binary.tif preserving CRS, transform, and nodata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prob_path = output_dir / "probability.tif"
    bin_path = output_dir / "binary.tif"

    with rasterio.open(reference_path) as ref:
        base_profile = ref.profile.copy()
        base_profile.pop("blockxsize", None)
        base_profile.pop("blockysize", None)
        base_profile.update(
            driver="GTiff",
            count=1,
            compress="lzw",
            tiled=ref.width >= 256 and ref.height >= 256,
        )
        if base_profile["tiled"]:
            base_profile.update(blockxsize=256, blockysize=256)

    prob_out = np.full(prob_map.shape, -1.0, dtype=np.float32)
    valid_finite = valid_mask & np.isfinite(prob_map)
    prob_out[valid_finite] = prob_map[valid_finite].astype(np.float32)

    prob_profile = {**base_profile, "dtype": "float32", "nodata": -1.0}
    with rasterio.open(prob_path, "w", **prob_profile) as dst:
        dst.write(prob_out, 1)

    bin_out = np.full(binary_mask.shape, 255, dtype=np.uint8)
    bin_out[valid_mask] = (binary_mask[valid_mask] > 0).astype(np.uint8)

    bin_profile = {**base_profile, "dtype": "uint8", "nodata": 255}
    with rasterio.open(bin_path, "w", **bin_profile) as dst:
        dst.write(bin_out, 1)

    return prob_path, bin_path


def _transform_geometry(geom: shapely.Geometry, src_crs: CRS, dst_crs: CRS) -> shapely.Geometry:
    """Reproject a Shapely geometry between two CRSs."""
    if src_crs == dst_crs:
        return geom
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def _fn(coords: np.ndarray) -> np.ndarray:
        tx, ty = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((tx, ty))

    return shapely.transform(geom, _fn)


def extract_polygons(
    binary_mask: np.ndarray,
    prob_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    src_crs: str,
    src_transform: Affine,
    bounds: tuple[float, float, float, float],
    min_area_ha: float = 0.01,
    simplify_tolerance_m: float = 2.0,
    geojson_output_path: Path | None = None,
) -> list[PolygonFeature]:
    """Extract, validate, simplify, and measure change polygons; optionally write GeoJSON."""
    src_crs_obj = CRS.from_user_input(src_crs)
    metric_crs = resolve_metric_crs(src_crs, bounds)
    wgs84_crs = CRS.from_epsg(4326)

    fg_mask = ((binary_mask > 0) & valid_mask).astype(np.uint8)
    features: list[PolygonFeature] = []
    geojson_features: list[dict[str, Any]] = []

    for geom_dict, value in shapes(fg_mask, mask=fg_mask == 1, transform=src_transform):
        if int(value) != 1:
            continue
        raw_geom = shape(geom_dict)
        repaired_src = shapely.make_valid(raw_geom)
        if repaired_src.is_empty:
            continue

        metric_geom = _transform_geometry(repaired_src, src_crs_obj, metric_crs)
        if simplify_tolerance_m > 0:
            metric_geom = metric_geom.simplify(simplify_tolerance_m, preserve_topology=True)
        metric_geom = shapely.make_valid(metric_geom)
        area_ha = float(metric_geom.area) / 10_000.0
        if area_ha < min_area_ha:
            continue

        inside_mask = geometry_mask(
            [mapping(repaired_src)],
            out_shape=prob_map.shape,
            transform=src_transform,
            invert=True,
        )
        probs = prob_map[inside_mask & valid_mask & np.isfinite(prob_map)]
        mean_prob = float(np.mean(probs)) if probs.size > 0 else 0.0

        wgs84_geom = _transform_geometry(metric_geom, metric_crs, wgs84_crs)
        geom_geojson = mapping(wgs84_geom)
        features.append(
            PolygonFeature(
                geometry_geojson=geom_geojson,
                geometry_wkt=metric_geom.wkt,
                area_ha=area_ha,
                mean_probability=mean_prob,
            )
        )
        geojson_features.append(
            {
                "type": "Feature",
                "geometry": geom_geojson,
                "properties": {
                    "area_ha": round(area_ha, 6),
                    "mean_probability": round(mean_prob, 6),
                },
            }
        )

    if geojson_output_path is not None:
        geojson_output_path.parent.mkdir(parents=True, exist_ok=True)
        collection = {
            "type": "FeatureCollection",
            "features": geojson_features,
        }
        geojson_output_path.write_text(json.dumps(collection, indent=2), encoding="utf-8")

    return features
