"""Unit and security tests for pair alignment and overlap checking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from ml.preprocessing.alignment import AlignmentConfig, align_image_pair, resolve_metric_crs
from ml.preprocessing.exceptions import PairAlignmentError


def _create_raster(
    path: Path,
    *,
    width: int = 64,
    height: int = 64,
    bands: int = 4,
    crs: str = "EPSG:32644",
    origin_x: float = 400000.0,
    origin_y: float = 1450000.0,
    pixel_size: float = 10.0,
    nodata: float | None = 0.0,
    fill_value: int = 1200,
) -> Path:
    data = np.full((bands, height, width), fill_value, dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=bands,
        dtype="uint16",
        crs=crs,
        transform=from_origin(origin_x, origin_y, pixel_size, pixel_size),
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


def test_resolve_metric_crs_selects_utm_44n_for_chennai_wgs84() -> None:
    metric = resolve_metric_crs("EPSG:4326", (80.18, 12.90, 80.26, 12.98))
    assert metric.to_epsg() == 32644


def test_align_reprojects_image_b_across_crs_and_preserves_grid(tmp_path: Path) -> None:
    img_a = _create_raster(
        tmp_path / "a_utm.tif", width=40, height=40, origin_x=400000.0, origin_y=1450000.0
    )

    # Create Image B in EPSG:4326 covering the same Chennai UTM 44N footprint
    to_wgs84 = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True)
    left, top = to_wgs84.transform(400000.0, 1450000.0)
    right, bottom = to_wgs84.transform(400400.0, 1449600.0)
    px_x = (right - left) / 40.0
    px_y = (top - bottom) / 40.0
    img_b_wgs84 = tmp_path / "b_wgs84.tif"
    with rasterio.open(
        img_b_wgs84,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=4,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(left, top, px_x, px_y),
        nodata=0,
    ) as dst:
        dst.write(np.full((4, 40, 40), 1400, dtype=np.uint16))

    aligned_b = tmp_path / "b_aligned.tif"
    report = align_image_pair(
        img_a,
        img_b_wgs84,
        aligned_b,
        config=AlignmentConfig(expected_bands=4, min_resolution_m=5.0, max_resolution_m=20.0),
    )

    assert report.reprojected is True
    assert report.overlap_ratio_a > 0.95
    with rasterio.open(img_a) as src_a, rasterio.open(aligned_b) as src_b:
        assert src_b.crs == src_a.crs
        assert src_b.transform == src_a.transform
        assert src_b.width == src_a.width
        assert src_b.height == src_a.height
        assert src_b.nodata == 0


def test_align_rejects_zero_and_insufficient_overlap(tmp_path: Path) -> None:
    img_a = _create_raster(
        tmp_path / "a.tif", width=40, height=40, origin_x=400000.0, origin_y=1450000.0
    )
    img_b_far = _create_raster(
        tmp_path / "b_far.tif",
        width=40,
        height=40,
        origin_x=410000.0,
        origin_y=1450000.0,
    )

    with pytest.raises(PairAlignmentError, match="do not spatially overlap"):
        align_image_pair(img_a, img_b_far, tmp_path / "out_far.tif")

    # Shift right by 200 m (half of 400 m width) -> 50% overlap (< 60% default)
    img_b_half = _create_raster(
        tmp_path / "b_half.tif",
        width=40,
        height=40,
        origin_x=400200.0,
        origin_y=1450000.0,
    )
    with pytest.raises(PairAlignmentError, match="below required threshold"):
        align_image_pair(img_a, img_b_half, tmp_path / "out_half.tif")


def test_align_rejects_band_and_resolution_mismatch(tmp_path: Path) -> None:
    img_a = _create_raster(tmp_path / "a.tif", bands=4, pixel_size=10.0)
    img_b_3band = _create_raster(tmp_path / "b3.tif", bands=3, pixel_size=10.0)

    with pytest.raises(PairAlignmentError, match="Band count mismatch"):
        align_image_pair(img_a, img_b_3band, tmp_path / "out_band.tif")

    img_b_4band = _create_raster(tmp_path / "b4.tif", bands=4, pixel_size=10.0)
    with pytest.raises(PairAlignmentError, match="expects 6"):
        align_image_pair(
            img_a,
            img_b_4band,
            tmp_path / "out_cfg_band.tif",
            config=AlignmentConfig(expected_bands=6),
        )

    with pytest.raises(PairAlignmentError, match="coarser than maximum"):
        align_image_pair(
            img_a,
            img_b_4band,
            tmp_path / "out_res.tif",
            config=AlignmentConfig(max_resolution_m=2.0),
        )
