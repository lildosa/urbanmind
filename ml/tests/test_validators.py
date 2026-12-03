"""Unit and security tests for GeoTIFF validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin

from ml.preprocessing.exceptions import GeospatialValidationError
from ml.preprocessing.validators import (
    ValidationLimits,
    ensure_safe_path,
    validate_client_filename,
    validate_geotiff,
)


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = "EPSG:32644",
    transform: Affine | None = None,
    nodata: float | None = None,
    compress: str | None = None,
    tags: dict[str, str] | None = None,
) -> Path:
    bands, height, width = data.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": bands,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform
        if transform is not None
        else from_origin(400000.0, 1450000.0, 10.0, 10.0),
        "nodata": nodata,
    }
    if compress is not None:
        profile["compress"] = compress

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if tags:
            dst.update_tags(**tags)
    return path


def test_validate_geotiff_extracts_metadata(tmp_path: Path) -> None:
    arr = np.full((4, 32, 48), 1500, dtype=np.uint16)
    tif_path = _write_geotiff(
        tmp_path / "valid_chennai.tif",
        arr,
        nodata=0,
        tags={"ACQUISITION_DATE": "2025-02-15"},
    )

    meta = validate_geotiff(tif_path, content_type="image/tiff")
    assert meta.width == 48
    assert meta.height == 32
    assert meta.band_count == 4
    assert meta.dtype == "uint16"
    assert meta.crs == "EPSG:32644"
    assert meta.resolution_x == pytest.approx(10.0)
    assert meta.resolution_y == pytest.approx(10.0)
    assert meta.nodata_value == pytest.approx(0.0)
    assert str(meta.acquisition_date) == "2025-02-15"


def test_rejects_traversal_filenames_and_symlinks(tmp_path: Path) -> None:
    for bad_name in ("../secret.tif", "/etc/passwd.tif", "dir\\file.tif", "a\x00b.tif", "bad.png"):
        with pytest.raises(GeospatialValidationError):
            validate_client_filename(bad_name)

    target = _write_geotiff(tmp_path / "real.tif", np.ones((3, 16, 16), dtype=np.uint8))
    link_path = tmp_path / "link.tif"
    link_path.symlink_to(target)

    with pytest.raises(GeospatialValidationError, match="Symbolic links"):
        validate_geotiff(link_path)

    outside = tmp_path / "outside.tif"
    _write_geotiff(outside, np.ones((3, 16, 16), dtype=np.uint8))
    allowed_dir = tmp_path / "uploads"
    allowed_dir.mkdir()
    with pytest.raises(GeospatialValidationError, match="outside the allowed directory"):
        ensure_safe_path(outside, base_dir=allowed_dir)


def test_rejects_wrong_extension_mime_and_malformed_tiff(tmp_path: Path) -> None:
    arr = np.ones((3, 16, 16), dtype=np.uint8)
    valid_tif = _write_geotiff(tmp_path / "scene.tif", arr)

    with pytest.raises(GeospatialValidationError, match="MIME"):
        validate_geotiff(valid_tif, content_type="image/png")

    wrong_ext = tmp_path / "scene.png"
    wrong_ext.write_bytes(valid_tif.read_bytes())
    with pytest.raises(GeospatialValidationError, match="extension"):
        validate_geotiff(wrong_ext)

    malformed = tmp_path / "malformed.tif"
    malformed.write_bytes(b"NOT_A_TIFF_HEADER_12345")
    with pytest.raises(GeospatialValidationError, match="TIFF"):
        validate_geotiff(malformed)

    corrupted_magic = tmp_path / "corrupt_body.tif"
    corrupted_magic.write_bytes(b"II*\x00" + b"\xff" * 32)
    with pytest.raises(GeospatialValidationError, match="malformed|corrupted"):
        validate_geotiff(corrupted_magic)


def test_rejects_decompression_bomb_and_oversized_dims(tmp_path: Path) -> None:
    zeros = np.ones((3, 512, 512), dtype=np.uint8)
    compressed_tif = _write_geotiff(tmp_path / "bomb.tif", zeros, compress="deflate")

    with pytest.raises(GeospatialValidationError, match="decompression bomb"):
        validate_geotiff(
            compressed_tif,
            limits=ValidationLimits(max_decompression_ratio=5.0),
        )

    with pytest.raises(GeospatialValidationError, match="exceed limit"):
        validate_geotiff(
            compressed_tif,
            limits=ValidationLimits(max_width=256, max_height=256),
        )

    with pytest.raises(GeospatialValidationError, match="exceeding limit"):
        validate_geotiff(
            compressed_tif,
            limits=ValidationLimits(max_bands=2),
        )


def test_rejects_missing_crs_missing_georef_all_nodata_and_nan_inf(tmp_path: Path) -> None:
    arr = np.ones((3, 16, 16), dtype=np.uint8)
    no_crs = _write_geotiff(tmp_path / "no_crs.tif", arr, crs=None)
    with pytest.raises(GeospatialValidationError, match="missing a Coordinate Reference System"):
        validate_geotiff(no_crs)

    no_georef = _write_geotiff(tmp_path / "no_georef.tif", arr, transform=Affine.identity())
    with pytest.raises(GeospatialValidationError, match="no georeferencing"):
        validate_geotiff(no_georef)

    all_nodata = _write_geotiff(
        tmp_path / "all_nodata.tif",
        np.full((3, 16, 16), 255, dtype=np.uint8),
        nodata=255,
    )
    with pytest.raises(GeospatialValidationError, match="no valid finite data"):
        validate_geotiff(all_nodata)

    nan_only = _write_geotiff(
        tmp_path / "nan_only.tif",
        np.full((3, 16, 16), np.nan, dtype=np.float32),
    )
    with pytest.raises(GeospatialValidationError, match="no valid finite data"):
        validate_geotiff(nan_only)

    has_inf = np.ones((3, 16, 16), dtype=np.float32)
    has_inf[0, 0, 0] = np.inf
    inf_tif = _write_geotiff(tmp_path / "has_inf.tif", has_inf)
    with pytest.raises(GeospatialValidationError, match="non-finite"):
        validate_geotiff(inf_tif)
