"""Tests for D8 Chennai demo acquisition, stacking, and profiling helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts.acquire_sentinel import (
    CHENNAI_AOIS,
    build_stac_search_payload,
    stack_local_scl_band,
    stack_local_sentinel_bands,
)
from scripts.acquire_sentinel import main as acquire_main
from scripts.profile_inference import profile_pipeline


def _write_band(path: Path, value: int, *, size: int = 32, crs: str = "EPSG:32644") -> Path:
    arr = np.full((1, size, size), value, dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=1,
        dtype="uint16",
        crs=crs,
        transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(arr)
    return path


def test_build_stac_search_payload_filters_low_cloud_dry_season() -> None:
    bbox = CHENNAI_AOIS["omr_corridor"]
    payload = build_stac_search_payload(
        bbox,
        start_date="2022-01-15",
        end_date="2022-04-15",
        max_cloud_pct=10.0,
        limit=5,
    )

    assert payload["collections"] == ["sentinel-2-l2a"]
    assert payload["bbox"] == list(bbox)
    assert payload["datetime"] == "2022-01-15T00:00:00Z/2022-04-15T23:59:59Z"
    assert payload["query"] == {"eo:cloud_cover": {"lte": 10.0}}
    assert payload["limit"] == 5
    assert payload["sortby"] == [{"field": "properties.eo:cloud_cover", "direction": "asc"}]


def test_chennai_aois_are_valid_wgs84_bboxes() -> None:
    assert set(CHENNAI_AOIS) == {"omr_corridor", "sholinganallur", "perungudi_pallikaranai"}
    for min_lon, min_lat, max_lon, max_lat in CHENNAI_AOIS.values():
        assert -180.0 <= min_lon < max_lon <= 180.0
        assert -90.0 <= min_lat < max_lat <= 90.0
        # Sanity check that every AOI sits over Chennai, Tamil Nadu.
        assert 80.0 <= min_lon <= 80.4
        assert 12.7 <= min_lat <= 13.2


def test_stack_local_sentinel_bands_writes_utm_44n_multiband_geotiff(tmp_path: Path) -> None:
    band_paths = {
        band: _write_band(tmp_path / f"{band}.tif", value)
        for band, value in (("B02", 100), ("B03", 200), ("B04", 300), ("B08", 400))
    }
    output_tif = tmp_path / "stacked.tif"

    written = stack_local_sentinel_bands(
        band_paths,
        output_tif,
        bands=("B02", "B03", "B04", "B08"),
        acquisition_date="2022-02-01",
    )

    assert written == output_tif
    with rasterio.open(output_tif) as src:
        assert src.crs is not None
        assert src.crs.to_string() == "EPSG:32644"
        assert src.count == 4
        assert src.descriptions == ("B02", "B03", "B04", "B08")
        assert src.width == 32
        assert src.height == 32
        assert src.tags().get("ACQUISITION_DATE") == "2022-02-01"
        assert src.read(1)[0, 0] == 100
        assert src.read(4)[0, 0] == 400
        # Confirm the 10 m reference grid is preserved in projected metres.
        assert src.transform.a == pytest.approx(10.0)
        assert src.transform.e == pytest.approx(-10.0)


def test_stack_local_sentinel_bands_requires_reference_and_present_files(tmp_path: Path) -> None:
    band_paths = {
        band: _write_band(tmp_path / f"{band}.tif", 100) for band in ("B03", "B04", "B08")
    }

    with pytest.raises(FileNotFoundError, match="B02"):
        stack_local_sentinel_bands(band_paths, tmp_path / "out.tif")

    band_paths["B02"] = _write_band(tmp_path / "B02.tif", 100)
    with pytest.raises(FileNotFoundError, match="B11"):
        stack_local_sentinel_bands(
            band_paths,
            tmp_path / "out.tif",
            bands=("B02", "B03", "B04", "B11"),
        )


def test_stack_local_sentinel_bands_requires_present_reference_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="B02"):
        stack_local_sentinel_bands(
            {"B02": tmp_path / "missing_B02.tif"},
            tmp_path / "out.tif",
        )


def test_stack_local_scl_band_aligns_to_b02_grid(tmp_path: Path) -> None:
    b02 = _write_band(tmp_path / "B02.tif", 500, size=32, crs="EPSG:32644")
    # SCL is natively 20 m in UTM 30N; stacking must reproject it onto the B02 grid.
    scl_data = np.zeros((1, 16, 16), dtype=np.uint8)
    scl_data[:, :8, :8] = 8  # cloud class in the north-west quadrant
    scl_data[:, 8:, 8:] = 6  # water class in the south-east quadrant
    scl_path = tmp_path / "SCL_20m_wgs84.tif"
    with rasterio.open(
        scl_path,
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=1,
        dtype="uint8",
        crs="EPSG:32644",
        transform=from_origin(400000.0, 1450000.0, 20.0, 20.0),
        nodata=0,
    ) as dst:
        dst.write(scl_data)

    output_scl = tmp_path / "scl.tif"
    stack_local_scl_band(scl_path, b02, output_scl, acquisition_date="2022-02-01")

    with rasterio.open(output_scl) as src:
        assert src.count == 1
        assert src.width == 32
        assert src.height == 32
        assert src.transform.a == pytest.approx(10.0)
        assert src.descriptions == ("SCL",)
        assert src.tags().get("ACQUISITION_DATE") == "2022-02-01"
        arr = src.read(1)
        assert set(np.unique(arr)).issubset({0, 6, 8})
        assert arr.shape == (32, 32)


def test_cli_help_lists_scl_stacking_option(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["acquire_sentinel.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        acquire_main()
    assert exc.value.code == 0
    assert "--scl-output-tif" in capsys.readouterr().out


def test_cli_stacks_local_bands_and_scl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for band, value in (("B02", 100), ("B03", 200), ("B04", 300), ("B08", 400)):
        _write_band(raw_dir / f"{band}.tif", value)
    with rasterio.open(
        raw_dir / "SCL.tif",
        "w",
        driver="GTiff",
        width=32,
        height=32,
        count=1,
        dtype="uint8",
        crs="EPSG:32644",
        transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(np.full((1, 32, 32), 4, dtype=np.uint8))

    output_tif = tmp_path / "date_a.tif"
    scl_output_tif = tmp_path / "scl_a.tif"
    monkeypatch.setattr(
        "sys.argv",
        [
            "acquire_sentinel.py",
            "--from-local-dir",
            str(raw_dir),
            "--output-tif",
            str(output_tif),
            "--scl-output-tif",
            str(scl_output_tif),
            "--acquisition-date",
            "2022-02-01",
        ],
    )

    assert acquire_main() == 0
    assert output_tif.is_file()
    assert scl_output_tif.is_file()
    with rasterio.open(scl_output_tif) as src:
        assert src.dtypes[0] == "uint8"


def test_profile_pipeline_reports_latency_and_memory() -> None:
    summary = profile_pipeline(size=128, bands=3, batch_size=1)

    assert summary["raster_size"] == 128
    assert summary["bands"] == 3
    assert summary["batch_size"] == 1
    assert summary["device"] in {"cpu", "cuda"}
    assert summary["elapsed_seconds"] >= 0.0
    assert summary["peak_tracemalloc_mb"] > 0.0
    assert summary["valid_area_ha"] > 0.0
