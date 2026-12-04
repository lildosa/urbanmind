"""Unit tests for normalization, 256x256 tiling, dataset loaders, and manifests."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from ml.datasets.levir import discover_levir_samples
from ml.datasets.oscd import (
    OSCD_CORE_BANDS,
    discover_oscd_samples,
    resolve_oscd_splits,
    stack_oscd_city_bands,
)
from ml.preprocessing.exceptions import GeospatialValidationError, TilingError
from ml.preprocessing.manifests import (
    ManifestEntry,
    read_manifest,
    verify_no_split_leakage,
    write_manifest,
)
from ml.preprocessing.normalization import (
    LEVIR_RGB_NORMALIZATION,
    OSCD_S2_NORMALIZATION,
    normalize_pair,
)
from ml.preprocessing.tiling import (
    binarize_change_label,
    compute_tile_grid,
    tile_aligned_pair,
)
from scripts.download_levir import safe_extract_zip


def test_fixed_normalization_is_identical_across_dates() -> None:
    date_a = np.full((4, 16, 16), 2500, dtype=np.uint16)
    date_b = np.full((4, 16, 16), 5000, dtype=np.uint16)
    date_b[:, 0, 0] = 2500  # Identical reflectance pixel should normalize identically

    norm_a, norm_b = normalize_pair(date_a, date_b, OSCD_S2_NORMALIZATION)
    assert norm_a[0, 0, 0] == pytest.approx(0.25)
    assert norm_b[0, 1, 1] == pytest.approx(0.50)
    assert norm_b[0, 0, 0] == pytest.approx(norm_a[0, 0, 0])

    rgb_a = np.full((3, 8, 8), 255, dtype=np.uint8)
    rgb_b = np.zeros((3, 8, 8), dtype=np.uint8)
    valid_mask = np.ones((8, 8), dtype=bool)
    valid_mask[0, 0] = False
    out_a, out_b = normalize_pair(rgb_a, rgb_b, LEVIR_RGB_NORMALIZATION, valid_mask=valid_mask)
    assert out_a[0, 0, 0] == pytest.approx(0.0)
    assert out_b[0, 0, 0] == pytest.approx(0.0)
    assert out_a[0, 1, 1] != out_b[0, 1, 1]


def test_compute_tile_grid_and_tile_aligned_pair(tmp_path: Path) -> None:
    specs = compute_tile_grid(400, 300, tile_size=256, overlap=64)
    # stride = 192 -> y offsets [0, 192], x offsets [0, 192]
    assert [(s.y_off, s.x_off, s.valid_h, s.valid_w) for s in specs] == [
        (0, 0, 256, 256),
        (0, 192, 256, 108),
        (192, 0, 208, 256),
        (192, 192, 208, 108),
    ]

    def write_pair_tif(path: Path, value: int, bands: int = 4) -> None:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=300,
            height=400,
            count=bands,
            dtype="uint16",
            crs="EPSG:32644",
            transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
            nodata=0,
        ) as dst:
            dst.write(np.full((bands, 400, 300), value, dtype=np.uint16))

    a_tif = tmp_path / "a.tif"
    b_tif = tmp_path / "b.tif"
    lbl_tif = tmp_path / "label.tif"
    write_pair_tif(a_tif, 2000)
    write_pair_tif(b_tif, 4000)
    write_pair_tif(lbl_tif, 1, bands=1)

    tiles_dir = tmp_path / "tiles"
    records = tile_aligned_pair(
        a_tif,
        b_tif,
        tiles_dir,
        pair_id="chennai_test",
        label_path=lbl_tif,
        norm_config=OSCD_S2_NORMALIZATION,
    )
    assert len(records) == 4

    last_tile = np.load(records[-1]["tile_path"])
    assert last_tile["image_a"].shape == (4, 256, 256)
    assert last_tile["image_b"].shape == (4, 256, 256)
    assert last_tile["valid_mask"].shape == (256, 256)
    assert last_tile["label"].shape == (256, 256)
    assert bool(last_tile["valid_mask"][207, 107]) is True
    assert bool(last_tile["valid_mask"][208, 108]) is False


def test_levir_and_oscd_official_splits_and_manifest_leakage(tmp_path: Path) -> None:
    levir_root = tmp_path / "levir_cd"
    for split in ("train", "val", "test"):
        for sub in ("A", "B", "label"):
            d = levir_root / split / sub
            d.mkdir(parents=True)
            with rasterio.open(
                d / f"{split}_1.tif",
                "w",
                driver="GTiff",
                width=16,
                height=16,
                count=3 if sub != "label" else 1,
                dtype="uint8",
                crs="EPSG:3857",
                transform=from_origin(0.0, 100.0, 0.5, 0.5),
            ) as dst:
                dst.write(np.ones((3 if sub != "label" else 1, 16, 16), dtype=np.uint8))

    levir_entries = discover_levir_samples(levir_root)
    assert [e.split for e in levir_entries] == ["train", "val", "test"]

    manifest_path = tmp_path / "levir.jsonl"
    write_manifest(levir_entries, manifest_path)
    loaded = read_manifest(manifest_path)
    assert len(loaded) == 3

    leaked = [
        ManifestEntry(
            dataset="oscd", split="train", sample_id="beirut", image_a_path="a", image_b_path="b"
        ),
        ManifestEntry(
            dataset="oscd", split="test", sample_id="beirut", image_a_path="a", image_b_path="b"
        ),
    ]
    with pytest.raises(GeospatialValidationError, match="Split leakage"):
        verify_no_split_leakage(leaked)

    with pytest.raises(GeospatialValidationError, match="official OSCD test split"):
        resolve_oscd_splits(val_cities=("dubai",))


def test_oscd_band_stacker_and_zip_slip_guard(tmp_path: Path) -> None:
    oscd_root = tmp_path / "oscd"
    for city in ("abudhabi", "brasilia"):
        for dname in ("imgs_1_rect", "imgs_2_rect"):
            bdir = oscd_root / "images" / city / dname
            bdir.mkdir(parents=True)
            for band in OSCD_CORE_BANDS:
                with rasterio.open(
                    bdir / f"{band}.tif",
                    "w",
                    driver="GTiff",
                    width=32,
                    height=32,
                    count=1,
                    dtype="uint16",
                    crs="EPSG:32640",
                    transform=from_origin(200000.0, 2700000.0, 10.0, 10.0),
                ) as dst:
                    dst.write(np.full((1, 32, 32), 1000, dtype=np.uint16))
        cm_dir = oscd_root / "labels" / city / "cm"
        cm_dir.mkdir(parents=True)
        (cm_dir / f"{city}-cm.tif").write_bytes(b"placeholder")

    samples = discover_oscd_samples(oscd_root)
    assert {s.sample_id: s.split for s in samples} == {"abudhabi": "train", "brasilia": "test"}

    stacked = stack_oscd_city_bands(
        oscd_root / "images" / "abudhabi" / "imgs_1_rect",
        tmp_path / "stacked_abudhabi.tif",
    )
    with rasterio.open(stacked) as src:
        assert src.count == 4
        assert src.crs.to_string() == "EPSG:32640"

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        safe_extract_zip(bad_zip, tmp_path / "extract")


def test_binarize_change_label_modes() -> None:
    raw = np.array([[0, 1, 2, 255]], dtype=np.uint8)
    assert binarize_change_label(raw, mode="nonzero").tolist() == [[0, 1, 1, 1]]
    # OSCD `*-cm.tif` uses 1 = unchanged, 2 = changed.
    assert binarize_change_label(raw, mode="one_indexed").tolist() == [[0, 0, 1, 1]]
    assert binarize_change_label(np.ones((2, 2), dtype=np.uint8), mode="one_indexed").sum() == 0
    assert binarize_change_label(np.full((2, 2), 2, dtype=np.uint8), mode="one_indexed").sum() == 4

    with pytest.raises(TilingError, match="Unsupported label encoding"):
        binarize_change_label(raw, mode="bogus")


def test_oscd_crsless_rect_stack_and_one_indexed_tiles(tmp_path: Path) -> None:
    rect_dir = tmp_path / "imgs_1_rect"
    rect_dir.mkdir()
    for band in OSCD_CORE_BANDS:
        with rasterio.open(
            rect_dir / f"{band}.tif",
            "w",
            driver="GTiff",
            width=16,
            height=16,
            count=1,
            dtype="uint16",
            crs=None,
            transform=from_origin(0.0, 16.0, 1.0, 1.0),
        ) as dst:
            dst.write(np.full((1, 16, 16), 1000, dtype=np.uint16))

    out = tmp_path / "stacked_rect.tif"
    with pytest.raises(GeospatialValidationError, match="missing CRS"):
        stack_oscd_city_bands(rect_dir, out)
    stacked = stack_oscd_city_bands(rect_dir, out, allow_missing_crs=True)
    with rasterio.open(stacked) as src:
        assert src.count == len(OSCD_CORE_BANDS)
        assert src.crs is None

    label = np.full((16, 16), 1, dtype=np.uint8)
    label[:, 8:] = 2
    label_tif = tmp_path / "label.tif"
    with rasterio.open(
        label_tif,
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=1,
        dtype="uint8",
        crs=None,
        transform=from_origin(0.0, 16.0, 1.0, 1.0),
    ) as dst:
        dst.write(label, 1)

    records = tile_aligned_pair(
        stacked,
        stacked,
        tmp_path / "tiles",
        pair_id="rect_city",
        label_path=label_tif,
        tile_size=16,
        overlap=0,
        label_mode="one_indexed",
    )
    tile = np.load(records[0]["tile_path"])
    assert tile["label"][:, :8].sum() == 0
    assert tile["label"][:, 8:].sum() == 8 * 16
