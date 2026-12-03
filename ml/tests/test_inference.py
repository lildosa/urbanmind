"""Unit, known-answer, and end-to-end tests for the D4 inference pipeline."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from torch import nn

from ml.inference import (
    InferenceConfig,
    build_pair_masks,
    build_qc_report,
    compute_area_metrics,
    extract_polygons,
    load_verified_model_card,
    make_blend_window,
    predict_tiled_probability,
    remove_small_regions,
    run_inference,
)
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from ml.preprocessing.exceptions import GeospatialValidationError


def _write_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str = "EPSG:32644",
    res: float = 10.0,
    nodata: float | None = 0.0,
) -> Path:
    bands, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=data.dtype,
        crs=crs,
        transform=from_origin(400000.0, 1450000.0, res, res),
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


def test_known_answer_100x100_at_10m_yields_exact_100_ha() -> None:
    # 200 x 200 raster at 10 m = 400 ha total; 100 x 100 change = 100 ha exact (25%)
    binary = np.zeros((200, 200), dtype=np.uint8)
    binary[20:120, 30:130] = 1
    prob_map = np.where(binary == 1, 0.85, 0.10).astype(np.float32)
    valid_mask = np.ones((200, 200), dtype=bool)
    transform = from_origin(400000.0, 1450000.0, 10.0, 10.0)
    bounds = (400000.0, 1448000.0, 402000.0, 1450000.0)

    metrics = compute_area_metrics(
        binary,
        prob_map,
        valid_mask,
        src_crs="EPSG:32644",
        src_transform=transform,
        bounds=bounds,
    )
    assert metrics.changed_ha == pytest.approx(100.0)
    assert metrics.valid_area_ha == pytest.approx(400.0)
    assert metrics.percent_change == pytest.approx(25.0)
    assert metrics.mean_changed_probability == pytest.approx(0.85)


def test_scl_masking_excludes_pixels_from_denominator_and_warns_when_missing(
    tmp_path: Path,
) -> None:
    img_a = _write_raster(tmp_path / "a.tif", np.full((4, 100, 100), 1200, dtype=np.uint16))
    img_b = _write_raster(tmp_path / "b.tif", np.full((4, 100, 100), 1400, dtype=np.uint16))

    # Without SCL -> warning emitted
    no_scl_masks = build_pair_masks(img_a, img_b)
    assert no_scl_masks.has_scl is False
    assert len(no_scl_masks.warnings) == 1

    # With SCL: top half (50x100) masked (cloud=8, shadow=3, cirrus=10, water=6, nodata=0)
    scl = np.full((1, 100, 100), 4, dtype=np.uint8)  # 4 = vegetation (valid)
    scl[0, 0:10, :] = 8  # cloud
    scl[0, 10:20, :] = 3  # shadow
    scl[0, 20:30, :] = 10  # cirrus
    scl[0, 30:40, :] = 6  # water
    scl[0, 40:50, :] = 0  # nodata
    scl_path = _write_raster(tmp_path / "scl_a.tif", scl, nodata=None)

    masks = build_pair_masks(img_a, img_b, scl_a_path=scl_path)
    assert masks.has_scl is True
    assert int(np.count_nonzero(masks.valid_mask)) == 5000
    assert int(np.count_nonzero(masks.cloud_mask)) == 1000
    assert int(np.count_nonzero(masks.shadow_mask)) == 1000
    assert int(np.count_nonzero(masks.cirrus_mask)) == 1000
    assert int(np.count_nonzero(masks.water_mask)) == 1000

    # Place 50x50 change inside valid bottom half (2500 px = 25 ha out of 50 ha valid = 50%)
    binary = np.zeros((100, 100), dtype=np.uint8)
    binary[50:100, 0:50] = 1
    binary[0:10, 0:50] = 1  # Inside cloud mask; must be excluded!
    prob_map = np.full((100, 100), 0.8, dtype=np.float32)

    area = compute_area_metrics(
        binary,
        prob_map,
        masks.valid_mask,
        src_crs="EPSG:32644",
        src_transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
        bounds=(400000.0, 1449000.0, 401000.0, 1450000.0),
    )
    assert area.valid_area_ha == pytest.approx(50.0)
    assert area.changed_ha == pytest.approx(25.0)
    assert area.percent_change == pytest.approx(50.0)


def test_blended_tiled_inference_has_no_seams(tmp_path: Path) -> None:
    class ConstantLogitModel(nn.Module):
        def forward(self, img_a: torch.Tensor, _img_b: torch.Tensor) -> torch.Tensor:
            return torch.zeros((img_a.shape[0], 1, img_a.shape[2], img_a.shape[3]))

    from ml.preprocessing.normalization import OSCD_S2_NORMALIZATION

    img_a = _write_raster(tmp_path / "a_320.tif", np.full((4, 320, 320), 2000, dtype=np.uint16))
    img_b = _write_raster(tmp_path / "b_320.tif", np.full((4, 320, 320), 2500, dtype=np.uint16))
    valid_mask = np.ones((320, 320), dtype=bool)

    kernel = make_blend_window(tile_size=256, overlap=64)
    assert kernel.shape == (256, 256)
    assert float(kernel.min()) > 0.0

    prob_map = predict_tiled_probability(
        ConstantLogitModel(),  # type: ignore[arg-type]
        img_a,
        img_b,
        valid_mask=valid_mask,
        norm_config=OSCD_S2_NORMALIZATION,
        device=torch.device("cpu"),
        batch_size=2,
        use_amp=False,
    )
    assert prob_map.shape == (320, 320)
    # sigmoid(0.0) == 0.5 uniformly across all overlapping tiles
    assert np.allclose(prob_map, 0.5, atol=1e-5)


def test_postprocessing_polygons_and_qc_warnings(tmp_path: Path) -> None:
    binary = np.zeros((64, 64), dtype=np.uint8)
    binary[10:30, 10:30] = 1  # 400 px = 4.0 ha
    binary[0:1, 0:2] = 1  # 2 px noise -> removed when min_pixels=4
    cleaned = remove_small_regions(binary, min_pixels=4)
    assert int(cleaned[0, 0]) == 0
    assert int(np.count_nonzero(cleaned)) == 400

    prob_map = np.full((64, 64), 0.55, dtype=np.float32)
    valid_mask = np.ones((64, 64), dtype=bool)
    geojson_out = tmp_path / "polygons.geojson"
    polygons = extract_polygons(
        cleaned,
        prob_map,
        valid_mask,
        src_crs="EPSG:32644",
        src_transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
        bounds=(400000.0, 1449360.0, 400640.0, 1450000.0),
        min_area_ha=0.01,
        geojson_output_path=geojson_out,
    )
    assert len(polygons) == 1
    assert polygons[0].area_ha == pytest.approx(4.0, rel=0.05)
    assert polygons[0].mean_probability == pytest.approx(0.55)
    fc = json.loads(geojson_out.read_text(encoding="utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1

    # Trigger QC warnings
    img_a = _write_raster(tmp_path / "qa.tif", np.full((4, 64, 64), 1000, dtype=np.uint16))
    img_b = _write_raster(tmp_path / "qb.tif", np.full((4, 64, 64), 1200, dtype=np.uint16))
    scl = np.full((1, 64, 64), 8, dtype=np.uint8)  # mostly cloud -> low coverage + high cloud
    scl[0, :30, :30] = 4
    scl_path = _write_raster(tmp_path / "qscl.tif", scl, nodata=None)
    masks = build_pair_masks(img_a, img_b, scl_a_path=scl_path)

    qc = build_qc_report(
        masks=masks,
        prob_map=prob_map,
        binary_mask=cleaned,
        threshold=0.5,
        model_name="oscd_s2",
        model_version="0.1.0",
        checkpoint_sha256="abc123",
        config_snapshot={"threshold": 0.5},
        acquisition_date_a=date(2020, 1, 15),
        acquisition_date_b=date(2024, 7, 20),
    )
    codes = {w["code"] for w in qc["warnings"]}
    assert {
        "low_valid_coverage",
        "high_cloud_exclusion",
        "large_date_gap",
        "season_gap",
        "many_near_threshold_detections",
    }.issubset(codes)


def test_model_card_verification_and_end_to_end_inference(tmp_path: Path) -> None:
    with pytest.raises(GeospatialValidationError, match="Model card JSON not found"):
        load_verified_model_card(tmp_path / "missing_card.json")

    ckpt_path = tmp_path / "best.pt"
    ckpt_path.write_bytes(b"fake-weights")
    bad_card = tmp_path / "model_card.json"
    bad_card.write_text(
        json.dumps(
            {
                "model_name": "oscd_s2",
                "version": "0.1.0",
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": "0" * 64,
                "bands": ["B02", "B03", "B04", "B08"],
                "resolution_range_m": [5.0, 20.0],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GeospatialValidationError, match="SHA-256"):
        load_verified_model_card(bad_card)

    # End-to-end run_inference with lightweight in-memory SiameseUNet
    img_a = _write_raster(tmp_path / "e2e_a.tif", np.full((4, 64, 64), 2000, dtype=np.uint16))
    img_b = _write_raster(tmp_path / "e2e_b.tif", np.full((4, 64, 64), 3500, dtype=np.uint16))
    model = SiameseUNet(SiameseUNetConfig(in_channels=4, pretrained=False))
    out_dir = tmp_path / "outputs"

    result = run_inference(
        img_a,
        img_b,
        out_dir,
        config=InferenceConfig(
            model_name="oscd_s2",
            model_version="0.1.0",
            normalization_mode="oscd_s2",
            bands=("B02", "B03", "B04", "B08"),
            threshold=0.5,
            use_amp=False,
        ),
        model=model,
    )

    assert result.probability_tif_path.is_file()
    assert result.binary_tif_path.is_file()
    assert result.geojson_path.is_file()
    assert result.qc_json_path.is_file()
    assert result.mask_paths["valid_mask"].is_file()
    with rasterio.open(result.probability_tif_path) as prob_src:
        assert prob_src.crs.to_string() == "EPSG:32644"
        assert prob_src.nodata == -1.0
    with rasterio.open(result.binary_tif_path) as bin_src:
        assert bin_src.crs.to_string() == "EPSG:32644"
        assert bin_src.nodata == 255
