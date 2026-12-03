"""End-to-end backend API workflow test: register -> upload -> analyze -> results -> qc -> tile."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from backend.app.core.config import Settings
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from scripts.register_model import register_model


def _make_geotiff_bytes(tmp_path: Path, name: str, value: int) -> bytes:
    path = tmp_path / name
    data = np.full((4, 32, 32), value, dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="uint16",
        crs="EPSG:32644",
        transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(data)
    return path.read_bytes()


def test_full_backend_analysis_workflow(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    model_dir = test_settings.checkpoints_dir / "oscd_s2"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = SiameseUNet(SiameseUNetConfig(in_channels=4, pretrained=False))
    torch.save(
        {"model_state_dict": model.state_dict(), "best_threshold": 0.5, "epoch": 1},
        model_dir / "best.pt",
    )
    (model_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "name": "oscd_s2",
                    "dataset": "oscd",
                    "encoder_name": "resnet34",
                    "in_channels": 4,
                    "bands": ["B02", "B03", "B04", "B08"],
                    "resolution_range_m": [5.0, 20.0],
                }
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(
            {
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "iou": 0.33,
                "threshold": 0.5,
                "confusion_matrix": {"tp": 1, "fp": 1, "tn": 1, "fn": 1},
            }
        ),
        encoding="utf-8",
    )
    register_model("oscd_s2", checkpoints_root=test_settings.checkpoints_dir)

    models_resp = client.get("/api/v1/models")
    assert models_resp.status_code == 200
    models = models_resp.json()
    assert len(models) == 1
    model_id = models[0]["id"]

    bytes_a = _make_geotiff_bytes(tmp_path, "date_a.tif", 1500)
    bytes_b = _make_geotiff_bytes(tmp_path, "date_b.tif", 3500)

    up_a = client.post(
        "/api/v1/uploads",
        files={"file": ("date_a.tif", bytes_a, "image/tiff")},
        data={"acquisition_date": "2023-02-01"},
    )
    assert up_a.status_code == 201
    assert "storage_path" not in up_a.json()
    img_a_id = up_a.json()["id"]

    up_b = client.post(
        "/api/v1/uploads",
        files={"file": ("date_b.tif", bytes_b, "image/tiff")},
        data={"acquisition_date": "2024-02-15"},
    )
    assert up_b.status_code == 201
    img_b_id = up_b.json()["id"]

    get_a = client.get(f"/api/v1/uploads/{img_a_id}")
    assert get_a.status_code == 200
    assert get_a.json()["crs"] == "EPSG:32644"

    create_resp = client.post(
        "/api/v1/analyses",
        json={
            "project_name": "Chennai OMR Demo",
            "region_name": "Chennai",
            "image_a_id": img_a_id,
            "image_b_id": img_b_id,
            "model_id": model_id,
        },
    )
    assert create_resp.status_code == 202
    analysis_id = create_resp.json()["id"]

    status_data = create_resp.json()
    for _ in range(150):
        status_data = client.get(f"/api/v1/analyses/{analysis_id}").json()
        if status_data["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert status_data["status"] == "completed", status_data.get("error_message")

    results_resp = client.get(f"/api/v1/analyses/{analysis_id}/results")
    assert results_resp.status_code == 200
    results_json = results_resp.json()
    assert results_json["valid_area_ha"] > 0.0
    assert "do not establish the cause" in results_json["limitations_note"].lower()

    qc_resp = client.get(f"/api/v1/analyses/{analysis_id}/qc")
    assert qc_resp.status_code == 200
    assert "valid_coverage_pct" in qc_resp.json()

    tile_resp = client.get(f"/api/v1/analyses/{analysis_id}/tiles/probability/0/0/0.png")
    assert tile_resp.status_code == 200
    assert tile_resp.headers["content-type"] == "image/png"
    assert tile_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # D7 Exports: GeoTIFF (probability & binary), invalid kind rejection, GeoJSON, and PDF report
    prob_export = client.get(f"/api/v1/analyses/{analysis_id}/export/geotiff?kind=probability")
    assert prob_export.status_code == 200
    assert prob_export.headers["content-type"] == "image/tiff"
    prob_tmp = tmp_path / "exported_prob.tif"
    prob_tmp.write_bytes(prob_export.content)
    with rasterio.open(prob_tmp) as src:
        assert src.crs.to_string() == "EPSG:32644"
        assert src.nodata == -1.0

    bin_export = client.get(f"/api/v1/analyses/{analysis_id}/export/geotiff?kind=binary")
    assert bin_export.status_code == 200
    bin_tmp = tmp_path / "exported_bin.tif"
    bin_tmp.write_bytes(bin_export.content)
    with rasterio.open(bin_tmp) as src:
        assert src.crs.to_string() == "EPSG:32644"
        assert src.nodata == 255

    bad_kind = client.get(f"/api/v1/analyses/{analysis_id}/export/geotiff?kind=invalid")
    assert bad_kind.status_code == 422

    geojson_export = client.get(f"/api/v1/analyses/{analysis_id}/export/geojson")
    assert geojson_export.status_code == 200
    assert geojson_export.json()["type"] == "FeatureCollection"

    pdf_export = client.get(f"/api/v1/analyses/{analysis_id}/report")
    assert pdf_export.status_code == 200
    assert pdf_export.headers["content-type"] == "application/pdf"
    assert pdf_export.content[:5] == b"%PDF-"
    assert (test_settings.reports_dir / f"{analysis_id}.pdf").is_file()
