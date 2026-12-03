"""Opt-in end-to-end test on a real Sentinel-2 L2A pair.

This test is intentionally skipped by default because it needs real imagery, a
registered checkpoint, and several minutes of CPU/GPU time. It exercises the full
application path: upload -> create analysis -> worker inference -> results -> QC ->
XYZ tile -> GeoTIFF/GeoJSON/PDF exports.

Run it after training and registering a model, using a *cropped* real pair
(keep the extent small; tiled CPU inference is slow):

    export URBANMIND_E2E_IMAGE_A=/path/to/date_a.tif
    export URBANMIND_E2E_IMAGE_B=/path/to/date_b.tif
    export URBANMIND_E2E_MODEL_DIR=artifacts/checkpoints/oscd_s2
    .venv/bin/pytest backend/tests/test_e2e_real_sentinel.py -v

Optional:
    URBANMIND_E2E_OUTPUT_DIR=/path/to/keep/report+rasters
    URBANMIND_E2E_DATE_A=2022-02-01
    URBANMIND_E2E_DATE_B=2025-02-01
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
import rasterio
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from scripts.register_model import register_model

REQUIRED_ENV = (
    "URBANMIND_E2E_IMAGE_A",
    "URBANMIND_E2E_IMAGE_B",
    "URBANMIND_E2E_MODEL_DIR",
)
MAX_E2E_PIXELS = 4_000_000


def _read_paths() -> tuple[Path, Path, Path]:
    values = {name: os.environ.get(name) for name in REQUIRED_ENV}
    missing = [name for name, value in values.items() if not value]
    if missing:
        pytest.skip(
            "Real-Sentinel E2E disabled; set "
            + ", ".join(REQUIRED_ENV)
            + " (missing: "
            + ", ".join(missing)
            + ")."
        )

    image_a = Path(str(values["URBANMIND_E2E_IMAGE_A"]))
    image_b = Path(str(values["URBANMIND_E2E_IMAGE_B"]))
    model_dir = Path(str(values["URBANMIND_E2E_MODEL_DIR"]))
    for label, path in (("image A", image_a), ("image B", image_b)):
        if not path.is_file():
            pytest.fail(f"URBANMIND_E2E_{label.upper().replace(' ', '_')} does not exist: {path}")
    if not model_dir.is_dir():
        pytest.fail(f"URBANMIND_E2E_MODEL_DIR does not exist: {model_dir}")
    return image_a, image_b, model_dir


def _install_model(model_dir: Path, checkpoints_dir: Path) -> str:
    """Copy the handoff artifacts into the isolated test checkpoint dir and register them."""
    target = checkpoints_dir / model_dir.name
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("best.pt", "config.yaml", "metrics.json"):
        source = model_dir / filename
        if not source.is_file():
            pytest.fail(f"Model handoff is missing {source}")
        shutil.copy2(source, target / filename)
    card_path = register_model(target.name, checkpoints_root=checkpoints_dir)
    return str(json.loads(card_path.read_text(encoding="utf-8"))["model_name"])


def _poll_until_done(client: TestClient, analysis_id: str, *, timeout_s: float = 300.0) -> dict:
    deadline = time.monotonic() + timeout_s
    payload: dict = {}
    while time.monotonic() < deadline:
        payload = client.get(f"/api/v1/analyses/{analysis_id}").json()
        if payload.get("status") in {"completed", "failed"}:
            return payload
        time.sleep(0.5)
    pytest.fail(f"Analysis {analysis_id} did not finish within {timeout_s:.0f}s: {payload}")


def test_real_sentinel_e2e_upload_to_exports(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    image_a, image_b, model_dir = _read_paths()

    with rasterio.open(image_a) as src:
        if src.width * src.height > MAX_E2E_PIXELS:
            pytest.skip(
                f"Image A is {src.width}x{src.height}px; crop to <= {MAX_E2E_PIXELS} pixels "
                "for a practical CPU E2E run."
            )

    model_name = _install_model(model_dir, test_settings.checkpoints_dir)
    models = client.get("/api/v1/models").json()
    model_matches = [m for m in models if m["name"] == model_name]
    assert model_matches, f"Registered model {model_name!r} was not listed by /models"
    model_id = model_matches[0]["id"]

    upload_data_a = (
        {"acquisition_date": os.environ["URBANMIND_E2E_DATE_A"]}
        if (os.environ.get("URBANMIND_E2E_DATE_A"))
        else None
    )
    upload_data_b = (
        {"acquisition_date": os.environ["URBANMIND_E2E_DATE_B"]}
        if (os.environ.get("URBANMIND_E2E_DATE_B"))
        else None
    )

    up_a = client.post(
        "/api/v1/uploads",
        files={"file": (image_a.name, image_a.read_bytes(), "image/tiff")},
        data=upload_data_a,
    )
    assert up_a.status_code == 201, up_a.text
    up_b = client.post(
        "/api/v1/uploads",
        files={"file": (image_b.name, image_b.read_bytes(), "image/tiff")},
        data=upload_data_b,
    )
    assert up_b.status_code == 201, up_b.text

    create_resp = client.post(
        "/api/v1/analyses",
        json={
            "project_name": "Chennai real-Sentinel E2E",
            "region_name": "Chennai",
            "image_a_id": up_a.json()["id"],
            "image_b_id": up_b.json()["id"],
            "model_id": model_id,
        },
    )
    assert create_resp.status_code == 202, create_resp.text
    analysis_id = create_resp.json()["id"]

    status = _poll_until_done(client, analysis_id)
    assert status["status"] == "completed", status.get("error_message")

    results_resp = client.get(f"/api/v1/analyses/{analysis_id}/results")
    assert results_resp.status_code == 200, results_resp.text
    results = results_resp.json()
    assert results["valid_area_ha"] > 0.0
    assert results["changed_ha"] >= 0.0
    assert 0.0 <= results["percent_change"] <= 100.0
    assert "do not establish the cause" in results["limitations_note"].lower()

    qc_resp = client.get(f"/api/v1/analyses/{analysis_id}/qc")
    assert qc_resp.status_code == 200, qc_resp.text
    qc = qc_resp.json()
    assert "valid_coverage_pct" in qc
    assert "excluded_pct_by_reason" in qc

    tile_resp = client.get(f"/api/v1/analyses/{analysis_id}/tiles/probability/0/0/0.png")
    assert tile_resp.status_code == 200
    assert tile_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    prob_resp = client.get(f"/api/v1/analyses/{analysis_id}/export/geotiff?kind=probability")
    bin_resp = client.get(f"/api/v1/analyses/{analysis_id}/export/geotiff?kind=binary")
    for name, response in (("probability", prob_resp), ("binary", bin_resp)):
        assert response.status_code == 200, response.text
        exported = tmp_path / f"{name}.tif"
        exported.write_bytes(response.content)
        with rasterio.open(exported) as src:
            assert src.crs is not None
            assert src.transform is not None
            assert src.count == 1

    geojson_resp = client.get(f"/api/v1/analyses/{analysis_id}/export/geojson")
    assert geojson_resp.status_code == 200
    assert geojson_resp.json()["type"] == "FeatureCollection"

    pdf_resp = client.get(f"/api/v1/analyses/{analysis_id}/report")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:5] == b"%PDF-"

    output_dir = os.environ.get("URBANMIND_E2E_OUTPUT_DIR")
    if output_dir:
        keep = Path(output_dir)
        keep.mkdir(parents=True, exist_ok=True)
        (keep / "report.pdf").write_bytes(pdf_resp.content)
        (keep / "probability.tif").write_bytes(prob_resp.content)
        (keep / "binary.tif").write_bytes(bin_resp.content)
        (keep / "polygons.geojson").write_bytes(geojson_resp.content)
        (keep / "results.json").write_text(results_resp.text, encoding="utf-8")
        (keep / "qc.json").write_text(qc_resp.text, encoding="utf-8")
