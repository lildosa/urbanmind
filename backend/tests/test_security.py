"""Security tests for uploads, auth, rate/queue limits, and hostile rasters."""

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
from backend.app.core.security import security_limiter
from backend.app.main import create_app
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from scripts.register_model import register_model


def _make_geotiff_bytes(
    tmp_path: Path,
    name: str,
    data: np.ndarray,
    *,
    origin_x: float = 400000.0,
    origin_y: float = 1450000.0,
    compress: str | None = None,
) -> bytes:
    path = tmp_path / name
    bands, h, w = data.shape
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": bands,
        "dtype": data.dtype,
        "crs": "EPSG:32644",
        "transform": from_origin(origin_x, origin_y, 10.0, 10.0),
        "nodata": 0,
    }
    if compress:
        profile["compress"] = compress
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path.read_bytes()


def _register_dummy_model(checkpoints_dir: Path) -> None:
    model_dir = checkpoints_dir / "oscd_s2"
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
    register_model("oscd_s2", checkpoints_root=checkpoints_dir)


def test_rejects_malformed_wrong_mime_traversal_and_nan_inf_uploads(
    client: TestClient,
    tmp_path: Path,
) -> None:
    # 1. Traversal filename
    valid_bytes = _make_geotiff_bytes(
        tmp_path, "valid.tif", np.full((4, 16, 16), 1200, dtype=np.uint16)
    )
    resp_trav = client.post(
        "/api/v1/uploads",
        files={"file": ("../../evil.tif", valid_bytes, "image/tiff")},
    )
    assert resp_trav.status_code == 400

    # 2. Wrong MIME type
    resp_mime = client.post(
        "/api/v1/uploads",
        files={"file": ("scene.tif", valid_bytes, "image/png")},
    )
    assert resp_mime.status_code == 400

    # 3. Malformed TIFF bytes
    resp_bad = client.post(
        "/api/v1/uploads",
        files={"file": ("bad.tif", b"NOT_A_TIFF_FILE", "image/tiff")},
    )
    assert resp_bad.status_code == 400

    # 4. NaN-only raster
    nan_bytes = _make_geotiff_bytes(
        tmp_path, "nan.tif", np.full((4, 16, 16), np.nan, dtype=np.float32)
    )
    resp_nan = client.post(
        "/api/v1/uploads",
        files={"file": ("nan.tif", nan_bytes, "image/tiff")},
    )
    assert resp_nan.status_code == 400


def test_rejects_decompression_bomb_and_oversized_dimensions(
    tmp_path: Path,
    temp_db_url: str,
) -> None:
    strict_settings = Settings(
        database_url=temp_db_url,
        environment="test",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        max_raster_width=64,
        max_raster_height=64,
        max_decompression_ratio=5.0,
    )
    app = create_app(settings=strict_settings)
    with TestClient(app) as strict_client:
        bomb_bytes = _make_geotiff_bytes(
            tmp_path,
            "bomb.tif",
            np.ones((4, 128, 128), dtype=np.uint8),
            compress="deflate",
        )
        resp = strict_client.post(
            "/api/v1/uploads",
            files={"file": ("bomb.tif", bomb_bytes, "image/tiff")},
        )
        assert resp.status_code == 400
        assert "exceed limit" in resp.json()["message"] or "decompression" in resp.json()["message"]


def test_api_key_auth_and_rate_limit_and_queue_flooding(
    tmp_path: Path,
    temp_db_url: str,
) -> None:
    security_limiter.reset()
    sec_settings = Settings(
        database_url=temp_db_url,
        environment="test",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        api_key="super-secret-test-key",
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
        max_concurrent_uploads=1,
        max_queue_size=1,
    )
    app = create_app(settings=sec_settings)
    valid_bytes = _make_geotiff_bytes(
        tmp_path, "ok.tif", np.full((4, 16, 16), 1200, dtype=np.uint16)
    )

    with TestClient(app) as sec_client:
        # Missing API key -> 401
        r_no_key = sec_client.post(
            "/api/v1/uploads",
            files={"file": ("ok.tif", valid_bytes, "image/tiff")},
        )
        assert r_no_key.status_code == 401

        # Valid API key -> 201 (up to rate limit 3)
        headers = {"X-API-Key": "super-secret-test-key"}
        for _ in range(3):
            r_ok = sec_client.post(
                "/api/v1/uploads",
                files={"file": ("ok.tif", valid_bytes, "image/tiff")},
                headers=headers,
            )
            assert r_ok.status_code == 201

        # 4th request hits rate limit -> 429
        r_limited = sec_client.post(
            "/api/v1/uploads",
            files={"file": ("ok.tif", valid_bytes, "image/tiff")},
            headers=headers,
        )
        assert r_limited.status_code == 429

        # Excessive concurrent upload slot test
        security_limiter.reset()
        security_limiter.acquire_upload_slot("testclient", max_concurrent=1)
        r_conc = sec_client.post(
            "/api/v1/uploads",
            files={"file": ("ok.tif", valid_bytes, "image/tiff")},
            headers={"X-API-Key": "super-secret-test-key"},
        )
        assert r_conc.status_code == 429

        # Queue flooding test (bounded max_queue_size=1)
        from backend.app.core.exceptions import QueueFullError

        sec_client.app.state.job_queue._queue.put_nowait("dummy-job-1")
        try:
            try:
                sec_client.app.state.job_queue.enqueue("dummy-job-2")
                raise AssertionError("Expected QueueFullError when bounded queue is full")
            except QueueFullError:
                pass
        finally:
            while not sec_client.app.state.job_queue._queue.empty():
                sec_client.app.state.job_queue._queue.get_nowait()
                sec_client.app.state.job_queue._queue.task_done()
    security_limiter.reset()


def test_zero_overlap_pair_fails_cleanly_in_job_worker(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    _register_dummy_model(test_settings.checkpoints_dir)
    models = client.get("/api/v1/models").json()
    model_id = models[0]["id"]

    bytes_a = _make_geotiff_bytes(
        tmp_path, "a.tif", np.full((4, 32, 32), 1200, dtype=np.uint16), origin_x=400000.0
    )
    bytes_b = _make_geotiff_bytes(
        tmp_path, "b.tif", np.full((4, 32, 32), 1400, dtype=np.uint16), origin_x=420000.0
    )

    up_a = client.post("/api/v1/uploads", files={"file": ("a.tif", bytes_a, "image/tiff")}).json()
    up_b = client.post("/api/v1/uploads", files={"file": ("b.tif", bytes_b, "image/tiff")}).json()

    resp = client.post(
        "/api/v1/analyses",
        json={
            "project_name": "Zero Overlap Test",
            "image_a_id": up_a["id"],
            "image_b_id": up_b["id"],
            "model_id": model_id,
        },
    )
    assert resp.status_code == 202
    analysis_id = resp.json()["id"]

    status_payload = resp.json()
    for _ in range(100):
        status_payload = client.get(f"/api/v1/analyses/{analysis_id}").json()
        if status_payload["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert status_payload["status"] == "failed"
    assert "overlap" in (status_payload["error_message"] or "").lower()

    # Invalid tile layer name rejected
    bad_tile = client.get(f"/api/v1/analyses/{analysis_id}/tiles/..%2Fetc/0/0/0.png")
    assert bad_tile.status_code in {400, 404}
