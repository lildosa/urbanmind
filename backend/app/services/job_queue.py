"""Bounded in-process job queue and single-worker execution for analysis runs."""

from __future__ import annotations

import json
import logging
import queue
import threading
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.core.exceptions import QueueFullError, ValidationFailedError
from backend.app.models.analysis import Analysis
from backend.app.models.image import Image
from backend.app.models.model_record import ModelRecord
from backend.app.models.polygon import Polygon
from backend.app.models.result import Result
from backend.app.services.restricted_worker import run_restricted_worker
from ml.inference import load_verified_model_card

logger = logging.getLogger(__name__)


class AnalysisJobQueue:
    """Single-worker bounded FIFO queue running one analysis job at a time."""

    def __init__(self, session_factory: sessionmaker, settings: Settings) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=settings.max_queue_size)
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the background worker thread if not already running."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="urbanmind-analysis-worker",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the worker thread to exit cleanly."""
        with self._lock:
            worker = self._worker
        if worker is None or not worker.is_alive():
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        worker.join(timeout=timeout)

    def enqueue(self, analysis_id: str) -> None:
        """Enqueue an analysis ID or raise QueueFullError if bounded queue is full."""
        self.start()
        try:
            self._queue.put_nowait(analysis_id)
        except queue.Full as exc:
            raise QueueFullError() from exc

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                self._process_analysis(item)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Unhandled error in job worker for %s: %s", item, type(exc).__name__
                )
            finally:
                self._queue.task_done()

    def _process_analysis(self, analysis_id: str) -> None:
        with self._session_factory() as db:
            analysis = db.get(Analysis, analysis_id)
            if analysis is None:
                return

            analysis.status = "processing"
            analysis.started_at = datetime.now(UTC)
            db.commit()

            try:
                img_a = db.get(Image, analysis.image_a_id)
                img_b = db.get(Image, analysis.image_b_id)
                model_rec = db.get(ModelRecord, analysis.model_id)
                if img_a is None or img_b is None or model_rec is None:
                    raise ValidationFailedError(
                        "Referenced image or model record no longer exists."
                    )

                card = load_verified_model_card(Path(model_rec.card_path))
                cfg_snapshot = (
                    json.loads(analysis.config_snapshot_json)
                    if analysis.config_snapshot_json
                    else {}
                )
                output_dir = self._settings.predictions_dir / analysis.id

                infer_payload = {
                    "image_a_path": img_a.storage_path,
                    "image_b_path": img_b.storage_path,
                    "output_dir": str(output_dir),
                    "model_card_path": model_rec.card_path,
                    "acquisition_date_a": (
                        img_a.acquisition_date.isoformat() if img_a.acquisition_date else None
                    ),
                    "acquisition_date_b": (
                        img_b.acquisition_date.isoformat() if img_b.acquisition_date else None
                    ),
                    "config": {
                        "model_name": model_rec.name,
                        "model_version": model_rec.version,
                        "normalization_mode": card["normalization_mode"],
                        "bands": card["bands"],
                        "threshold": float(cfg_snapshot.get("threshold", card["threshold"])),
                        "min_overlap_ratio": float(cfg_snapshot.get("min_overlap_ratio", 0.60)),
                        "min_resolution_m": model_rec.min_resolution_m,
                        "max_resolution_m": model_rec.max_resolution_m,
                        "min_region_pixels": int(cfg_snapshot.get("min_region_pixels", 4)),
                        "min_polygon_area_ha": float(cfg_snapshot.get("min_polygon_area_ha", 0.01)),
                        "simplify_tolerance_m": float(
                            cfg_snapshot.get("simplify_tolerance_m", 2.0)
                        ),
                        "ndvi_filter_enabled": bool(cfg_snapshot.get("ndvi_filter_enabled", False)),
                    },
                    "limits": {
                        "max_file_size_bytes": self._settings.max_upload_bytes,
                        "max_width": self._settings.max_raster_width,
                        "max_height": self._settings.max_raster_height,
                        "max_bands": self._settings.max_raster_bands,
                        "max_decompression_ratio": self._settings.max_decompression_ratio,
                    },
                }

                output = run_restricted_worker(
                    "infer",
                    infer_payload,
                    settings=self._settings,
                )

                result_row = Result(
                    analysis_id=analysis.id,
                    changed_ha=float(output["changed_ha"]),
                    valid_area_ha=float(output["valid_area_ha"]),
                    percent_change=float(output["percent_change"]),
                    mean_changed_probability=output["mean_changed_probability"],
                    mean_valid_probability=output["mean_valid_probability"],
                    prob_raster_path=str(output["prob_raster_path"]),
                    binary_raster_path=str(output["binary_raster_path"]),
                    qc_json_path=str(output["qc_json_path"]),
                    warnings_json=json.dumps(output["warnings"]),
                )
                db.add(result_row)

                for poly in output["polygons"]:
                    db.add(
                        Polygon(
                            analysis_id=analysis.id,
                            geometry_geojson=poly["geometry_geojson"],
                            geometry_wkt=poly["geometry_wkt"],
                            area_ha=float(poly["area_ha"]),
                            mean_probability=float(poly["mean_probability"]),
                        )
                    )

                analysis.status = "completed"
                analysis.completed_at = datetime.now(UTC)
                db.commit()
            except Exception as exc:  # noqa: BLE001
                db.rollback()
                analysis = db.get(Analysis, analysis_id)
                if analysis is not None:
                    analysis.status = "failed"
                    analysis.error_message = getattr(
                        exc, "message", "Analysis failed during raster processing."
                    )
                    analysis.completed_at = datetime.now(UTC)
                    db.commit()
