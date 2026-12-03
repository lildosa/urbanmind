"""Hardened GeoTIFF upload handling and metadata persistence."""

from __future__ import annotations

import json
from datetime import date
from uuid import uuid4

from fastapi import UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationFailedError
from backend.app.core.security import security_limiter
from backend.app.models.image import Image
from backend.app.services.restricted_worker import run_restricted_worker
from ml.inference import GeospatialValidationError, validate_client_filename

CHUNK_SIZE = 1024 * 1024


async def save_and_validate_upload(
    file: UploadFile,
    *,
    client_id: str,
    acquisition_date: date | None,
    db: Session,
    settings: Settings,
) -> Image:
    """Stream an upload to a random server path, validate in restricted worker, and store row."""
    try:
        ext = validate_client_filename(file.filename or "")
    except GeospatialValidationError as exc:
        raise ValidationFailedError(exc.message, hint=exc.hint, status_code=400) from exc

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    image_id = str(uuid4())
    stored_filename = f"{image_id}{ext}"
    dest_path = (settings.uploads_dir / stored_filename).resolve()

    total_bytes = 0
    try:
        with dest_path.open("wb") as handle:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise ValidationFailedError(
                        f"Upload exceeds maximum allowed size of "
                        f"{settings.max_upload_bytes} bytes.",
                        hint="Crop the GeoTIFF before uploading.",
                        status_code=413,
                    )
                handle.write(chunk)

        security_limiter.record_upload_bytes(
            client_id,
            total_bytes,
            quota_bytes=settings.max_upload_quota_bytes,
            window_seconds=settings.rate_limit_window_seconds,
        )

        meta = run_restricted_worker(
            "validate",
            {
                "path": str(dest_path),
                "base_dir": str(settings.uploads_dir.resolve()),
                "content_type": file.content_type or "application/octet-stream",
                "limits": {
                    "max_file_size_bytes": settings.max_upload_bytes,
                    "max_width": settings.max_raster_width,
                    "max_height": settings.max_raster_height,
                    "max_bands": settings.max_raster_bands,
                    "max_decompression_ratio": settings.max_decompression_ratio,
                },
            },
            settings=settings,
        )
    except Exception:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise

    parsed_date = acquisition_date
    if parsed_date is None and meta.get("acquisition_date"):
        parsed_date = date.fromisoformat(str(meta["acquisition_date"]))

    record = Image(
        id=image_id,
        stored_filename=stored_filename,
        storage_path=str(dest_path),
        content_type=file.content_type or "image/tiff",
        file_size_bytes=int(meta["file_size_bytes"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        band_count=int(meta["band_count"]),
        dtype=str(meta["dtype"]),
        crs=str(meta["crs"]),
        resolution_x=float(meta["resolution_x"]),
        resolution_y=float(meta["resolution_y"]),
        bounds_json=json.dumps(meta["bounds"]),
        nodata_value=meta["nodata_value"],
        acquisition_date=parsed_date,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
