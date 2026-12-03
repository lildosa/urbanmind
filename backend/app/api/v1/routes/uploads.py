"""GeoTIFF upload and metadata endpoints."""

from datetime import date

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import NotFoundError
from backend.app.core.security import get_client_ip, require_api_key, security_limiter
from backend.app.db.session import get_db
from backend.app.models.image import Image
from backend.app.schemas.uploads import ImageResponse
from backend.app.services.uploads import save_and_validate_upload

router = APIRouter(prefix="/uploads", tags=["uploads"])


def _to_image_response(record: Image) -> ImageResponse:
    import json

    return ImageResponse(
        id=record.id,
        content_type=record.content_type,
        file_size_bytes=record.file_size_bytes,
        width=record.width,
        height=record.height,
        band_count=record.band_count,
        dtype=record.dtype,
        crs=record.crs,
        resolution_x=record.resolution_x,
        resolution_y=record.resolution_y,
        bounds=json.loads(record.bounds_json),
        nodata_value=record.nodata_value,
        acquisition_date=record.acquisition_date,
        created_at=record.created_at,
    )


@router.post("", response_model=ImageResponse, status_code=201)
async def upload_geotiff(
    request: Request,
    file: UploadFile = File(...),
    acquisition_date: date | None = Form(default=None),
    _: None = Depends(require_api_key),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ImageResponse:
    """Upload and validate a GeoTIFF inside a restricted worker."""
    client_id = get_client_ip(request)
    security_limiter.check_rate_limit(
        client_id,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    security_limiter.acquire_upload_slot(client_id, max_concurrent=settings.max_concurrent_uploads)
    try:
        record = await save_and_validate_upload(
            file,
            client_id=client_id,
            acquisition_date=acquisition_date,
            db=db,
            settings=settings,
        )
    finally:
        security_limiter.release_upload_slot(client_id)

    return _to_image_response(record)


@router.get("/{image_id}", response_model=ImageResponse)
def get_upload_metadata(image_id: str, db: Session = Depends(get_db)) -> ImageResponse:
    """Return validated metadata for an uploaded GeoTIFF."""
    record = db.get(Image, image_id)
    if record is None:
        raise NotFoundError("Uploaded image")
    return _to_image_response(record)
