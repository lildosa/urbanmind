"""Pydantic schemas for image upload endpoints (never exposing server file paths)."""

from datetime import date, datetime

from pydantic import BaseModel


class ImageResponse(BaseModel):
    """Public metadata for an uploaded GeoTIFF."""

    id: str
    content_type: str
    file_size_bytes: int
    width: int
    height: int
    band_count: int
    dtype: str
    crs: str
    resolution_x: float
    resolution_y: float
    bounds: list[float]
    nodata_value: float | None
    acquisition_date: date | None
    created_at: datetime
