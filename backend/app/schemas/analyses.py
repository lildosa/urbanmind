"""Pydantic schemas for analyses, results, polygons, and QC endpoints."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalysisCreateRequest(BaseModel):
    """Request body for POST /api/v1/analyses."""

    project_name: str = Field(min_length=1, max_length=200)
    region_name: str | None = Field(default=None, max_length=200)
    image_a_id: str = Field(min_length=1, max_length=64)
    image_b_id: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=64)
    min_overlap_ratio: float = Field(default=0.60, ge=0.1, le=1.0)
    min_region_pixels: int = Field(default=4, ge=1, le=10000)
    min_polygon_area_ha: float = Field(default=0.01, ge=0.0, le=1000.0)
    ndvi_filter_enabled: bool = False


class AnalysisResponse(BaseModel):
    """Analysis job status and metadata."""

    id: str
    project_name: str
    region_name: str | None
    image_a_id: str
    image_b_id: str
    model_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class PolygonResponse(BaseModel):
    """Detected change polygon feature."""

    id: str
    geometry: dict[str, Any]
    area_ha: float
    mean_probability: float


class AnalysisResultsResponse(BaseModel):
    """Quantitative change-detection results and extracted polygons."""

    analysis_id: str
    changed_ha: float
    valid_area_ha: float
    percent_change: float
    mean_changed_probability: float | None
    mean_valid_probability: float | None
    warnings: list[dict[str, Any]]
    polygons: list[PolygonResponse]
    limitations_note: str
    created_at: datetime
