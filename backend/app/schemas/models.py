"""Pydantic schemas for registered model endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class ModelResponse(BaseModel):
    """Public metadata for a verified registered model card."""

    id: str
    name: str
    version: str
    dataset: str
    checkpoint_sha256: str
    supported_bands: list[str]
    min_resolution_m: float | None
    max_resolution_m: float | None
    metrics: dict[str, Any] | None
    is_active: bool
    created_at: datetime
