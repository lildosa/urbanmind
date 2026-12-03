"""Common API response schemas."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health."""

    status: Literal["ok"]
    database: Literal["connected"]
    app: str
    version: str
    environment: str


class ErrorResponse(BaseModel):
    """Standardized, client-safe error response."""

    code: str
    message: str
    hint: str | None = None
