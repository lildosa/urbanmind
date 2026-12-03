"""Health check endpoint verifying API and SQLite database readiness."""

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import DatabaseUnavailableError
from backend.app.db.session import check_db_connection, get_db
from backend.app.schemas.common import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service and SQLite database health status."""
    try:
        check_db_connection(db)
    except SQLAlchemyError as exc:
        logger.error("Health check database query failed: %s", type(exc).__name__)
        raise DatabaseUnavailableError() from exc

    return HealthResponse(
        status="ok",
        database="connected",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )
