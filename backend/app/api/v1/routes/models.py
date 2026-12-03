"""Registered model listing endpoint."""

import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.db.session import get_db
from backend.app.schemas.models import ModelResponse
from backend.app.services.model_registry import sync_models_from_cards

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelResponse])
def list_models(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[ModelResponse]:
    """Synchronize validated model cards and return active registered models."""
    records = sync_models_from_cards(db, settings.checkpoints_dir)
    return [
        ModelResponse(
            id=rec.id,
            name=rec.name,
            version=rec.version,
            dataset=rec.dataset,
            checkpoint_sha256=rec.checkpoint_sha256,
            supported_bands=json.loads(rec.supported_bands_json),
            min_resolution_m=rec.min_resolution_m,
            max_resolution_m=rec.max_resolution_m,
            metrics=json.loads(rec.metrics_json) if rec.metrics_json else None,
            is_active=rec.is_active,
            created_at=rec.created_at,
        )
        for rec in records
    ]
