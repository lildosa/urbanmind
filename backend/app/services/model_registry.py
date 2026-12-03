"""Model registry synchronization from canonical model_card.json files."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.model_record import ModelRecord
from ml.inference import GeospatialValidationError, load_verified_model_card

logger = logging.getLogger(__name__)


def sync_models_from_cards(db: Session, checkpoints_dir: Path) -> list[ModelRecord]:
    """Scan model_card.json files, verify SHA-256 integrity, and sync SQLite index."""
    discovered_names: set[str] = set()

    if checkpoints_dir.is_dir():
        for card_path in sorted(checkpoints_dir.glob("*/model_card.json")):
            try:
                card = load_verified_model_card(card_path)
            except GeospatialValidationError as exc:
                logger.warning(
                    "Skipping invalid model card %s: %s", card_path.parent.name, exc.message
                )
                continue

            name = str(card["model_name"])
            discovered_names.add(name)
            res_range = card["resolution_range_m"]

            existing = db.scalar(select(ModelRecord).where(ModelRecord.name == name))
            if existing is None:
                record = ModelRecord(
                    name=name,
                    version=str(card["version"]),
                    dataset=str(card["dataset"]),
                    checkpoint_sha256=str(card["checkpoint_sha256"]),
                    card_path=str(card_path.resolve()),
                    supported_bands_json=json.dumps(card["bands"]),
                    min_resolution_m=float(res_range[0]),
                    max_resolution_m=float(res_range[1]),
                    metrics_json=json.dumps(card.get("metrics")),
                    is_active=True,
                )
                db.add(record)
            else:
                existing.version = str(card["version"])
                existing.dataset = str(card["dataset"])
                existing.checkpoint_sha256 = str(card["checkpoint_sha256"])
                existing.card_path = str(card_path.resolve())
                existing.supported_bands_json = json.dumps(card["bands"])
                existing.min_resolution_m = float(res_range[0])
                existing.max_resolution_m = float(res_range[1])
                existing.metrics_json = json.dumps(card.get("metrics"))
                existing.is_active = True

    all_rows = list(db.scalars(select(ModelRecord)).all())
    for row in all_rows:
        if row.name not in discovered_names:
            row.is_active = False

    db.commit()
    return (
        [row for row in all_rows if row.is_active]
        if all_rows
        else list(db.scalars(select(ModelRecord).where(ModelRecord.is_active.is_(True))).all())
    )
