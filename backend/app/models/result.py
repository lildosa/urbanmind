"""SQLAlchemy model for analysis summary metrics and artifact paths (results table)."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class Result(Base):
    """Measured outputs, QC summary path, and raster artifact locations for an analysis."""

    __tablename__ = "results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    analysis_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    changed_ha: Mapped[float] = mapped_column(Float, nullable=False)
    valid_area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    percent_change: Mapped[float] = mapped_column(Float, nullable=False)
    mean_changed_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_valid_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    prob_raster_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    binary_raster_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    qc_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
