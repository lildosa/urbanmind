"""SQLAlchemy model for detected change polygons (polygons table)."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class Polygon(Base):
    """Detected change region stored as GeoJSON/WKT text (no PostGIS in MVP)."""

    __tablename__ = "polygons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    analysis_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    geometry_geojson: Mapped[str] = mapped_column(Text, nullable=False)
    geometry_wkt: Mapped[str | None] = mapped_column(Text, nullable=True)
    area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    mean_probability: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
