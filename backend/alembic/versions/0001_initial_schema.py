"""Create initial URBANMIND tables: models, images, analyses, results, polygons.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-01 21:20:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "models",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("dataset", sa.String(length=64), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=False),
        sa.Column("card_path", sa.String(length=512), nullable=False),
        sa.Column("supported_bands_json", sa.Text(), nullable=False),
        sa.Column("min_resolution_m", sa.Float(), nullable=True),
        sa.Column("max_resolution_m", sa.Float(), nullable=True),
        sa.Column("metrics_json", sa.Text(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_index("ix_models_name", "models", ["name"], unique=True)

    op.create_table(
        "images",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("stored_filename", sa.String(length=128), nullable=False),
        sa.Column("storage_path", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("band_count", sa.Integer(), nullable=False),
        sa.Column("dtype", sa.String(length=32), nullable=False),
        sa.Column("crs", sa.String(length=128), nullable=False),
        sa.Column("resolution_x", sa.Float(), nullable=False),
        sa.Column("resolution_y", sa.Float(), nullable=False),
        sa.Column("bounds_json", sa.Text(), nullable=False),
        sa.Column("nodata_value", sa.Float(), nullable=True),
        sa.Column("acquisition_date", sa.Date(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("stored_filename"),
    )

    op.create_table(
        "analyses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_name", sa.String(length=200), nullable=False),
        sa.Column("region_name", sa.String(length=200), nullable=True),
        sa.Column("image_a_id", sa.String(length=36), nullable=False),
        sa.Column("image_b_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("config_snapshot_json", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["image_a_id"], ["images.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["image_b_id"], ["images.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analyses_image_a_id", "analyses", ["image_a_id"], unique=False)
    op.create_index("ix_analyses_image_b_id", "analyses", ["image_b_id"], unique=False)
    op.create_index("ix_analyses_model_id", "analyses", ["model_id"], unique=False)
    op.create_index("ix_analyses_status", "analyses", ["status"], unique=False)

    op.create_table(
        "results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("analysis_id", sa.String(length=36), nullable=False),
        sa.Column("changed_ha", sa.Float(), nullable=False),
        sa.Column("valid_area_ha", sa.Float(), nullable=False),
        sa.Column("percent_change", sa.Float(), nullable=False),
        sa.Column("mean_changed_probability", sa.Float(), nullable=True),
        sa.Column("mean_valid_probability", sa.Float(), nullable=True),
        sa.Column("prob_raster_path", sa.String(length=512), nullable=True),
        sa.Column("binary_raster_path", sa.String(length=512), nullable=True),
        sa.Column("qc_json_path", sa.String(length=512), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("analysis_id"),
    )
    op.create_index("ix_results_analysis_id", "results", ["analysis_id"], unique=True)

    op.create_table(
        "polygons",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("analysis_id", sa.String(length=36), nullable=False),
        sa.Column("geometry_geojson", sa.Text(), nullable=False),
        sa.Column("geometry_wkt", sa.Text(), nullable=True),
        sa.Column("area_ha", sa.Float(), nullable=False),
        sa.Column("mean_probability", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_polygons_analysis_id", "polygons", ["analysis_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_polygons_analysis_id", table_name="polygons")
    op.drop_table("polygons")

    op.drop_index("ix_results_analysis_id", table_name="results")
    op.drop_table("results")

    op.drop_index("ix_analyses_status", table_name="analyses")
    op.drop_index("ix_analyses_model_id", table_name="analyses")
    op.drop_index("ix_analyses_image_b_id", table_name="analyses")
    op.drop_index("ix_analyses_image_a_id", table_name="analyses")
    op.drop_table("analyses")

    op.drop_table("images")

    op.drop_index("ix_models_name", table_name="models")
    op.drop_table("models")
