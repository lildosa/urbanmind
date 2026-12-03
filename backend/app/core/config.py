"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for the URBANMIND backend."""

    model_config = SettingsConfigDict(
        env_prefix="URBANMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "URBANMIND"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "sqlite:///./urbanmind.db"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    data_dir: Path = Path("./data")
    artifacts_dir: Path = Path("./artifacts")

    # Security, upload limits, and worker isolation
    api_key: str | None = None
    max_upload_bytes: int = 256 * 1024 * 1024
    max_raster_width: int = 20_000
    max_raster_height: int = 20_000
    max_raster_bands: int = 16
    max_decompression_ratio: float = 100.0

    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    max_upload_quota_bytes: int = 1024 * 1024 * 1024
    max_concurrent_uploads: int = 4
    max_queue_size: int = 8

    worker_timeout_seconds: int = 300
    worker_cpu_seconds: int = 240
    worker_max_file_bytes: int = 1024 * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "interim" / "uploads"

    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_dir / "checkpoints"

    @property
    def predictions_dir(self) -> Path:
        return self.artifacts_dir / "predictions"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
