"""Pytest fixtures for backend unit, security, and API integration tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.core.security import security_limiter
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    """Return a temporary SQLite database URL with Alembic migrations applied."""
    db_path = tmp_path / "test_urbanmind.db"
    db_url = f"sqlite:///{db_path}"

    alembic_cfg = Config("backend/alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")
    return db_url


@pytest.fixture()
def test_settings(tmp_path: Path, temp_db_url: str) -> Settings:
    """Isolated settings pointing to tmp_path data/artifacts directories."""
    return Settings(
        database_url=temp_db_url,
        environment="test",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )


@pytest.fixture()
def client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to a migrated temporary SQLite DB."""
    security_limiter.reset()
    engine = create_db_engine(test_settings.database_url)
    testing_session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    def override_get_db() -> Generator[Session, None, None]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    security_limiter.reset()
    engine.dispose()
