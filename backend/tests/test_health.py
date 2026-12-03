"""Tests for D1 health endpoint, security headers, and Alembic schema."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from backend.app.db.session import create_db_engine


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["app"] == "URBANMIND"
    assert payload["environment"] == "test"


def test_security_headers_are_present(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert response.headers["cache-control"] == "no-store"


def test_alembic_migration_creates_all_five_tables(temp_db_url: str) -> None:
    engine = create_db_engine(temp_db_url)
    try:
        table_names = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()

    expected = {"models", "images", "analyses", "results", "polygons", "alembic_version"}
    assert expected.issubset(table_names)


def test_health_returns_503_when_db_unavailable(client: TestClient, tmp_path: Path) -> None:
    missing_dir_db = f"sqlite:///{tmp_path / 'nonexistent_dir' / 'broken.db'}"
    broken_engine = create_db_engine(missing_dir_db)

    from backend.app.db.session import get_db
    from backend.app.main import create_app

    app = create_app()

    def broken_db():
        from sqlalchemy.orm import sessionmaker

        session_cls = sessionmaker(bind=broken_engine)
        db = session_cls()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = broken_db
    with TestClient(app) as broken_client:
        response = broken_client.get("/api/v1/health")
    broken_engine.dispose()

    assert response.status_code == 503
    payload = response.json()
    assert payload["code"] == "database_unavailable"
    assert "nonexistent_dir" not in payload["message"]
