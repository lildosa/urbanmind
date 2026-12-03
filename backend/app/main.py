"""FastAPI application entrypoint, lifespan worker queue, and security middleware."""

from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.db.session import SessionLocal, create_db_engine, get_db
from backend.app.services.job_queue import AnalysisJobQueue


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    if settings is not None:
        engine = create_db_engine(cfg.database_url)
        session_factory = sessionmaker(
            bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    else:
        engine = None
        session_factory = SessionLocal

    job_queue = AnalysisJobQueue(session_factory=session_factory, settings=cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.job_queue = job_queue
        job_queue.start()
        try:
            yield
        finally:
            job_queue.stop()
            if engine is not None:
                engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url="/api/docs" if cfg.environment != "production" else None,
        redoc_url="/api/redoc" if cfg.environment != "production" else None,
        lifespan=lifespan,
    )
    app.state.job_queue = job_queue

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def add_security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    register_exception_handlers(app)
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: cfg

        def _override_get_db() -> Generator[Session, None, None]:
            db = session_factory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
    app.include_router(api_v1_router)
    return app


app = create_app()
