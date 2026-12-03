"""Typed domain exceptions and safe HTTP exception handlers."""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.schemas.common import ErrorResponse

logger = logging.getLogger(__name__)


class UrbanMindError(Exception):
    """Base application exception with user-safe message and fix hint."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        hint: str | None = None,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.status_code = status_code


class DatabaseUnavailableError(UrbanMindError):
    """Raised when the SQLite database cannot be reached."""

    def __init__(self) -> None:
        super().__init__(
            code="database_unavailable",
            message="The database is currently unavailable.",
            hint="Check the database file configuration and ensure migrations are applied.",
            status_code=503,
        )


class NotFoundError(UrbanMindError):
    """Raised when a requested resource does not exist."""

    def __init__(self, resource: str, hint: str | None = None) -> None:
        super().__init__(
            code="not_found",
            message=f"{resource} was not found.",
            hint=hint,
            status_code=404,
        )


class UnauthorizedError(UrbanMindError):
    """Raised when API-key authentication is configured and missing/invalid."""

    def __init__(self) -> None:
        super().__init__(
            code="unauthorized",
            message="Valid X-API-Key header is required for this operation.",
            hint="Provide the configured API key in the X-API-Key request header.",
            status_code=401,
        )


class RateLimitError(UrbanMindError):
    """Raised when a client exceeds rate, concurrency, or upload quota limits."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(
            code="rate_limit_exceeded",
            message=message,
            hint=hint or "Wait briefly and retry the request.",
            status_code=429,
        )


class QueueFullError(UrbanMindError):
    """Raised when the bounded analysis job queue is full."""

    def __init__(self) -> None:
        super().__init__(
            code="queue_full",
            message="The analysis job queue is currently full.",
            hint="Wait for an active analysis to complete before submitting another.",
            status_code=429,
        )


class ValidationFailedError(UrbanMindError):
    """Raised when upload or parameter validation fails."""

    def __init__(self, message: str, hint: str | None = None, status_code: int = 400) -> None:
        super().__init__(
            code="validation_failed",
            message=message,
            hint=hint,
            status_code=status_code,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers that never expose raw paths or stack traces."""

    @app.exception_handler(UrbanMindError)
    async def handle_urbanmind_error(_request: Request, exc: UrbanMindError) -> JSONResponse:
        body = ErrorResponse(code=exc.code, message=exc.message, hint=exc.hint)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning("Request validation failed: count=%d", len(exc.errors()))
        body = ErrorResponse(
            code="validation_error",
            message="The request parameters failed validation.",
            hint="Verify all required fields and parameter types match the API schema.",
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        body = ErrorResponse(
            code=f"http_{exc.status_code}",
            message=str(exc.detail) if isinstance(exc.detail, str) else "Request failed.",
            hint=None,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error: %s", type(exc).__name__)
        body = ErrorResponse(
            code="internal_error",
            message="An unexpected internal error occurred.",
            hint="Retry the request or inspect server logs if the problem persists.",
        )
        return JSONResponse(status_code=500, content=body.model_dump())
