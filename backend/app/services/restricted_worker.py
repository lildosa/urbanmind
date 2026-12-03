"""Subprocess launcher for restricted raster parsing and inference."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationFailedError


def _sanitized_worker_env() -> dict[str, str]:
    """Build a minimal environment for the restricted worker without network proxy vars."""
    env: dict[str, str] = {}
    for key in ("PATH", "HOME", "LANG", "LC_ALL", "PYTHONPATH", "VIRTUAL_ENV"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["GDAL_NUM_THREADS"] = "1"
    return env


def run_restricted_worker(
    action: str,
    payload: dict[str, Any],
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Execute a raster validation or inference task in a bounded subprocess."""
    request = {
        "action": action,
        "payload": payload,
        "cpu_seconds": settings.worker_cpu_seconds,
        "max_file_bytes": settings.worker_max_file_bytes,
    }
    try:
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "backend.app.services.worker_entrypoint"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=settings.worker_timeout_seconds,
            env=_sanitized_worker_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValidationFailedError(
            "Raster processing timed out inside restricted worker.",
            hint="Use a smaller raster extent or increase worker timeout.",
            status_code=504,
        ) from exc

    stdout = proc.stdout.strip()
    if not stdout:
        raise ValidationFailedError(
            "Restricted worker terminated unexpectedly while parsing raster.",
            hint="Verify the uploaded GeoTIFF is valid and uncorrupted.",
            status_code=400,
        )

    try:
        response = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ValidationFailedError(
            "Restricted worker returned an invalid response.",
            hint="Check server logs for details.",
            status_code=500,
        ) from exc

    if not response.get("ok"):
        raise ValidationFailedError(
            str(response.get("message", "Raster processing failed.")),
            hint=response.get("hint"),
            status_code=400 if response.get("code") == "validation_failed" else 422,
        )

    return dict(response["data"])
