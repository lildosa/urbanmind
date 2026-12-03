"""Optional API-key auth, per-client rate limiting, upload quotas, and concurrency caps."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, Header, Request

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import RateLimitError, UnauthorizedError


def get_client_ip(request: Request) -> str:
    """Resolve client identifier from connection peer (ignoring spoofable headers by default)."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce constant-time X-API-Key check when URBANMIND_API_KEY is configured."""
    expected = settings.api_key
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise UnauthorizedError()


class ClientSecurityLimiter:
    """Thread-safe sliding-window rate limiter, upload quota, and concurrency guard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._upload_bytes: dict[str, deque[tuple[float, int]]] = defaultdict(deque)
        self._active_uploads: dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        """Clear all tracked client counters (used in tests)."""
        with self._lock:
            self._requests.clear()
            self._upload_bytes.clear()
            self._active_uploads.clear()

    def check_rate_limit(self, client_id: str, *, max_requests: int, window_seconds: int) -> None:
        """Reject requests exceeding sliding-window limit."""
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            bucket = self._requests[client_id]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                raise RateLimitError(
                    "Too many requests from this client.",
                    hint=f"Limit is {max_requests} requests per {window_seconds}s.",
                )
            bucket.append(now)

    def acquire_upload_slot(self, client_id: str, *, max_concurrent: int) -> None:
        """Acquire a per-client concurrent upload slot."""
        with self._lock:
            if self._active_uploads[client_id] >= max_concurrent:
                raise RateLimitError(
                    "Too many concurrent uploads from this client.",
                    hint=f"Maximum {max_concurrent} concurrent uploads permitted.",
                )
            self._active_uploads[client_id] += 1

    def release_upload_slot(self, client_id: str) -> None:
        """Release a per-client concurrent upload slot."""
        with self._lock:
            current = self._active_uploads.get(client_id, 0)
            if current <= 1:
                self._active_uploads.pop(client_id, None)
            else:
                self._active_uploads[client_id] = current - 1

    def record_upload_bytes(
        self,
        client_id: str,
        num_bytes: int,
        *,
        quota_bytes: int,
        window_seconds: int,
    ) -> None:
        """Track uploaded bytes in the current window and enforce quota."""
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            bucket = self._upload_bytes[client_id]
            while bucket and bucket[0][0] < cutoff:
                bucket.popleft()
            used = sum(size for _, size in bucket)
            if used + num_bytes > quota_bytes:
                raise RateLimitError(
                    "Client upload quota exceeded.",
                    hint="Wait before uploading additional imagery.",
                )
            bucket.append((now, num_bytes))


security_limiter = ClientSecurityLimiter()
