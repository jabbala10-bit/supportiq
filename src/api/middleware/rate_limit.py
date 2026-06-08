"""
src/api/middleware/rate_limit.py
---------------------------------
Per-customer-ID rate limiter using a sliding window counter.

Rate limits by customer_id (from request body or header) rather than
IP address — customers behind a corporate NAT share an IP but should
have individual rate limits. Falls back to IP if no customer_id available.

Production: replace defaultdict with Redis for multi-instance deployments.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

EXEMPT_PATHS = {"/api/v1/health", "/api/v1/ready", "/metrics"}


class CustomerRateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding window rate limiter keyed by customer_id."""

    def __init__(self, app, calls_per_minute: int = 60) -> None:
        super().__init__(app)
        self._limit  = calls_per_minute
        self._window = 60.0
        self._calls: dict[str, list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        # Prefer customer_id header; fall back to IP
        key = request.headers.get("X-Customer-ID") or (
            request.client.host if request.client else "unknown"
        )
        now = time.monotonic()

        # Purge expired entries
        self._calls[key] = [t for t in self._calls[key] if now - t < self._window]

        if len(self._calls[key]) >= self._limit:
            return JSONResponse(
                status_code=429,
                content={
                    "error_code": "RATE_LIMIT_EXCEEDED",
                    "message": f"Rate limit: {self._limit} requests/minute. Retry after 60s.",
                },
                headers={"Retry-After": "60"},
            )

        self._calls[key].append(now)
        return await call_next(request)
