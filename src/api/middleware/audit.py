"""
src/api/middleware/audit.py
----------------------------
ISO 27001 / GDPR-compliant audit logging middleware.

Logs: timestamp, method, path, status_code, latency_ms, request_id,
      has_auth, channel, customer_id_hash (hashed, not raw — privacy).

NEVER logs: query text (may contain PII), response body, raw customer_id.
"""

from __future__ import annotations

import hashlib
import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from src.observability.logging import get_logger

logger = get_logger("audit")


class AuditMiddleware(BaseHTTPMiddleware):
    """Append-only audit log for every HTTP request."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start      = time.monotonic()
        request_id = request.headers.get("X-Request-ID", "none")

        # Hash customer_id for audit log — never log raw identifiers
        raw_customer = request.headers.get("X-Customer-ID", "")
        customer_hash = hashlib.sha256(raw_customer.encode()).hexdigest()[:12] if raw_customer else "none"

        response = await call_next(request)

        logger.info(
            "audit.request",
            method=request.method,
            path=str(request.url.path),
            status_code=response.status_code,
            latency_ms=round((time.monotonic() - start) * 1000, 2),
            request_id=request_id,
            customer_hash=customer_hash,
            has_auth="Authorization" in request.headers,
            channel=request.headers.get("X-Channel", "unknown"),
        )
        return response
