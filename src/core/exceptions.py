"""
src/core/exceptions.py
-----------------------
Domain-specific exception hierarchy for SupportIQ.
"""


class SupportIQError(Exception):
    """Base exception — all domain errors inherit from here."""
    http_status: int = 500
    error_code:  str = "INTERNAL_ERROR"


class RouterError(SupportIQError):
    """Router failed to classify the query."""
    http_status = 503
    error_code  = "ROUTER_FAILED"


class SQLAgentError(SupportIQError):
    """SQL agent could not produce a valid query after retries."""
    http_status = 503
    error_code  = "SQL_AGENT_FAILED"


class SQLValidationError(SupportIQError):
    """Generated SQL failed safety validation (non-SELECT, injection attempt)."""
    http_status = 422
    error_code  = "SQL_VALIDATION_FAILED"


class RAGRetrievalError(SupportIQError):
    """RAG retrieval pipeline failed (ChromaDB unavailable, etc.)."""
    http_status = 503
    error_code  = "RAG_RETRIEVAL_FAILED"


class WebSearchError(SupportIQError):
    """Web search failed or returned no usable results."""
    http_status = 503
    error_code  = "WEB_SEARCH_FAILED"


class EscalationRequired(SupportIQError):
    """Raised when the agent pipeline determines human escalation is needed.
    Not an error — the API layer catches this and creates an escalation ticket.
    """
    http_status = 200
    error_code  = "ESCALATION_REQUIRED"


class DatabaseConnectionError(SupportIQError):
    """MySQL connection pool exhausted or database unreachable."""
    http_status = 503
    error_code  = "DATABASE_UNAVAILABLE"


class RateLimitError(SupportIQError):
    http_status = 429
    error_code  = "RATE_LIMIT_EXCEEDED"


class UnauthorizedError(SupportIQError):
    http_status = 403
    error_code  = "UNAUTHORIZED"
