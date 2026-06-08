"""
src/api/main.py
---------------
FastAPI application factory for SupportIQ.

Middleware stack (outer → inner):
1. CORSMiddleware       — cross-origin access for the Gradio UI
2. AuditMiddleware      — ISO 27001 compliance logging
3. RateLimitMiddleware  — per-customer-ID rate limiting
4. HTTPBearer security  — JWT validation on protected routes

Lifespan: initialises all service connections at startup,
closes them gracefully at shutdown.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.core.exceptions import SupportIQError
from src.observability.logging import configure_logging, get_logger
from src.observability.metrics import setup_prometheus
from src.utils.config import Settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    settings: Settings = app.state.settings
    configure_logging(log_level=settings.log_level, json_logs=settings.json_logs)
    logger.info("startup.begin", version=settings.app_version, env=settings.env)

    # Initialise MySQL connection pool
    await app.state.mysql_service.connect()
    logger.info("startup.mysql_pool_ready")

    # Warm up LLM health check
    llm_ok = await app.state.llm_service.health_check()
    if not llm_ok:
        logger.warning("startup.llm_not_ready_continuing_anyway")

    setup_prometheus(app)
    logger.info("startup.complete")

    yield   # --- Application runs ---

    logger.info("shutdown.begin")
    await app.state.llm_service.close()
    await app.state.mysql_service.close()
    logger.info("shutdown.complete")


def create_app(settings: Settings) -> FastAPI:
    """Construct and configure the FastAPI application."""
    app = FastAPI(
        title="SupportIQ API",
        description=(
            "Adaptive RAG multi-agent system for customer support automation. "
            "Routes queries across SQL, document RAG, and live web search."
        ),
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.state.settings = settings

    # ── Services ──────────────────────────────────────────────────────────────
    from src.services.llm_service import LLMService
    from src.services.mysql_service import MySQLService
    from src.agents.rag_agent.retriever import HybridRetriever

    app.state.llm_service = LLMService(
        ollama_base_url=settings.ollama_base_url,
        model_name=settings.llm_model,
    )
    app.state.mysql_service = MySQLService(
        host=settings.mysql_host,
        port=settings.mysql_port,
        database=settings.mysql_database,
        user=settings.mysql_user,
        password=settings.mysql_password,
    )
    app.state.retriever = HybridRetriever(
        chroma_host=settings.chroma_host,
        chroma_port=settings.chroma_port,
        ollama_base_url=settings.ollama_base_url,
        embed_model=settings.embed_model,
    )

    # Orchestrator is built fresh per-request (stateless except graph compile)
    from src.agents.orchestrator import SupportIQOrchestrator
    app.state.orchestrator = SupportIQOrchestrator(
        llm_service=app.state.llm_service,
        mysql_service=app.state.mysql_service,
        retriever=app.state.retriever,
    )

    # ── Middleware ─────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Customer-ID"],
    )

    from src.api.middleware.audit import AuditMiddleware
    from src.api.middleware.rate_limit import CustomerRateLimitMiddleware
    app.add_middleware(AuditMiddleware)
    app.add_middleware(CustomerRateLimitMiddleware, calls_per_minute=settings.rate_limit_rpm)

    # ── Exception handlers ────────────────────────────────────────────────────
    @app.exception_handler(SupportIQError)
    async def domain_exc_handler(request: Request, exc: SupportIQError) -> JSONResponse:
        logger.error("api.domain_error", code=exc.error_code, msg=str(exc))
        return JSONResponse(
            status_code=exc.http_status,
            content={"error_code": exc.error_code, "message": str(exc)},
        )

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("api.unhandled_error", path=str(request.url))
        return JSONResponse(
            status_code=500,
            content={"error_code": "INTERNAL_ERROR",
                     "message": "An unexpected error occurred."},
        )

    # ── Routes ────────────────────────────────────────────────────────────────
    from src.api.routes.support import router as support_router
    from src.api.routes.health import router as health_router

    app.include_router(health_router,   prefix="/api/v1",          tags=["Health"])
    app.include_router(support_router,  prefix="/api/v1/support",  tags=["Support"])

    return app


from src.utils.config import get_settings
app = create_app(get_settings())
