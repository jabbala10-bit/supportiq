"""
src/api/routes/health.py
"""
from fastapi import APIRouter, Request
from src.core.schemas import HealthResponse
from src.utils.config import get_settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    llm_ok    = await request.app.state.llm_service.health_check()
    mysql_ok  = await request.app.state.mysql_service.health_check()
    chroma_ok = await request.app.state.retriever.health_check()
    return HealthResponse(
        status="ok" if all([llm_ok, chroma_ok]) else "degraded",
        version=settings.app_version,
        ollama_reachable=llm_ok,
        chromadb_reachable=chroma_ok,
        mysql_reachable=mysql_ok,
    )


@router.get("/ready")
async def ready(request: Request) -> dict:
    llm_ok    = await request.app.state.llm_service.health_check()
    chroma_ok = await request.app.state.retriever.health_check()
    if not (llm_ok and chroma_ok):
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Dependencies not ready")
    return {"status": "ready"}
