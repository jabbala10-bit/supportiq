"""
src/api/routes/support.py
--------------------------
Primary support query endpoint.

POST /api/v1/support/query — Receives a customer query and returns
an AI-generated answer routed through the appropriate specialist agent.

Authentication: JWT bearer token.
Rate limiting: 60 req/min per customer_id (enforced by middleware).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.core.schemas import QueryRequest, QueryResponse
from src.observability.logging import get_logger

logger = get_logger(__name__)
router  = APIRouter()
security = HTTPBearer()


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit a customer support query",
    description=(
        "Routes the query through the Adaptive RAG system. "
        "The router classifies the query and delegates to the SQL agent "
        "(order/account), RAG agent (policy/product), or Web agent (live info). "
        "Returns the AI answer with agent attribution, confidence, and citations."
    ),
)
async def submit_query(
    request_body: QueryRequest,
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> QueryResponse:
    """Process a customer support query through the multi-agent pipeline."""
    orchestrator = request.app.state.orchestrator

    logger.info(
        "support.query.received",
        customer_id=request_body.customer_id,
        channel=request_body.channel,
        query_preview=request_body.query[:80],
    )

    start = time.monotonic()

    answer = await orchestrator.process_query(
        query_text=request_body.query,
        customer_id=request_body.customer_id,
        session_id=request_body.session_id,
        channel=request_body.channel,
    )

    elapsed_ms = (time.monotonic() - start) * 1000

    logger.info(
        "support.query.complete",
        customer_id=request_body.customer_id,
        agent_used=answer.agent_used.value,
        confidence=answer.confidence,
        requires_escalation=answer.requires_escalation,
        elapsed_ms=round(elapsed_ms, 0),
    )

    return QueryResponse(
        ticket_id=str(answer.answer_id),
        answer=answer.answer,
        agent_used=answer.agent_used.value,
        confidence=round(answer.confidence, 3),
        citations=answer.citations,
        requires_escalation=answer.requires_escalation,
        escalation_reason=(
            answer.escalation_reason.value if answer.escalation_reason else None
        ),
        answer_ms=round(elapsed_ms, 1),
        message=(
            "⚠️ Escalated to human agent — you'll receive a follow-up shortly."
            if answer.requires_escalation
            else "✅ Answered by AI support"
        ),
    )
