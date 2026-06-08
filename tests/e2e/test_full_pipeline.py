"""
tests/e2e/test_full_pipeline.py
--------------------------------
End-to-end tests simulating realistic customer support scenarios.
All 3 agent paths (SQL, RAG, Web) + escalation are tested.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.api.main import create_app
from src.core.schemas import (
    AgentType, CustomerQuery, EscalationReason, QueryRoute, SupportAnswer,
)
from src.utils.config import Settings


def build_app_with_orchestrator(orchestrator):
    settings = Settings(
        env="development",
        ollama_base_url="http://mock",
        chroma_host="mock",
        chroma_port=8200,
        mysql_host="mock",
        mysql_password="mock",
        rate_limit_rpm=1000,
        jwt_secret_key="e2e-secret",
        json_logs=False,
    )
    app = create_app(settings)
    app.state.llm_service   = AsyncMock()
    app.state.llm_service.health_check.return_value = True
    app.state.llm_service.close = AsyncMock()
    app.state.mysql_service = AsyncMock()
    app.state.mysql_service.connect = AsyncMock()
    app.state.mysql_service.health_check.return_value = True
    app.state.mysql_service.close = AsyncMock()
    app.state.retriever = AsyncMock()
    app.state.retriever.health_check.return_value = True
    app.state.orchestrator = orchestrator
    return app


def answer_factory(**kwargs) -> SupportAnswer:
    defaults = dict(
        query="test",
        answer="Test answer",
        agent_used=AgentType.SQL,
        route=QueryRoute.ORDER_LOOKUP,
        confidence=0.92,
        citations=[],
        answer_ms=1200.0,
    )
    defaults.update(kwargs)
    return SupportAnswer(**defaults)


class TestAllAgentRoutes:
    """One test per agent route — verifies correct attribution in response."""

    @pytest.mark.asyncio
    async def test_sql_agent_route(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(
            answer="Your order ORD-2026-001234 was shipped on June 1st via UPS. "
                   "Tracking: 1Z999AA10123456784. Expected delivery: June 10.",
            agent_used=AgentType.SQL,
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.96,
        )
        app = build_app_with_orchestrator(orch)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok", "X-Customer-ID": "CUST-001"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-001", "session_id": "s1",
                "query": "Where is my order ORD-2026-001234?",
            })
        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_used"] == "sql"
        assert "shipped" in body["answer"].lower() or "tracking" in body["answer"].lower()
        assert body["requires_escalation"] is False

    @pytest.mark.asyncio
    async def test_rag_agent_route(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(
            answer="Our return policy allows returns within 30 days of purchase. "
                   "Items must be in original packaging.",
            agent_used=AgentType.RAG,
            route=QueryRoute.POLICY_QUESTION,
            confidence=0.89,
            citations=["Return Policy Guide, p.3", "Customer FAQ, p.7"],
        )
        app = build_app_with_orchestrator(orch)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-002", "session_id": "s2",
                "query": "What is your return policy?",
            })
        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_used"] == "rag"
        assert len(body["citations"]) > 0
        assert "30 days" in body["answer"]

    @pytest.mark.asyncio
    async def test_web_agent_route(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(
            answer="We currently have a Summer Sale with 20% off all electronics. "
                   "Ends June 30, 2026.",
            agent_used=AgentType.WEB,
            route=QueryRoute.LIVE_INFO,
            confidence=0.75,
            web_sources=["https://shop.example.com/sale"],
        )
        app = build_app_with_orchestrator(orch)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-003", "session_id": "s3",
                "query": "Any sales today?",
            })
        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_used"] == "web"
        assert "sale" in body["answer"].lower() or "20%" in body["answer"]

    @pytest.mark.asyncio
    async def test_human_escalation_route(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(
            answer="I understand this has been frustrating. A senior specialist will contact you within 1 hour.",
            agent_used=AgentType.HUMAN,
            route=QueryRoute.COMPLEX,
            confidence=1.0,
            requires_escalation=True,
            escalation_reason=EscalationReason.SENTIMENT_NEGATIVE,
        )
        app = build_app_with_orchestrator(orch)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-004", "session_id": "s4",
                "query": "I am FURIOUS! You ruined my wedding day order!!!",
            })
        assert resp.status_code == 200
        body = resp.json()
        assert body["requires_escalation"] is True
        assert body["escalation_reason"] == "negative_sentiment"
        assert "⚠️" in body["message"]

    @pytest.mark.asyncio
    async def test_multi_turn_conversation_same_session(self):
        """Multiple queries with the same session_id should each get responses."""
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(
            answer="Session-aware response.", confidence=0.88
        )
        app = build_app_with_orchestrator(orch)
        session_id = "multi-turn-session"

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            for i in range(3):
                resp = await cl.post("/api/v1/support/query", json={
                    "customer_id": "CUST-005",
                    "session_id":  session_id,
                    "query":       f"Follow-up question {i}",
                })
                assert resp.status_code == 200

        # Orchestrator called 3 times with same session_id
        calls = orch.process_query.call_args_list
        assert len(calls) == 3
        assert all(c.kwargs["session_id"] == session_id for c in calls)


class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_unicode_query_handled(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory(answer="Response to unicode query.")
        app = build_app_with_orchestrator(orch)

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-006", "session_id": "s6",
                "query": "¿Dónde está mi pedido? 我的订单在哪里？",
            })
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_channel_mobile_accepted(self):
        orch = AsyncMock()
        orch.process_query.return_value = answer_factory()
        app = build_app_with_orchestrator(orch)

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer tok"},
        ) as cl:
            resp = await cl.post("/api/v1/support/query", json={
                "customer_id": "CUST-007", "session_id": "s7",
                "query": "Test from mobile",
                "channel": "mobile",
            })
        assert resp.status_code == 200
        orch.process_query.assert_called_once()
        assert orch.process_query.call_args.kwargs["channel"] == "mobile"
