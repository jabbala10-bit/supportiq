"""
tests/integration/test_api_support.py
---------------------------------------
Integration tests for the SupportIQ API endpoints.

All external services (LLM, MySQL, ChromaDB) are mocked.
Exercises full middleware stack: auth, rate limiting, audit logging.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.agents.orchestrator import SupportIQOrchestrator
from src.api.main import create_app
from src.core.schemas import (
    AgentType,
    EscalationReason,
    QueryRoute,
    SupportAnswer,
)
from src.utils.config import Settings


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_settings() -> Settings:
    return Settings(
        env="development",
        ollama_base_url="http://mock-ollama",
        chroma_host="mock-chroma",
        chroma_port=8200,
        mysql_host="mock-mysql",
        mysql_password="mock-pass",
        rate_limit_rpm=1000,
        jwt_secret_key="test-secret",
        json_logs=False,
    )


def make_mock_orchestrator(
    answer_text: str = "Your order was shipped on June 1st.",
    agent: AgentType = AgentType.SQL,
    confidence: float = 0.92,
    escalated: bool = False,
    escalation_reason: EscalationReason | None = None,
) -> AsyncMock:
    """Create a mock orchestrator returning a predetermined answer."""
    orch = AsyncMock(spec=SupportIQOrchestrator)
    orch.process_query.return_value = SupportAnswer(
        query="test query",
        answer=answer_text,
        agent_used=agent,
        route=QueryRoute.ORDER_LOOKUP,
        confidence=confidence,
        citations=[],
        requires_escalation=escalated,
        escalation_reason=escalation_reason,
        answer_ms=850.0,
    )
    return orch


@pytest_asyncio.fixture
async def app(test_settings):
    application = create_app(test_settings)

    # Patch all services with mocks
    application.state.llm_service   = AsyncMock()
    application.state.llm_service.health_check.return_value = True
    application.state.llm_service.close = AsyncMock()

    application.state.mysql_service = AsyncMock()
    application.state.mysql_service.connect  = AsyncMock()
    application.state.mysql_service.health_check.return_value = True
    application.state.mysql_service.close    = AsyncMock()

    application.state.retriever = AsyncMock()
    application.state.retriever.health_check.return_value = True

    application.state.orchestrator = make_mock_orchestrator()

    yield application


@pytest_asyncio.fixture
async def client(app) -> AsyncClient:
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        headers={
            "Authorization": "Bearer test-token",
            "X-Customer-ID": "CUST-TEST-001",
        },
    ) as ac:
        yield ac, app


# ── Support query tests ───────────────────────────────────────────────────────

class TestSupportQueryEndpoint:
    ENDPOINT = "/api/v1/support/query"

    @pytest.mark.asyncio
    async def test_successful_query_returns_200(self, client):
        cl, app = client
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "Where is my order?",
            "channel":     "web",
        })
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_response_has_required_fields(self, client):
        cl, _ = client
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "What is your return policy?",
        })
        body = resp.json()
        required = {"ticket_id", "answer", "agent_used", "confidence",
                    "citations", "requires_escalation", "answer_ms", "message"}
        assert required.issubset(body.keys())

    @pytest.mark.asyncio
    async def test_sql_agent_answer_returned_correctly(self, client):
        cl, app = client
        app.state.orchestrator = make_mock_orchestrator(
            answer_text="Your order shipped June 1st via UPS. Tracking: 1Z999AA1.",
            agent=AgentType.SQL,
            confidence=0.94,
        )
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "Where is my order?",
        })
        body = resp.json()
        assert "shipped" in body["answer"]
        assert body["agent_used"] == "sql"
        assert body["confidence"] > 0.90

    @pytest.mark.asyncio
    async def test_escalated_answer_flagged(self, client):
        cl, app = client
        app.state.orchestrator = make_mock_orchestrator(
            answer_text="A specialist will contact you shortly.",
            agent=AgentType.HUMAN,
            confidence=1.0,
            escalated=True,
            escalation_reason=EscalationReason.SENTIMENT_NEGATIVE,
        )
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "I am furious about this!",
        })
        body = resp.json()
        assert body["requires_escalation"] is True
        assert body["escalation_reason"] == "negative_sentiment"
        assert "⚠️" in body["message"] or "Escalated" in body["message"]

    @pytest.mark.asyncio
    async def test_missing_query_returns_422(self, client):
        cl, _ = client
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            # Missing "query" field
        })
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_empty_query_returns_422(self, client):
        cl, _ = client
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "",
        })
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_query_too_long_returns_422(self, client):
        cl, _ = client
        resp = await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-001",
            "session_id":  "sess-001",
            "query":       "x" * 4001,
        })
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_auth_returns_403(self, app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as unauthed:
            resp = await unauthed.post(self.ENDPOINT, json={
                "customer_id": "CUST-001",
                "session_id":  "sess-001",
                "query":       "Where is my order?",
            })
            assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_orchestrator_called_with_correct_params(self, client):
        cl, app = client
        orch = make_mock_orchestrator()
        app.state.orchestrator = orch

        await cl.post(self.ENDPOINT, json={
            "customer_id": "CUST-XYZ",
            "session_id":  "sess-XYZ",
            "query":       "Test query",
            "channel":     "mobile",
        })

        orch.process_query.assert_called_once_with(
            query_text="Test query",
            customer_id="CUST-XYZ",
            session_id="sess-XYZ",
            channel="mobile",
        )


# ── Health endpoint tests ─────────────────────────────────────────────────────

class TestHealthEndpoints:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, client):
        cl, _ = client
        resp = await cl.get("/api/v1/health")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_health_response_structure(self, client):
        cl, _ = client
        resp = await cl.get("/api/v1/health")
        body = resp.json()
        assert "status" in body
        assert "ollama_reachable" in body
        assert "mysql_reachable" in body
        assert "chromadb_reachable" in body

    @pytest.mark.asyncio
    async def test_health_no_auth_required(self, app):
        """Health endpoint must work without auth — for K8s probes."""
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as cl:
            resp = await cl.get("/api/v1/health")
            assert resp.status_code == 200
