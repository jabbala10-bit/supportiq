"""
tests/unit/test_router.py
--------------------------
Unit tests for the Adaptive Router agent.
All LLM calls are mocked — no Ollama needed.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.router import RouterAgent
from src.core.schemas import (
    CustomerQuery,
    EscalationReason,
    QueryRoute,
    TicketStatus,
)
from src.core.state import make_initial_state


def make_mock_llm(route: str, confidence: float, reasoning: str = "test") -> AsyncMock:
    """Return a mock LLMService that returns a specific routing decision."""
    svc = AsyncMock()
    svc.chat.return_value = json.dumps({
        "route":                  route,
        "confidence":             confidence,
        "reasoning":              reasoning,
        "detected_intent":        f"Customer wants {route}",
        "requires_order_id":      route == "order_lookup",
        "requires_customer_auth": route in ("order_lookup", "complex"),
        "estimated_complexity":   "low",
    })
    return svc


def make_state(query_text: str, history: list | None = None) -> dict:
    q = CustomerQuery(
        customer_id="CUST-TEST-001",
        session_id="sess-test",
        query_text=query_text,
    )
    return make_initial_state(q, history)


class TestRouterClassification:
    @pytest.mark.asyncio
    async def test_order_query_routes_to_sql(self):
        router = RouterAgent(make_mock_llm("order_lookup", 0.95))
        state  = make_state("Where is my order ORD-2026-001?")
        result = await router.classify(state)

        assert result["route"] == QueryRoute.ORDER_LOOKUP
        assert result["requires_escalation"] is False

    @pytest.mark.asyncio
    async def test_policy_query_routes_to_rag(self):
        router = RouterAgent(make_mock_llm("policy_question", 0.90))
        state  = make_state("What is your return policy?")
        result = await router.classify(state)

        assert result["route"] == QueryRoute.POLICY_QUESTION

    @pytest.mark.asyncio
    async def test_live_info_routes_to_web(self):
        router = RouterAgent(make_mock_llm("live_info", 0.88))
        state  = make_state("Are there any promotions happening today?")
        result = await router.classify(state)

        assert result["route"] == QueryRoute.LIVE_INFO

    @pytest.mark.asyncio
    async def test_complex_query_escalates(self):
        router = RouterAgent(make_mock_llm("complex", 0.92))
        state  = make_state("I'm so angry, you lost my package and charged me twice!")
        result = await router.classify(state)

        assert result["route"] == QueryRoute.COMPLEX
        assert result["requires_escalation"] is True
        assert result["ticket_status"] == TicketStatus.ESCALATED

    @pytest.mark.asyncio
    async def test_low_router_confidence_escalates(self):
        """When the LLM returns confidence < 0.50, RouterDecision auto-escalates."""
        router = RouterAgent(make_mock_llm("order_lookup", 0.35))
        state  = make_state("ambiguous unclear query")
        result = await router.classify(state)

        # RouterDecision model validator converts low confidence to COMPLEX
        assert result["route"] == QueryRoute.COMPLEX

    @pytest.mark.asyncio
    async def test_messages_appended_to_state(self):
        """Every router classification must append an audit message."""
        router = RouterAgent(make_mock_llm("policy_question", 0.87))
        state  = make_state("What is your warranty policy?")
        result = await router.classify(state)

        assert len(result["messages"]) > 0
        assert "router" in result["messages"][0]["content"].lower() or \
               "policy" in result["messages"][0]["content"].lower()


class TestNegativeSentimentDetection:
    @pytest.mark.asyncio
    async def test_furious_triggers_escalation(self):
        """Explicit anger words should bypass LLM and escalate immediately."""
        router = RouterAgent(AsyncMock())    # LLM should NOT be called
        state  = make_state("I am FURIOUS about this. This is the worst service EVER!!!")
        result = await router.classify(state)

        assert result["route"] == QueryRoute.COMPLEX
        assert result["requires_escalation"] is True
        assert result["escalation_reason"] == EscalationReason.SENTIMENT_NEGATIVE

    @pytest.mark.asyncio
    async def test_fraud_word_triggers_escalation(self):
        router = RouterAgent(AsyncMock())
        state  = make_state("This is a SCAM. I'm reporting you for FRAUD.")
        result = await router.classify(state)

        assert result["requires_escalation"] is True
        # LLM should not be called for obvious sentiment triggers
        router._llm.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_normal_complaint_does_not_auto_escalate(self):
        """Mild dissatisfaction should still go through the LLM router."""
        router = RouterAgent(make_mock_llm("policy_question", 0.80))
        state  = make_state("I'm a bit disappointed with my order quality.")
        result = await router.classify(state)

        # Normal phrasing, not auto-escalated — goes to LLM
        router._llm.chat.assert_called_once()


class TestRouterWithHistory:
    @pytest.mark.asyncio
    async def test_history_included_in_prompt(self):
        """Conversation history should be included in the classification prompt."""
        llm_mock = make_mock_llm("order_lookup", 0.90)
        router   = RouterAgent(llm_mock)

        history = [
            {"role": "user",      "content": "My order hasn't arrived"},
            {"role": "assistant", "content": "I can look that up for you."},
        ]
        state = make_state("Can you check again?", history=history)
        await router.classify(state)

        # Verify the LLM was called with history context
        call_args = llm_mock.chat.call_args
        user_message = call_args.kwargs.get("user_message", "")
        assert "Conversation history" in user_message or "hasn't arrived" in user_message


class TestRouterErrorHandling:
    @pytest.mark.asyncio
    async def test_llm_returning_invalid_json_raises_router_error(self):
        from src.core.exceptions import RouterError
        llm = AsyncMock()
        llm.chat.return_value = "this is not json at all"

        router = RouterAgent(llm)
        state  = make_state("test query")

        with pytest.raises(RouterError, match="non-JSON"):
            await router.classify(state)

    @pytest.mark.asyncio
    async def test_llm_timeout_raises_router_error(self):
        import httpx
        from src.core.exceptions import RouterError

        llm = AsyncMock()
        llm.chat.side_effect = httpx.TimeoutException("timeout")

        router = RouterAgent(llm)
        state  = make_state("test query")

        with pytest.raises(RouterError):
            await router.classify(state)
