"""
tests/unit/test_schemas.py
--------------------------
Unit tests for core domain schemas — fast, no I/O.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.schemas import (
    CustomerQuery,
    EscalationReason,
    QueryRoute,
    QueryRequest,
    RouterDecision,
    SQLQuery,
    SupportAnswer,
    AgentType,
)


class TestCustomerQuery:
    def test_valid_query(self):
        q = CustomerQuery(customer_id="CUST-001", session_id="sess-abc", query_text="  Hello  ")
        assert q.query_text == "Hello"  # Sanitised

    def test_empty_query_rejected(self):
        with pytest.raises(ValidationError):
            CustomerQuery(customer_id="CUST-001", session_id="sess-abc", query_text="")

    def test_query_too_long_rejected(self):
        with pytest.raises(ValidationError):
            CustomerQuery(customer_id="CUST-001", session_id="sess-abc", query_text="x" * 4001)

    def test_invalid_channel_rejected(self):
        with pytest.raises(ValidationError):
            CustomerQuery(customer_id="CUST-001", session_id="sess-abc",
                          query_text="hello", channel="fax")

    def test_whitespace_normalised(self):
        q = CustomerQuery(customer_id="C1", session_id="s1",
                          query_text="  Where   is  my   order?  ")
        assert q.query_text == "Where is my order?"


class TestRouterDecision:
    def test_valid_decision(self):
        d = RouterDecision(
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.95,
            reasoning="Contains order reference",
            detected_intent="Customer wants order status",
            estimated_complexity="low",
        )
        assert d.route == QueryRoute.ORDER_LOOKUP

    def test_low_confidence_auto_escalates(self):
        """Confidence < 0.50 should auto-escalate to COMPLEX route."""
        d = RouterDecision(
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.35,  # Below threshold
            reasoning="Uncertain classification",
            detected_intent="Unclear",
        )
        assert d.route == QueryRoute.COMPLEX

    def test_high_confidence_does_not_escalate(self):
        d = RouterDecision(
            route=QueryRoute.POLICY_QUESTION,
            confidence=0.92,
            reasoning="Clear policy question",
            detected_intent="Return policy query",
        )
        assert d.route == QueryRoute.POLICY_QUESTION

    def test_invalid_complexity_rejected(self):
        with pytest.raises(ValidationError):
            RouterDecision(
                route=QueryRoute.GENERAL,
                confidence=0.8,
                reasoning="test",
                detected_intent="test",
                estimated_complexity="extreme",  # Not in low|medium|high
            )

    def test_confidence_boundary_exactly_050_does_not_escalate(self):
        """Confidence exactly 0.50 should NOT auto-escalate."""
        d = RouterDecision(
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.50,
            reasoning="Exactly on boundary",
            detected_intent="Order query",
        )
        assert d.route == QueryRoute.ORDER_LOOKUP


class TestSQLQuery:
    def test_valid_select_accepted(self):
        q = SQLQuery(
            sql="SELECT id, status FROM orders WHERE customer_id = 'CUST-001' LIMIT 10"
        )
        assert q.sql is not None

    def test_insert_rejected(self):
        with pytest.raises(ValidationError, match="Only SELECT"):
            SQLQuery(sql="INSERT INTO orders VALUES (1, 2, 3)")

    def test_delete_rejected(self):
        with pytest.raises(ValidationError):
            SQLQuery(sql="DELETE FROM orders WHERE 1=1")

    def test_drop_rejected(self):
        with pytest.raises(ValidationError):
            SQLQuery(sql="DROP TABLE orders")

    def test_update_rejected(self):
        with pytest.raises(ValidationError):
            SQLQuery(sql="UPDATE orders SET status='cancelled' WHERE id=1")

    def test_case_insensitive_detection(self):
        with pytest.raises(ValidationError):
            SQLQuery(sql="delete from orders where id = 1")


class TestSupportAnswer:
    def test_low_confidence_auto_escalates(self):
        """Confidence < 0.70 should auto-set requires_escalation=True."""
        a = SupportAnswer(
            query="Where is my order?",
            answer="I found your order.",
            agent_used=AgentType.SQL,
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.55,
            answer_ms=500.0,
        )
        assert a.requires_escalation is True
        assert a.escalation_reason == EscalationReason.LOW_CONFIDENCE

    def test_high_confidence_not_escalated(self):
        a = SupportAnswer(
            query="Where is my order?",
            answer="Your order was delivered on June 1st.",
            agent_used=AgentType.SQL,
            route=QueryRoute.ORDER_LOOKUP,
            confidence=0.93,
            answer_ms=1200.0,
        )
        assert a.requires_escalation is False
        assert a.escalation_reason is None

    def test_confidence_exactly_070_not_escalated(self):
        """Exactly 0.70 confidence should NOT escalate (threshold is < 0.70)."""
        a = SupportAnswer(
            query="test",
            answer="test answer",
            agent_used=AgentType.RAG,
            route=QueryRoute.POLICY_QUESTION,
            confidence=0.70,
            answer_ms=100.0,
        )
        assert a.requires_escalation is False

    def test_answer_id_is_uuid(self):
        import uuid
        a = SupportAnswer(
            query="test", answer="answer",
            agent_used=AgentType.WEB, route=QueryRoute.LIVE_INFO,
            confidence=0.80, answer_ms=200.0,
        )
        uuid.UUID(str(a.answer_id))  # Should not raise
