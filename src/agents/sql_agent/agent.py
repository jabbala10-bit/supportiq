"""
src/agents/sql_agent/agent.py
------------------------------
SQL Agent — handles order/account/billing queries via MySQL.

Architecture: LangGraph ReAct agent with 5 specialised tools.
The agent loop: reason → call tool → observe result → reason again → ...

Max iterations: 8 (prevents runaway loops on complex queries).
Max SQL fix retries: 2 (before escalating to human).

See ADR-004: SQL Agent security and design rationale.
"""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from src.core.exceptions import SQLAgentError
from src.core.schemas import (
    AgentType,
    EscalationReason,
    QueryRoute,
    SQLResult,
    SupportAnswer,
    TicketStatus,
)
from src.core.state import SupportIQState
from src.observability.logging import get_logger
from src.observability.metrics import AGENT_LATENCY, AGENT_RESOLUTIONS
from src.services.llm_service import LLMService
from src.services.mysql_service import MySQLService
from src.agents.sql_agent.tools import build_sql_tools

logger = get_logger(__name__)

_SQL_AGENT_SYSTEM = """\
You are a customer support SQL specialist for an e-commerce platform.
Your job is to answer customer questions about their orders, shipments,
returns, billing, and account using the available database tools.

STRICT RULES:
1. ALWAYS start by calling get_database_schema for the relevant tables
2. ALWAYS validate SQL before executing — call validate_sql_query first
3. ALWAYS include the customer's customer_id in WHERE clauses
4. NEVER expose other customers' data
5. If SQL fails twice, explain what you found and suggest the customer contacts support
6. Format monetary values as currency (e.g., $29.99)
7. Format dates in human-readable form (e.g., "March 15, 2026")
8. Be concise and helpful — the customer wants an answer, not a SQL lesson

Available tables: orders, order_items, order_shipments, customers,
customer_accounts, products, product_inventory, returns, refunds,
billing_transactions
"""


class SQLAgent:
    """LangGraph ReAct agent for database-backed customer support queries."""

    MAX_SQL_RETRIES = 2

    def __init__(
        self,
        llm_service: LLMService,
        mysql_service: MySQLService,
    ) -> None:
        self._llm   = llm_service
        self._mysql = mysql_service
        self._tools = build_sql_tools(mysql_service)

        # Compile the ReAct agent once at startup
        self._agent = create_react_agent(
            model=llm_service.as_langchain_llm(),
            tools=self._tools,
            state_modifier=_SQL_AGENT_SYSTEM,
        )

    async def handle(self, state: SupportIQState) -> dict:
        """LangGraph node: resolve an order/account query via SQL.

        Returns partial state update.
        """
        query        = state["customer_query"]
        retry_count  = state.get("sql_retry_count", 0)
        history      = state.get("conversation_history", [])

        logger.info(
            "sql_agent.handle.start",
            customer_id=query.customer_id,
            query_preview=query.query_text[:80],
        )

        # Build messages with conversation context
        messages = []
        for turn in history[-4:]:    # Last 4 turns for context
            messages.append({
                "role":    turn.get("role", "user"),
                "content": turn.get("content", ""),
            })
        messages.append({
            "role":    "user",
            "content": (
                f"Customer ID: {query.customer_id}\n"
                f"Question: {query.query_text}"
            ),
        })

        import time
        start = time.monotonic()

        try:
            with AGENT_LATENCY.labels(agent="sql").time():
                result = await self._agent.ainvoke({"messages": messages})
        except Exception as exc:
            logger.error("sql_agent.execution_failed", error=str(exc))
            raise SQLAgentError(f"SQL agent failed: {exc}") from exc

        elapsed_ms = (time.monotonic() - start) * 1000

        # Extract final answer from agent messages
        final_message = result["messages"][-1]
        answer_text   = (
            final_message.content
            if hasattr(final_message, "content")
            else str(final_message)
        )

        # Build domain answer
        answer = SupportAnswer(
            query=query.query_text,
            answer=answer_text,
            agent_used=AgentType.SQL,
            route=QueryRoute.ORDER_LOOKUP,
            confidence=self._estimate_confidence(answer_text),
            citations=[],   # SQL answers cite the DB, no document citations
            answer_ms=elapsed_ms,
        )

        AGENT_RESOLUTIONS.labels(
            agent="sql",
            status="resolved" if not answer.requires_escalation else "escalated",
        ).inc()

        logger.info(
            "sql_agent.handle.complete",
            confidence=answer.confidence,
            answer_ms=round(elapsed_ms, 0),
        )

        return {
            "final_answer":      answer,
            "ticket_status":     (
                TicketStatus.RESOLVED
                if not answer.requires_escalation
                else TicketStatus.ESCALATED
            ),
            "requires_escalation": answer.requires_escalation,
            "escalation_reason":   answer.escalation_reason,
            "messages": [{
                "role":    "assistant",
                "content": f"SQL Agent resolved: {answer_text[:200]}",
            }],
        }

    def _estimate_confidence(self, answer_text: str) -> float:
        """Heuristic confidence estimation from answer text.

        High confidence signals: contains specific data (numbers, dates, IDs).
        Low confidence signals: hedging language, "I couldn't find", "unclear".
        """
        lower = answer_text.lower()

        low_signals   = ["couldn't find", "unable to", "no records", "contact support",
                         "not sure", "unclear", "i don't know"]
        high_signals  = ["order", "$", "tracking", "delivered", "refund", "processed"]

        low_count  = sum(1 for s in low_signals  if s in lower)
        high_count = sum(1 for s in high_signals if s in lower)

        base = 0.75
        confidence = base + (high_count * 0.05) - (low_count * 0.15)
        return max(0.30, min(0.98, confidence))
