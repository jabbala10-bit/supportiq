"""
src/agents/router.py
---------------------
Adaptive Router — the central intelligence of SupportIQ.

The router classifies every incoming query into one of five routes and
delegates to the appropriate specialist agent. This is the "Adaptive" in
Adaptive RAG: the system adapts its retrieval and generation strategy
based on the query type, not applying the same RAG pipeline to everything.

Design decisions:
- Structured output via Pydantic (RouterDecision) — no brittle regex parsing
- Confidence threshold at 0.50 — below this, escalate rather than guess
- Sentiment detection — negative sentiment triggers human routing
- Multi-turn context — previous conversation included in classification prompt

See ADR-003: Why Adaptive Routing over Static RAG.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.core.exceptions import RouterError
from src.core.schemas import (
    EscalationReason,
    QueryRoute,
    RouterDecision,
    TicketStatus,
)
from src.core.state import SupportIQState
from src.observability.logging import get_logger
from src.observability.metrics import ROUTER_DECISIONS
from src.services.llm_service import LLMService

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Router prompt
# ---------------------------------------------------------------------------

_ROUTER_SYSTEM_PROMPT = """\
You are a customer support query router for an e-commerce platform.
Your job is to classify the customer's query and decide which specialist
agent should handle it.

Available routes:
- order_lookup     : Questions about specific orders, shipments, returns, billing, account
                     statements, refund status. Requires access to live order database.
                     Examples: "Where is my order?", "I was charged twice", "Track package"

- policy_question  : Questions about company policies, return windows, warranty terms,
                     how processes work. Answered from the knowledge base (PDFs/docs).
                     Examples: "What is your return policy?", "Do you offer price matching?"

- product_spec     : Questions about specific product features, compatibility, manuals,
                     specifications. Answered from product documentation.
                     Examples: "What batteries does X take?", "Is Y compatible with Z?"

- live_info        : Questions needing current/real-time information: today's promotions,
                     system status, recent announcements, current stock levels.
                     Examples: "Any sales happening?", "Is the site down?", "Current price?"

- complex          : Multi-domain questions, complaints with emotional content, billing
                     disputes, or anything requiring human judgment and empathy.
                     Examples: "I've been a customer for 10 years and you lost my package",
                               "I want to cancel and get a full refund for everything"

- general          : Anything that doesn't clearly fit the above — catch-all for
                     knowledge base lookup.

Respond ONLY with a valid JSON object — no markdown, no explanation outside the JSON.

{
  "route": "<route_name>",
  "confidence": <0.0 to 1.0>,
  "reasoning": "<why this route>",
  "detected_intent": "<one-sentence summary of what the customer wants>",
  "requires_order_id": <true if the query mentions a specific order/tracking number>,
  "requires_customer_auth": <true if the query needs account verification>,
  "estimated_complexity": "<low|medium|high>"
}
"""

_NEGATIVE_SENTIMENT_PATTERNS = [
    r"\b(furious|angry|disgusted|terrible|horrible|awful|worst|lawsuit|fraud|scam)\b",
    r"\b(never.+again|cancel.+account|report.+bbb|social media)\b",
    r"!!{2,}",       # Multiple exclamation marks
    r"[A-Z]{5,}",    # All-caps shouting (5+ consecutive uppercase)
]
_SENTIMENT_RE = re.compile(
    "|".join(_NEGATIVE_SENTIMENT_PATTERNS), re.IGNORECASE
)


class RouterAgent:
    """Classifies customer queries and returns a validated RouterDecision.

    This class is intentionally stateless — each call to classify() is
    fully independent. The LangGraph state carries all cross-call context.
    """

    def __init__(self, llm_service: LLMService) -> None:
        self._llm = llm_service

    async def classify(self, state: SupportIQState) -> dict:
        """LangGraph node: classify the query and return routing decision.

        Returns a partial state update dict (only changed keys).
        """
        query = state["customer_query"]
        history = state.get("conversation_history", [])

        logger.info(
            "router.classify.start",
            customer_id=query.customer_id,
            query_preview=query.query_text[:80],
        )

        # ── Pre-check: negative sentiment → immediate human routing ───────────
        if self._detect_negative_sentiment(query.query_text):
            logger.info("router.negative_sentiment_detected", customer_id=query.customer_id)
            decision = RouterDecision(
                route=QueryRoute.COMPLEX,
                confidence=0.95,
                reasoning="Negative sentiment detected — routing to human agent for empathetic handling",
                detected_intent="Customer appears frustrated or distressed",
                requires_order_id=False,
                requires_customer_auth=True,
                estimated_complexity="high",
            )
            ROUTER_DECISIONS.labels(route=QueryRoute.COMPLEX.value, reason="sentiment").inc()
            return self._build_state_update(decision, escalated=True,
                                            reason=EscalationReason.SENTIMENT_NEGATIVE)

        # ── Build classification prompt with conversation context ──────────────
        user_message = self._build_user_message(query.query_text, history)

        try:
            raw_response = await self._llm.chat(
                system_prompt=_ROUTER_SYSTEM_PROMPT,
                user_message=user_message,
                temperature=0.0,    # Deterministic classification
                max_tokens=400,
            )
        except Exception as exc:
            raise RouterError(f"LLM routing call failed: {exc}") from exc

        # ── Parse and validate structured output ─────────────────────────────
        decision = self._parse_decision(raw_response)

        logger.info(
            "router.classify.complete",
            route=decision.route.value,
            confidence=decision.confidence,
            customer_id=query.customer_id,
        )
        ROUTER_DECISIONS.labels(route=decision.route.value, reason="normal").inc()

        # Complex route → escalate
        is_complex = decision.route == QueryRoute.COMPLEX
        return self._build_state_update(
            decision,
            escalated=is_complex,
            reason=EscalationReason.COMPLEX_QUERY if is_complex else None,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _detect_negative_sentiment(self, text: str) -> bool:
        """Quick regex-based negative sentiment check.

        Not a replacement for full sentiment analysis — just catches
        obvious high-distress patterns for immediate escalation.
        """
        return bool(_SENTIMENT_RE.search(text))

    def _build_user_message(self, query: str, history: list[dict]) -> str:
        """Construct the user message, optionally including prior turns."""
        if not history:
            return f"Customer query: {query}"

        # Include last 3 turns for context (keep prompt manageable)
        recent = history[-3:]
        context_lines = []
        for turn in recent:
            role = turn.get("role", "unknown")
            content = turn.get("content", "")[:200]  # Truncate for prompt efficiency
            context_lines.append(f"{role.capitalize()}: {content}")

        context_str = "\n".join(context_lines)
        return (
            f"Conversation history (last {len(recent)} turns):\n"
            f"{context_str}\n\n"
            f"Current customer query: {query}"
        )

    def _parse_decision(self, raw: str) -> RouterDecision:
        """Parse LLM JSON response into a validated RouterDecision."""
        # Strip markdown fences
        clean = raw.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
            clean = clean.strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError as exc:
            logger.error("router.json_parse_failed", raw=raw[:300])
            raise RouterError(f"Router LLM returned non-JSON: {raw[:200]}") from exc

        try:
            return RouterDecision(**data)
        except Exception as exc:
            logger.error("router.schema_validation_failed", data=data)
            raise RouterError(f"Router decision schema invalid: {exc}") from exc

    def _build_state_update(
        self,
        decision: RouterDecision,
        escalated: bool,
        reason: EscalationReason | None,
    ) -> dict:
        """Build the partial state dict returned by this LangGraph node."""
        return {
            "router_decision":   decision,
            "route":             decision.route,
            "requires_escalation": escalated,
            "escalation_reason": reason,
            "ticket_status":     TicketStatus.ESCALATED if escalated else TicketStatus.IN_PROGRESS,
            "messages": [{
                "role":    "system",
                "content": (
                    f"Router: {decision.route.value} "
                    f"(confidence: {decision.confidence:.2f}) — {decision.detected_intent}"
                ),
            }],
        }
