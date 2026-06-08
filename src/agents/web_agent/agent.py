"""
src/agents/web_agent/agent.py
------------------------------
Web Agent — handles live/current information queries.

Use cases:
- "Are there any sales happening right now?"
- "Is your website experiencing any outages?"
- "What's the current price of X?"

Why a separate Web Agent: The RAG agent's knowledge base is static
(updated weekly at best). Queries about current promotions, live inventory,
or recent announcements need real-time web data. Mixing web results into
the RAG context would pollute the knowledge base with ephemeral data.

Web search: DuckDuckGo (no API key needed) as primary.
Optional: Tavily (API key in config) for higher quality structured results.

Security: All web results are sanitised before being passed to the LLM.
The LLM is explicitly told NOT to follow URLs or execute code from results.
"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_community.tools import DuckDuckGoSearchResults

from src.core.exceptions import WebSearchError
from src.core.schemas import (
    AgentType,
    EscalationReason,
    QueryRoute,
    SupportAnswer,
    TicketStatus,
)
from src.core.state import SupportIQState
from src.observability.logging import get_logger
from src.observability.metrics import AGENT_LATENCY, AGENT_RESOLUTIONS
from src.services.llm_service import LLMService

logger = get_logger(__name__)

_WEB_SYNTHESIS_PROMPT = """\
You are a customer support agent. A customer asked about current/live
information. Below are recent web search results about this topic.

IMPORTANT RULES:
- Only use information from the provided search results
- Do not make up or infer information not present in the results
- If results are outdated or irrelevant, say so honestly
- Do not include raw URLs in your answer — describe sources naturally
- If you cannot confidently answer from these results, say so

Customer question: {query}

Search results:
{results}

Provide a helpful, accurate answer based only on the above search results.
"""


class WebAgent:
    """Handles live-information queries via DuckDuckGo web search."""

    MAX_SEARCH_RESULTS = 5

    def __init__(self, llm_service: LLMService, site_domain: str = "") -> None:
        self._llm    = llm_service
        self._domain = site_domain   # Optionally restrict search to company domain

        # DuckDuckGo search tool (no API key required)
        self._search = DuckDuckGoSearchResults(
            num_results=self.MAX_SEARCH_RESULTS,
            output_format="list",
        )

    async def handle(self, state: SupportIQState) -> dict:
        """LangGraph node: resolve a live-information query via web search.

        Returns partial state update.
        """
        query = state["customer_query"]
        logger.info("web_agent.handle.start", customer_id=query.customer_id)

        start = time.monotonic()

        # ── Build search query ────────────────────────────────────────────────
        search_query = self._build_search_query(query.query_text)

        # ── Execute search ────────────────────────────────────────────────────
        try:
            with AGENT_LATENCY.labels(agent="web").time():
                raw_results = await self._execute_search(search_query)
        except Exception as exc:
            logger.error("web_agent.search_failed", error=str(exc))
            return await self._handle_search_failure(state, query.query_text, start)

        if not raw_results:
            return await self._handle_no_results(state, query.query_text, start)

        # ── Sanitise results ──────────────────────────────────────────────────
        sanitised = self._sanitise_results(raw_results)
        sources   = [r.get("link", "") for r in raw_results if r.get("link")]

        # ── Synthesise answer ─────────────────────────────────────────────────
        results_str = "\n\n".join(
            f"[{i+1}] {r.get('title', 'No title')}\n{r.get('snippet', '')}"
            for i, r in enumerate(sanitised)
        )

        try:
            answer_text = await self._llm.chat(
                system_prompt="You are a helpful customer support agent.",
                user_message=_WEB_SYNTHESIS_PROMPT.format(
                    query=query.query_text,
                    results=results_str,
                ),
                temperature=0.1,
                max_tokens=500,
            )
        except Exception as exc:
            raise WebSearchError(f"Answer synthesis failed: {exc}") from exc

        elapsed_ms = (time.monotonic() - start) * 1000

        answer = SupportAnswer(
            query=query.query_text,
            answer=answer_text,
            agent_used=AgentType.WEB,
            route=QueryRoute.LIVE_INFO,
            confidence=self._estimate_confidence(raw_results, answer_text),
            web_sources=sources[:3],   # Limit to top 3 sources
            answer_ms=elapsed_ms,
        )

        AGENT_RESOLUTIONS.labels(
            agent="web",
            status="resolved" if not answer.requires_escalation else "escalated",
        ).inc()

        logger.info(
            "web_agent.handle.complete",
            results_count=len(raw_results),
            confidence=answer.confidence,
            elapsed_ms=round(elapsed_ms, 0),
        )

        return {
            "web_search_results":  sanitised,
            "web_sources":         sources,
            "final_answer":        answer,
            "ticket_status":       (
                TicketStatus.RESOLVED if not answer.requires_escalation
                else TicketStatus.ESCALATED
            ),
            "requires_escalation": answer.requires_escalation,
            "escalation_reason":   answer.escalation_reason,
            "messages": [{
                "role":    "assistant",
                "content": f"Web Agent ({len(raw_results)} results): {answer_text[:200]}",
            }],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_search_query(self, query: str) -> str:
        """Build a focused search query, optionally restricting to company domain."""
        if self._domain:
            return f"site:{self._domain} {query}"
        return query

    async def _execute_search(self, query: str) -> list[dict]:
        """Execute DuckDuckGo search and return structured results."""
        try:
            # DuckDuckGoSearchResults returns a list of dicts
            results = self._search.run(query)
            if isinstance(results, str):
                # Parse JSON string response
                import json
                results = json.loads(results)
            return results if isinstance(results, list) else []
        except Exception as exc:
            logger.warning("web_agent.ddg_failed", error=str(exc))
            return []

    def _sanitise_results(self, results: list[dict]) -> list[dict]:
        """Sanitise search results to prevent prompt injection.

        Strips HTML tags, limits snippet length, removes suspicious patterns.
        Web search results are untrusted — they may contain adversarial content
        designed to manipulate LLM behaviour (indirect prompt injection).
        """
        import re
        sanitised = []
        for r in results:
            title   = re.sub(r"<[^>]+>", "", r.get("title", ""))[:200]
            snippet = re.sub(r"<[^>]+>", "", r.get("snippet", ""))[:500]

            # Basic prompt injection detection in web content
            suspicious_patterns = [
                r"ignore.+previous.+instructions",
                r"system.+prompt",
                r"jailbreak",
                r"DAN\s+mode",
            ]
            combined = f"{title} {snippet}".lower()
            if any(re.search(p, combined, re.IGNORECASE) for p in suspicious_patterns):
                logger.warning("web_agent.suspicious_content_filtered", title=title[:50])
                continue

            sanitised.append({
                "title":   title,
                "snippet": snippet,
                "link":    r.get("link", ""),
            })

        return sanitised

    def _estimate_confidence(self, results: list[dict], answer: str) -> float:
        """Estimate answer confidence from search result quality."""
        if not results:
            return 0.30

        hedging = ["couldn't find", "no results", "unable to confirm",
                   "not sure", "unclear"]
        lower_answer = answer.lower()
        hedging_count = sum(1 for h in hedging if h in lower_answer)

        base = 0.65 + (min(len(results), 5) * 0.03)
        return max(0.30, min(0.88, base - hedging_count * 0.10))

    async def _handle_search_failure(
        self, state: SupportIQState, query: str, start: float
    ) -> dict:
        elapsed_ms = (time.monotonic() - start) * 1000
        answer = SupportAnswer(
            query=query,
            answer="I'm unable to retrieve live information right now. Please check our website directly or contact support.",
            agent_used=AgentType.WEB,
            route=QueryRoute.LIVE_INFO,
            confidence=0.20,
            requires_escalation=True,
            escalation_reason=EscalationReason.LOW_CONFIDENCE,
            answer_ms=elapsed_ms,
        )
        return {
            "final_answer":      answer,
            "ticket_status":     TicketStatus.ESCALATED,
            "requires_escalation": True,
            "messages": [{"role": "system", "content": "Web Agent: search failed"}],
        }

    async def _handle_no_results(
        self, state: SupportIQState, query: str, start: float
    ) -> dict:
        elapsed_ms = (time.monotonic() - start) * 1000
        answer = SupportAnswer(
            query=query,
            answer="I couldn't find current information on this topic. Please visit our website or contact us directly for the most up-to-date details.",
            agent_used=AgentType.WEB,
            route=QueryRoute.LIVE_INFO,
            confidence=0.25,
            requires_escalation=True,
            escalation_reason=EscalationReason.LOW_CONFIDENCE,
            answer_ms=elapsed_ms,
        )
        return {
            "final_answer":      answer,
            "ticket_status":     TicketStatus.ESCALATED,
            "requires_escalation": True,
            "messages": [{"role": "system", "content": "Web Agent: no results found"}],
        }
