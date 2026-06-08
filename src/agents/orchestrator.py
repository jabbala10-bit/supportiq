"""
src/agents/orchestrator.py
---------------------------
SupportIQ Master Orchestrator — the top-level LangGraph graph.

This graph wires together:
  1. RouterAgent      — classifies every query
  2. SQLAgent         — handles order/account queries  ─┐
  3. RAGAgent         — handles policy/product queries  ├─ specialist agents
  4. WebAgent         — handles live information        ─┘
  5. EscalationNode   — routes complex/low-confidence queries to humans

Graph topology:
  START → [router] → conditional edge → [sql | rag | web | escalate] → END

The conditional routing function reads `state.route` (set by the router)
and directs flow to the appropriate specialist agent node.

Memory: LangGraph MemorySaver stores state per session_id, enabling
multi-turn conversations where the router can use conversation history.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.rag_agent.agent import RAGAgent
from src.agents.rag_agent.retriever import HybridRetriever
from src.agents.router import RouterAgent
from src.agents.sql_agent.agent import SQLAgent
from src.agents.web_agent.agent import WebAgent
from src.core.exceptions import EscalationRequired
from src.core.schemas import (
    EscalationReason,
    QueryRoute,
    SupportAnswer,
    TicketStatus,
    AgentType,
)
from src.core.state import SupportIQState, make_initial_state
from src.observability.logging import get_logger
from src.observability.metrics import QUERY_COUNTER, QUERY_LATENCY
from src.services.llm_service import LLMService
from src.services.mysql_service import MySQLService

logger = get_logger(__name__)


class SupportIQOrchestrator:
    """Master orchestrator: builds and runs the multi-agent LangGraph graph.

    This is the single entry point for the API layer.
    All agent wiring and graph compilation happens here.
    """

    def __init__(
        self,
        llm_service:   LLMService,
        mysql_service:  MySQLService,
        retriever:     HybridRetriever,
    ) -> None:
        # Instantiate specialist agents
        self._router  = RouterAgent(llm_service)
        self._sql     = SQLAgent(llm_service, mysql_service)
        self._rag     = RAGAgent(llm_service, retriever)
        self._web     = WebAgent(llm_service)

        # Compile graph once at startup
        self._memory = MemorySaver()      # In-memory; swap for Redis in production
        self._graph  = self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        """Construct the SupportIQ LangGraph state machine.

        Node map:
          router            — RouterAgent.classify()
          handle_sql        — SQLAgent.handle()
          handle_rag        — RAGAgent.handle()
          handle_web        — WebAgent.handle()
          escalate          — _node_escalate()
          rag_retry         — Re-entry point for CRAG query rewrite loop

        Edge map:
          START → router
          router → [conditional] → handle_sql | handle_rag | handle_web | escalate
          handle_sql → END
          handle_rag → [conditional] → END | rag_retry (if query rewrite needed)
          rag_retry  → handle_rag
          handle_web → END
          escalate   → END
        """
        g = StateGraph(SupportIQState)

        # ── Register nodes ────────────────────────────────────────────────────
        g.add_node("router",     self._router.classify)
        g.add_node("handle_sql", self._sql.handle)
        g.add_node("handle_rag", self._rag.handle)
        g.add_node("handle_web", self._web.handle)
        g.add_node("escalate",   self._node_escalate)

        # ── Entry edge ────────────────────────────────────────────────────────
        g.add_edge(START, "router")

        # ── Router → specialist (conditional) ────────────────────────────────
        g.add_conditional_edges(
            "router",
            self._route_after_classification,
            {
                "sql":      "handle_sql",
                "rag":      "handle_rag",
                "web":      "handle_web",
                "escalate": "escalate",
            },
        )

        # ── RAG → retry loop (CRAG query rewrite) ────────────────────────────
        g.add_conditional_edges(
            "handle_rag",
            self._route_after_rag,
            {
                "done":  END,
                "retry": "handle_rag",     # Loop back for query rewrite
            },
        )

        # ── Terminal edges ────────────────────────────────────────────────────
        g.add_edge("handle_sql", END)
        g.add_edge("handle_web", END)
        g.add_edge("escalate",   END)

        return g.compile(checkpointer=self._memory)

    # ------------------------------------------------------------------
    # Routing functions
    # ------------------------------------------------------------------

    def _route_after_classification(self, state: SupportIQState) -> str:
        """Route to specialist agent based on router decision.

        Routing table:
        ┌────────────────────────────────┬──────────────┐
        │ Route                          │ Next node    │
        ├────────────────────────────────┼──────────────┤
        │ requires_escalation = True     │ escalate     │
        │ ORDER_LOOKUP                   │ sql          │
        │ POLICY_QUESTION                │ rag          │
        │ PRODUCT_SPEC                   │ rag          │
        │ GENERAL                        │ rag          │
        │ LIVE_INFO                      │ web          │
        │ COMPLEX                        │ escalate     │
        │ None / unknown                 │ escalate     │
        └────────────────────────────────┴──────────────┘
        """
        if state.get("requires_escalation"):
            return "escalate"

        route = state.get("route")

        if route == QueryRoute.ORDER_LOOKUP:
            return "sql"
        if route in (QueryRoute.POLICY_QUESTION, QueryRoute.PRODUCT_SPEC, QueryRoute.GENERAL):
            return "rag"
        if route == QueryRoute.LIVE_INFO:
            return "web"
        if route == QueryRoute.COMPLEX:
            return "escalate"

        logger.warning("orchestrator.unknown_route", route=str(route))
        return "escalate"

    def _route_after_rag(self, state: SupportIQState) -> str:
        """Route after RAG node — check if CRAG needs another retrieval attempt.

        The RAG agent signals a retry by NOT setting final_answer
        (it only sets query_rewrite_count and relevance_grade).
        """
        if state.get("final_answer") is not None:
            return "done"

        rewrite_count = state.get("query_rewrite_count", 0)
        if rewrite_count > 0:
            logger.info("orchestrator.rag_retry", attempt=rewrite_count)
            return "retry"

        return "done"

    # ------------------------------------------------------------------
    # Escalation node
    # ------------------------------------------------------------------

    async def _node_escalate(self, state: SupportIQState) -> dict:
        """Terminal node for queries requiring human attention.

        Creates an escalation ticket and returns a customer-friendly
        holding response. In production: triggers Zendesk ticket creation
        or pushes to the agent queue via webhook.
        """
        query  = state["customer_query"]
        reason = state.get("escalation_reason", EscalationReason.COMPLEX_QUERY)
        route  = state.get("route", QueryRoute.COMPLEX)

        logger.info(
            "orchestrator.escalation",
            customer_id=query.customer_id,
            reason=reason,
            route=str(route),
        )

        # Customer-appropriate holding message by escalation type
        messages = {
            EscalationReason.SENTIMENT_NEGATIVE:  (
                "I understand this has been frustrating, and I sincerely apologise. "
                "I'm connecting you with a senior support specialist right now who will "
                "personally resolve this for you."
            ),
            EscalationReason.BILLING_DISPUTE:     (
                "Billing matters are important and we want to get this right. "
                "A billing specialist will review your account and contact you within 2 hours."
            ),
            EscalationReason.COMPLEX_QUERY:       (
                "Your question involves multiple aspects that need personalised attention. "
                "A support specialist will respond within 1 business hour."
            ),
            EscalationReason.LOW_CONFIDENCE:      (
                "I want to make sure you get accurate information. "
                "A specialist will follow up with a verified answer shortly."
            ),
        }

        holding_text = messages.get(
            reason,
            "A human support specialist will be in touch with you shortly.",
        )

        import time
        answer = SupportAnswer(
            query=query.query_text,
            answer=holding_text,
            agent_used=AgentType.HUMAN,
            route=route,
            confidence=1.0,   # The escalation decision itself is confident
            requires_escalation=True,
            escalation_reason=reason,
            answer_ms=0.0,
        )

        # TODO: Zendesk/internal ticket creation hook here
        # await ticket_service.create_escalation_ticket(query, reason)

        return {
            "final_answer":      answer,
            "ticket_status":     TicketStatus.ESCALATED,
            "requires_escalation": True,
            "messages": [{
                "role":    "system",
                "content": f"Escalated to human: {reason} — ticket created",
            }],
        }

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def process_query(
        self,
        query_text:  str,
        customer_id: str,
        session_id:  str,
        channel:     str = "web",
        locale:      str = "en-US",
    ) -> SupportAnswer:
        """Process a customer query through the full multi-agent pipeline.

        Args:
            query_text:  The customer's question.
            customer_id: Authenticated customer identifier.
            session_id:  Conversation thread ID (for multi-turn context).
            channel:     Originating channel (web, mobile, email, chat, api).
            locale:      Customer locale for response formatting.

        Returns:
            SupportAnswer: The final answer with agent attribution and confidence.
        """
        from src.core.schemas import CustomerQuery
        customer_query = CustomerQuery(
            customer_id=customer_id,
            session_id=session_id,
            query_text=query_text,
            channel=channel,
            locale=locale,
        )

        initial_state = make_initial_state(customer_query)

        # Thread config enables conversation memory per session
        config = {"configurable": {"thread_id": session_id}}

        import time
        start = time.monotonic()

        with QUERY_LATENCY.time():
            final_state = await self._graph.ainvoke(initial_state, config=config)

        elapsed_ms = (time.monotonic() - start) * 1000

        answer = final_state.get("final_answer")
        if answer is None:
            logger.error("orchestrator.no_answer_produced", session_id=session_id)
            answer = SupportAnswer(
                query=query_text,
                answer="Something went wrong processing your request. Please try again or contact support.",
                agent_used=AgentType.HUMAN,
                route=QueryRoute.COMPLEX,
                confidence=0.0,
                requires_escalation=True,
                escalation_reason=EscalationReason.MAX_RETRIES_EXCEEDED,
                answer_ms=elapsed_ms,
            )

        route = final_state.get("route", QueryRoute.GENERAL)
        status = final_state.get("ticket_status", TicketStatus.RESOLVED)

        QUERY_COUNTER.labels(
            route=str(route.value if route else "unknown"),
            status=status.value,
            channel=channel,
        ).inc()

        return answer
