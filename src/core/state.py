"""
src/core/state.py
------------------
Shared LangGraph state TypedDict for the entire SupportIQ multi-agent system.

Design: A single state flows through the router, then into the chosen
specialist agent. Every agent reads from and writes to the same state
structure — this enables the adaptive router to inspect any agent's
intermediate results for meta-reasoning.

State fields follow the convention:
  - snake_case
  - Optional[T] with None default for fields populated by specific agents
  - Annotated[list, add_messages] for the audit trail (append semantics)
  - All other fields: last-write-wins semantics
"""

from __future__ import annotations

from typing import Annotated, Optional, Any
from uuid import UUID

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from src.core.schemas import (
    CustomerQuery,
    EscalationReason,
    QueryRoute,
    RAGContext,
    RouterDecision,
    SQLResult,
    SupportAnswer,
    TicketStatus,
)


class SupportIQState(TypedDict):
    """Complete state flowing through the SupportIQ LangGraph graph.

    Lifecycle:
    1. Initialised in the API layer from the incoming CustomerQuery
    2. Router populates: router_decision, route
    3. Specialist agent populates: sql_result OR rag_context OR web_sources
    4. Answer assembler populates: final_answer
    5. Confidence checker may set: requires_escalation, escalation_reason

    The `messages` field accumulates every agent action for full auditability.
    """

    # ── Inputs (set at graph entry) ──────────────────────────────────────────
    customer_query:         CustomerQuery
    conversation_history:   list[dict]          # Prior turns in this session

    # ── Router output ────────────────────────────────────────────────────────
    router_decision:        Optional[RouterDecision]
    route:                  Optional[QueryRoute]

    # ── SQL Agent state ──────────────────────────────────────────────────────
    db_schema:              Optional[str]        # Relevant tables/columns
    generated_sql:          Optional[str]        # LLM-generated SQL
    sql_validation_errors:  list[str]
    sql_result:             Optional[SQLResult]
    sql_retry_count:        int                  # Guards against infinite SQL fix loops

    # ── RAG Agent state ──────────────────────────────────────────────────────
    rag_context:            Optional[RAGContext]
    query_rewrite_count:    int                  # CRAG rewrite loop guard
    relevance_grade:        Optional[str]        # 'relevant' | 'irrelevant' | 'partial'

    # ── Web Agent state ──────────────────────────────────────────────────────
    web_search_results:     list[dict]           # Raw search results
    web_sources:            list[str]            # Cited URLs

    # ── Final output ─────────────────────────────────────────────────────────
    final_answer:           Optional[SupportAnswer]
    ticket_status:          TicketStatus

    # ── Control flow ─────────────────────────────────────────────────────────
    requires_escalation:    bool
    escalation_reason:      Optional[EscalationReason]
    error_message:          Optional[str]

    # ── Audit trail — append-only, never overwritten ─────────────────────────
    messages: Annotated[list, add_messages]


def make_initial_state(
    query: CustomerQuery,
    history: list[dict] | None = None,
) -> SupportIQState:
    """Build the initial empty state for a new query.

    Called by the API layer before invoking the LangGraph graph.
    All Optional fields start as None; all lists start empty.
    All counters start at 0.
    """
    return SupportIQState(
        customer_query        = query,
        conversation_history  = history or [],
        router_decision       = None,
        route                 = None,
        db_schema             = None,
        generated_sql         = None,
        sql_validation_errors = [],
        sql_result            = None,
        sql_retry_count       = 0,
        rag_context           = None,
        query_rewrite_count   = 0,
        relevance_grade       = None,
        web_search_results    = [],
        web_sources           = [],
        final_answer          = None,
        ticket_status         = TicketStatus.OPEN,
        requires_escalation   = False,
        escalation_reason     = None,
        error_message         = None,
        messages              = [],
    )
