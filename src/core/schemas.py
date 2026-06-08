"""
src/core/schemas.py
--------------------
Domain models for SupportIQ — the Adaptive RAG customer support system.

Design: All Pydantic schemas live here, separated from ORM models and API
request/response objects. The agent layer depends only on these pure domain
models, keeping it framework-agnostic and trivially testable.

See ADR-002: Clean Architecture in the LangGraph agent context.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class QueryRoute(str, Enum):
    """Destination for a classified customer query.

    The router agent produces one of these values. Every other part of the
    system treats this as an immutable routing decision.
    """
    ORDER_LOOKUP     = "order_lookup"      # → SQL Agent: order/account/billing
    POLICY_QUESTION  = "policy_question"   # → RAG Agent: returns, warranties, ToS
    PRODUCT_SPEC     = "product_spec"      # → RAG Agent: manuals, specs, features
    LIVE_INFO        = "live_info"         # → Web Agent: promotions, outages, news
    COMPLEX          = "complex"           # → Human escalation (multi-domain)
    GENERAL          = "general"           # → RAG Agent: catch-all knowledge base


class TicketStatus(str, Enum):
    """Lifecycle state of a support ticket."""
    OPEN        = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED    = "resolved"       # Auto-resolved by AI
    ESCALATED   = "escalated"      # Routed to human agent
    CLOSED      = "closed"


class AgentType(str, Enum):
    """Which specialist agent handled (or attempted) the query."""
    ROUTER  = "router"
    SQL     = "sql"
    RAG     = "rag"
    WEB     = "web"
    HUMAN   = "human"


class EscalationReason(str, Enum):
    """Why a query was routed to a human agent."""
    LOW_CONFIDENCE       = "low_confidence"         # Answer confidence < threshold
    COMPLEX_QUERY        = "complex_query"           # Router classified as complex
    CUSTOMER_REQUEST     = "customer_requested"      # Customer explicitly asked for human
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"    # Agent loop could not resolve
    SENTIMENT_NEGATIVE   = "negative_sentiment"      # Frustrated customer detected
    BILLING_DISPUTE      = "billing_dispute"         # High-stakes financial query


class RelevanceGrade(str, Enum):
    """CRAG relevance classification for retrieved documents."""
    RELEVANT   = "relevant"
    IRRELEVANT = "irrelevant"
    PARTIAL    = "partial"      # Some relevant, some not — rewrite and supplement


# ---------------------------------------------------------------------------
# Router output
# ---------------------------------------------------------------------------

class RouterDecision(BaseModel):
    """Structured output from the Adaptive Router agent.

    Using Pydantic-enforced structured output prevents the router from
    producing free-text responses that require brittle string parsing.
    """
    route: QueryRoute
    confidence: float                = Field(..., ge=0.0, le=1.0)
    reasoning: str                   = Field(..., description="Why this route was chosen")
    detected_intent: str             = Field(..., description="Human-readable intent summary")
    requires_order_id: bool          = Field(default=False)
    requires_customer_auth: bool     = Field(default=False)
    estimated_complexity: str        = Field(
        default="low",
        pattern=r"^(low|medium|high)$",
    )

    @model_validator(mode="after")
    def escalate_low_confidence(self) -> "RouterDecision":
        """Auto-escalate complex queries where router is uncertain."""
        if self.confidence < 0.50 and self.route != QueryRoute.COMPLEX:
            self.route     = QueryRoute.COMPLEX
            self.reasoning = (
                f"Router confidence {self.confidence:.2f} below 0.50 threshold. "
                f"Original route: {self.route}. Escalating to human."
            )
        return self


# ---------------------------------------------------------------------------
# SQL Agent schemas
# ---------------------------------------------------------------------------

class SQLQuery(BaseModel):
    """A validated SQL query ready for execution.

    We never execute raw LLM-generated SQL. This model is the gate that
    ensures every query has passed validation before touching the database.
    """
    sql: str                            = Field(..., description="The SQL statement")
    tables_accessed: list[str]          = Field(default_factory=list)
    estimated_rows: Optional[int]       = None
    is_read_only: bool                  = Field(default=True)
    validation_passed: bool             = Field(default=False)
    validation_errors: list[str]        = Field(default_factory=list)

    @field_validator("sql")
    @classmethod
    def must_be_select_only(cls, v: str) -> str:
        """Enforce read-only constraint at the schema level.

        This is a belt-and-suspenders check — the MySQL user also has
        read-only privileges, but we reject non-SELECT at the application
        layer too so we can return a meaningful error to the agent.
        """
        stripped = v.strip().upper()
        forbidden = ("INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE",
                     "ALTER", "CREATE", "GRANT", "REVOKE")
        for keyword in forbidden:
            if stripped.startswith(keyword):
                raise ValueError(
                    f"Only SELECT statements permitted. Got: {keyword}. "
                    "This is a read-only interface."
                )
        return v


class SQLResult(BaseModel):
    """Result of an executed SQL query."""
    query:          SQLQuery
    rows:           list[dict[str, Any]] = Field(default_factory=list)
    row_count:      int                   = 0
    execution_ms:   float                 = 0.0
    error:          Optional[str]         = None
    truncated:      bool                  = False    # True if >100 rows returned


# ---------------------------------------------------------------------------
# RAG Agent schemas
# ---------------------------------------------------------------------------

class RetrievedChunk(BaseModel):
    """A single document chunk returned from ChromaDB."""
    chunk_id:        str
    content:         str
    source_document: str
    page_number:     Optional[int]  = None
    section:         Optional[str]  = None
    similarity_score: float         = Field(..., ge=0.0, le=1.0)
    bm25_score:      Optional[float] = None
    final_score:     float          = 0.0          # Combined ranking score


class RAGContext(BaseModel):
    """Assembled context from the RAG retrieval pipeline."""
    query:           str
    chunks:          list[RetrievedChunk]
    rewritten_query: Optional[str]  = None          # Set if CRAG rewrote the query
    retrieval_ms:    float          = 0.0
    grade:           RelevanceGrade = RelevanceGrade.RELEVANT
    grade_reasoning: str            = ""


# ---------------------------------------------------------------------------
# Answer and Ticket schemas
# ---------------------------------------------------------------------------

class SupportAnswer(BaseModel):
    """The final answer returned to the customer.

    Every answer carries its provenance so we can audit and improve.
    """
    answer_id:          UUID                    = Field(default_factory=uuid4)
    query:              str
    answer:             str
    agent_used:         AgentType
    route:              QueryRoute
    confidence:         float                   = Field(..., ge=0.0, le=1.0)
    citations:          list[str]               = Field(default_factory=list)
    requires_escalation: bool                   = False
    escalation_reason:  Optional[EscalationReason] = None
    sql_query_used:     Optional[str]           = None      # For audit trail
    web_sources:        list[str]               = Field(default_factory=list)
    answer_ms:          float                   = 0.0
    created_at:         datetime                = Field(default_factory=datetime.utcnow)

    @model_validator(mode="after")
    def flag_escalation_if_low_confidence(self) -> "SupportAnswer":
        """Flag for human review when confidence is below the auto-resolution threshold."""
        if self.confidence < 0.70 and not self.requires_escalation:
            self.requires_escalation = True
            self.escalation_reason   = EscalationReason.LOW_CONFIDENCE
        return self


class CustomerQuery(BaseModel):
    """Incoming query from a customer, as received by the API."""
    query_id:    UUID   = Field(default_factory=uuid4)
    customer_id: str    = Field(..., min_length=3, max_length=50)
    session_id:  str    = Field(..., description="Conversation thread ID for multi-turn context")
    query_text:  str    = Field(..., min_length=1, max_length=4000)
    channel:     str    = Field(default="web", pattern=r"^(web|mobile|email|chat|api)$")
    locale:      str    = Field(default="en-US")
    metadata:    dict   = Field(default_factory=dict)
    created_at:  datetime = Field(default_factory=datetime.utcnow)

    @field_validator("query_text")
    @classmethod
    def sanitise_query(cls, v: str) -> str:
        """Strip leading/trailing whitespace and normalise line endings."""
        return " ".join(v.split())


class SupportTicket(BaseModel):
    """A tracked support interaction in the system."""
    ticket_id:   UUID   = Field(default_factory=uuid4)
    query:       CustomerQuery
    answer:      Optional[SupportAnswer] = None
    status:      TicketStatus            = TicketStatus.OPEN
    created_at:  datetime                = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime]      = None
    agent_notes: Optional[str]           = None


# ---------------------------------------------------------------------------
# API request / response
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """HTTP request body for POST /support/query."""
    customer_id: str  = Field(..., min_length=3)
    session_id:  str  = Field(...)
    query:       str  = Field(..., min_length=1, max_length=4000)
    channel:     str  = Field(default="web")


class QueryResponse(BaseModel):
    """HTTP response for a resolved customer query."""
    ticket_id:           str
    answer:              str
    agent_used:          str
    confidence:          float
    citations:           list[str]
    requires_escalation: bool
    escalation_reason:   Optional[str]
    answer_ms:           float
    message:             str


class HealthResponse(BaseModel):
    """System health status."""
    status:             str
    version:            str
    ollama_reachable:   bool
    chromadb_reachable: bool
    mysql_reachable:    bool
    timestamp:          datetime = Field(default_factory=datetime.utcnow)
