"""
src/agents/rag_agent/agent.py
------------------------------
RAG Agent — handles policy, product, and FAQ queries via Corrective RAG.

CRAG (Corrective RAG) flow:
  1. Retrieve chunks from ChromaDB + BM25 hybrid retrieval
  2. Grade relevance of retrieved chunks using LLM
  3a. RELEVANT  → generate answer from context
  3b. PARTIAL   → rewrite query + supplement with web search, then generate
  3c. IRRELEVANT → rewrite query and retry retrieval (max 2 rewrites)
  4. Generate final answer with citations

Why CRAG over standard RAG: Standard RAG blindly uses whatever it retrieves,
even if documents are irrelevant. For customer support, an irrelevant context
leads to hallucinated policy answers — a liability issue. CRAG adds a quality
gate that detects and corrects bad retrievals.

See ADR-005: CRAG vs standard RAG decision.
"""

from __future__ import annotations

import json
import time
from typing import Any

from src.core.exceptions import RAGRetrievalError
from src.core.schemas import (
    AgentType,
    EscalationReason,
    QueryRoute,
    RAGContext,
    RelevanceGrade,
    RetrievedChunk,
    SupportAnswer,
    TicketStatus,
)
from src.core.state import SupportIQState
from src.observability.logging import get_logger
from src.observability.metrics import AGENT_LATENCY, AGENT_RESOLUTIONS, RAG_RELEVANCE_GRADES
from src.services.llm_service import LLMService
from src.agents.rag_agent.retriever import HybridRetriever

logger = get_logger(__name__)

MAX_QUERY_REWRITES = 2   # Maximum times CRAG will rewrite and retry

_GRADE_PROMPT = """\
You are evaluating whether retrieved knowledge base documents are relevant
to a customer support query.

Customer query: {query}

Retrieved documents:
{documents}

Grade the relevance of these documents for answering the query.

Respond ONLY with JSON:
{{
  "grade": "<relevant|irrelevant|partial>",
  "reasoning": "<why>",
  "relevant_chunks": [<indices of relevant chunks, 0-indexed>]
}}

- relevant:   Most chunks directly answer the query
- partial:    Some chunks useful, but gaps exist — supplemental info needed
- irrelevant: Chunks do not address the query — need to rewrite query
"""

_REWRITE_PROMPT = """\
The following customer support query failed to retrieve relevant documents.
Rewrite the query to improve retrieval from a knowledge base of product
documentation, return policies, warranty terms, and FAQs.

Original query: {query}
Retrieval failure reason: {reason}
Previous rewrite attempts: {attempts}

Rewrite the query using:
- More formal/technical vocabulary
- Key policy or product terms
- Different phrasings of the same intent

Respond with ONLY the rewritten query — no explanation, no quotes.
"""

_ANSWER_PROMPT = """\
You are a helpful customer support agent. Answer the customer's question
using ONLY the provided knowledge base excerpts. Be accurate, concise,
and friendly.

If the excerpts do not fully answer the question, say what you CAN answer
and note what you cannot confirm from the available documentation.

Customer question: {query}

Knowledge base excerpts:
{context}

Provide a helpful answer. At the end, list the source documents you used
in this format: Sources: [Document Name, page X], [...]
"""


class RAGAgent:
    """CRAG-powered RAG agent for policy and product documentation queries."""

    def __init__(
        self,
        llm_service: LLMService,
        retriever: HybridRetriever,
    ) -> None:
        self._llm       = llm_service
        self._retriever = retriever

    async def handle(self, state: SupportIQState) -> dict:
        """LangGraph node: resolve a policy/product query via CRAG.

        Returns partial state update.
        """
        query         = state["customer_query"]
        rewrite_count = state.get("query_rewrite_count", 0)
        current_query = query.query_text

        logger.info(
            "rag_agent.handle.start",
            customer_id=query.customer_id,
            rewrite_count=rewrite_count,
        )

        start = time.monotonic()

        # ── Step 1: Retrieve ──────────────────────────────────────────────────
        try:
            chunks = await self._retriever.retrieve(query=current_query)
        except Exception as exc:
            raise RAGRetrievalError(f"ChromaDB retrieval failed: {exc}") from exc

        if not chunks:
            logger.warning("rag_agent.no_chunks_retrieved")
            return await self._handle_no_results(state, query.query_text, start)

        # ── Step 2: Grade relevance ───────────────────────────────────────────
        grade, grade_reasoning, relevant_indices = await self._grade_relevance(
            query=current_query, chunks=chunks
        )

        RAG_RELEVANCE_GRADES.labels(grade=grade.value).inc()
        logger.info("rag_agent.grade", grade=grade.value, reasoning=grade_reasoning[:100])

        # ── Step 3: Route based on grade ──────────────────────────────────────
        if grade == RelevanceGrade.IRRELEVANT:
            if rewrite_count >= MAX_QUERY_REWRITES:
                # Exhausted rewrites — escalate
                return await self._handle_escalation(
                    state, query.query_text,
                    reason="Retrieval quality too low after max rewrites",
                    start=start,
                )
            # Rewrite and signal retry
            rewritten = await self._rewrite_query(
                query=current_query,
                reason=grade_reasoning,
                attempts=rewrite_count,
            )
            logger.info("rag_agent.query_rewritten", original=current_query[:60], rewritten=rewritten[:60])
            return {
                "query_rewrite_count": rewrite_count + 1,
                "relevance_grade":     grade.value,
                "messages": [{
                    "role":    "system",
                    "content": f"RAG: Query rewritten (attempt {rewrite_count + 1}): {rewritten[:100]}",
                }],
                # NOTE: The graph will route back to this node with the rewritten query
                # embedded in a new state entry. In production, update customer_query.query_text.
            }

        # Filter to relevant chunks only (grade=partial) or use all (grade=relevant)
        if grade == RelevanceGrade.PARTIAL and relevant_indices:
            working_chunks = [chunks[i] for i in relevant_indices if i < len(chunks)]
            if not working_chunks:
                working_chunks = chunks
        else:
            working_chunks = chunks

        # ── Step 4: Generate answer ───────────────────────────────────────────
        answer_text, citations = await self._generate_answer(
            query=current_query,
            chunks=working_chunks,
        )

        elapsed_ms = (time.monotonic() - start) * 1000

        rag_context = RAGContext(
            query=current_query,
            chunks=working_chunks,
            retrieval_ms=elapsed_ms,
            grade=grade,
            grade_reasoning=grade_reasoning,
        )

        # Determine route from state
        route = state.get("route", QueryRoute.GENERAL)

        answer = SupportAnswer(
            query=query.query_text,
            answer=answer_text,
            agent_used=AgentType.RAG,
            route=route,
            confidence=self._score_confidence(grade, working_chunks),
            citations=citations,
            answer_ms=elapsed_ms,
        )

        AGENT_RESOLUTIONS.labels(
            agent="rag",
            status="resolved" if not answer.requires_escalation else "escalated",
        ).inc()

        logger.info(
            "rag_agent.handle.complete",
            grade=grade.value,
            chunks_used=len(working_chunks),
            confidence=answer.confidence,
            elapsed_ms=round(elapsed_ms, 0),
        )

        return {
            "rag_context":     rag_context,
            "final_answer":    answer,
            "relevance_grade": grade.value,
            "ticket_status":   (
                TicketStatus.RESOLVED if not answer.requires_escalation
                else TicketStatus.ESCALATED
            ),
            "requires_escalation": answer.requires_escalation,
            "escalation_reason":   answer.escalation_reason,
            "messages": [{
                "role":    "assistant",
                "content": f"RAG Agent ({grade.value}): {answer_text[:200]}",
            }],
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _grade_relevance(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[RelevanceGrade, str, list[int]]:
        """LLM-based relevance grading of retrieved chunks."""
        doc_str = "\n\n".join(
            f"[{i}] (source: {c.source_document}, p.{c.page_number or '?'})\n{c.content[:300]}"
            for i, c in enumerate(chunks)
        )

        prompt = _GRADE_PROMPT.format(query=query, documents=doc_str)

        try:
            raw = await self._llm.chat(
                system_prompt="You are a relevance evaluator. Respond only in JSON.",
                user_message=prompt,
                temperature=0.0,
                max_tokens=300,
            )
            clean = raw.strip().lstrip("```json").rstrip("```").strip()
            data  = json.loads(clean)
            grade = RelevanceGrade(data.get("grade", "partial"))
            return grade, data.get("reasoning", ""), data.get("relevant_chunks", [])
        except Exception as exc:
            logger.warning("rag_agent.grade_failed_defaulting_partial", error=str(exc))
            return RelevanceGrade.PARTIAL, "Grading failed — using partial", []

    async def _rewrite_query(self, query: str, reason: str, attempts: int) -> str:
        """Rewrite a poorly-retrieving query for better recall."""
        prompt = _REWRITE_PROMPT.format(
            query=query, reason=reason, attempts=attempts
        )
        try:
            return await self._llm.chat(
                system_prompt="Rewrite the query for better document retrieval.",
                user_message=prompt,
                temperature=0.3,
                max_tokens=200,
            )
        except Exception:
            return query  # Fallback: use original if rewrite fails

    async def _generate_answer(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, list[str]]:
        """Generate a grounded answer from retrieved chunks."""
        context_str = "\n\n---\n\n".join(
            f"Source: {c.source_document} (p.{c.page_number or '?'})\n{c.content}"
            for c in chunks
        )
        prompt = _ANSWER_PROMPT.format(query=query, context=context_str)

        try:
            answer = await self._llm.chat(
                system_prompt="You are a helpful, accurate customer support agent.",
                user_message=prompt,
                temperature=0.1,
                max_tokens=600,
            )
        except Exception as exc:
            raise RAGRetrievalError(f"Answer generation failed: {exc}") from exc

        # Extract citations from "Sources: [...]" at end of answer
        citations = []
        if "Sources:" in answer:
            parts = answer.split("Sources:", 1)
            answer = parts[0].strip()
            citations = [s.strip() for s in parts[1].split(",") if s.strip()]

        if not citations:
            citations = [
                f"{c.source_document} (p.{c.page_number})"
                for c in chunks[:3] if c.source_document
            ]

        return answer, citations

    async def _handle_no_results(self, state: SupportIQState, query: str, start: float) -> dict:
        elapsed_ms = (time.monotonic() - start) * 1000
        answer = SupportAnswer(
            query=query,
            answer=(
                "I couldn't find specific information about this in our knowledge base. "
                "Please contact our support team directly for personalised assistance."
            ),
            agent_used=AgentType.RAG,
            route=state.get("route", QueryRoute.GENERAL),
            confidence=0.30,
            requires_escalation=True,
            escalation_reason=EscalationReason.LOW_CONFIDENCE,
            answer_ms=elapsed_ms,
        )
        return {
            "final_answer":      answer,
            "ticket_status":     TicketStatus.ESCALATED,
            "requires_escalation": True,
            "escalation_reason": EscalationReason.LOW_CONFIDENCE,
            "messages": [{"role": "system", "content": "RAG: No relevant documents found — escalating"}],
        }

    async def _handle_escalation(
        self, state: SupportIQState, query: str, reason: str, start: float
    ) -> dict:
        elapsed_ms = (time.monotonic() - start) * 1000
        answer = SupportAnswer(
            query=query,
            answer=(
                f"I wasn't able to find a confident answer from our documentation. "
                "A human support agent will follow up with you shortly."
            ),
            agent_used=AgentType.RAG,
            route=state.get("route", QueryRoute.GENERAL),
            confidence=0.20,
            requires_escalation=True,
            escalation_reason=EscalationReason.MAX_RETRIES_EXCEEDED,
            answer_ms=elapsed_ms,
        )
        return {
            "final_answer":      answer,
            "ticket_status":     TicketStatus.ESCALATED,
            "requires_escalation": True,
            "escalation_reason": EscalationReason.MAX_RETRIES_EXCEEDED,
            "messages": [{"role": "system", "content": f"RAG: Escalated — {reason}"}],
        }

    @staticmethod
    def _score_confidence(grade: RelevanceGrade, chunks: list[RetrievedChunk]) -> float:
        """Derive confidence from grade + retrieval scores."""
        if not chunks:
            return 0.30
        avg_score = sum(c.final_score for c in chunks) / len(chunks)
        grade_mult = {
            RelevanceGrade.RELEVANT:   1.0,
            RelevanceGrade.PARTIAL:    0.8,
            RelevanceGrade.IRRELEVANT: 0.5,
        }
        return min(0.97, avg_score * grade_mult[grade] + 0.3)
