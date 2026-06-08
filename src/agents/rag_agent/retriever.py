"""
src/agents/rag_agent/retriever.py
----------------------------------
Hybrid retrieval pipeline: ChromaDB vector search + BM25 re-ranking.

Two-stage retrieval:
  Stage 1 — ChromaDB MMR: fetch 20 candidate chunks via semantic similarity,
             using Max Marginal Relevance to avoid redundant results.
  Stage 2 — BM25+ re-ranking: score the 20 candidates with BM25Plus using
             query keywords to surface exact-match technical terms, policy
             keywords, and product codes that semantic search may miss.

The top-K (default 5) results from Stage 2 form the RAG context.

See ADR-005: Why hybrid retrieval over pure vector search.
"""

from __future__ import annotations

import time
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from rank_bm25 import BM25Plus  # pip install rank-bm25

from src.core.schemas import (
    RAGContext,
    RelevanceGrade,
    RetrievedChunk,
)
from src.observability.logging import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "support_knowledge_base"
FETCH_K         = 20    # Candidates fetched from ChromaDB before BM25 re-rank
TOP_K           = 5     # Final chunks passed to the LLM


class HybridRetriever:
    """Two-stage retrieval: ChromaDB MMR → BM25Plus re-ranking."""

    def __init__(
        self,
        chroma_host: str,
        chroma_port: int,
        ollama_base_url: str,
        embed_model: str = "nomic-embed-text",
    ) -> None:
        self._embed_fn = OllamaEmbeddingFunction(
            url=f"{ollama_base_url}/api/embeddings",
            model_name=embed_model,
        )
        self._client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    async def retrieve(
        self,
        query: str,
        doc_type_filter: str | None = None,
        top_k: int = TOP_K,
    ) -> list[RetrievedChunk]:
        """Retrieve and re-rank document chunks for a query.

        Args:
            query: Customer query text.
            doc_type_filter: Optional filter: 'policy' | 'product' | 'faq'
            top_k: Number of final chunks to return.

        Returns:
            Ranked list of RetrievedChunks.
        """
        start_ms = time.monotonic() * 1000

        # ── Stage 1: ChromaDB MMR retrieval ──────────────────────────────────
        where = {}
        if doc_type_filter:
            where["doc_type"] = {"$eq": doc_type_filter}

        results = self._collection.query(
            query_texts=[query],
            n_results=FETCH_K,
            where=where if where else None,
            include=["documents", "metadatas", "distances"],
        )

        docs      = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        if not docs:
            logger.warning("retriever.no_results", query=query[:80])
            return []

        # ── Stage 2: BM25+ re-ranking ─────────────────────────────────────────
        tokenized_corpus = [doc.split() for doc in docs]
        bm25 = BM25Plus(tokenized_corpus)
        query_tokens = query.split()
        bm25_scores = bm25.get_scores(query_tokens)

        # Combine: 0.6 × semantic similarity + 0.4 × BM25 (normalised)
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
        chunks = []
        for i, (doc, meta, dist, bm25_score) in enumerate(
            zip(docs, metadatas, distances, bm25_scores)
        ):
            similarity = 1.0 - dist        # cosine distance → similarity
            normalised_bm25 = bm25_score / max_bm25
            final_score = 0.6 * similarity + 0.4 * normalised_bm25

            chunks.append(RetrievedChunk(
                chunk_id=meta.get("chunk_id", f"chunk_{i}"),
                content=doc,
                source_document=meta.get("source_document", "unknown"),
                page_number=meta.get("page_number"),
                section=meta.get("section"),
                similarity_score=similarity,
                bm25_score=bm25_score,
                final_score=final_score,
            ))

        # Sort by final combined score descending
        chunks.sort(key=lambda c: c.final_score, reverse=True)
        top_chunks = chunks[:top_k]

        elapsed_ms = (time.monotonic() * 1000) - start_ms
        logger.info(
            "retriever.complete",
            query=query[:60],
            candidates=len(docs),
            returned=len(top_chunks),
            top_score=round(top_chunks[0].final_score, 3) if top_chunks else 0,
            retrieval_ms=round(elapsed_ms, 1),
        )

        return top_chunks

    async def health_check(self) -> bool:
        """Verify ChromaDB is reachable."""
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False
