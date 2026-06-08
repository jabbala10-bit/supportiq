"""
src/observability/metrics.py
-----------------------------
Prometheus metrics for SupportIQ.

Key metrics for the Grafana auto-resolution dashboard:
- supportiq_queries_total{route, status, channel}
- supportiq_query_duration_seconds
- supportiq_agent_duration_seconds{agent}
- supportiq_router_decisions_total{route, reason}
- supportiq_agent_resolutions_total{agent, status}
- supportiq_rag_relevance_grades_total{grade}
- supportiq_escalations_total{reason}
"""

from __future__ import annotations

from fastapi import FastAPI
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST,
)
from starlette.responses import Response

# ── Counters ──────────────────────────────────────────────────────────────────

QUERY_COUNTER = Counter(
    "supportiq_queries_total",
    "Total customer queries processed",
    ["route", "status", "channel"],
)

ROUTER_DECISIONS = Counter(
    "supportiq_router_decisions_total",
    "Router classification decisions",
    ["route", "reason"],
)

AGENT_RESOLUTIONS = Counter(
    "supportiq_agent_resolutions_total",
    "Agent resolution outcomes",
    ["agent", "status"],
)

RAG_RELEVANCE_GRADES = Counter(
    "supportiq_rag_relevance_grades_total",
    "CRAG relevance grading outcomes",
    ["grade"],
)

ESCALATION_COUNTER = Counter(
    "supportiq_escalations_total",
    "Queries escalated to human agents",
    ["reason"],
)

# ── Histograms ────────────────────────────────────────────────────────────────

QUERY_LATENCY = Histogram(
    "supportiq_query_duration_seconds",
    "End-to-end query latency",
    buckets=[0.5, 1, 2, 5, 8, 10, 15, 20, 30, 60],
)

AGENT_LATENCY = Histogram(
    "supportiq_agent_duration_seconds",
    "Per-agent processing latency",
    ["agent"],
    buckets=[0.5, 1, 2, 5, 10, 20, 30],
)

LLM_CONFIDENCE = Histogram(
    "supportiq_llm_confidence",
    "Distribution of LLM answer confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
)

# ── Gauges ────────────────────────────────────────────────────────────────────

ESCALATION_QUEUE = Gauge(
    "supportiq_escalation_queue_size",
    "Queries currently awaiting human agent",
)

AUTO_RESOLUTION_RATE = Gauge(
    "supportiq_auto_resolution_rate",
    "Rolling 5-minute auto-resolution rate (0-1)",
)


def setup_prometheus(app: FastAPI) -> None:
    """Add /metrics endpoint."""
    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
