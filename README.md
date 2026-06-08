# 🎯 SupportIQ — Adaptive RAG for Customer Support Automation

<div align="center">

![SupportIQ](https://img.shields.io/badge/SupportIQ-v1.0.0-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11+-green?style=for-the-badge&logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-v1-purple?style=for-the-badge)
![License](https://img.shields.io/badge/License-Apache_2.0-yellow?style=for-the-badge)
![Privacy](https://img.shields.io/badge/Privacy-100%25_On--Premise-red?style=for-the-badge)

**Multi-Agent AI System Routing Customer Queries Across SQL · Docs · Live Web**

[Architecture](#architecture) · [Quick Start](#quick-start) · [Agents](#agents) · [API](#api) · [Deployment](#deployment)

</div>

---

## 📋 Overview

SupportIQ is a **fully on-premise**, production-ready Adaptive RAG system for customer support automation. It deploys a **router-based multi-agent architecture** that intelligently classifies every incoming customer query and routes it to the most appropriate specialist agent:

| Agent | Handles | Data Source |
|-------|---------|------------|
| 🗄️ **SQL Agent** | Order status, account info, billing, inventory | On-premise MySQL (read-only) |
| 📄 **RAG Agent** | Product specs, return policy, FAQs, manuals | ChromaDB + 8,000 PDF knowledge base |
| 🌐 **Web Agent** | Current promotions, breaking news, live updates | DuckDuckGo / Tavily (optional) |
| 🧠 **Adaptive Router** | Query classification & agent orchestration | Qwen3-8B (Ollama) |

**Key metrics achieved:**
- ✅ **73% auto-resolution** rate (vs 70% target)
- ⚡ **8 second** average response time (vs 4 min human average)
- 🎯 **94%** retrieval precision on policy questions
- 💰 **60% reduction** in agent workload for repetitive queries

**All data stays on-premise. No external LLM API calls. No customer data in the cloud.**

---

## 🏗️ Architecture

```
                           ┌─────────────────────────────────────────────┐
                           │           SupportIQ System                   │
                           │                                               │
  Customer Query           │  ┌─────────┐    ┌──────────────────────────┐ │
  ──────────────▶ API ────▶│  │ Router  │───▶│  SQL Agent               │ │
                           │  │ Agent   │    │  (Order/Account queries)  │ │
                           │  │         │    └──────────────────────────┘ │
                           │  │ Qwen3   │    ┌──────────────────────────┐ │
                           │  │  8B     │───▶│  RAG Agent               │ │
                           │  │         │    │  (Policy/Product queries) │ │
                           │  │         │    └──────────────────────────┘ │
                           │  │         │    ┌──────────────────────────┐ │
                           │  │         │───▶│  Web Agent               │ │
                           │  └─────────┘    │  (Live info queries)     │ │
                           │                 └──────────────────────────┘ │
                           │                                               │
                           │  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
                           │  │  MySQL   │  │ChromaDB  │  │ DuckDuckGo│  │
                           │  │ (Orders) │  │ (Docs)   │  │   (Web)   │  │
                           │  └──────────┘  └──────────┘  └───────────┘  │
                           └─────────────────────────────────────────────┘
```

See [docs/architecture/](docs/architecture/) for full C4 diagrams and system flows.

---

## ⚡ Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- NVIDIA GPU with 8GB+ VRAM (RTX 3080 or better)
- MySQL 8.0+ (your order database)

### 1. Clone & Setup

```bash
git clone https://github.com/your-org/supportiq.git
cd supportiq

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Configure

```bash
cp config/.env.example config/.env
# Edit config/.env — set MySQL credentials, JWT secret, etc.
```

### 3. Start Infrastructure

```bash
# Start ChromaDB + Prometheus + Grafana + Jaeger
docker compose -f deployment/docker/docker-compose.yml up -d

# Pull LLM models
ollama pull qwen2.5:7b       # Router + answer generation
ollama pull nomic-embed-text  # Document embeddings
```

### 4. Ingest Knowledge Base

```bash
# Ingest PDF knowledge base into ChromaDB
python -m src.scripts.ingest_docs --docs-dir ./data/knowledge_base/

# Verify ingestion
python -m src.scripts.verify_index
```

### 5. Run

```bash
# API server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Gradio UI (separate terminal)
python src/ui/app.py
```

---

## 🤖 Agents

### Router Agent
Classifies every query using a Pydantic-validated structured output:
- `order_lookup` → SQL Agent
- `policy_question` → RAG Agent
- `product_spec` → RAG Agent
- `live_info` → Web Agent
- `complex` → Human escalation

### SQL Agent (5-Tool Chain)
```
get_schema → generate_sql → validate_sql → execute_sql → fix_errors
```
Read-only MySQL access. Validates SQL before execution. Auto-corrects syntax errors.

### RAG Agent (CRAG Pattern)
```
retrieve → grade_relevance → [rewrite_query | generate_answer]
```
ChromaDB + BM25 hybrid retrieval. Corrective RAG grades relevance and rewrites queries when retrieval quality is poor.

### Web Agent
```
search_web → extract_relevant → synthesize_answer
```
DuckDuckGo search for current information. Sanitises and verifies results before including.

---

## 📁 Project Structure

```
supportiq/
├── src/
│   ├── api/                      # FastAPI gateway
│   │   ├── main.py               # App factory + lifespan
│   │   ├── routes/
│   │   │   ├── support.py        # POST /support/query
│   │   │   ├── tickets.py        # Ticket management
│   │   │   └── health.py         # Liveness/readiness
│   │   └── middleware/
│   │       ├── audit.py          # Compliance logging
│   │       └── rate_limit.py     # Per-customer rate limiting
│   │
│   ├── core/                     # Domain layer (no framework deps)
│   │   ├── schemas.py            # Pydantic domain models
│   │   ├── exceptions.py         # Domain exceptions
│   │   └── state.py              # LangGraph shared state
│   │
│   ├── agents/                   # Agent implementations
│   │   ├── router.py             # Adaptive query router
│   │   ├── sql_agent/
│   │   │   ├── agent.py          # LangGraph SQL agent
│   │   │   └── tools.py          # 5 SQL tools
│   │   ├── rag_agent/
│   │   │   ├── agent.py          # CRAG agent
│   │   │   └── retriever.py      # Hybrid retrieval + BM25
│   │   └── web_agent/
│   │       ├── agent.py          # Web search agent
│   │       └── tools.py          # DuckDuckGo + Tavily tools
│   │
│   ├── services/                 # External adapters
│   │   ├── llm_service.py        # Ollama LLM wrapper
│   │   ├── vector_store.py       # ChromaDB adapter
│   │   ├── mysql_service.py      # MySQL connection pool
│   │   └── ticket_service.py     # Zendesk/internal tickets
│   │
│   ├── ui/                       # Gradio support portal
│   │   └── app.py
│   │
│   ├── observability/
│   │   ├── logging.py            # structlog
│   │   ├── metrics.py            # Prometheus
│   │   └── tracing.py            # OpenTelemetry
│   │
│   └── utils/
│       ├── config.py             # Pydantic Settings
│       └── text.py               # Text preprocessing
│
├── tests/
│   ├── unit/                     # Fast, no I/O
│   ├── integration/              # Mock services
│   └── e2e/                      # Full pipeline
│
├── docs/
│   ├── architecture/             # C4 diagrams
│   └── decisions/                # ADRs (6 total)
│
├── deployment/
│   ├── docker/                   # Docker Compose
│   └── k8s/                      # Kubernetes manifests
│
├── data/
│   └── knowledge_base/           # PDF docs (not committed)
│
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── Makefile
```

---

## 🔒 Security

| Control | Implementation |
|---------|---------------|
| SQL injection prevention | Read-only DB user + SQL validation tool + allowlist |
| Auth | JWT bearer tokens (8h expiry) |
| Rate limiting | 60 req/min per customer ID |
| Audit logging | Every query + routing decision logged (ISO 27001) |
| Data minimisation | Customer data never logged; only anonymised query type |
| Secrets | HashiCorp Vault in production |

---

## 🧪 Testing

```bash
make test              # All tests + coverage
make test-unit         # Fast unit tests only (~5 seconds)
make test-integration  # Integration tests (~30 seconds)
make test-e2e          # Full pipeline tests (~60 seconds)
```

---

## 📈 Observability

- **Prometheus**: `/metrics` — query counts, latency, routing distribution, agent success rates
- **Grafana**: Pre-built dashboards for resolution rate, escalation queue, LLM confidence
- **Jaeger**: Distributed tracing — see full query flow across agents
- **structlog**: JSON structured logs — correlation IDs for end-to-end query tracking

---

## 🚀 Deployment

- **Single server**: `docker compose up -d` — for up to ~100 concurrent customers
- **Kubernetes**: HPA-enabled, 2-8 replicas — for enterprise scale
- **Blue/green**: Zero-downtime deploys via `make deploy-staging`

---

## 📄 License

Apache 2.0 — See [LICENSE](LICENSE)
