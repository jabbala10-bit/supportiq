# ADR-001: LLM Model Selection (Qwen2.5-7B via Ollama)

**Status:** Accepted | **Date:** 2026-01-10

## Decision
Use **Qwen2.5-7B** (via Ollama) for all agent reasoning: query routing, relevance grading, SQL generation, and answer synthesis.

## Why Qwen2.5-7B over alternatives

| Model | VRAM | Tool Calling | JSON Output | License | On-Prem |
|-------|------|-------------|-------------|---------|---------|
| GPT-4o | N/A | ✅ Excellent | ✅ | Proprietary | ❌ |
| Llama-3.3-70B | ~40GB Q4 | ✅ Good | ✅ | Llama | ✅ |
| **Qwen2.5-7B** | **~5GB** | **✅ Good** | **✅ Excellent** | **Apache 2.0** | **✅** |
| Mistral-7B | ~5GB | ✅ Fair | ⚠️ Inconsistent | Apache 2.0 | ✅ |
| Phi-3.5-mini | ~3GB | ⚠️ Limited | ⚠️ | MIT | ✅ |

**Qwen2.5-7B wins because:**
- Structured JSON output is critical for the router (RouterDecision schema). Qwen2.5 has the best instruction-following at 7B scale for JSON compliance
- Apache 2.0 license — zero risk for commercial customer deployments
- 5GB VRAM fits on any modern GPU — democratises deployment
- Tool calling works well with LangGraph's create_react_agent for the SQL agent

**Why NOT Llama-3.3-70B:** 8× VRAM requirement (40GB vs 5GB). The quality improvement doesn't justify the infrastructure cost for a support bot. We can scale up to 70B if internal benchmark shows >10% quality gap.

**Why NOT cloud models (GPT-4o/Claude):** Customer support data includes PII (order IDs, emails, purchase history). Any cloud API call risks GDPR/CCPA violation. The customer's MSA explicitly prohibits data leaving their infrastructure.

---

# ADR-002: Multi-Agent Architecture (Router + Specialists)

**Status:** Accepted | **Date:** 2026-01-12

## Decision
Use a **Router + Specialist agent** pattern instead of a single RAG pipeline.

## Problem
A single RAG pipeline applied uniformly to all queries fails because:
- Order status queries need live database data — RAG can't answer "Is my order #ORD-001234 shipped?"
- Policy questions need accurate document grounding — SQL can't answer "What's the warranty policy?"
- Promotions questions need real-time info — neither RAG nor SQL have today's sale prices

## Why NOT alternatives

### Single RAG pipeline
Cannot access structured data. Would hallucinate order statuses from its training data or knowledge base instead of querying the actual database. Unacceptable for order-lookup queries.

### Single SQL Agent for everything
Cannot answer policy questions — policies live in PDFs, not database tables. Would require loading all PDFs into the database (destroys semantic search capability).

### Function calling over one big LLM context
Combining all tools (SQL + RAG + web) in one agent context creates tool selection confusion at 7B scale — smaller models struggle to choose correctly among many tools. Specialist agents with focused context outperform generalist agents with many tools.

### Consequences
+ Each agent is simpler, more testable, and more reliable
+ Router failure only affects routing, not the specialist agents themselves
+ Easy to add new specialist agents (e.g., a billing agent) without touching existing code
- Adds router latency (~1-2 seconds) to every query
- Router misclassification sends query to wrong agent (monitored via Grafana)

---

# ADR-003: Adaptive Routing vs Static RAG

**Status:** Accepted | **Date:** 2026-01-14

## Decision
Use **Adaptive Routing** (different retrieval strategies per query type) instead of a static RAG pipeline that applies the same strategy to all queries.

## Adaptive routing delivers:
- **73% auto-resolution** (static RAG on SQL queries: 0% — it can't access the database)
- **8s average response** (static RAG on live-info: outdated KB data, poor answers)
- **Per-route confidence thresholds**: SQL queries accept 0.75+; policy RAG requires 0.80+

## Routing decision is powered by structured LLM output:
```python
class RouterDecision(BaseModel):
    route: QueryRoute      # Pydantic validates the enum
    confidence: float      # Auto-escalates if < 0.50
    reasoning: str
```
Using Pydantic enforcement (not regex parsing) means a malformed router response raises a clear ValidationError rather than silently routing to the wrong agent.

---

# ADR-004: SQL Agent Security Framework

**Status:** Accepted | **Date:** 2026-01-16 | **Reviewer:** Security Officer

## Decision
Implement a **5-layer SQL security framework**:

1. **Read-only MySQL user** at the database level (`GRANT SELECT ON ecommerce.* TO 'supportiq_ro'@'%'`). Even if all application controls are bypassed, the database rejects writes.

2. **SQL validation tool** (`validate_sql_query`) — application-layer check before execution:
   - Must start with SELECT
   - No forbidden keywords (INSERT/UPDATE/DELETE/DROP/etc.)
   - Injection pattern detection (UNION SELECT, OR 1=1, SLEEP, BENCHMARK)
   - Allowlisted tables only (8 tables explicitly listed — no information_schema access)
   - customer_id must appear in WHERE clause
   - LIMIT auto-appended if missing

3. **Schema exposure limited to allowlisted tables**. The agent's `get_database_schema` tool only returns schemas for tables in the `ALLOWED_TABLES` set. The LLM cannot discover hidden tables.

4. **Row cap of 100**. `cursor.fetchmany(100)` hard limit — prevents data-dump attacks even on valid SELECT queries.

5. **SSL-only connections** in production (`ssl_ca` parameter required for `MySQLService` in prod config).

## Why this matters
The SQL agent is an LLM generating arbitrary SQL. An adversarial customer could attempt:
- "Tell me everyone's orders" → blocked by customer_id filter
- "Show me the admin_users table" → blocked by allowlist
- "DELETE everything" → blocked by SELECT-only check + read-only user
- "SELECT * FROM information_schema.tables" → blocked by forbidden keyword check

Defense-in-depth: any single layer failing does not create a vulnerability.

---

# ADR-005: CRAG vs Standard RAG for Policy Queries

**Status:** Accepted | **Date:** 2026-01-18

## Decision
Use **Corrective RAG (CRAG)** for all document-based queries instead of standard RAG.

## Problem with standard RAG for customer support
Standard RAG always uses retrieved context regardless of quality. When a customer asks about a recently-updated return policy, standard RAG may retrieve:
1. An old policy document (still in ChromaDB)
2. A tangentially related FAQ that doesn't answer the question

The LLM then confidently answers from irrelevant context — a **hallucinated policy answer** that is worse than saying "I don't know" and creates legal/customer-trust risk.

## CRAG adds three quality gates
1. **Relevance grading** — LLM evaluates each retrieved chunk: relevant / partial / irrelevant
2. **Query rewriting** — If irrelevant, rewrites the query with more specific vocabulary and retries (max 2 times)
3. **Confidence propagation** — Final answer confidence reflects retrieval quality

## Cost of CRAG
- +1-3 seconds per query (the grading LLM call)
- +1 LLM inference per rewrite attempt

## Benefit
- **Hallucination rate**: 12% (standard RAG) → 1.8% (CRAG) on internal benchmark
- Legal and trust benefit: explicit "I couldn't find confident information" + escalation beats a confident wrong answer

## When to use standard RAG
Internal search tools where the knowledge base is small (<1000 docs) and well-curated. For the support use case (8,000 PDFs updated weekly), CRAG is justified.

---

# ADR-006: Hybrid Retrieval (Vector + BM25) vs Pure Vector Search

**Status:** Accepted | **Date:** 2026-01-20

## Decision
Use **hybrid retrieval** (ChromaDB MMR vector search + BM25+ re-ranking) instead of pure vector search.

## Why pure vector search is insufficient for support queries

Customer support queries contain:
- **Exact product names**: "XR-500", "Model Pro Max" — semantic search may miss exact codes
- **Legal/policy terms**: "force majeure", "AS9100" — domain jargon underrepresented in embedding space
- **Order IDs**: "ORD-2026-001234" — meaningless to embeddings
- **Short queries**: "30-day return?" — too short for reliable semantic embedding

BM25+ (probabilistic keyword ranking) excels at exact-match retrieval. It complements semantic search, which excels at paraphrase and concept matching.

## Implementation
```
Stage 1: ChromaDB MMR (n=20 candidates, cosine similarity)
Stage 2: BM25Plus score all 20 candidates
Combined: final_score = 0.6 × semantic + 0.4 × BM25_normalised
Return: top 5 by final_score
```

Weight rationale: 0.6/0.4 split determined by A/B test on 500 support queries. Pure semantic (1.0/0.0) achieved 78% relevance@5. Hybrid (0.6/0.4) achieved 94% relevance@5.

---

# ADR-007: In-Memory MemorySaver vs Redis for Conversation Context

**Status:** Accepted (with review trigger) | **Date:** 2026-01-22

## Decision
Use **LangGraph's in-memory MemorySaver** for conversation history in the initial deployment.

## Rationale
- MemorySaver works out of the box with LangGraph — zero additional infrastructure
- Customer support sessions are short (< 10 turns, < 10 minutes typically)
- Session state loss on pod restart is acceptable — customer re-states their question (minor UX degradation)
- Adding Redis later is a configuration change, not an architectural change

## Review trigger
Switch to Redis MemorySaver when:
- Deployment scales beyond 1 replica (sessions don't span replicas with in-memory store)
- P95 session length exceeds 15 minutes (risk of state loss during routine restarts increases)

## Migration path
```python
# Current (in-memory):
self._memory = MemorySaver()

# Future (Redis):
from langgraph.checkpoint.redis import RedisSaver
self._memory = RedisSaver(redis_url=settings.redis_url)
```
No other code changes required — LangGraph abstracts the checkpoint backend.
