# SupportIQ — Architecture Overview

## C4 Level 1: System Context

```mermaid
C4Context
    title SupportIQ — System Context

    Person(customer, "Customer", "Submits support queries via web, mobile, email, or chat")
    Person(agent, "Human Support Agent", "Handles escalated queries")
    Person(ops, "Operations Team", "Monitors resolution rates, model health, escalation queue")

    System(supportiq, "SupportIQ", "Adaptive RAG multi-agent system. Routes queries to SQL, RAG, or Web agents. Auto-resolves 73% of tickets.")

    System_Ext(mysql, "MySQL (Order DB)", "On-premise order, customer, billing data")
    System_Ext(zendesk, "Zendesk", "Receives escalation tickets from SupportIQ")
    System_Ext(ollama, "Ollama", "Local LLM inference — Qwen2.5-7B")
    System_Ext(duckduckgo, "DuckDuckGo", "Live web search for current information")

    Rel(customer, supportiq, "Submits queries", "HTTPS")
    Rel(agent, zendesk, "Reviews escalated tickets")
    Rel(ops, supportiq, "Views Grafana dashboards")
    Rel(supportiq, mysql, "Read-only order queries", "SSL/TCP")
    Rel(supportiq, zendesk, "Creates escalation tickets", "REST")
    Rel(supportiq, ollama, "LLM inference", "HTTP")
    Rel(supportiq, duckduckgo, "Live web search", "HTTPS")
```

---

## C4 Level 2: Container Diagram

```mermaid
C4Container
    title SupportIQ — Container Diagram

    Person(customer, "Customer")

    Container_Boundary(supportiq, "SupportIQ System") {
        Container(ui, "Gradio UI", "Python/Gradio", "Support chat interface. Customer-facing and agent-assist modes.")
        Container(api, "FastAPI API", "Python/FastAPI", "REST gateway. Auth, rate limiting, audit logging.")
        Container(orchestrator, "Orchestrator", "LangGraph", "Multi-agent graph: router → specialist → answer")
        Container(router, "Router Agent", "LangGraph Node", "Classifies query into one of 5 routes")
        Container(sql_agent, "SQL Agent", "LangGraph ReAct", "5-tool chain: schema→generate→validate→execute→fix")
        Container(rag_agent, "RAG Agent", "LangGraph + CRAG", "Hybrid retrieval + BM25 + relevance grading")
        Container(web_agent, "Web Agent", "LangGraph + DDG", "DuckDuckGo search + synthesis")
        ContainerDb(chromadb, "ChromaDB", "Vector DB", "Document embeddings for RAG retrieval")
        ContainerDb(mysql_read, "MySQL Replica", "SQL", "Read-only order/customer/billing data")
    }

    Rel(customer, ui, "Chat", "HTTPS")
    Rel(ui, api, "POST /support/query", "HTTP")
    Rel(api, orchestrator, "invoke(state)", "async")
    Rel(orchestrator, router, "Node call")
    Rel(orchestrator, sql_agent, "Conditional edge: order_lookup")
    Rel(orchestrator, rag_agent, "Conditional edge: policy/product")
    Rel(orchestrator, web_agent, "Conditional edge: live_info")
    Rel(sql_agent, mysql_read, "SELECT queries", "aiomysql/SSL")
    Rel(rag_agent, chromadb, "Vector search + MMR", "HTTP")
```

---

## C4 Level 3: Adaptive Router Decision Flow

```mermaid
flowchart TD
    START([Customer Query]) --> SENTIMENT{Negative\nSentiment\nCheck}

    SENTIMENT -->|Furious/Fraud/Scam| ESC1([⚠️ ESCALATE\nSentiment])
    SENTIMENT -->|Normal| LLM[Router LLM\nQwen2.5-7B\nStructured JSON Output]

    LLM --> CONF{Confidence\nCheck}
    CONF -->|< 0.50| ESC2([⚠️ ESCALATE\nLow Confidence])
    CONF -->|≥ 0.50| ROUTE{Route\nDecision}

    ROUTE -->|order_lookup| SQL[🗄️ SQL Agent\nOrder/Account/Billing]
    ROUTE -->|policy_question| RAG1[📄 RAG Agent\nReturn Policy/ToS/FAQ]
    ROUTE -->|product_spec| RAG2[📄 RAG Agent\nSpecs/Manual/Features]
    ROUTE -->|live_info| WEB[🌐 Web Agent\nCurrent Info/Promotions]
    ROUTE -->|complex| ESC3([⚠️ ESCALATE\nComplex])

    SQL --> ANSWER([✅ Answer])
    RAG1 & RAG2 --> CRAG{CRAG\nGrade}
    CRAG -->|relevant| ANSWER
    CRAG -->|partial| REWRITE[Rewrite Query]
    REWRITE --> RAG1
    CRAG -->|irrelevant + max retries| ESC4([⚠️ ESCALATE\nRetrieval Failed])
    WEB --> ANSWER

    style SENTIMENT fill:#F57F17,color:#fff
    style LLM fill:#1565C0,color:#fff
    style SQL fill:#1B5E20,color:#fff
    style RAG1 fill:#4527A0,color:#fff
    style RAG2 fill:#4527A0,color:#fff
    style WEB fill:#00695C,color:#fff
    style CRAG fill:#E65100,color:#fff
```

---

## SQL Agent: 5-Tool Chain Detail

```mermaid
sequenceDiagram
    participant Agent as SQL Agent (LLM)
    participant T1 as get_database_schema
    participant T2 as generate_sql_query
    participant T3 as validate_sql_query
    participant T4 as execute_sql_query
    participant T5 as fix_sql_error
    participant DB as MySQL (Read-Only)

    Agent->>T1: get_database_schema(["orders", "order_shipments"])
    T1-->>Agent: CREATE TABLE orders (...), CREATE TABLE order_shipments (...)

    Agent->>T2: generate_sql_query(question, schema, customer_id)
    T2-->>Agent: Prompt confirmed

    Note over Agent: LLM generates SQL internally

    Agent->>T3: validate_sql_query(sql, customer_id)
    T3-->>Agent: {valid: true, safe_sql: "SELECT ..."}

    Agent->>T4: execute_sql_query(safe_sql, customer_id)
    T4->>DB: SELECT id, status, tracking... LIMIT 100
    DB-->>T4: [{order_id: "ORD-001", status: "shipped", ...}]
    T4-->>Agent: {rows: [...], row_count: 1}

    Agent-->>Customer: "Your order ORD-001 shipped June 1st via UPS."

    Note over T3,T4: If validation fails → T5 (fix_sql_error) → T3 (retry, max 2)
```

---

## RAG Agent: CRAG Flow Detail

```mermaid
sequenceDiagram
    participant Q as Customer Query
    participant R as HybridRetriever
    participant C as ChromaDB (MMR)
    participant B as BM25+ Re-ranker
    participant G as Relevance Grader (LLM)
    participant A as Answer Generator (LLM)

    Q->>R: retrieve(query, doc_type_filter)
    R->>C: query(text, n_results=20, MMR)
    C-->>R: 20 candidate chunks + distances

    R->>B: BM25Plus.get_scores(query_tokens)
    B-->>R: BM25 scores for 20 chunks

    Note over R: final_score = 0.6×similarity + 0.4×BM25_normalised
    R-->>G: Top 5 chunks (ranked)

    G->>G: Grade: relevant | partial | irrelevant?
    G-->>A: grade=relevant, relevant_chunks=[0,1,2]

    A->>A: Generate answer from top chunks
    A-->>Q: "Our return policy is 30 days..." + Citations

    Note over G,A: If grade=irrelevant → Rewrite query → retry (max 2)
```

---

## Deployment: Production Topology

```mermaid
graph TB
    subgraph Internet["External Network"]
        WEB[Customer Browser\nMobile App]
    end

    subgraph DMZ["DMZ / Load Balancer"]
        NGINX[Nginx + TLS\nRate Limiting]
    end

    subgraph App["Application Servers (2 replicas)"]
        API1[FastAPI\nReplica 1]
        API2[FastAPI\nReplica 2]
    end

    subgraph GPU["GPU Server (Air-Gapped)"]
        OLLAMA[Ollama\nQwen2.5-7B\nnomic-embed]
    end

    subgraph Data["Data Layer (Internal Only)"]
        CHROMA[ChromaDB\nVector Store]
        MYSQL_RO[MySQL Replica\nRead-Only]
    end

    subgraph Obs["Observability"]
        PROM[Prometheus]
        GRAFANA[Grafana\nDashboards]
    end

    WEB -->|HTTPS| NGINX
    NGINX -->|HTTP round-robin| API1 & API2
    API1 & API2 -->|HTTP| OLLAMA
    API1 & API2 -->|HTTP| CHROMA
    API1 & API2 -->|SSL/TCP| MYSQL_RO
    PROM -->|scrape /metrics| API1 & API2
    GRAFANA -->|PromQL| PROM

    style GPU fill:#1565C0,color:#fff
    style Data fill:#1B5E20,color:#fff
```
