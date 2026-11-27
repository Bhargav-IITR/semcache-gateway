# Plan: Semantic AI Gateway & Cache

## Context
We need to build a high-performance **Semantic AI Gateway & Cache** ("semcache-gateway"). The core objective is to intercept OpenAI-compatible API requests, compute vector embeddings of incoming prompts, check for semantic similarity (>98% cosine similarity threshold) against a vector store of cached prompts/responses, and return cached outputs instantly without hitting upstream LLMs (saving cost and GPU latency).

Per instructions, we are currently in **Plan Mode**. We will design the complete architecture, tech stack, directory structure, and performance testing strategy, and write the plan to `C:\Users\User\.claude\plans\we-need-to-build-glistening-nebula.md` (and also create `PLAN.md` in the project root if appropriate).

---

## Architecture & Tech Stack

### 1. Technology Stack
- **Language & Runtime**: Python 3.11+ with FastAPI (high-performance async API framework, OpenAI-compatible proxy endpoints).
- **Embeddings**: Lightweight local embedding model (e.g., `sentence-transformers` using `all-MiniLM-L6-v2` or `bge-small-en-v1.5`) running locally on CPU/GPU to embed prompts quickly without heavy external API dependency.
- **Vector Database / Storage**: 
  - **Redis Stack (RediSearch)**: Selected for robust persistence (RDB/AOF), native TTL support for cache expiration, multi-instance sharing across gateway replicas, and blazing-fast in-memory HNSW vector similarity search.
- **Proxy / Gateway Layer**: FastAPI application implementing `/v1/chat/completions` and `/v1/embeddings` proxying to upstream LLMs (OpenAI, Anthropic, Ollama, vLLM, etc.) when cache misses occur.
- **Performance Testing & Benchmarking**: Custom benchmarking script (using `locust` or `asyncio`) measuring cache hit rate, p50/p99 latency, cost savings, and throughput.

---

### 2. High-Level Architecture Diagram

```ascii
+-----------------------------------------------------------------+
|                       Client Application                        |
|              (OpenAI SDK / HTTP POST /v1/chat/completions)      |
+-----------------------------------------------------------------+
                                 |
                                 v
+-----------------------------------------------------------------+
|                     Semantic AI Gateway                         |
|                                                                 |
|  1. API Proxy Router (/v1/chat/completions)                     |
|  2. Prompt Extractor & Normalizer                               |
|  3. Embedding Engine (Local SentenceTransformer / CPU)          |
|  4. Semantic Cache Engine (Cosine Similarity >= 0.98)           |
+-----------------------------------------------------------------+
         |                                       |
   [Cache HIT]                             [Cache MISS]
         |                                       |
         v                                       v
+-----------------------+               +-------------------------+
| Vector Store / Cache  |               |  Upstream LLM Provider  |
| (FAISS / SQLite /     |               |  (OpenAI / vLLM / etc.) |
|  Prompt + Response)   |               +-------------------------+
+-----------------------+                         |
         |                                        |
         +--------------------+-------------------+
                              |
                              v
             Returns Response to Client (Instant vs LLM)
```

---

### 3. Proposed Directory Structure

```
semcache-gateway/
├── PLAN.md                     # Project architecture & plan
├── README.md                   # Project overview
├── pyproject.toml / requirements.txt # Python dependencies
├── config.yaml                 # Configuration (thresholds, models, upstream URLs)
├── src/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application entrypoint
│   ├── config.py               # Pydantic settings management
│   ├── gateway/
│   │   ├── __init__.py
│   │   ├── proxy.py            # OpenAI-compatible proxy routes & streaming
│   │   └── middleware.py       # Metrics, logging, auth headers
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py         # Local embedding model wrapper
│   ├── cache/
│   │   ├── __init__.py
│   │   ├── base.py             # Abstract base vector store interface
│   │   ├── vector_store.py     # FAISS / Chroma implementation
│   │   └── semantic_cache.py   # Similarity check (>98%) & TTL eviction
│   └── models/
│       ├── __init__.py
│       └── schemas.py          # Pydantic models for API requests/responses
├── tests/
│   ├── __init__.py
│   ├── test_gateway.py
│   ├── test_embeddings.py
│   └── test_semantic_cache.py
└── benchmarks/
    ├── __init__.py
    ├── load_test.py            # Locust or async benchmark script
    └── dataset.json            # Sample prompts for testing hit rates & latency
```

---

### 4. Core Features & Workflow

1. **Request Interception**: Client sends standard OpenAI chat completion request.
2. **Normalization & Embedding**: Gateway extracts the user prompt, normalizes whitespace/casing, and passes it to the local embedder to get a 384 or 768-dimensional vector.
3. **Similarity Search**: Gateway queries the vector store for the nearest neighbor.
4. **Threshold Check**: If cosine similarity $\ge 0.98$, a **Cache Hit** occurs:
   - Returns cached response immediately with simulated streaming or direct JSON response, adding headers like `X-Cache: HIT`, `X-Similarity: 0.992`.
5. **Cache Miss**: If similarity $< 0.98$:
   - Forwards request to upstream LLM.
   - Captures LLM response.
   - Asynchronously computes embedding and stores `(prompt_text, embedding, response_json)` in the vector store.
   - Returns response with `X-Cache: MISS`.

---

### 5. Performance Testing Strategy

To prove that the semantic cache saves GPU compute and reduces latency:
- **Benchmark Script (`benchmarks/load_test.py`)**:
  - Sends a mix of exact matches, semantically similar phrasing (e.g., "Explain quantum computing in simple terms" vs "Can you explain quantum computing simply?"), and completely novel queries.
- **Metrics Tracked**:
  - Latency (p50, p95, p99) for cache hits vs LLM upstream calls.
  - Throughput (requests per second).
  - Cache Hit Rate percentage.
  - Estimated GPU cost/time savings.
- **Automated Verification**: Pytest suite + benchmark report generation.
