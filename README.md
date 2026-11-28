# semcache-gateway

OpenAI-compatible proxy that embeds incoming prompts and checks for semantically similar past requests via vector search. On a match above the similarity threshold, it returns the cached response instantly and skips the LLM call entirely.

## Architecture

The system consists of a FastAPI proxy that sits between clients and an upstream LLM provider. The flow is:

```
Client Request
    ↓
FastAPI /v1/chat/completions endpoint
    ↓
1. Extract last user message
    ↓
2. Generate embedding (SentenceTransformer all-MiniLM-L6-v2, 384-dim CPU)
    ↓
3. Search Redis Stack RediSearch HNSW index for cosine similarity > 0.98
    ↓
  → Cache HIT: Return cached response instantly (X-Cache: HIT, X-Similarity header)
  → Cache MISS: Forward to upstream LLM, store in cache, return response (X-Cache: MISS)
    ↓
Upstream LLM Provider (e.g., OpenAI, vLLM, etc.)
```

## Technology Stack

- **Language**: Python 3.11+
- **Web Framework**: FastAPI
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`) - 384-dimensional CPU embeddings
- **Vector Store**: Redis Stack (RediSearch) with HNSW index for cosine similarity
- **Configuration**: Pydantic Settings with `.env` file
- **HTTP Client**: httpx (async)
- **Testing**: httpx-based benchmark scripts

## Directory Structure

```
semcache-gateway/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── src/
│   ├── main.py               # FastAPI application entrypoint
│   ├── config.py             # Pydantic Settings configuration
│   ├── gateway/proxy.py      # OpenAI-compatible proxy routes
│   ├── embeddings/embedder.py  # SentenceTransformer singleton with text normalization
│   └── cache/vector_store.py # Redis Stack vector store with HNSW index, KNN search, TTL
├── benchmarks/load_test.py   # 3-phase performance benchmark
├── mock_llm.py               # Deterministic mock LLM server (port 8080)
├── .env                      # Environment configuration
└── .gitignore                # Python/Redis artifacts
```

## Key Files Explained

### `src/config.py`
Pydantic Settings configuration with defaults:
- `upstream_base_url`: Upstream LLM server URL (default: http://localhost:8080)
- `embedding_model`: SentenceTransformer model name
- `similarity_threshold`: Cosine similarity threshold (default: 0.98 / 98%)
- `redis_url`: Redis connection URL
- `redis_ttl_seconds`: Cache TTL in seconds (default: 86400 = 1 day)

### `src/embeddings/embedder.py`
Singleton `PromptEmbedder` wrapping `SentenceTransformer`:
- `_normalize_text()`: Strips whitespace and lowercases text before embedding
- `embed()`: Generates 384-dim normalized embedding vector
- Embeddings are normalized (`normalize_embeddings=True`) for cosine similarity

### `src/cache/vector_store.py`
`SemanticCache` class using Redis Stack RediSearch:
- `_ensure_index()`: Creates HNSW index with `DISTANCE_METRIC: COSINE`
- `search()`: KNN search with threshold check
  - **Critical**: Converts Redis COSINE distance (1 - similarity) to similarity score
  - Returns cached hit if `similarity >= threshold` (0.98)
- `store()`: Stores prompt/embedding/response with TTL expiration
- **Fixed**: Uses `hashlib.sha256()` instead of Python's non-deterministic `hash()` for cache key generation (ensures cross-restart persistence)

### `src/gateway/proxy.py`
Main FastAPI route `/v1/chat/completions`:
- Cache check happens **before** forwarding to upstream
- On HIT: Returns cached response with `X-Cache: HIT` and `X-Similarity` headers
- On MISS: Forwards to upstream, stores in cache, returns with `X-Cache: MISS` header
- **Fixed**: Builds fresh headers instead of copying from original request (resolves h11 Content-Length conflict)

### `benchmarks/load_test.py`
3-phase performance benchmark:
- **Phase 1**: Initial requests (populate cache - expected MISS)
- **Phase 2**: Exact repeat requests (expect HITs - measure latency improvement)
- **Phase 3**: Semantically similar requests (HIT if >98% cosine similarity)
- Outputs: avg MISS latency, avg HIT latency, speedup factor, cache hit rate

### `mock_llm.py`
Deterministic mock LLM server running on port 8080:
- Returns mock responses based on input prompt content
- Used for local testing without real API keys

### `.env`
Configuration file (copy from example or set environment variables):
```
UPSTREAM_BASE_URL=http://localhost:8080
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
SIMILARITY_THRESHOLD=0.98
REDIS_URL=redis://localhost:6379
REDIS_TTL_SECONDS=86400
UPSTREAM_API_KEY=
```

## How It Works

### Cache Hit Path (0.05-0.1ms typical)

1. Client sends POST to `/v1/chat/completions`
2. Proxy extracts the last user message
3. Generates embedding using SentenceTransformer
4. Searches Redis HNSW index for nearest neighbor
5. If cosine similarity >= 0.98 → returns cached response instantly
6. Response includes `X-Cache: HIT` and `X-Similarity: 0.9935` (or 1.0000 for exact repeats)

### Cache Miss Path (upstream LLM latency)

1. Same steps 1-3
2. If similarity < 0.98 → forwards request to upstream LLM
3. Receives response from upstream
4. Stores prompt + embedding + response in Redis with TTL
5. Returns response with `X-Cache: MISS` header

### Key Design Decisions

- **Similarity threshold 0.98**: Balances cache hit rate with response relevance
- **TTL 86400s (1 day)**: Automatic cache expiration prevents stale data
- **HNSW index**: Efficient vector search in Redis Stack
- **Deterministic hashing**: SHA256 for cache keys (survives Python restarts)
- **Fresh headers**: Avoids h11 Content-Length conflicts with httpx

## Running

```bash
# 1. Install dependencies
cd D:\semcache-gateway
.\venv\Scripts\pip install -r requirements.txt

# 2. Start mock LLM (port 8080)
python mock_llm.py

# 3. Start gateway (port 8000)
.\venv\Scripts\python.exe -m uvicorn src.main:app --host 0.0.0.0 --port 8000

# 4. Run benchmark
.\venv\Scripts\python.exe .\benchmarks\load_test.py
```

## Expected Benchmark Results

With 5 prompts:

```
Phase 1: Initial requests (MISSes) - ~400-500ms each
Phase 2: Exact repeats (HITs) - ~20-30ms each (15-20x speedup)
Phase 3: Semantic similar - 1 HIT + 4 MISS (depending on similarity scores)
```

Sample output:
```
Avg Latency (Cache MISS/Upstream): 416.08ms
Avg Latency (Cache HIT):            23.12ms
Speedup:                             18.0x faster
Cache Hit Rate (Phases 2 & 3):      60.0%
```