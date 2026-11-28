"""Redis Stack vector store implementation for semantic caching."""

import json
import hashlib
import logging
import numpy as np
from redis import Redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from src.config import settings

logger = logging.getLogger(__name__)

INDEX_NAME = "idx:semantic_cache"
DOC_PREFIX = "cache:"
# Use deterministic hash based on prompt content (SHA256) instead of Python's
# non-deterministic hash() which varies across restarts due to PYTHONHASHSEED
HASH_SEED = "semcache-gateway-v1"


class SemanticCache:
    """Semantic cache using Redis Stack for vector similarity search."""

    def __init__(self, redis_url: str | None = None):
        url = redis_url or settings.redis_url
        logger.info(f"Connecting to Redis at {url}...")
        # decode_responses=True breaks binary embedding storage; use False and decode manually
        self.redis = Redis.from_url(url, decode_responses=False)
        self.vector_dim = settings.embedding_dimension
        self._ensure_index()

    def _ensure_index(self):
        """Create the RediSearch index if it doesn't already exist."""
        try:
            self.redis.ft(INDEX_NAME).info()
            logger.info(f"Index {INDEX_NAME} already exists.")
        except Exception:
            logger.info(f"Creating RediSearch index {INDEX_NAME}...")
            schema = (
                TextField("prompt"),
                TextField("response"),
                VectorField(
                    "embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.vector_dim,
                        "DISTANCE_METRIC": "COSINE",
                        "INITIAL_CAP": 1000,
                    },
                ),
            )
            definition = IndexDefinition(prefix=[DOC_PREFIX], index_type=IndexType.HASH)
            self.redis.ft(INDEX_NAME).create_index(fields=schema, definition=definition)

    def search(self, vector: list[float], threshold: float | None = None) -> dict | None:
        """Search for the most semantically similar cached response."""
        limit = threshold or settings.similarity_threshold

        # Convert to bytes for Redis
        vector_bytes = np.array(vector, dtype=np.float32).tobytes()

        # RediSearch query: return the single nearest neighbor with its score
        # Note: COSINE distance in Redis is 1 - CosineSimilarity.
        # So score = 0.0 means perfect match (Similarity 1.0)
        # Similarity 0.98 means score 0.02
        max_distance = 1.0 - limit

        query = (
            Query(f"*=>[KNN 1 @embedding $vec as score]")
            .sort_by("score")
            .return_fields("prompt", "response", "score")
            .paging(0, 1)
            .dialect(2)
        )

        params = {"vec": vector_bytes}
        try:
            results = self.redis.ft(INDEX_NAME).search(query, query_params=params)
        except Exception as exc:
            # Index was wiped (e.g. FLUSHALL) — recreate it and treat this as a miss
            logger.warning(f"Search failed (index missing?): {exc}. Recreating index...")
            self._ensure_index()
            return None

        if results.docs:
            doc = results.docs[0]
            # With decode_responses=False, all fields come back as bytes; decode manually
            raw_score = doc.score
            score = float(raw_score.decode() if isinstance(raw_score, bytes) else raw_score)
            similarity = 1.0 - score

            if similarity >= limit:
                logger.info(f"Semantic Cache HIT! Similarity: {similarity:.4f}")
                raw_prompt = doc.prompt
                raw_response = doc.response
                return {
                    "prompt": raw_prompt.decode() if isinstance(raw_prompt, bytes) else raw_prompt,
                    "response": json.loads(raw_response.decode() if isinstance(raw_response, bytes) else raw_response),
                    "similarity": similarity
                }
            else:
                logger.debug(f"Cache miss: Nearest similarity {similarity:.4f} < {limit}")

        return None

    def store(self, prompt: str, embedding: list[float], response: dict, ttl: int | None = None):
        """Store a prompt and its response in the semantic cache with TTL."""
        # Deterministic hash based on prompt content so cache lookups work
        # across Python restarts (unlike Python's built-in hash() which is randomized)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        cache_id = f"{DOC_PREFIX}{prompt_hash}"
        ttl_val = ttl or settings.redis_ttl_seconds

        data = {
            "prompt": prompt,
            "response": json.dumps(response),
            "embedding": np.array(embedding, dtype=np.float32).tobytes(),
        }

        try:
            self.redis.hset(cache_id, mapping=data)
        except Exception as exc:
            # Index was wiped — recreate it then retry the store
            logger.warning(f"Store failed (index missing?): {exc}. Recreating index and retrying...")
            self._ensure_index()
            self.redis.hset(cache_id, mapping=data)

        if ttl_val > 0:
            self.redis.expire(cache_id, ttl_val)

        logger.info(f"Stored response in cache (TTL: {ttl_val}s)")


# Global cache instance
semantic_cache = SemanticCache()
