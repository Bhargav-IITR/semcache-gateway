"""Diagnostic script to verify Redis connectivity and index setup."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.config import settings
from redis import Redis
import numpy as np

INDEX_NAME = "idx:semantic_cache"

print("=" * 60)
print("Semantic Cache Diagnostic")
print("=" * 60)

# 1. Check Redis connection
try:
    r = Redis.from_url(settings.redis_url, decode_responses=True)
    pong = r.ping()
    print(f"[OK] Redis connection: ping={pong}")
except Exception as e:
    print(f"[FAIL] Redis connection failed: {e}")
    sys.exit(1)

# 2. Check RediSearch index
try:
    info = r.ft(INDEX_NAME).info()
    doc_count = info.get("doccount", 0)
    print(f"[OK] RediSearch index '{INDEX_NAME}' exists, doc_count={doc_count}")
except Exception as e:
    print(f"[WARN] RediSearch index check: {e}")
    print("[INFO] Attempting to create index...")
    try:
        from redis.commands.search.field import TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        schema = (
            TextField("prompt"),
            TextField("response"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": settings.embedding_dimension,
                    "DISTANCE_METRIC": "COSINE",
                    "INITIAL_CAP": 1000,
                },
            ),
        )
        definition = IndexDefinition(prefix=["cache:"], index_type=IndexType.HASH)
        r.ft(INDEX_NAME).create_index(fields=schema, definition=definition)
        print("[OK] Index created successfully")
    except Exception as e2:
        print(f"[FAIL] Index creation failed: {e2}")
        sys.exit(1)

# 3. Test embedding
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.embedding_model)
    vec = model.encode("test prompt", normalize_embeddings=True)
    print(f"[OK] Embedding generated: dim={len(vec)}")
except Exception as e:
    print(f"[FAIL] Embedding generation failed: {e}")

# 4. Test storing and searching
try:
    # Store a test entry
    test_vec = [0.1] * 384
    test_doc = f"test_doc_{np.random.randint(10000)}"
    r.hset(f"cache:{test_doc}", mapping={
        "prompt": "Test prompt",
        "response": '{"test": true}',
        "embedding": np.array(test_vec, dtype=np.float32).tobytes()
    })
    print(f"[OK] Stored test document")

    # Search with same vector (need exact match for score=0)
    # Since cosine similarity, we need a normalized vector close to stored
    query_vec = np.array(test_vec, dtype=np.float32).tobytes()
    from redis.commands.search.query import Query
    query = Query(f"*=>[KNN 1 @embedding $vec as score]").sort_by("score").return_fields("prompt", "response", "score").paging(0, 1).dialect(2)
    results = r.ft(INDEX_NAME).search(query, query_params={"vec": query_vec})

    if results.docs:
        doc = results.docs[0]
        score = float(doc.score)
        similarity = 1.0 - score
        print(f"[OK] Search found: similarity={similarity:.4f}")
    else:
        print("[FAIL] Search returned no results")
finally:
    # cleanup
    try:
        for key in r.scan_iter("cache:test_doc*"):
            r.delete(key)
    except:
        pass

print("\n" + "=" * 60)
print("Diagnostic complete - Redis & Index OK")
print("=" * 60)