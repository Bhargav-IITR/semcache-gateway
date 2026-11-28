"""Direct test to reproduce the 500 error."""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.config import settings
from src.embeddings.embedder import embedder
from src.cache.vector_store import semantic_cache

async def main():
    print("Testing individual components...")

    # Test embedding
    print("\n1. Testing embedding...")
    try:
        vec = embedder.embed("test")
        print(f"   OK: got embedding of dim {len(vec)}")
    except Exception as e:
        print(f"   FAIL: {e}")
        return

    # Test Redis cache search
    print("\n2. Testing cache search...")
    try:
        result = semantic_cache.search(vec)
        print(f"   OK: result={result}")
    except Exception as e:
        print(f"   FAIL: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\nAll component tests passed!")

if __name__ == "__main__":
    asyncio.run(main())