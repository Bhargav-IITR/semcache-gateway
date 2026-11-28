"""Debug the actual request processing."""

import asyncio
import json
import httpx
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.config import settings
from src.embeddings.embedder import embedder
from src.cache.vector_store import semantic_cache

async def test_request():
    """Test the full request flow."""

    # Create a fake request
    fake_request = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "user", "content": "What is the capital of France?"}
        ]
    }

    print("Testing request processing...")

    # Step 1: Extract prompt
    user_messages = [m for m in fake_request["messages"] if m["role"] == "user"]
    if not user_messages:
        print("No user messages")
        return

    last_prompt = user_messages[-1]["content"]
    print(f"Extracted prompt: {last_prompt}")

    # Step 2: Generate embedding
    print("\nGenerating embedding...")
    try:
        embedding = embedder.embed(last_prompt)
        print(f"Embedding shape: {len(embedding)}")
    except Exception as e:
        print(f"Embedding failed: {e}")
        return

    # Step 3: Check cache
    print("\nChecking cache...")
    try:
        cached = semantic_cache.search(embedding)
        print(f"Cache result: {cached}")
    except Exception as e:
        print(f"Cache search failed: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\nTest completed successfully")

if __name__ == "__main__":
    asyncio.run(test_request())