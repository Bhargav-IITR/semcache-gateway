#!/usr/bin/env python
"""Quick test to verify the gateway and cache are working correctly."""

import httpx
import time

GATEWAY_URL = "http://localhost:8000/v1/chat/completions"

def test_cache_behavior():
    """Test that cache works correctly."""

    test_prompt = "What is the capital of France?"

    print("Testing Semantic Cache Gateway...")
    print("-" * 50)

    # Test 1: First request (cache MISS)
    print("\n1. First request (expect MISS):")
    payload = {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": test_prompt}]}
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(GATEWAY_URL, json=payload)
        print(f"   Status: {resp.status_code}")
        print(f"   X-Cache: {resp.headers.get('X-Cache', 'N/A')}")
        print(f"   X-Similarity: {resp.headers.get('X-Similarity', 'N/A')}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"   Response (first 80 chars): {data.get('choices', [{}])[0].get('message', {}).get('content', '')[:80]}...")

    time.sleep(0.5)

    # Test 2: Exact repeat (cache HIT)
    print("\n2. Exact repeat request (expect HIT):")
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(GATEWAY_URL, json=payload)
        print(f"   Status: {resp.status_code}")
        print(f"   X-Cache: {resp.headers.get('X-Cache', 'N/A')}")
        print(f"   X-Similarity: {resp.headers.get('X-Similarity', 'N/A')}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"   Response matches: {data.get('choices', [{}])[0].get('message', {}).get('content', '')[:80]}...")

    print("\n" + "-" * 50)
    print("Test complete!")

if __name__ == "__main__":
    test_cache_behavior()