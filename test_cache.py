"""Test script to verify cache hit/miss behavior."""

import httpx
import json

GATEWAY = 'http://localhost:8000/v1/chat/completions'
payload = {'model': 'gpt-3.5-turbo', 'messages': [{'role': 'user', 'content': 'What is the capital of France?'}]}

print("Testing Semantic Cache Behavior")
print("=" * 50)

# First request - should be MISS
print("\n1. First request (expect Cache MISS):")
with httpx.Client(timeout=30.0) as client:
    resp = client.post(GATEWAY, json=payload)
    cache1 = resp.headers.get('X-Cache', 'N/A')
    sim1 = resp.headers.get('X-Similarity', 'N/A')
    print(f"   X-Cache: {cache1}")
    print(f"   X-Similarity: {sim1}")
    print(f"   Status: {resp.status_code}")

# Second request - should be HIT
print("\n2. Second repeat request (expect Cache HIT):")
with httpx.Client(timeout=30.0) as client:
    resp = client.post(GATEWAY, json=payload)
    cache2 = resp.headers.get('X-Cache', 'N/A')
    sim2 = resp.headers.get('X-Similarity', 'N/A')
    print(f"   X-Cache: {cache2}")
    print(f"   X-Similarity: {sim2}")
    print(f"   Status: {resp.status_code}")

print("\n" + "=" * 50)
if cache1 == 'MISS' and cache2 == 'HIT':
    print("✅ CACHE IS WORKING CORRECTLY!")
else:
    print("⚠️  Cache may not be working as expected")
    print(f"   First: {cache1}, Second: {cache2}")