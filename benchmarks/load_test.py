"""Performance benchmarking script for Semantic AI Gateway & Cache."""

import asyncio
import time
import uuid
import httpx
import numpy as np
from typing import List, Dict

# Configuration for benchmark
GATEWAY_URL = "http://localhost:8000/v1/chat/completions"
PROMPTS = [
    "What is the capital of France?",
    "Tell me about quantum computing.",
    "How do I bake a chocolate cake?",
    "What is the speed of light?",
    "Explain general relativity to a five year old.",
]

# Variations of prompts to test semantic similarity hit (>= 98%)
SIMILAR_PROMPTS = [
    "What's the capital of France?",  # Slightly different phrasing
    "Explain quantum computing.",      # Shorter
    "How to make a chocolate cake?",   # Synonyms
    "What's the speed of light in a vacuum?", # More specific
    "Can you explain general relativity for a 5 year old?", # Phrasing change
]


async def send_request(client: httpx.AsyncClient, prompt: str) -> Dict:
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}]
    }
    start_time = time.perf_counter()
    try:
        response = await client.post(GATEWAY_URL, json=payload, timeout=60.0)
        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000 # ms
        cache_status = response.headers.get("X-Cache", "UNKNOWN")
        similarity = response.headers.get("X-Similarity", "N/A")

        return {
            "prompt": prompt,
            "status_code": response.status_code,
            "latency": latency,
            "cache": cache_status,
            "similarity": similarity
        }
    except Exception as e:
        return {"error": str(e)}


async def run_benchmark():
    print(f"🚀 Starting Benchmark on {GATEWAY_URL}...")
    print("-" * 60)

    async with httpx.AsyncClient() as client:
        # Phase 1: Initial requests (Cache MISSes)
        print("Phase 1: Initial requests (populating cache)...")
        results_p1 = []
        for prompt in PROMPTS:
            res = await send_request(client, prompt)
            results_p1.append(res)
            print(f"Prompt: {prompt[:30]}... | Cache: {res.get('cache')} | Latency: {res.get('latency'):.2f}ms")

        # Phase 2: Repeat requests (Exact HITs)
        print("\nPhase 2: Exact repeat requests (expecting HITs)...")
        results_p2 = []
        for prompt in PROMPTS:
            res = await send_request(client, prompt)
            results_p2.append(res)
            print(f"Prompt: {prompt[:30]}... | Cache: {res.get('cache')} | Latency: {res.get('latency'):.2f}ms")

        # Phase 3: Similar requests (Semantic HITs)
        print("\nPhase 3: Semantically similar requests (expecting HITs if >98%)...")
        results_p3 = []
        for prompt in SIMILAR_PROMPTS:
            res = await send_request(client, prompt)
            results_p3.append(res)
            print(f"Prompt: {prompt[:30]}... | Cache: {res.get('cache')} | Similarity: {res.get('similarity')} | Latency: {res.get('latency'):.2f}ms")

    # Summary Stats
    all_latencies_miss = [r['latency'] for r in results_p1 if 'latency' in r]
    all_latencies_hit = [r['latency'] for r in results_p2 + results_p3 if r.get('cache') == 'HIT']

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    if all_latencies_miss:
        print(f"Avg Latency (Cache MISS/Upstream): {np.mean(all_latencies_miss):.2f}ms")
    if all_latencies_hit:
        print(f"Avg Latency (Cache HIT):            {np.mean(all_latencies_hit):.2f}ms")
        speedup = np.mean(all_latencies_miss) / np.mean(all_latencies_hit)
        print(f"Speedup Factor:                     {speedup:.2f}x faster")

    hit_rate = len(all_latencies_hit) / (len(results_p2) + len(results_p3)) * 100
    print(f"Cache Hit Rate (Phases 2 & 3):      {hit_rate:.1f}%")
    print("-" * 60)


if __name__ == "__main__":
    try:
        asyncio.run(run_benchmark())
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure the gateway is running (python -m src.main) and Redis Stack is accessible.")
