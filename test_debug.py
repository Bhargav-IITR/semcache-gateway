"""Debug proxy request flow."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)

payload = {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "What is the capital of France?"}]}

# First request - should be MISS
print("Request 1 (expect Cache MISS):")
r1 = client.post("/v1/chat/completions", json=payload)
print(f"  status={r1.status_code}  X-Cache={r1.headers.get('X-Cache')}")
print(f"  X-Similarity={r1.headers.get('X-Similarity')}")
print(f"  Response: {r1.text[:200]}")
print()

# Second request - should be HIT
print("Request 2 (expect Cache HIT):")
r2 = client.post("/v1/chat/completions", json=payload)
print(f"  status={r2.status_code}  X-Cache={r2.headers.get('X-Cache')}")
print(f"  X-Similarity={r2.headers.get('X-Similarity')}")
print(f"  Response: {r2.text[:200]}")