"""Reproduce the 500 error in-process to see the real traceback."""

import sys, os, json, traceback
sys.path.insert(0, os.path.dirname(__file__))

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)

payload = {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "What is the capital of France?"}]}

print("Request 1:")
r1 = client.post("/v1/chat/completions", json=payload)
print(f"  status={r1.status_code}  X-Cache={r1.headers.get('X-Cache')}")
if r1.status_code >= 500:
    # Starlette TestClient re-raises server exceptions - capture it
    try:
        r1.raise_for_status()
    except Exception:
        traceback.print_exc()

print("Request 2 (repeat):")
r2 = client.post("/v1/chat/completions", json=payload)
print(f"  status={r2.status_code}  X-Cache={r2.headers.get('X-Cache')}")
if r2.status_code >= 500:
    try:
        r2.raise_for_status()
    except Exception:
        traceback.print_exc()
