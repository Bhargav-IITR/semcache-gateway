"""FastAPI proxy implementation for intercepting and caching LLM requests."""

import logging
import httpx
from fastapi import APIRouter, HTTPException, Request, Header
from fastapi.responses import JSONResponse

from src.config import settings
from src.models.schemas import ChatCompletionRequest, ChatCompletionResponse
from src.embeddings.embedder import embedder
from src.cache.vector_store import semantic_cache

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    proxy_request: Request,
    authorization: str = Header(None)
):
    """
    OpenAI-compatible chat completions endpoint with semantic caching.
    """
    # 1. Extract the last user message as the primary prompt
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="Request must contain at least one user message.")

    last_prompt = user_messages[-1].content

    # 2. Generate embedding for the prompt
    # Note: embedder is CPU-bound; in high-load scenarios consider wrapping in run_in_threadpool
    embedding = embedder.embed(last_prompt)

    # 3. Check semantic cache
    try:
        cached_hit = semantic_cache.search(embedding)
    except Exception as exc:
        # Cache search failed (e.g. Redis down) — treat as a miss, don't crash the request
        logger.error(f"Cache search error: {exc}", exc_info=True)
        cached_hit = None

    if cached_hit:
        # Return cached response instantly
        response_data = cached_hit["response"]
        # Inject metadata headers to signal cache hit
        headers = {
            "X-Cache": "HIT",
            "X-Similarity": f"{cached_hit['similarity']:.4f}"
        }
        return JSONResponse(content=response_data, headers=headers)

    # 4. Cache Miss: Forward to upstream LLM
    upstream_url = f"{settings.upstream_base_url}/v1/chat/completions"

    # Build fresh headers for the upstream request
    # We don't copy headers from the original request to avoid Content-Length conflicts
    # and other header conflicts since httpx.json= sets Content-Type and Content-Length automatically
    headers = {}
    if settings.upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"
    # Set Content-Type since we're sending JSON
    headers["Content-Type"] = "application/json"

    # Prepare payload for upstream
    payload = request.model_dump(exclude_none=True)

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            logger.info(f"Cache MISS. Forwarding request to {upstream_url}")
            upstream_resp = await client.post(
                upstream_url,
                json=payload,
                headers=headers
            )
            upstream_resp.raise_for_status()
            response_json = upstream_resp.json()
        except httpx.HTTPError as exc:
            logger.error(f"Error forwarding to upstream: {exc}")
            raise HTTPException(status_code=502, detail=f"Upstream LLM error: {str(exc)}")

    # 5. Store in cache asynchronously
    # (Simplified: in production, use BackgroundTasks or a task queue)
    try:
        semantic_cache.store(last_prompt, embedding, response_json)
    except Exception as exc:
        # Log but don't fail the request — cache is best-effort
        logger.error(f"Failed to store response in cache: {exc}", exc_info=True)

    return JSONResponse(
        content=response_json,
        headers={"X-Cache": "MISS"}
    )