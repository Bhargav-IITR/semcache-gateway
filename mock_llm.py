"""Mock LLM server for local testing - returns deterministic responses."""

import asyncio
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import time
import random

app = FastAPI(title="Mock LLM Server")

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False

class Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str = "stop"

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """Mock endpoint that returns a deterministic response based on the prompt."""

    # Simulate some processing time (like real LLM)
    await asyncio.sleep(0.1)

    # Get the user prompt
    user_msg = [m for m in request.messages if m.role == "user"]
    prompt = user_msg[-1].content if user_msg else "Hello"

    # Generate deterministic response based on prompt content
    response_content = f"This is a mock response for: {prompt[:50]}..."

    return ChatCompletionResponse(
        id=f"chatcmpl-{int(time.time())}",
        created=int(time.time()),
        model=request.model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=response_content),
                finish_reason="stop"
            )
        ],
        usage=Usage(
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(response_content.split()),
            total_tokens=len(prompt.split()) + len(response_content.split())
        )
    )

@app.get("/health")
def health():
    return {"status": "ok", "service": "mock-llm"}

if __name__ == "__main__":
    import asyncio
    uvicorn.run(app, host="0.0.0.0", port=8080)