"""Pydantic models for OpenAI-compatible API requests and responses."""

from typing import Optional, List, Union
from pydantic import BaseModel, Field


# OpenAI Chat Completion Schemas (partial - for proxy forwarding)
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stream: Optional[bool] = False
    user: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list
    usage: dict


class Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


# Internal cached response wrapper
class CachedResponse(BaseModel):
    prompt: str
    response: dict
    similarity: float
    source: str = "cache"