"""Pydantic API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ORMOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    run_id: str
    trace: dict[str, Any]
    langsmith_run_url: str | None = None
    latency_ms: int = 0


class ThreadOut(ORMOut):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(ORMOut):
    id: str
    role: str
    content: str
    run_id: str | None = None
    created_at: datetime


class DocumentOut(ORMOut):
    id: str
    filename: str
    status: str
    chunk_count: int
    size_bytes: int
    error: str | None = None
    created_at: datetime


class RunOut(ORMOut):
    id: str
    conversation_id: str
    question: str
    answer: str
    verdict: str
    reason: str
    trace: dict[str, Any]
    latency_ms: int
    groq_calls: int
    tokens_estimate: int
    langsmith_run_url: str | None = None
    created_at: datetime
