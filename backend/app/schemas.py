"""Pydantic API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ORMOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None
    # Optional scope: specific book version IDs (Document IDs).
    # None/omitted => default to all indexed versions in the user's personal library.
    # [] => explicit none (web-search-only fallback if needed).
    # [ids...] => only selected versions.
    selected_document_ids: list[str] | None = None

    @field_validator("selected_document_ids")
    @classmethod
    def _clean_ids(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        seen: set[str] = set()
        out: list[str] = []
        for item in v:
            s = str(item).strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out[:100]


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    run_id: str
    trace: dict[str, Any]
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
    book_id: str | None = None
    version_number: int = 1
    version_label: str | None = None
    is_latest: bool = True
    book_title: str | None = None
    visibility: str | None = None
    owner_id: str | None = None


class BookVersionOut(BaseModel):
    id: str
    filename: str
    status: str
    chunk_count: int
    size_bytes: int
    error: str | None = None
    created_at: datetime
    version_number: int = 1
    version_label: str | None = None
    is_latest: bool = True


class BookOut(BaseModel):
    id: str
    owner_id: str
    owner_email: str | None = None
    title: str
    description: str | None = None
    visibility: str
    is_owner: bool = False
    in_library: bool = False
    library_source: str | None = None
    can_manage: bool = False
    created_at: datetime
    updated_at: datetime
    versions: list[BookVersionOut] = Field(default_factory=list)


class LibraryItemOut(BaseModel):
    id: str
    source: str
    created_at: datetime
    book: BookOut


class AccessGrantOut(BaseModel):
    id: str
    book_id: str
    book_title: str | None = None
    owner_id: str
    grantee_user_id: str
    grantee_email: str | None = None
    created_at: datetime


class GrantAccessRequest(BaseModel):
    grantee_user_id: str = Field(min_length=1, max_length=255)

    @field_validator("grantee_user_id")
    @classmethod
    def _clean(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("grantee_user_id is required")
        return s


class BookVisibilityRequest(BaseModel):
    visibility: Literal["private", "public"]


class LibraryAddRequest(BaseModel):
    book_id: str = Field(min_length=1, max_length=64)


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
    created_at: datetime
