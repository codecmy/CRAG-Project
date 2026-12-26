"""API-level tests with external services mocked."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI

from app.auth.clerk import ClerkIdentity, get_current_user
from app.routers import chat
from app.rate_limit.limiter import RateLimitExceeded, RateLimitResult


ORIGINAL_PREPARE = chat._prepare


class FakeGraph:
    async def ainvoke(self, state, config=None):
        return {
            **state,
            "verdict": "CORRECT",
            "reason": "At least one chunk scored > 0.7.",
            "doc_scores": [{"index": 0, "score": 0.9, "reason": "direct", "kept": True, "source": "book.pdf", "page": 1}],
            "answer": "Grounded answer.",
            "budget": {"groq_calls": 3, "tokens_estimate": 1200},
            "status": "Answer generated",
        }

    async def astream(self, state, config=None, stream_mode=None):
        yield (
            "updates",
            {"eval_each_doc": {"verdict": "CORRECT", "reason": "good chunk", "doc_scores": []}},
        )
        yield ("messages", (type("Chunk", (), {"content": "Grounded "})(), {"langgraph_node": "generate"}))
        yield ("messages", (type("Chunk", (), {"content": "answer."})(), {"langgraph_node": "generate"}))
        yield ("updates", {"generate": {"answer": "Grounded answer.", "status": "Answer generated"}})


@pytest.fixture
def api_app(monkeypatch):
    app = FastAPI()
    app.include_router(chat.router)
    app.state.checkpointer = None
    app.dependency_overrides[get_current_user] = lambda: ClerkIdentity(user_id="user_test")

    async def fake_prepare(payload, request, user):
        import time
        from uuid import uuid4

        from app.rag.state import CRAGState
        from app.rag.observability import LangSmithRunCollector

        return (
            "thread_test",
            str(uuid4()),
            time.monotonic(),
            CRAGState(question=payload.question, user_id=user.user_id, conversation_id="thread_test"),
            LangSmithRunCollector(),
            {"configurable": {"thread_id": "thread_test"}},
        )

    async def fake_persist(**kwargs):
        return {
            "run_id": kwargs["run_id"],
            "thread_id": kwargs["conversation_id"],
            "answer": kwargs["answer"],
            "trace": {
                "verdict": "CORRECT",
                "reason": "At least one chunk scored > 0.7.",
                "doc_scores": kwargs["state"].get("doc_scores", []),
            },
            "langsmith_run_url": None,
            "latency_ms": 12,
        }

    monkeypatch.setattr(chat, "_prepare", fake_prepare)
    monkeypatch.setattr(chat, "_persist_run", fake_persist)
    monkeypatch.setattr(chat, "build_graph", lambda cp: FakeGraph())
    return app


@pytest.mark.asyncio
async def test_non_streaming_chat(api_app):
    transport = httpx.ASGITransport(app=api_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/v1/chat", json={"question": "What is batch normalization?"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "Grounded answer."
    assert body["trace"]["verdict"] == "CORRECT"


@pytest.mark.asyncio
async def test_streaming_chat_sse(api_app):
    transport = httpx.ASGITransport(app=api_app)
    events = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST", "/api/v1/chat/stream", json={"question": "What is attention?"}
        ) as res:
            assert res.status_code == 200
            async for line in res.aiter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
    tokens = "".join(e["text"] for e in events if "text" in e)
    assert tokens == "Grounded answer."
    assert any(
        e.get("verdict") == "CORRECT" or e.get("trace", {}).get("verdict") == "CORRECT"
        for e in events
    )


@pytest.mark.asyncio
async def test_rate_limit_returns_429_with_headers(api_app, monkeypatch):
    async def deny(user_id, client_ip, kind="query"):
        raise RateLimitExceeded("user_query_min", RateLimitResult(False, 10, 30, 10))

    monkeypatch.setattr(chat, "_prepare", ORIGINAL_PREPARE)
    monkeypatch.setattr(chat.limiter, "enforce_request", deny)
    transport = httpx.ASGITransport(app=api_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/v1/chat", json={"question": "hello"})
    assert res.status_code == 429
    assert res.headers["Retry-After"] == "30"
