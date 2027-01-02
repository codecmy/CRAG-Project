"""CRAG chat endpoints: SSE streaming, non-streaming, thread history, and run traces."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.config import settings
from app.db.history import append_messages, ensure_conversation
from app.db.models import Conversation, Message, QueryRun, User as UserRow
from app.db.postgres import SessionLocal, get_session
from app.rag.access import get_accessible_document_ids_for_books
from app.rag.graph import build_graph
from app.rag.observability import build_trace
from app.rag.state import CRAGState
from app.rate_limit.budgets import BudgetExceeded
from app.rate_limit.limiter import RateLimitExceeded, client_ip, limiter, rate_limit_http_exception
from app.schemas import ChatRequest, ChatResponse, MessageOut, RunOut, ThreadOut

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _initial_state(
    payload: ChatRequest,
    user: ClerkIdentity,
    conversation_id: str,
    run_id: str,
    *,
    selected_document_ids: list[str] | None = None,
) -> CRAGState:
    return CRAGState(
        question=payload.question.strip(),
        user_id=user.user_id,
        conversation_id=conversation_id,
        run_id=run_id,
        selected_document_ids=selected_document_ids or [],
        docs=[],
        doc_scores=[],
        good_docs=[],
        verdict="",
        reason="",
        strips=[],
        kept_strips=[],
        refined_context="",
        web_query="",
        web_docs=[],
        image_results=[],
        answer="",
        budget={},
        status="",
    )


def _run_config(conversation_id: str, user: ClerkIdentity, run_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": conversation_id},
        "metadata": {
            "clerk_user_id": user.user_id,
            "conversation_id": conversation_id,
            "run_id": run_id,
            "app_env": settings.app_env,
        },
        "tags": ["crag", settings.app_env],
    }


async def _ensure_user(session: AsyncSession, user: ClerkIdentity) -> None:
    if await session.get(UserRow, user.user_id) is None:
        session.add(UserRow(id=user.user_id, email=user.email))
        await session.commit()


async def _persist_run(
    *,
    user: ClerkIdentity,
    conversation_id: str,
    run_id: str,
    question: str,
    answer: str,
    state: CRAGState,
    latency_ms: int,
) -> dict[str, Any]:
    trace = build_trace(state)
    budget = state.get("budget") or {}
    async with SessionLocal() as session:
        await _ensure_user(session, user)
        session.add(
            QueryRun(
                id=run_id,
                conversation_id=conversation_id,
                owner_id=user.user_id,
                question=question,
                answer=answer,
                verdict=state.get("verdict", ""),
                reason=state.get("reason", ""),
                upper_th=settings.upper_th,
                lower_th=settings.lower_th,
                trace=trace,
                latency_ms=latency_ms,
                groq_calls=int(budget.get("groq_calls", 0)),
                tokens_estimate=int(budget.get("tokens_estimate", 0)),
            )
        )
        await append_messages(
            session, conversation_id, user.user_id, question, answer, run_id
        )
    return {
        "run_id": run_id,
        "thread_id": conversation_id,
        "answer": answer,
        "trace": trace,
        "latency_ms": latency_ms,
    }


async def _prepare(
    payload: ChatRequest, request: Request, user: ClerkIdentity
) -> tuple[str, str, float, CRAGState, dict[str, Any]]:
    try:
        await limiter.enforce_request(user.user_id, client_ip(request), kind="query")
    except RateLimitExceeded as exc:
        raise rate_limit_http_exception(exc) from exc

    run_id = str(uuid4())
    async with SessionLocal() as session:
        await _ensure_user(session, user)
        conv = await ensure_conversation(session, user.user_id, payload.thread_id)
        conversation_id = conv.id
        # Resolve scope: explicit selected versions, else default to all indexed versions
        # in the user's personal library. This keeps answers grounded in library books.
        selected = payload.selected_document_ids or None
        selected_document_ids = await get_accessible_document_ids_for_books(
            session,
            user.user_id,
            document_ids=selected,
            book_ids=None,
        )

    state = _initial_state(payload, user, conversation_id, run_id, selected_document_ids=selected_document_ids)
    config = _run_config(conversation_id, user, run_id)
    return conversation_id, run_id, time.monotonic(), state, config


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    user: ClerkIdentity = Depends(get_current_user),
) -> StreamingResponse:
    conversation_id, run_id, started, initial, config = await _prepare(
        payload, request, user
    )
    graph = build_graph(request.app.state.checkpointer)

    async def event_generator() -> AsyncIterator[str]:
        current: CRAGState = dict(initial)
        answer_parts: list[str] = []
        error_event: dict[str, Any] | None = None
        first_status_ms: float | None = None
        first_token_ms: float | None = None
        verdict_ms: float | None = None

        try:
            async with asyncio.timeout(settings.max_run_seconds):
                async for mode, chunk in graph.astream(
                    initial, config=config, stream_mode=["updates", "messages"]
                ):
                    if mode == "messages":
                        message_chunk, meta = chunk
                        if (
                            meta.get("langgraph_node") == "generate"
                            and isinstance(message_chunk.content, str)
                            and message_chunk.content
                        ):
                            if first_token_ms is None:
                                first_token_ms = (time.monotonic() - started) * 1000
                            answer_parts.append(message_chunk.content)
                            yield _sse("token", {"text": message_chunk.content})
                    elif mode == "updates":
                        for node_name, update in chunk.items():
                            if not isinstance(update, dict):
                                continue
                            current.update(update)
                            if "status" in update:
                                if first_status_ms is None:
                                    first_status_ms = (time.monotonic() - started) * 1000
                                if node_name == "eval_each_doc" and verdict_ms is None:
                                    verdict_ms = (time.monotonic() - started) * 1000
                                partial = build_trace(current)
                                yield _sse(
                                    "status",
                                    {
                                        "node": node_name,
                                        "message": update["status"],
                                        "trace": partial,
                                    },
                                )
        except RateLimitExceeded as exc:
            error_event = {
                "error": "rate_limit_exceeded",
                "scope": exc.scope,
                "retry_after": exc.result.retry_after,
                "message": "Global Groq rate limit reached; retry shortly.",
            }
            yield _sse("rate_limit", error_event)
        except (BudgetExceeded, asyncio.TimeoutError) as exc:
            error_event = {
                "error": "budget_exceeded",
                "message": f"Query stopped by strict execution budget: {exc}",
            }
            yield _sse("error", error_event)
        except Exception as exc:
            logger.exception("CRAG stream failed for run %s", run_id)
            error_event = {"error": "internal_error", "message": str(exc)[:300]}
            yield _sse("error", error_event)

        answer = "".join(answer_parts) or current.get("answer", "")
        if error_event is not None:
            answer = answer or "I couldn't complete that request."
            current["answer"] = answer

        latency_ms = int((time.monotonic() - started) * 1000)
        result = await _persist_run(
            user=user,
            conversation_id=conversation_id,
            run_id=run_id,
            question=payload.question.strip(),
            answer=answer,
            state=current,
            latency_ms=latency_ms,
        )
        result["timings"] = {
            "ttft_ms": round(first_token_ms, 2) if first_token_ms is not None else None,
            "first_status_ms": round(first_status_ms, 2) if first_status_ms is not None else None,
            "verdict_ms": round(verdict_ms, 2) if verdict_ms is not None else None,
            "total_ms": latency_ms,
            "output_chars": len(answer),
            "output_tokens_est": len(answer.split()),
        }
        if first_token_ms is not None and latency_ms > first_token_ms:
            gen_s = (latency_ms - first_token_ms) / 1000.0
            result["timings"]["tps_est"] = round(len(answer.split()) / gen_s, 3) if gen_s > 0 else None
        else:
            result["timings"]["tps_est"] = None
        if error_event is not None:
            result["error"] = error_event
        yield _sse("done", result)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    user: ClerkIdentity = Depends(get_current_user),
) -> ChatResponse:
    conversation_id, run_id, started, initial, config = await _prepare(
        payload, request, user
    )
    graph = build_graph(request.app.state.checkpointer)
    try:
        async with asyncio.timeout(settings.max_run_seconds):
            final = await graph.ainvoke(initial, config=config)
    except RateLimitExceeded as exc:
        raise rate_limit_http_exception(exc) from exc
    except (BudgetExceeded, asyncio.TimeoutError) as exc:
        raise HTTPException(status_code=504, detail=f"Query budget exceeded: {exc}") from exc

    result = await _persist_run(
        user=user,
        conversation_id=conversation_id,
        run_id=run_id,
        question=payload.question.strip(),
        answer=final.get("answer", ""),
        state=final,
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    return ChatResponse(**result)


@router.get("/threads", response_model=list[ThreadOut])
async def list_threads(
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[ThreadOut]:
    result = await session.execute(
        select(Conversation)
        .where(Conversation.owner_id == user.user_id)
        .order_by(Conversation.updated_at.desc())
        .limit(100)
    )
    return [ThreadOut.model_validate(r) for r in result.scalars().all()]


@router.get("/threads/{thread_id}/messages", response_model=list[MessageOut])
async def thread_messages(
    thread_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[MessageOut]:
    owner = await session.execute(
        select(Conversation.id).where(
            Conversation.id == thread_id, Conversation.owner_id == user.user_id
        )
    )
    if owner.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == thread_id, Message.owner_id == user.user_id)
        .order_by(Message.created_at.asc())
        .limit(200)
    )
    return [MessageOut.model_validate(r) for r in result.scalars().all()]


@router.delete("/threads/{thread_id}", status_code=204, response_class=Response)
async def remove_thread(
    thread_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    result = await session.execute(
        delete(Conversation).where(
            Conversation.id == thread_id, Conversation.owner_id == user.user_id
        )
    )
    await session.commit()
    if not result.rowcount:
        raise HTTPException(status_code=404, detail="Thread not found")
    return Response(status_code=204)


@router.get("/runs/{run_id}", response_model=RunOut)
async def get_run(
    run_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> RunOut:
    result = await session.execute(
        select(QueryRun).where(QueryRun.id == run_id, QueryRun.owner_id == user.user_id)
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return RunOut.model_validate(row)
