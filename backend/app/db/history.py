"""Helpers for reading/writing chat history stored in Postgres."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Conversation, Message


async def ensure_conversation(
    session: AsyncSession, owner_id: str, conversation_id: str | None = None, title: str = "New chat"
) -> Conversation:
    if conversation_id:
        result = await session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id, Conversation.owner_id == owner_id
            )
        )
        conv = result.scalar_one_or_none()
        if conv is None:
            raise PermissionError("Conversation not found or not owned by user")
        return conv
    conv = Conversation(id=str(uuid4()), owner_id=owner_id, title=title[:255])
    session.add(conv)
    await session.commit()
    await session.refresh(conv)
    return conv


async def load_messages(
    session: AsyncSession, conversation_id: str, owner_id: str, limit: int = 20
) -> list[dict[str, str]]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id, Message.owner_id == owner_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    rows = list(reversed(result.scalars().all()))
    return [{"role": m.role, "content": m.content} for m in rows]


async def append_messages(
    session: AsyncSession,
    conversation_id: str,
    owner_id: str,
    user_text: str,
    assistant_text: str,
    run_id: str,
) -> None:
    session.add(
        Message(
            id=str(uuid4()),
            conversation_id=conversation_id,
            owner_id=owner_id,
            role="user",
            content=user_text,
            run_id=run_id,
        )
    )
    session.add(
        Message(
            id=str(uuid4()),
            conversation_id=conversation_id,
            owner_id=owner_id,
            role="assistant",
            content=assistant_text,
            run_id=run_id,
        )
    )
    result = await session.execute(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == owner_id
        )
    )
    conv = result.scalar_one_or_none()
    if conv is not None:
        if conv.title == "New chat":
            conv.title = user_text.strip()[:120] or "New chat"
        conv.updated_at = datetime.now(timezone.utc)
    await session.commit()


async def delete_conversation(session: AsyncSession, conversation_id: str, owner_id: str) -> bool:
    result = await session.execute(
        delete(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == owner_id
        )
    )
    await session.commit()
    return bool(result.rowcount)
