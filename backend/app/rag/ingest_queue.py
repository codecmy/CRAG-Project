"""Redis-backed ingestion job queue consumed by `python -m app.worker`."""

from __future__ import annotations

import json
import logging
from typing import Any

import redis.asyncio as redis

from app.config import settings

logger = logging.getLogger(__name__)
_client: redis.Redis | None = None


def _redis() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=max(10, settings.ingest_block_seconds + 5),
            max_connections=8,
        )
    return _client


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def enqueue_ingest(job: dict[str, Any]) -> None:
    """Atomically append a document ingestion job (storage key only, never PDF bytes)."""
    await _redis().rpush(settings.ingest_queue_name, json.dumps(job))
    logger.info("Enqueued ingestion job document_id=%s", job.get("document_id"))


async def dequeue_ingest(timeout: int | None = None) -> dict[str, Any] | None:
    """Blocking pop; returns None when the timeout elapses with no job."""
    item = await _redis().blpop(
        [settings.ingest_queue_name], timeout=timeout or settings.ingest_block_seconds
    )
    if item is None:
        return None
    try:
        return json.loads(item[1])
    except (ValueError, TypeError):
        logger.error("Discarding malformed ingestion job payload")
        return None


async def queue_depth() -> int:
    return int(await _redis().llen(settings.ingest_queue_name))


async def acquire_job_lock(document_id: str) -> bool:
    """Ensure only one worker ingests a given document at a time."""
    return bool(
        await _redis().set(
            f"crag:ingest:lock:{document_id}", "1", nx=True, ex=settings.ingest_lock_seconds
        )
    )


async def release_job_lock(document_id: str) -> None:
    await _redis().delete(f"crag:ingest:lock:{document_id}")
