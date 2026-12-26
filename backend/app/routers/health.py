"""Liveness and readiness probes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.db.postgres import SessionLocal
from app.rag.vectorstore import get_qdrant_client
from app.rate_limit.limiter import limiter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    checks: dict[str, bool] = {}
    try:
        async with SessionLocal() as session:
            await session.execute(text("SELECT 1"))
        checks["postgres"] = True
    except Exception as exc:
        logger.warning("Postgres readiness failed: %s", exc)
        checks["postgres"] = False

    try:
        client = get_qdrant_client()
        client.get_collections()
        checks["qdrant"] = True
    except Exception as exc:
        logger.warning("Qdrant readiness failed: %s", exc)
        checks["qdrant"] = False

    checks["redis"] = await limiter.ping()
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "degraded", "checks": checks},
    )
