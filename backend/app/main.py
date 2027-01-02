"""FastAPI entrypoint for the Corrective RAG service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.db.postgres import checkpointer, init_db
from app.rag.ingest_queue import close as close_ingest_queue
from app.rate_limit.limiter import RateLimitExceeded, limiter
from app.routers import chat, documents, health, images, library

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("crag")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting CRAG backend (env=%s)", settings.app_env)
    await init_db()
    async with checkpointer() as saver:
        app.state.checkpointer = saver
        yield
    await limiter.close()
    await close_ingest_queue()
    logger.info("CRAG backend stopped")


app = FastAPI(
    title="Corrective RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "Retry-After",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
        "X-RateLimit-Scope",
    ],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "error": "rate_limit_exceeded",
            "scope": exc.scope,
            "retry_after": exc.result.retry_after,
        },
        headers=exc.headers(),
    )


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(images.router)
app.include_router(library.router)
