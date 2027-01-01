"""Async SQLAlchemy engine / session management and LangGraph checkpointer setup."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import settings
from app.db.migrate import run_migrations

logger = logging.getLogger(__name__)

engine = create_async_engine(
    settings.async_postgres_url,
    poolclass=NullPool,
    echo=False,
)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db() -> None:
    """Apply Alembic migrations (source of truth for app schema)."""
    await asyncio.to_thread(run_migrations)
    logger.info("Postgres schema ready (Alembic migrations applied)")


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


@asynccontextmanager
async def checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """Create and set up the async LangGraph PostgresSaver checkpointer (psycopg3 pool)."""
    pool = AsyncConnectionPool(
        conninfo=settings.sync_postgres_dsn,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    try:
        saver = AsyncPostgresSaver(conn=pool)
        await saver.setup()
        logger.info("LangGraph AsyncPostgresSaver ready")
        yield saver
    finally:
        await pool.close()
