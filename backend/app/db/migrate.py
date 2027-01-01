"""Database migrations (Alembic) with a Postgres advisory lock.

Used by backend/worker startup and python -m app.db.migrate.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from app.config import settings

logger = logging.getLogger(__name__)

# A fixed advisory lock key so concurrent starters (backend replicas/worker)
# don't run Alembic migrations at the same time.
MIGRATION_LOCK_ID = 8_241_551_203


def _alembic_config() -> Config:
    backend_dir = Path(__file__).resolve().parents[2]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "migrations"))
    cfg.set_main_option("sqlalchemy.url", settings.sync_sqlalchemy_url)
    return cfg


def run_migrations() -> None:
    """Apply Alembic migrations to head (safe for concurrent callers)."""
    engine = create_engine(settings.sync_sqlalchemy_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:lock_id)"), {"lock_id": MIGRATION_LOCK_ID})
        try:
            logger.info("Running database migrations")
            command.upgrade(_alembic_config(), "head")
            logger.info("Database migrations up to date")
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:lock_id)"), {"lock_id": MIGRATION_LOCK_ID})
    engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run_migrations()
