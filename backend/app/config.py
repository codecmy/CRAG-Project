"""Central application configuration (env-driven, AWS-friendly)."""

from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_env: str = "dev"
    log_level: str = "INFO"
    require_auth: bool = True
    require_redis: bool = True
    cors_origins: str = "http://localhost:5173,http://localhost"

    # Clerk
    clerk_publishable_key: str = ""
    clerk_secret_key: str = ""
    clerk_jwks_url: str = ""
    clerk_issuer: str = ""
    clerk_audience: str = ""

    # Groq
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_temperature: float = 0.0

    # Tavily
    tavily_api_key: str = ""

    # Embeddings / pgvector
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_threads: int | None = None
    fastembed_cache_dir: str | None = Field(default=None, validation_alias="FASTEMBED_CACHE_PATH")

    # CLIP image embeddings (semantic image search over images extracted from PDFs)
    image_text_embedding_model: str = "Qdrant/clip-ViT-B-32-text"
    image_vision_embedding_model: str = "Qdrant/clip-ViT-B-32-vision"
    image_embedding_dimension: int = 512
    image_retriever_k: int = 4
    image_min_score: float = 0.2
    max_images_per_document: int = 40
    max_image_bytes: int = 10 * 1024 * 1024
    min_image_pixels: int = 10_000  # skip tiny icons/logos (width*height)

    # LangSmith backend tracing (not surfaced in the UI)
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "crag-dev"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Postgres: either full URLs or discrete fields (used by ECS Secrets Manager injection)
    postgres_url: str = ""
    postgres_dsn: str = ""
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "crag"
    postgres_user: str = "crag"
    postgres_password: str = "crag"

    # Redis (rate limiting / distributed budgets)
    redis_url: str = "redis://redis:6379/0"

    # Storage for uploaded PDFs
    storage_backend: str = "local"  # local | s3
    local_upload_dir: str = "/data/uploads"
    s3_bucket: str = ""
    aws_region: str = "us-east-1"

    # CRAG thresholds & retrieval (from 6_ambiguous.ipynb)
    upper_th: float = 0.7
    lower_th: float = 0.3
    retriever_k: int = 4
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Per-run budgets (strict node-level limits)
    max_docs_per_query: int = 4
    max_strips_per_refine: int = 60
    max_filter_calls: int = 8
    max_web_results: int = 5
    max_web_calls_per_run: int = 1
    max_groq_calls_per_run: int = 60
    max_tokens_per_run: int = 30_000
    max_run_seconds: int = 45
    max_context_chars: int = 24_000
    max_question_chars: int = 2_000
    max_upload_bytes: int = 32 * 1024 * 1024
    max_pdf_pages: int = 500
    max_chunks_per_document: int = 1600
    max_user_documents: int = 50
    max_user_storage_bytes: int = 100 * 1024 * 1024

    # Async ingestion queue (Redis list consumed by app.worker)
    ingest_queue_name: str = "crag:ingest:queue"
    ingest_block_seconds: int = 5
    ingest_stale_after_minutes: int = 45
    ingest_lock_seconds: int = 3600

    # Redis rate limits
    rate_query_per_minute: int = 10
    rate_query_per_hour: int = 60
    rate_query_per_day: int = 200
    rate_ingest_per_minute: int = 5
    rate_ingest_per_day: int = 20
    rate_ip_per_minute: int = 30
    rate_global_groq_per_minute: int = 16
    rate_global_groq_main_per_minute: int = 8
    # 1 rewrite + up to 8 sentence filters = 9 fast-model calls per CRAG run
    rate_global_groq_fast_per_minute: int = 9
    rate_global_tokens_per_minute: int = 60_000
    rate_limit_enabled: bool = True

    @property
    def async_postgres_url(self) -> str:
        """asyncpg URL for SQLAlchemy; built from discrete parts when no full URL is set."""
        if self.postgres_url:
            return self.postgres_url
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sync_postgres_dsn(self) -> str:
        """psycopg3 DSN for LangGraph PostgresSaver."""
        if self.postgres_dsn:
            return self.postgres_dsn
        url = self.postgres_url
        if url:
            if url.startswith("postgresql+asyncpg://"):
                return "postgresql://" + url[len("postgresql+asyncpg://") :]
            if url.startswith("postgresql+psycopg://"):
                return "postgresql://" + url[len("postgresql+psycopg://") :]
            return url
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sync_sqlalchemy_url(self) -> str:
        """SQLAlchemy sync URL (psycopg3 driver) for Alembic migrations."""
        dsn = self.sync_postgres_dsn
        if dsn.startswith("postgresql://"):
            return "postgresql+psycopg://" + dsn[len("postgresql://") :]
        if dsn.startswith("postgres://"):
            return "postgresql+psycopg://" + dsn[len("postgres://") :]
        return dsn

    @property
    def allowed_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def embedding_dimension(self) -> int:
        known = {
            "BAAI/bge-small-en-v1.5": 384,
            "BAAI/bge-base-en-v1.5": 768,
            "BAAI/bge-large-en-v1.5": 1024,
            "sentence-transformers/all-MiniLM-L6-v2": 384,
            "intfloat/e5-small-v2": 384,
        }
        return known.get(self.embedding_model, 384)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # Mirror LangChain's standard environment variables so tracing works out of the box.
    import os

    s = Settings()
    if s.langchain_tracing_v2:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = s.langchain_project
        # Flush callback context before request completion so runs are not lost.
        os.environ["LANGCHAIN_CALLBACKS_BACKGROUND"] = "false"
        os.environ["LANGSMITH_ENDPOINT"] = s.langsmith_endpoint
        if s.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = s.langchain_api_key
    return s


def configure_runtime() -> None:
    """Apply LangSmith tracing settings before LangChain clients are created."""
    get_settings()


def configure_langsmith() -> None:
    """Backward-compatible alias for configure_runtime."""
    return configure_runtime()


settings = get_settings()
