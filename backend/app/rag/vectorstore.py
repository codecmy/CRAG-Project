"""Postgres pgvector store with local fastembed embeddings and owner-scoped filtering."""

from __future__ import annotations

import asyncio
import logging
import uuid
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from app.config import settings
from app.db.models import DocumentChunk
from app.db.postgres import SessionLocal

logger = logging.getLogger("crag.vectorstore")


def _sync_session_factory():
    dsn = settings.sync_postgres_dsn
    if not dsn.startswith("postgresql+"):
        dsn = dsn.replace("postgresql://", "postgresql+psycopg://", 1)
    engine = create_engine(dsn, poolclass=NullPool, echo=False)
    return sessionmaker(bind=engine, expire_on_commit=False)


_sync_session = _sync_session_factory()


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Local fastembed/BGE model; weights are baked into the Docker image."""
    try:
        from langchain_community.embeddings import FastEmbedEmbeddings
    except ImportError:  # pragma: no cover - alternate package name
        from langchain_fastembed import FastEmbedEmbeddings  # type: ignore
    kwargs: dict[str, Any] = {
        "model_name": settings.embedding_model,
        "threads": settings.fastembed_threads,
    }
    if settings.fastembed_cache_dir:
        kwargs["cache_dir"] = settings.fastembed_cache_dir
    return FastEmbedEmbeddings(**kwargs)


def _require_owner(user_id: str) -> str:
    """Never allow an empty tenant filter — that would turn a filtered query into a global one."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A non-empty owner_id is required for all vector store operations")
    return user_id


def owner_filter(user_id: str, document_ids: list[str] | None = None):
    """SQLAlchemy predicate enforcing tenant isolation on every vector query.

    When document_ids is provided, retrieval is restricted to that explicit allowlist.
    The allowlist MUST be pre-authorized (owner/shared/public) by the caller.
    This supports personal-library scoping and shared/public books where the querying
    user is not the chunk owner.
    """
    from sqlalchemy import and_, false

    _require_owner(user_id)
    if document_ids is not None:
        cleaned = [str(d).strip() for d in document_ids if str(d).strip()]
        if not cleaned:
            return false()
        return DocumentChunk.document_id.in_(cleaned)

    # Legacy/default: owner-only.
    return DocumentChunk.owner_id == user_id


class PgVectorRetriever(BaseRetriever):
    """LangChain retriever backed by pgvector cosine distance, scoped to one owner/scope."""

    user_id: str
    k: int = 4
    document_ids: list[str] | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: Any = None, **kwargs: Any
    ) -> list[Document]:
        raise NotImplementedError("Use ainvoke(); pgvector retrieval is async")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: Any = None, **kwargs: Any
    ) -> list[Document]:
        user_id = _require_owner(self.user_id)
        if self.document_ids is not None and len([d for d in self.document_ids if str(d).strip()]) == 0:
            return []
        query_vec = await asyncio.to_thread(get_embeddings().embed_query, query)
        stmt = (
            select(
                DocumentChunk.content,
                DocumentChunk.metadata_,
                DocumentChunk.document_id,
                DocumentChunk.embedding.cosine_distance(query_vec).label("distance"),
            )
            .where(owner_filter(user_id, self.document_ids))
            .order_by("distance")
            .limit(self.k)
        )
        async with SessionLocal() as session:
            rows = (await session.execute(stmt)).all()
        return [
            Document(
                page_content=row.content,
                metadata={
                    **(row.metadata_ or {}),
                    "document_id": row.document_id,
                    "distance": float(row.distance),
                },
            )
            for row in rows
        ]


def get_retriever(
    user_id: str,
    k: int | None = None,
    document_ids: list[str] | None = None,
) -> BaseRetriever:
    _require_owner(user_id)
    return PgVectorRetriever(user_id=user_id, k=k or settings.retriever_k, document_ids=document_ids)


def add_documents(
    user_id: str,
    document_id: str,
    filename: str,
    chunks: list[Document],
    *,
    book_id: str | None = None,
    version_number: int | None = None,
    version_label: str | None = None,
    book_title: str | None = None,
) -> None:
    _require_owner(user_id)
    # Idempotent retry: remove any chunks from a previous attempt before inserting.
    delete_document(user_id, document_id)
    vectors = get_embeddings().embed_documents([chunk.page_content for chunk in chunks])
    rows = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        meta = {
            **chunk.metadata,
            "owner_id": user_id,
            "document_id": document_id,
            "source": filename,
            "chunk_index": i,
        }
        if book_id:
            meta["book_id"] = book_id
        if version_number is not None:
            meta["version_number"] = version_number
        if version_label:
            meta["version_label"] = version_label
        if book_title:
            meta["book_title"] = book_title
        rows.append(
            DocumentChunk(
                id=str(uuid.uuid4()),
                owner_id=user_id,
                document_id=document_id,
                content=chunk.page_content,
                metadata_=meta,
                embedding=vector,
            )
        )
    with _sync_session() as session:
        session.add_all(rows)
        session.commit()


def delete_document(user_id: str, document_id: str) -> None:
    _require_owner(user_id)
    with _sync_session() as session:
        session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.owner_id == user_id,
                DocumentChunk.document_id == document_id,
            )
        )
        session.commit()
