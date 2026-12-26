"""Qdrant vector store with local fastembed embeddings and owner-scoped payload filtering."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings

logger = logging.getLogger(__name__)

try:
    from langchain_community.embeddings import FastEmbedEmbeddings
except ImportError:  # pragma: no cover - alternate package name
    from langchain_fastembed import FastEmbedEmbeddings  # type: ignore


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Local fastembed/BGE model; weights are baked into the Docker image."""
    return FastEmbedEmbeddings(
        model_name=settings.qdrant_embedding_model,
        threads=settings.fastembed_threads,
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=settings.qdrant_timeout,
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()
    collection = settings.qdrant_collection
    try:
        collections = client.get_collections().collections
        names = {c.name for c in collections}
    except Exception as exc:
        raise RuntimeError(f"Cannot reach Qdrant at {settings.qdrant_url}: {exc}") from exc

    if collection not in names:
        client.create_collection(
            collection_name=collection,
            vectors_config=qmodels.VectorParams(
                size=settings.embedding_dimension,
                distance=qmodels.Distance.COSINE,
            ),
        )
        logger.info("Created Qdrant collection %s", collection)

    # Critical for multi-tenant isolation: index owner_id for fast filtered search.
    # langchain-qdrant stores Document.metadata under the "metadata" payload key,
    # so tenant fields are addressed with dotted paths.
    client.create_payload_index(
        collection_name=collection,
        field_name="metadata.owner_id",
        field_schema=qmodels.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection,
        field_name="metadata.document_id",
        field_schema=qmodels.PayloadSchemaType.KEYWORD,
    )

    embedding = get_embeddings()
    try:
        return QdrantVectorStore(
            client=client,
            collection_name=collection,
            embedding=embedding,
        )
    except TypeError:  # langchain-qdrant < 0.2
        return QdrantVectorStore(
            client=client,
            collection_name=collection,
            embeddings=embedding,  # type: ignore[call-arg]
        )


def _require_owner(user_id: str) -> str:
    """Never allow an empty tenant filter — that would turn a filtered query into a global one."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A non-empty owner_id is required for all Qdrant operations")
    return user_id


def owner_filter(user_id: str) -> qmodels.Filter:
    _require_owner(user_id)
    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(key="metadata.owner_id", match=qmodels.MatchValue(value=user_id))
        ]
    )


def get_retriever(user_id: str, k: int | None = None) -> Any:
    _require_owner(user_id)
    store = get_vectorstore()
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k or settings.retriever_k,
            "filter": owner_filter(user_id),
        },
    )


def add_documents(user_id: str, document_id: str, filename: str, chunks: list[Document]) -> None:
    _require_owner(user_id)
    # Idempotent retry: remove any points from a previous attempt before upserting.
    delete_document(user_id, document_id)
    for i, chunk in enumerate(chunks):
        chunk.metadata = {
            **chunk.metadata,
            "owner_id": user_id,
            "document_id": document_id,
            "source": filename,
            "chunk_index": i,
        }
    get_vectorstore().add_documents(chunks)


def delete_document(user_id: str, document_id: str) -> None:
    _require_owner(user_id)
    get_qdrant_client().delete(
        collection_name=settings.qdrant_collection,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="metadata.owner_id", match=qmodels.MatchValue(value=user_id)
                    ),
                    qmodels.FieldCondition(
                        key="metadata.document_id", match=qmodels.MatchValue(value=document_id)
                    ),
                ]
            )
        ),
    )
