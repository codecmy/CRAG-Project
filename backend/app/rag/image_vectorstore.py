"""CLIP-based image embedding store for images extracted from uploaded PDFs.

Images are embedded with a CLIP vision model; text queries are embedded with the
matching CLIP text model into the same vector space for semantic retrieval.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from functools import lru_cache
from typing import Any

from sqlalchemy import delete, select

from app.config import settings
from app.db.models import ImageAsset, ImageEmbedding
from app.db.postgres import SessionLocal
from app.rag.vectorstore import _sync_session

logger = logging.getLogger("crag.image_vectorstore")


def _require_owner(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A non-empty owner_id is required for image operations")
    return user_id


@lru_cache(maxsize=1)
def get_image_model():
    from fastembed import ImageEmbedding as ClipImageEmbedding

    kwargs: dict[str, Any] = {
        "model_name": settings.image_vision_embedding_model,
        "threads": settings.fastembed_threads,
    }
    if settings.fastembed_cache_dir:
        kwargs["cache_dir"] = settings.fastembed_cache_dir
    return ClipImageEmbedding(**kwargs)


@lru_cache(maxsize=1)
def get_image_text_model():
    from fastembed import TextEmbedding

    kwargs: dict[str, Any] = {
        "model_name": settings.image_text_embedding_model,
        "threads": settings.fastembed_threads,
    }
    if settings.fastembed_cache_dir:
        kwargs["cache_dir"] = settings.fastembed_cache_dir
    return TextEmbedding(**kwargs)


def embed_images(images: list[Any]) -> list[list[float]]:
    """Embed PIL images / image paths using the CLIP vision model."""
    if not images:
        return []
    model = get_image_model()
    # fastembed returns a generator of numpy arrays
    return [vec.tolist() for vec in model.embed(images)]


def embed_image_query(text: str) -> list[float]:
    model = get_image_text_model()
    # query_embed uses the text-model query prompt when available
    vectors = list(model.query_embed(text))
    if not vectors:
        raise ValueError("Image text embedder returned no vector")
    return vectors[0].tolist()


def add_image_embeddings(
    *,
    owner_id: str,
    document_id: str,
    rows: list[dict[str, Any]],
) -> int:
    """Persist ImageAsset rows and their CLIP embeddings.

    Each row dict must contain: image_id, filename, storage_key, content_type,
    page_number, width, height, size_bytes, image (PIL.Image).
    """
    _require_owner(owner_id)
    if not rows:
        return 0
    vectors = embed_images([r["image"] for r in rows])
    assets: list[ImageAsset] = []
    embeds: list[ImageEmbedding] = []
    for row, vector in zip(rows, vectors):
        content = f"Image from {row['filename']} page {row.get('page_number', 0)}"
        meta = {
            "owner_id": owner_id,
            "document_id": document_id,
            "image_id": row["image_id"],
            "source": row["filename"],
            "page": row.get("page_number"),
            "storage_key": row["storage_key"],
            "content_type": row.get("content_type", "image/png"),
            "width": row.get("width", 0),
            "height": row.get("height", 0),
            "kind": "pdf_image",
            "book_id": row.get("book_id"),
            "book_title": row.get("book_title"),
            "version_number": row.get("version_number"),
            "version_label": row.get("version_label"),
        }
        assets.append(
            ImageAsset(
                id=row["image_id"],
                owner_id=owner_id,
                document_id=document_id,
                filename=row["filename"],
                storage_key=row["storage_key"],
                content_type=row.get("content_type", "image/png"),
                page_number=int(row.get("page_number") or 0),
                width=int(row.get("width") or 0),
                height=int(row.get("height") or 0),
                size_bytes=int(row.get("size_bytes") or 0),
                status="indexed",
            )
        )
        embeds.append(
            ImageEmbedding(
                id=str(uuid.uuid4()),
                owner_id=owner_id,
                document_id=document_id,
                image_id=row["image_id"],
                content=content,
                metadata_=meta,
                embedding=vector,
            )
        )

    with _sync_session() as session:
        session.add_all(assets)
        session.add_all(embeds)
        session.commit()
    return len(embeds)


def delete_document_images(owner_id: str, document_id: str) -> list[str]:
    """Delete image rows for a document and return storage keys for object cleanup."""
    _require_owner(owner_id)
    with _sync_session() as session:
        keys = (
            session.execute(
                select(ImageAsset.storage_key).where(
                    ImageAsset.owner_id == owner_id,
                    ImageAsset.document_id == document_id,
                )
            )
            .scalars()
            .all()
        )
        session.execute(
            delete(ImageEmbedding).where(
                ImageEmbedding.owner_id == owner_id,
                ImageEmbedding.document_id == document_id,
            )
        )
        session.execute(
            delete(ImageAsset).where(
                ImageAsset.owner_id == owner_id,
                ImageAsset.document_id == document_id,
            )
        )
        session.commit()
    return [k for k in keys if k]


async def search_images(
    *,
    owner_id: str,
    query: str,
    k: int | None = None,
    min_score: float | None = None,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Semantic image search over CLIP image embeddings.

    document_ids is an explicit, pre-authorized allowlist (owner/shared/public scope).
    If document_ids is provided as an empty list, no results are returned.
    """
    _require_owner(owner_id)
    k = k or settings.image_retriever_k
    min_score = settings.image_min_score if min_score is None else min_score

    where_clause = ImageEmbedding.owner_id == owner_id
    if document_ids is not None:
        cleaned = [str(d).strip() for d in document_ids if str(d).strip()]
        if not cleaned:
            return []
        where_clause = ImageEmbedding.document_id.in_(cleaned)

    query_vec = await asyncio.to_thread(embed_image_query, query)
    # cosine distance: smaller = closer. similarity = 1 - distance
    distance = ImageEmbedding.embedding.cosine_distance(query_vec).label("distance")
    stmt = (
        select(
            ImageEmbedding.image_id,
            ImageEmbedding.document_id,
            ImageEmbedding.metadata_,
            distance,
        )
        .where(where_clause)
        .order_by("distance")
        .limit(k)
    )
    async with SessionLocal() as session:
        rows = (await session.execute(stmt)).all()

    results: list[dict[str, Any]] = []
    for row in rows:
        score = 1.0 - float(row.distance)
        if score < min_score:
            continue
        meta = row.metadata_ or {}
        results.append(
            {
                "image_id": row.image_id,
                "document_id": row.document_id,
                "score": round(score, 4),
                "page": meta.get("page"),
                "source": meta.get("source"),
                "content_type": meta.get("content_type", "image/png"),
                "width": meta.get("width", 0),
                "height": meta.get("height", 0),
                "storage_key": meta.get("storage_key"),
                "url": f"/api/v1/images/{row.image_id}/content",
                "book_id": meta.get("book_id"),
                "book_title": meta.get("book_title"),
                "version_label": meta.get("version_label") or (f"v{meta.get('version_number')}" if meta.get('version_number') else None),
                "owner_id": meta.get("owner_id"),
            }
        )
    return results
