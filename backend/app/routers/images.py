"""Image endpoints: semantic search over extracted PDF images and image serving."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.db.models import Book, BookAccessGrant, Document as DocumentRow, ImageAsset
from app.db.postgres import get_session
from app.rag.access import get_accessible_document_ids_for_books
from app.rag.image_vectorstore import search_images
from app.storage import read_object

router = APIRouter(prefix="/api/v1/images", tags=["images"])


@router.get("/search")
async def semantic_image_search(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(default=4, ge=1, le=12),
    document_id: list[str] | None = Query(default=None),
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict:
    allowed_doc_ids = await get_accessible_document_ids_for_books(
        session, user.user_id, document_ids=document_id, book_ids=None
    )
    results = await search_images(owner_id=user.user_id, query=q, k=k, document_ids=allowed_doc_ids)
    return {"query": q, "results": results}


@router.get("", response_model=list[dict])
async def list_images(
    document_id: str | None = None,
    limit: int = Query(default=60, ge=1, le=200),
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[dict]:
    access_clause = or_(
        Book.owner_id == user.user_id,
        Book.visibility == "public",
        Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user.user_id)),
    )
    stmt = (
        select(ImageAsset)
        .join(DocumentRow, DocumentRow.id == ImageAsset.document_id)
        .join(Book, Book.id == DocumentRow.book_id)
        .where(access_clause)
        .order_by(ImageAsset.created_at.desc())
        .limit(limit)
    )
    if document_id:
        stmt = stmt.where(ImageAsset.document_id == document_id)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "id": r.id,
            "document_id": r.document_id,
            "filename": r.filename,
            "page": r.page_number,
            "content_type": r.content_type,
            "width": r.width,
            "height": r.height,
            "url": f"/api/v1/images/{r.id}/content",
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/{image_id}/content")
async def get_image_content(
    image_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    access_clause = or_(
        Book.owner_id == user.user_id,
        Book.visibility == "public",
        Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user.user_id)),
    )
    stmt = (
        select(ImageAsset)
        .join(DocumentRow, DocumentRow.id == ImageAsset.document_id)
        .join(Book, Book.id == DocumentRow.book_id)
        .where(ImageAsset.id == image_id)
        .where(access_clause)
    )
    row = (await session.execute(stmt)).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        data = await asyncio.to_thread(read_object, row.storage_key)
    except Exception:
        raise HTTPException(status_code=404, detail="Image content not found")
    return Response(
        content=data,
        media_type=row.content_type or "image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )
