"""Image endpoints: semantic search over extracted PDF images and image serving."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.db.models import ImageAsset
from app.db.postgres import get_session
from app.rag.image_vectorstore import search_images
from app.storage import read_object

router = APIRouter(prefix="/api/v1/images", tags=["images"])


@router.get("/search")
async def semantic_image_search(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(default=4, ge=1, le=12),
    user: ClerkIdentity = Depends(get_current_user),
) -> dict:
    results = await search_images(owner_id=user.user_id, query=q, k=k)
    return {"query": q, "results": results}


@router.get("", response_model=list[dict])
async def list_images(
    document_id: str | None = None,
    limit: int = Query(default=60, ge=1, le=200),
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[dict]:
    stmt = (
        select(ImageAsset)
        .where(ImageAsset.owner_id == user.user_id)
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
    result = await session.execute(
        select(ImageAsset).where(ImageAsset.id == image_id, ImageAsset.owner_id == user.user_id)
    )
    row = result.scalar_one_or_none()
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
