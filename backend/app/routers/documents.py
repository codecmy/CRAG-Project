"""Tenant-scoped PDF upload (async ingestion), status polling, listing, and deletion."""

from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.config import settings
from app.db.models import Document as DocumentRow
from app.db.models import User as UserRow
from app.db.postgres import SessionLocal, get_session
from app.rag.ingest_queue import enqueue_ingest
from app.rag.image_vectorstore import delete_document_images
from app.rag.vectorstore import delete_document
from app.rate_limit.limiter import RateLimitExceeded, client_ip, limiter, rate_limit_http_exception
from app.schemas import DocumentOut
from app.storage import delete_object, delete_objects, save_object

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def validate_pdf(data: bytes) -> None:
    """Validate size and PDF magic header before storing or queuing anything."""
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_bytes} byte limit",
        )
    # PDF spec allows up to 1024 bytes of leading binary/whitespace before %PDF-.
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400, detail="File is not a valid PDF (missing %PDF- header)"
        )


async def _enforce_quota(session: AsyncSession, user_id: str, incoming_bytes: int) -> None:
    """Serialize concurrent uploads per user and enforce document count + total bytes."""
    await session.execute(select(UserRow.id).where(UserRow.id == user_id).with_for_update())
    sizes = (
        (
            await session.execute(
                select(DocumentRow.size_bytes).where(DocumentRow.owner_id == user_id)
            )
        )
        .scalars()
        .all()
    )
    if len(sizes) >= settings.max_user_documents:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document limit reached ({settings.max_user_documents} per account)",
        )
    if sum(sizes) + incoming_bytes > settings.max_user_storage_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Storage quota exceeded ({settings.max_user_storage_bytes} bytes per account)",
        )


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    user: ClerkIdentity = Depends(get_current_user),
) -> DocumentOut:
    try:
        await limiter.enforce_request(user.user_id, client_ip(request), kind="ingest")
    except RateLimitExceeded as exc:
        raise rate_limit_http_exception(exc) from exc

    filename = (file.filename or "document.pdf").replace("\\", "/").split("/")[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported")

    data = await file.read()
    validate_pdf(data)

    doc_id = str(uuid4())
    key = f"{user.user_id}/{doc_id}/{filename}"
    async with SessionLocal() as session:
        if await session.get(UserRow, user.user_id) is None:
            session.add(UserRow(id=user.user_id, email=user.email))
            await session.commit()
        await _enforce_quota(session, user.user_id, len(data))
        storage_key = await save_object(key, data)
        row = DocumentRow(
            id=doc_id,
            owner_id=user.user_id,
            filename=filename,
            storage_key=storage_key,
            status="processing",
            size_bytes=len(data),
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)

    try:
        await enqueue_ingest(
            {
                "document_id": doc_id,
                "owner_id": user.user_id,
                "storage_key": storage_key,
                "filename": filename,
            }
        )
    except Exception as exc:
        logger.exception("Failed to enqueue ingestion job for %s; rolling back upload", doc_id)
        await delete_object(storage_key)
        async with SessionLocal() as session:
            row = await session.get(DocumentRow, doc_id)
            if row is not None:
                await session.delete(row)
                await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion queue unavailable; upload rejected",
        ) from exc

    return DocumentOut.model_validate(row)


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[DocumentOut]:
    result = await session.execute(
        select(DocumentRow)
        .where(DocumentRow.owner_id == user.user_id)
        .order_by(DocumentRow.created_at.desc())
    )
    return [DocumentOut.model_validate(r) for r in result.scalars().all()]


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> DocumentOut:
    result = await session.execute(
        select(DocumentRow).where(
            DocumentRow.id == document_id, DocumentRow.owner_id == user.user_id
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentOut.model_validate(row)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def remove_document(
    document_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    result = await session.execute(
        select(DocumentRow).where(
            DocumentRow.id == document_id, DocumentRow.owner_id == user.user_id
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    await asyncio.to_thread(delete_document, user.user_id, document_id)
    image_keys = await asyncio.to_thread(delete_document_images, user.user_id, document_id)
    if image_keys:
        await delete_objects(image_keys)
    await delete_object(row.storage_key)
    await session.delete(row)
    await session.commit()
    return Response(status_code=204)
