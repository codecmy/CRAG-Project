"""Tenant-scoped PDF upload, listing, and deletion."""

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
from app.rag.ingestion import ingest_pdf
from app.rag.vectorstore import delete_document
from app.rate_limit.limiter import RateLimitExceeded, client_ip, limiter, rate_limit_http_exception
from app.schemas import DocumentOut
from app.storage import delete_object, local_path, save_object

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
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
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_bytes} byte limit",
        )

    doc_id = str(uuid4())
    key = f"{user.user_id}/{doc_id}/{filename}"
    storage_key = await save_object(key, data)

    async with SessionLocal() as session:
        existing = await session.get(UserRow, user.user_id)
        if existing is None:
            session.add(UserRow(id=user.user_id, email=user.email))
            await session.commit()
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

    try:
        path = await asyncio.to_thread(local_path, storage_key)
        chunk_count = await asyncio.to_thread(
            ingest_pdf, user.user_id, doc_id, path, filename
        )
    except Exception as exc:
        logger.exception("PDF ingestion failed for %s", filename)
        async with SessionLocal() as session:
            row = await session.get(DocumentRow, doc_id)
            if row is not None:
                row.status = "failed"
                row.error = str(exc)[:1000]
                await session.commit()
        await delete_object(storage_key)
        raise HTTPException(status_code=422, detail=f"Could not ingest PDF: {exc}") from exc

    async with SessionLocal() as session:
        row = await session.get(DocumentRow, doc_id)
        if row is not None:
            row.status = "indexed"
            row.chunk_count = chunk_count
            await session.commit()
            await session.refresh(row)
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
    await delete_object(row.storage_key)
    await session.delete(row)
    await session.commit()
    return Response(status_code=204)
