"""Tenant-scoped PDF upload (async ingestion), status polling, listing, and deletion.

Supports personal library model:
- uploading a PDF creates a Book (logical) + Document (version v1)
- uploading to an existing book creates a new version
"""
from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.config import settings
from app.db.models import Book, Document as DocumentRow, LibraryItem, User as UserRow
from app.db.postgres import SessionLocal, get_session
from app.rag.ingest_queue import enqueue_ingest
from app.rag.image_vectorstore import delete_document_images
from app.rag.vectorstore import delete_document
from app.rate_limit.limiter import RateLimitExceeded, client_ip, limiter, rate_limit_http_exception
from app.schemas import DocumentOut
from app.storage import delete_object, delete_objects, save_object

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["documents"])


def validate_pdf(data: bytes) -> None:
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_bytes} byte limit",
        )
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File is not a valid PDF (missing %PDF- header)")


async def _enforce_quota(session: AsyncSession, user_id: str, incoming_bytes: int) -> None:
    await session.execute(select(UserRow.id).where(UserRow.id == user_id).with_for_update())
    sizes = (
        (
            await session.execute(select(DocumentRow.size_bytes).where(DocumentRow.owner_id == user_id))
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


async def _ensure_user(session: AsyncSession, user: ClerkIdentity) -> None:
    if await session.get(UserRow, user.user_id) is None:
        session.add(UserRow(id=user.user_id, email=user.email))
        await session.flush()


def _doc_out(row: DocumentRow, *, book: Book | None = None) -> DocumentOut:
    return DocumentOut(
        id=row.id,
        filename=row.filename,
        status=row.status,
        chunk_count=row.chunk_count,
        size_bytes=row.size_bytes,
        error=row.error,
        created_at=row.created_at,
        book_id=row.book_id,
        version_number=row.version_number or 1,
        version_label=row.version_label or f"v{row.version_number or 1}",
        is_latest=bool(row.is_latest),
        book_title=book.title if book else None,
        visibility=book.visibility if book else None,
        owner_id=row.owner_id,
    )


async def _create_version(
    *,
    session: AsyncSession,
    user: ClerkIdentity,
    file: UploadFile,
    book: Book | None,
    title: str | None,
) -> DocumentOut:
    filename = (file.filename or "document.pdf").replace("\\", "/").split("/")[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported")
    data = await file.read()
    validate_pdf(data)

    await _ensure_user(session, user)
    await _enforce_quota(session, user.user_id, len(data))

    if book is None:
        book_id = str(uuid4())
        book = Book(
            id=book_id,
            owner_id=user.user_id,
            title=(title or filename.rsplit(".", 1)[0] or filename).strip()[:512],
            visibility="private",
        )
        session.add(book)
        session.add(LibraryItem(id=str(uuid4()), user_id=user.user_id, book_id=book_id, source="owned"))
        version_number = 1
    else:
        if book.owner_id != user.user_id:
            raise HTTPException(status_code=403, detail="Only the book owner can upload new versions")
        max_v = (
            await session.execute(
                select(func.max(DocumentRow.version_number)).where(DocumentRow.book_id == book.id)
            )
        ).scalar_one()
        version_number = int(max_v or 0) + 1
        # mark previous versions not latest
        prev = (
            await session.execute(select(DocumentRow).where(DocumentRow.book_id == book.id))
        ).scalars().all()
        for p in prev:
            p.is_latest = False
        if title:
            book.title = title.strip()[:512] or book.title

    doc_id = str(uuid4())
    key = f"{user.user_id}/{doc_id}/{filename}"
    storage_key = await save_object(key, data)
    row = DocumentRow(
        id=doc_id,
        owner_id=user.user_id,
        book_id=book.id,
        version_number=version_number,
        version_label=f"v{version_number}",
        is_latest=True,
        filename=filename,
        storage_key=storage_key,
        status="processing",
        size_bytes=len(data),
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    await session.refresh(book)

    try:
        await enqueue_ingest(
            {
                "document_id": doc_id,
                "owner_id": user.user_id,
                "storage_key": storage_key,
                "filename": filename,
                "book_id": book.id,
                "book_title": book.title,
                "version_number": version_number,
                "version_label": row.version_label,
            }
        )
    except Exception as exc:
        logger.exception("Failed to enqueue ingestion job for %s; rolling back upload", doc_id)
        await delete_object(storage_key)
        async with SessionLocal() as s2:
            r = await s2.get(DocumentRow, doc_id)
            if r is not None:
                await s2.delete(r)
                await s2.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion queue unavailable; upload rejected",
        ) from exc

    return _doc_out(row, book=book)


@router.post("/documents", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    book_id: str | None = Form(default=None),
    title: str | None = Form(default=None),
    user: ClerkIdentity = Depends(get_current_user),
) -> DocumentOut:
    try:
        await limiter.enforce_request(user.user_id, client_ip(request), kind="ingest")
    except RateLimitExceeded as exc:
        raise rate_limit_http_exception(exc) from exc

    async with SessionLocal() as session:
        book = None
        if book_id:
            book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
            if book is None:
                raise HTTPException(status_code=404, detail="Book not found")
        return await _create_version(session=session, user=user, file=file, book=book, title=title)


@router.post("/books/{book_id}/versions", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_book_version(
    book_id: str,
    request: Request,
    file: UploadFile = File(...),
    user: ClerkIdentity = Depends(get_current_user),
) -> DocumentOut:
    try:
        await limiter.enforce_request(user.user_id, client_ip(request), kind="ingest")
    except RateLimitExceeded as exc:
        raise rate_limit_http_exception(exc) from exc
    async with SessionLocal() as session:
        book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
        if book is None:
            raise HTTPException(status_code=404, detail="Book not found")
        return await _create_version(session=session, user=user, file=file, book=book, title=None)


@router.get("/documents", response_model=list[DocumentOut])
async def list_documents(
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[DocumentOut]:
    rows = (
        await session.execute(
            select(DocumentRow, Book)
            .outerjoin(Book, Book.id == DocumentRow.book_id)
            .where(DocumentRow.owner_id == user.user_id)
            .order_by(DocumentRow.created_at.desc())
        )
    ).all()
    return [_doc_out(doc, book=book) for doc, book in rows]


@router.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> DocumentOut:
    row = (
        await session.execute(
            select(DocumentRow, Book)
            .outerjoin(Book, Book.id == DocumentRow.book_id)
            .where(DocumentRow.id == document_id, DocumentRow.owner_id == user.user_id)
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    doc, book = row
    return _doc_out(doc, book=book)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def remove_document(
    document_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    result = await session.execute(
        select(DocumentRow).where(DocumentRow.id == document_id, DocumentRow.owner_id == user.user_id)
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")

    book_id = row.book_id
    await asyncio.to_thread(delete_document, user.user_id, document_id)
    image_keys = await asyncio.to_thread(delete_document_images, user.user_id, document_id)
    if image_keys:
        await delete_objects(image_keys)
    await delete_object(row.storage_key)
    await session.delete(row)
    await session.flush()

    # If book has no versions left, remove the book (cascades library/grants).
    if book_id:
        remaining = (
            await session.execute(select(func.count()).select_from(DocumentRow).where(DocumentRow.book_id == book_id))
        ).scalar_one()
        if int(remaining or 0) == 0:
            book = await session.get(Book, book_id)
            if book is not None and book.owner_id == user.user_id:
                await session.delete(book)
        else:
            # ensure latest flag is consistent
            latest = (
                await session.execute(
                    select(DocumentRow)
                    .where(DocumentRow.book_id == book_id)
                    .order_by(DocumentRow.version_number.desc(), DocumentRow.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if latest is not None:
                latest.is_latest = True

    await session.commit()
    return Response(status_code=204)
