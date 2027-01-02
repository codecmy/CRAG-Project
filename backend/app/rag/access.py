"""Access control helpers for books, document versions, and retrieval scope."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Book, BookAccessGrant, Document as DocumentRow, LibraryItem


async def get_accessible_document_ids(
    session: AsyncSession,
    user_id: str,
    *,
    selected_document_ids: list[str] | None = None,
) -> list[str]:
    """Return indexed document (version) IDs the user may query.

    Access is granted when the user owns the book, has an explicit share grant,
    or the book is public. Only indexed versions are returned.
    If selected_document_ids is provided (even empty), it acts as an allowlist.
    """
    stmt = (
        select(DocumentRow.id)
        .join(Book, Book.id == DocumentRow.book_id)
        .where(DocumentRow.status == "indexed")
        .where(
            or_(
                Book.owner_id == user_id,
                Book.visibility == "public",
                Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
            )
        )
        .order_by(DocumentRow.created_at.desc())
    )

    # When caller explicitly provided a selection list, enforce it (empty => none).
    if selected_document_ids is not None:
        cleaned = [str(x) for x in selected_document_ids if str(x).strip()]
        if not cleaned:
            return []
        stmt = stmt.where(DocumentRow.id.in_(cleaned))

    rows = (await session.execute(stmt)).scalars().all()
    # preserve order, unique
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


async def get_accessible_document_ids_for_books(
    session: AsyncSession,
    user_id: str,
    *,
    book_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
) -> list[str]:
    """Resolve accessible indexed versions from either book IDs or version IDs.

    - If document_ids provided: only those (that are accessible/indexed).
    - Else if book_ids provided: latest indexed version per accessible book (or all indexed versions of those books).
    - Else: all indexed versions from user's personal library (owned/shared/public-added books) that are accessible.
    """
    if document_ids:
        return await get_accessible_document_ids(session, user_id, selected_document_ids=document_ids)

    if book_ids:
        cleaned_books = [str(b).strip() for b in book_ids if str(b).strip()]
        if not cleaned_books:
            return []
        stmt = (
            select(DocumentRow.id)
            .join(Book, Book.id == DocumentRow.book_id)
            .where(DocumentRow.status == "indexed")
            .where(Book.id.in_(cleaned_books))
            .where(
                or_(
                    Book.owner_id == user_id,
                    Book.visibility == "public",
                    Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
                )
            )
            .order_by(DocumentRow.is_latest.desc(), DocumentRow.version_number.desc(), DocumentRow.created_at.desc())
        )
        rows = (await session.execute(stmt)).scalars().all()
        # keep one latest indexed version per book when selecting by book
        # (we don't have book_id in row here; do a second query)
        stmt2 = (
            select(DocumentRow.id, DocumentRow.book_id)
            .join(Book, Book.id == DocumentRow.book_id)
            .where(DocumentRow.status == "indexed")
            .where(Book.id.in_(cleaned_books))
            .where(
                or_(
                    Book.owner_id == user_id,
                    Book.visibility == "public",
                    Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
                )
            )
            .order_by(DocumentRow.is_latest.desc(), DocumentRow.version_number.desc(), DocumentRow.created_at.desc())
        )
        rows2 = (await session.execute(stmt2)).all()
        seen_books: set[str] = set()
        out: list[str] = []
        for doc_id, book_id in rows2:
            if not book_id or book_id in seen_books:
                continue
            seen_books.add(book_id)
            out.append(doc_id)
        return out

    # Default: all indexed versions from books in the user's personal library that are still accessible.
    stmt = (
        select(DocumentRow.id)
        .join(Book, Book.id == DocumentRow.book_id)
        .join(LibraryItem, LibraryItem.book_id == Book.id)
        .where(LibraryItem.user_id == user_id)
        .where(DocumentRow.status == "indexed")
        .where(
            or_(
                Book.owner_id == user_id,
                Book.visibility == "public",
                Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
            )
        )
        .order_by(Book.updated_at.desc(), DocumentRow.is_latest.desc(), DocumentRow.version_number.desc())
    )
    rows = (await session.execute(stmt)).scalars().all()
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


async def can_access_book(session: AsyncSession, user_id: str, book_id: str) -> bool:
    stmt = (
        select(Book.id)
        .where(Book.id == book_id)
        .where(
            or_(
                Book.owner_id == user_id,
                Book.visibility == "public",
                Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
            )
        )
    )
    return (await session.execute(stmt)).scalar_one_or_none() is not None


async def can_access_document(session: AsyncSession, user_id: str, document_id: str) -> bool:
    stmt = (
        select(DocumentRow.id)
        .join(Book, Book.id == DocumentRow.book_id)
        .where(DocumentRow.id == document_id)
        .where(
            or_(
                Book.owner_id == user_id,
                Book.visibility == "public",
                Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
            )
        )
    )
    return (await session.execute(stmt)).scalar_one_or_none() is not None
