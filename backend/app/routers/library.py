"""Personal library, grand library discovery, and owner-managed sharing."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.clerk import ClerkIdentity, get_current_user
from app.db.models import (
    Book,
    BookAccessGrant,
    Document as DocumentRow,
    LibraryItem,
    User as UserRow,
)


async def _ensure_user(session: AsyncSession, user_id: str, email: str | None) -> None:
    row = await session.get(UserRow, user_id)
    if row is None:
        session.add(UserRow(id=user_id, email=email))
        await session.flush()
    elif email and row.email != email:
        row.email = email
from app.db.postgres import get_session
from app.schemas import (
    AccessGrantOut,
    BookOut,
    BookVersionOut,
    BookVisibilityRequest,
    GrantAccessRequest,
    LibraryAddRequest,
    LibraryItemOut,
)

router = APIRouter(prefix="/api/v1", tags=["library"])


def _version_out(row: DocumentRow) -> BookVersionOut:
    return BookVersionOut(
        id=row.id,
        filename=row.filename,
        status=row.status,
        chunk_count=row.chunk_count,
        size_bytes=row.size_bytes,
        error=row.error,
        created_at=row.created_at,
        version_number=row.version_number or 1,
        version_label=row.version_label or f"v{row.version_number or 1}",
        is_latest=bool(row.is_latest),
    )


async def _load_versions(session: AsyncSession, book_ids: list[str]) -> dict[str, list[BookVersionOut]]:
    if not book_ids:
        return {}
    rows = (
        await session.execute(
            select(DocumentRow)
            .where(DocumentRow.book_id.in_(book_ids))
            .order_by(DocumentRow.book_id.asc(), DocumentRow.version_number.desc(), DocumentRow.created_at.desc())
        )
    ).scalars().all()
    out: dict[str, list[BookVersionOut]] = {}
    for r in rows:
        if not r.book_id:
            continue
        out.setdefault(r.book_id, []).append(_version_out(r))
    return out


async def _book_out(
    session: AsyncSession,
    *,
    book: Book,
    user_id: str,
    in_library: bool,
    library_source: str | None,
    owner_email: str | None = None,
    versions: list[BookVersionOut] | None = None,
) -> BookOut:
    return BookOut(
        id=book.id,
        owner_id=book.owner_id,
        owner_email=owner_email,
        title=book.title,
        description=book.description,
        visibility=book.visibility,
        is_owner=book.owner_id == user_id,
        in_library=in_library,
        library_source=library_source,
        can_manage=book.owner_id == user_id,
        created_at=book.created_at,
        updated_at=book.updated_at,
        versions=versions or [],
    )


@router.get("/library", response_model=list[LibraryItemOut])
async def list_my_library(
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[LibraryItemOut]:
    stmt = (
        select(LibraryItem, Book, UserRow.email)
        .join(Book, Book.id == LibraryItem.book_id)
        .outerjoin(UserRow, UserRow.id == Book.owner_id)
        .where(LibraryItem.user_id == user.user_id)
        .order_by(Book.updated_at.desc(), LibraryItem.created_at.desc())
    )
    rows = (await session.execute(stmt)).all()
    book_ids = [book.id for _, book, _ in rows]
    versions_map = await _load_versions(session, book_ids)

    # Remove stale inaccessible private shared items (owner revoked or made private after share edge case)
    accessible_book_ids = await _accessible_book_ids_for_user(session, user.user_id)
    out: list[LibraryItemOut] = []
    for item, book, owner_email in rows:
        if book.id not in accessible_book_ids and book.owner_id != user.user_id:
            # keep row but mark by skipping? better hide inaccessible revoked private entries
            continue
        out.append(
            LibraryItemOut(
                id=item.id,
                source=item.source,
                created_at=item.created_at,
                book=await _book_out(
                    session,
                    book=book,
                    user_id=user.user_id,
                    in_library=True,
                    library_source=item.source,
                    owner_email=owner_email,
                    versions=versions_map.get(book.id, []),
                ),
            )
        )
    return out


async def _accessible_book_ids_for_user(session: AsyncSession, user_id: str) -> set[str]:
    # owner, public, or explicitly granted
    stmt = (
        select(Book.id)
        .where(
            or_(
                Book.owner_id == user_id,
                Book.visibility == "public",
                Book.id.in_(select(BookAccessGrant.book_id).where(BookAccessGrant.grantee_user_id == user_id)),
            )
        )
    )
    return set((await session.execute(stmt)).scalars().all())


@router.get("/library/discover", response_model=list[BookOut])
async def discover_grand_library(
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=30, ge=1, le=100),
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[BookOut]:
    # Grand library: ONLY public books. Private books are hidden from everyone except owner.
    q_clean = q.strip()
    stmt = (
        select(Book, UserRow.email, LibraryItem.source)
        .outerjoin(UserRow, UserRow.id == Book.owner_id)
        .outerjoin(
            LibraryItem,
            and_(LibraryItem.book_id == Book.id, LibraryItem.user_id == user.user_id),
        )
        .where(Book.visibility == "public")
        .order_by(Book.updated_at.desc())
        .limit(limit)
    )
    if q_clean:
        like = f"%{q_clean.lower()}%"
        stmt = stmt.where(
            or_(
                func.lower(Book.title).like(like),
                func.lower(func.coalesce(Book.description, "")).like(like),
                func.lower(func.coalesce(UserRow.email, "")).like(like),
            )
        )
    rows = (await session.execute(stmt)).all()
    book_ids = [book.id for book, _, _ in rows]
    versions_map = await _load_versions(session, book_ids)
    return [
        await _book_out(
            session,
            book=book,
            user_id=user.user_id,
            in_library=lib_source is not None,
            library_source=lib_source,
            owner_email=owner_email,
            versions=versions_map.get(book.id, []),
        )
        for book, owner_email, lib_source in rows
    ]


@router.post("/library/add", response_model=LibraryItemOut)
async def add_public_book_to_library(
    payload: LibraryAddRequest,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> LibraryItemOut:
    await _ensure_user(session, user.user_id, user.email)
    book = (
        await session.execute(select(Book).where(Book.id == payload.book_id))
    ).scalar_one_or_none()
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found")
    if book.visibility != "public" and book.owner_id != user.user_id:
        # private books cannot be discovered/added by non-owners
        raise HTTPException(status_code=403, detail="This book is private")

    existing = (
        await session.execute(
            select(LibraryItem).where(LibraryItem.user_id == user.user_id, LibraryItem.book_id == book.id)
        )
    ).scalar_one_or_none()
    if existing is None:
        existing = LibraryItem(
            id=str(uuid4()),
            user_id=user.user_id,
            book_id=book.id,
            source="owned" if book.owner_id == user.user_id else "public",
        )
        session.add(existing)
        await session.commit()
        await session.refresh(existing)

    owner_email = (
        await session.execute(select(UserRow.email).where(UserRow.id == book.owner_id))
    ).scalar_one_or_none()
    versions_map = await _load_versions(session, [book.id])
    return LibraryItemOut(
        id=existing.id,
        source=existing.source,
        created_at=existing.created_at,
        book=await _book_out(
            session,
            book=book,
            user_id=user.user_id,
            in_library=True,
            library_source=existing.source,
            owner_email=owner_email,
            versions=versions_map.get(book.id, []),
        ),
    )


@router.patch("/books/{book_id}/visibility", response_model=BookOut)
async def update_book_visibility(
    book_id: str,
    payload: BookVisibilityRequest,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> BookOut:
    book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
    if book is None or book.owner_id != user.user_id:
        raise HTTPException(status_code=404, detail="Book not found")
    book.visibility = payload.visibility
    await session.commit()
    await session.refresh(book)
    owner_email = (
        await session.execute(select(UserRow.email).where(UserRow.id == book.owner_id))
    ).scalar_one_or_none()
    versions_map = await _load_versions(session, [book.id])
    return await _book_out(
        session,
        book=book,
        user_id=user.user_id,
        in_library=True,
        library_source="owned",
        owner_email=owner_email,
        versions=versions_map.get(book.id, []),
    )


@router.get("/books/{book_id}/grants", response_model=list[AccessGrantOut])
async def list_book_grants(
    book_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[AccessGrantOut]:
    book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
    if book is None or book.owner_id != user.user_id:
        raise HTTPException(status_code=404, detail="Book not found")
    rows = (
        await session.execute(
            select(BookAccessGrant, UserRow.email)
            .outerjoin(UserRow, UserRow.id == BookAccessGrant.grantee_user_id)
            .where(BookAccessGrant.book_id == book_id)
            .order_by(BookAccessGrant.created_at.desc())
        )
    ).all()
    return [
        AccessGrantOut(
            id=g.id,
            book_id=g.book_id,
            book_title=book.title,
            owner_id=g.owner_id,
            grantee_user_id=g.grantee_user_id,
            grantee_email=email,
            created_at=g.created_at,
        )
        for g, email in rows
    ]


@router.post("/books/{book_id}/grants", response_model=AccessGrantOut)
async def grant_book_access(
    book_id: str,
    payload: GrantAccessRequest,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> AccessGrantOut:
    book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
    if book is None or book.owner_id != user.user_id:
        raise HTTPException(status_code=404, detail="Book not found")

    grantee_id = payload.grantee_user_id.strip()
    # Allow passing email; resolve to user id if found.
    grantee = (await session.execute(select(UserRow).where(UserRow.id == grantee_id))).scalar_one_or_none()
    if grantee is None:
        grantee = (
            await session.execute(select(UserRow).where(func.lower(UserRow.email) == grantee_id.lower()))
        ).scalar_one_or_none()
    if grantee is None:
        raise HTTPException(status_code=404, detail="User not found. Ask them to sign in once, then share by their user ID or email.")
    if grantee.id == user.user_id:
        raise HTTPException(status_code=400, detail="You already own this book")

    existing = (
        await session.execute(
            select(BookAccessGrant).where(
                BookAccessGrant.book_id == book_id,
                BookAccessGrant.grantee_user_id == grantee.id,
            )
        )
    ).scalar_one_or_none()
    if existing is None:
        existing = BookAccessGrant(
            id=str(uuid4()),
            book_id=book_id,
            owner_id=user.user_id,
            grantee_user_id=grantee.id,
        )
        session.add(existing)
        # Add to grantee's personal library.
        lib = (
            await session.execute(
                select(LibraryItem).where(LibraryItem.user_id == grantee.id, LibraryItem.book_id == book_id)
            )
        ).scalar_one_or_none()
        if lib is None:
            session.add(LibraryItem(id=str(uuid4()), user_id=grantee.id, book_id=book_id, source="shared"))
        await session.commit()
        await session.refresh(existing)
    else:
        # ensure library item exists
        lib = (
            await session.execute(
                select(LibraryItem).where(LibraryItem.user_id == grantee.id, LibraryItem.book_id == book_id)
            )
        ).scalar_one_or_none()
        if lib is None:
            session.add(LibraryItem(id=str(uuid4()), user_id=grantee.id, book_id=book_id, source="shared"))
            await session.commit()

    return AccessGrantOut(
        id=existing.id,
        book_id=book_id,
        book_title=book.title,
        owner_id=user.user_id,
        grantee_user_id=grantee.id,
        grantee_email=grantee.email,
        created_at=existing.created_at,
    )


@router.delete("/books/{book_id}/grants/{grantee_user_id}", status_code=204)
async def revoke_book_access(
    book_id: str,
    grantee_user_id: str,
    user: ClerkIdentity = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    book = (await session.execute(select(Book).where(Book.id == book_id))).scalar_one_or_none()
    if book is None or book.owner_id != user.user_id:
        raise HTTPException(status_code=404, detail="Book not found")
    grant = (
        await session.execute(
            select(BookAccessGrant).where(
                BookAccessGrant.book_id == book_id,
                BookAccessGrant.grantee_user_id == grantee_user_id,
            )
        )
    ).scalar_one_or_none()
    if grant is not None:
        await session.delete(grant)
    # remove shared library item (but don't touch if somehow owned)
    lib = (
        await session.execute(
            select(LibraryItem).where(LibraryItem.user_id == grantee_user_id, LibraryItem.book_id == book_id)
        )
    ).scalar_one_or_none()
    if lib is not None and lib.source == "shared":
        await session.delete(lib)
    await session.commit()
    return None
