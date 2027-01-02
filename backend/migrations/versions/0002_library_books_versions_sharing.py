"""Add books, versioned documents, personal library, and sharing grants.

Revision ID: 0002_library_sharing
Revises: 0001_initial_schema
Create Date: 2027-01-02
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_library_sharing"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def _has_table(inspector: sa.Inspector, name: str) -> bool:
    return name in set(inspector.get_table_names())


def _has_column(inspector: sa.Inspector, table: str, column: str) -> bool:
    return any(c.get("name") == column for c in inspector.get_columns(table))


def _has_index(inspector: sa.Inspector, table: str, name: str) -> bool:
    return any(ix.get("name") == name for ix in inspector.get_indexes(table))


def _has_fk(inspector: sa.Inspector, table: str, name: str) -> bool:
    return any(fk.get("name") == name for fk in inspector.get_foreign_keys(table))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not _has_table(inspector, "books"):
        op.create_table(
            "books",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("title", sa.String(length=512), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("visibility", sa.String(length=16), nullable=False, server_default="private"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )

    inspector = sa.inspect(bind)
    if _has_table(inspector, "books"):
        if not _has_index(inspector, "books", op.f("ix_books_owner_id")):
            op.create_index(op.f("ix_books_owner_id"), "books", ["owner_id"], unique=False)
        if not _has_index(inspector, "books", op.f("ix_books_visibility")):
            op.create_index(op.f("ix_books_visibility"), "books", ["visibility"], unique=False)
        if not _has_index(inspector, "books", "ix_books_owner_title"):
            op.create_index("ix_books_owner_title", "books", ["owner_id", "title"], unique=False)

    # Extend documents into version rows.
    inspector = sa.inspect(bind)
    if _has_table(inspector, "documents"):
        if not _has_column(inspector, "documents", "book_id"):
            op.add_column("documents", sa.Column("book_id", sa.String(length=64), nullable=True))
        if not _has_column(inspector, "documents", "version_number"):
            op.add_column("documents", sa.Column("version_number", sa.Integer(), nullable=False, server_default="1"))
        if not _has_column(inspector, "documents", "version_label"):
            op.add_column("documents", sa.Column("version_label", sa.String(length=64), nullable=True))
        if not _has_column(inspector, "documents", "is_latest"):
            op.add_column("documents", sa.Column("is_latest", sa.Boolean(), nullable=False, server_default=sa.true()))

    inspector = sa.inspect(bind)
    if _has_table(inspector, "documents"):
        if not _has_index(inspector, "documents", op.f("ix_documents_book_id")):
            op.create_index(op.f("ix_documents_book_id"), "documents", ["book_id"], unique=False)
        if not _has_index(inspector, "documents", "ix_documents_book_version"):
            op.create_index("ix_documents_book_version", "documents", ["book_id", "version_number"], unique=False)
        if not _has_fk(inspector, "documents", "fk_documents_book_id_books"):
            op.create_foreign_key(
                "fk_documents_book_id_books",
                "documents",
                "books",
                ["book_id"],
                ["id"],
                ondelete="CASCADE",
            )

    # Personal library membership.
    inspector = sa.inspect(bind)
    if not _has_table(inspector, "library_items"):
        op.create_table(
            "library_items",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("user_id", sa.String(length=255), nullable=False),
            sa.Column("book_id", sa.String(length=64), nullable=False),
            sa.Column("source", sa.String(length=16), nullable=False, server_default="owned"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["book_id"], ["books.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("user_id", "book_id", name="uq_library_items_user_book"),
        )
    inspector = sa.inspect(bind)
    if _has_table(inspector, "library_items"):
        if not _has_index(inspector, "library_items", op.f("ix_library_items_user_id")):
            op.create_index(op.f("ix_library_items_user_id"), "library_items", ["user_id"], unique=False)
        if not _has_index(inspector, "library_items", op.f("ix_library_items_book_id")):
            op.create_index(op.f("ix_library_items_book_id"), "library_items", ["book_id"], unique=False)

    # Owner-initiated sharing grants (grant exists = access; delete = revoked).
    inspector = sa.inspect(bind)
    if not _has_table(inspector, "book_access_grants"):
        op.create_table(
            "book_access_grants",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("book_id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("grantee_user_id", sa.String(length=255), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["book_id"], ["books.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["grantee_user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("book_id", "grantee_user_id", name="uq_book_access_grants_book_grantee"),
        )
    inspector = sa.inspect(bind)
    if _has_table(inspector, "book_access_grants"):
        if not _has_index(inspector, "book_access_grants", op.f("ix_book_access_grants_book_id")):
            op.create_index(op.f("ix_book_access_grants_book_id"), "book_access_grants", ["book_id"], unique=False)
        if not _has_index(inspector, "book_access_grants", op.f("ix_book_access_grants_owner_id")):
            op.create_index(op.f("ix_book_access_grants_owner_id"), "book_access_grants", ["owner_id"], unique=False)
        if not _has_index(inspector, "book_access_grants", op.f("ix_book_access_grants_grantee_user_id")):
            op.create_index(op.f("ix_book_access_grants_grantee_user_id"), "book_access_grants", ["grantee_user_id"], unique=False)

    # Backfill: each existing document becomes a private book + v1 + owned library item.
    op.execute(
        sa.text(
            """
            INSERT INTO books (id, owner_id, title, description, visibility, created_at, updated_at)
            SELECT d.id, d.owner_id, d.filename, NULL, 'private', d.created_at, d.created_at
            FROM documents d
            WHERE d.book_id IS NULL
              AND NOT EXISTS (SELECT 1 FROM books b WHERE b.id = d.id)
            """
        )
    )
    op.execute(
        sa.text(
            """
            UPDATE documents
            SET book_id = id,
                version_number = COALESCE(version_number, 1),
                is_latest = COALESCE(is_latest, TRUE),
                version_label = COALESCE(version_label, 'v1')
            WHERE book_id IS NULL
            """
        )
    )
    op.execute(
        sa.text(
            """
            INSERT INTO library_items (id, user_id, book_id, source, created_at)
            SELECT d.id, d.owner_id, d.book_id, 'owned', d.created_at
            FROM documents d
            WHERE d.book_id IS NOT NULL
              AND NOT EXISTS (
                SELECT 1 FROM library_items li WHERE li.user_id = d.owner_id AND li.book_id = d.book_id
              )
            """
        )
    )


def downgrade() -> None:
    # Forward-only safety: no destructive downgrade.
    pass
