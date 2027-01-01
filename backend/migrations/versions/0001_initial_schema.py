"""Initial application schema (pgvector + core tables + image tables).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-06-13
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

EMBEDDING_DIM = 384
IMAGE_EMBEDDING_DIM = 512


def _has_index(inspector: sa.Inspector, table: str, name: str) -> bool:
    return any(ix.get("name") == name for ix in inspector.get_indexes(table))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    if "users" not in existing:
        op.create_table(
            "users",
            sa.Column("id", sa.String(length=255), nullable=False),
            sa.Column("email", sa.String(length=320), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )

    if "documents" not in existing:
        op.create_table(
            "documents",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("filename", sa.String(length=512), nullable=False),
            sa.Column("storage_key", sa.Text(), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("chunk_count", sa.Integer(), nullable=False),
            sa.Column("size_bytes", sa.Integer(), nullable=False),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
    if "documents" in set(sa.inspect(bind).get_table_names()):
        inspector = sa.inspect(bind)
        if not _has_index(inspector, "documents", op.f("ix_documents_owner_id")):
            op.create_index(op.f("ix_documents_owner_id"), "documents", ["owner_id"], unique=False)
        if not _has_index(inspector, "documents", op.f("ix_documents_status")):
            op.create_index(op.f("ix_documents_status"), "documents", ["status"], unique=False)

    if "conversations" not in existing:
        op.create_table(
            "conversations",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("title", sa.String(length=255), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "conversations" in set(inspector.get_table_names()) and not _has_index(inspector, "conversations", op.f("ix_conversations_owner_id")):
        op.create_index(op.f("ix_conversations_owner_id"), "conversations", ["owner_id"], unique=False)

    if "messages" not in existing:
        op.create_table(
            "messages",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("conversation_id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("role", sa.String(length=16), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("run_id", sa.String(length=64), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "messages" in set(inspector.get_table_names()):
        if not _has_index(inspector, "messages", op.f("ix_messages_conversation_id")):
            op.create_index(op.f("ix_messages_conversation_id"), "messages", ["conversation_id"], unique=False)
        if not _has_index(inspector, "messages", op.f("ix_messages_owner_id")):
            op.create_index(op.f("ix_messages_owner_id"), "messages", ["owner_id"], unique=False)
        if not _has_index(inspector, "messages", op.f("ix_messages_run_id")):
            op.create_index(op.f("ix_messages_run_id"), "messages", ["run_id"], unique=False)

    if "query_runs" not in existing:
        op.create_table(
            "query_runs",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("conversation_id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("question", sa.Text(), nullable=False),
            sa.Column("answer", sa.Text(), nullable=False),
            sa.Column("verdict", sa.String(length=32), nullable=False),
            sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("upper_th", sa.Float(), nullable=False),
            sa.Column("lower_th", sa.Float(), nullable=False),
            sa.Column("trace", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
            sa.Column("latency_ms", sa.Integer(), nullable=False),
            sa.Column("groq_calls", sa.Integer(), nullable=False),
            sa.Column("tokens_estimate", sa.Integer(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "query_runs" in set(inspector.get_table_names()):
        if not _has_index(inspector, "query_runs", op.f("ix_query_runs_conversation_id")):
            op.create_index(op.f("ix_query_runs_conversation_id"), "query_runs", ["conversation_id"], unique=False)
        if not _has_index(inspector, "query_runs", op.f("ix_query_runs_owner_id")):
            op.create_index(op.f("ix_query_runs_owner_id"), "query_runs", ["owner_id"], unique=False)

    if "document_chunks" not in existing:
        op.create_table(
            "document_chunks",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("document_id", sa.String(length=64), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
            sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "document_chunks" in set(inspector.get_table_names()):
        if not _has_index(inspector, "document_chunks", "ix_document_chunks_owner_doc"):
            op.create_index("ix_document_chunks_owner_doc", "document_chunks", ["owner_id", "document_id"], unique=False)
        if not _has_index(inspector, "document_chunks", "ix_document_chunks_embedding_hnsw"):
            op.create_index(
                "ix_document_chunks_embedding_hnsw",
                "document_chunks",
                ["embedding"],
                unique=False,
                postgresql_using="hnsw",
                postgresql_ops={"embedding": "vector_cosine_ops"},
            )

    if "image_assets" not in existing:
        op.create_table(
            "image_assets",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("document_id", sa.String(length=64), nullable=False),
            sa.Column("filename", sa.String(length=512), nullable=False),
            sa.Column("storage_key", sa.Text(), nullable=False),
            sa.Column("content_type", sa.String(length=64), nullable=False),
            sa.Column("page_number", sa.Integer(), nullable=False),
            sa.Column("width", sa.Integer(), nullable=False),
            sa.Column("height", sa.Integer(), nullable=False),
            sa.Column("size_bytes", sa.Integer(), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "image_assets" in set(inspector.get_table_names()):
        for name, cols in [
            (op.f("ix_image_assets_document_id"), ["document_id"]),
            (op.f("ix_image_assets_owner_id"), ["owner_id"]),
            (op.f("ix_image_assets_status"), ["status"]),
        ]:
            if not _has_index(inspector, "image_assets", name):
                op.create_index(name, "image_assets", cols, unique=False)

    if "image_embeddings" not in existing:
        op.create_table(
            "image_embeddings",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("owner_id", sa.String(length=255), nullable=False),
            sa.Column("document_id", sa.String(length=64), nullable=False),
            sa.Column("image_id", sa.String(length=64), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
            sa.Column("embedding", Vector(IMAGE_EMBEDDING_DIM), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
    inspector = sa.inspect(bind)
    if "image_embeddings" in set(inspector.get_table_names()):
        if not _has_index(inspector, "image_embeddings", "ix_image_embeddings_owner_doc"):
            op.create_index("ix_image_embeddings_owner_doc", "image_embeddings", ["owner_id", "document_id"], unique=False)
        if not _has_index(inspector, "image_embeddings", op.f("ix_image_embeddings_image_id")):
            op.create_index(op.f("ix_image_embeddings_image_id"), "image_embeddings", ["image_id"], unique=False)
        if not _has_index(inspector, "image_embeddings", "ix_image_embeddings_embedding_hnsw"):
            op.create_index(
                "ix_image_embeddings_embedding_hnsw",
                "image_embeddings",
                ["embedding"],
                unique=False,
                postgresql_using="hnsw",
                postgresql_ops={"embedding": "vector_cosine_ops"},
            )


def downgrade() -> None:
    # Downgrade intentionally omitted for safety in production.
    # Use a forward migration to roll back schema changes.
    pass
