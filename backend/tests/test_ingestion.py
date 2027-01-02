"""Async PDF ingestion: validation, limits, storage safety, queue, and worker."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document

from app.config import settings
from app.rag import ingest_queue, ingestion
from app.rag.vectorstore import add_documents, get_retriever, owner_filter
from app.routers.documents import validate_pdf
from app.storage import TEMP_UPLOAD_DIR, cleanup_local_path, local_path
from app import worker


# --------------------------- upload validation ---------------------------


def test_validate_pdf_accepts_header_and_rejects_invalid():
    validate_pdf(b"%PDF-1.7\nhello")
    validate_pdf(b"\n\n  %PDF-1.4\n")
    with pytest.raises(HTTPException) as empty:
        validate_pdf(b"")
    assert empty.value.status_code == 400
    with pytest.raises(HTTPException) as fake:
        validate_pdf(b"not a pdf at all")
    assert fake.value.status_code == 400
    with pytest.raises(HTTPException) as big:
        validate_pdf(b"%PDF-" + b"x" * settings.max_upload_bytes)
    assert big.value.status_code == 413


# --------------------------- ingestion limits ---------------------------


def _fake_pdf(monkeypatch, pages: int, chunks: list[str]):
    docs = [Document(page_content=f"page {i}", metadata={"page": i}) for i in range(pages)]
    monkeypatch.setattr(ingestion, "PyPDFLoader", lambda path: MagicMock(load=lambda: docs))
    splitter = MagicMock()
    splitter.split_documents.return_value = [
        Document(page_content=text, metadata={"page": 0}) for text in chunks
    ]
    monkeypatch.setattr(ingestion, "RecursiveCharacterTextSplitter", lambda **kw: splitter)


def test_ingest_pdf_caps_pages_and_chunks_and_stamps_ownership(monkeypatch):
    captured = []
    monkeypatch.setattr(
        ingestion,
        "add_documents",
        lambda owner, doc_id, filename, chunks, **kw: captured.append(
            (owner, doc_id, filename, len(chunks), kw.get("book_id"), kw.get("version_label"))
        ),
    )

    _fake_pdf(monkeypatch, pages=3, chunks=["hello world", "second chunk"])
    assert ingestion.ingest_pdf("user-a", "doc-1", "/tmp/a.pdf", "a.pdf") == 2
    assert captured == [("user-a", "doc-1", "a.pdf", 2, None, None)]

    _fake_pdf(monkeypatch, pages=settings.max_pdf_pages + 1, chunks=["x"])
    with pytest.raises(ingestion.IngestionError, match="page limit"):
        ingestion.ingest_pdf("user-a", "doc-2", "/tmp/b.pdf", "b.pdf")

    _fake_pdf(monkeypatch, pages=1, chunks=["x"] * (settings.max_chunks_per_document + 1))
    with pytest.raises(ingestion.IngestionError, match="chunk limit"):
        ingestion.ingest_pdf("user-a", "doc-3", "/tmp/c.pdf", "c.pdf")

    _fake_pdf(monkeypatch, pages=1, chunks=[])
    with pytest.raises(ingestion.IngestionError, match="no extractable text"):
        ingestion.ingest_pdf("user-a", "doc-4", "/tmp/d.pdf", "d.pdf")


# --------------------------- tenant guards ---------------------------


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_owner_is_rejected_everywhere(bad):
    with pytest.raises(ValueError):
        owner_filter(bad)
    with pytest.raises(ValueError):
        get_retriever(bad)
    with pytest.raises(ValueError):
        add_documents(bad, "doc-1", "a.pdf", [Document(page_content="hi")])


def test_add_documents_clears_previous_points_before_upsert(monkeypatch):
    deleted = []
    stored = []
    session = MagicMock()
    session.add_all.side_effect = lambda rows: stored.append(rows)
    session_cm = MagicMock()
    session_cm.__enter__.return_value = session
    monkeypatch.setattr(
        "app.rag.vectorstore.delete_document",
        lambda owner, doc_id: deleted.append((owner, doc_id)),
    )
    monkeypatch.setattr(
        "app.rag.vectorstore.get_embeddings",
        lambda: MagicMock(embed_documents=lambda texts: [[0.1] * settings.embedding_dimension for _ in texts]),
    )
    monkeypatch.setattr("app.rag.vectorstore._sync_session", lambda: session_cm)
    chunks = [Document(page_content="hello", metadata={"page": 1})]
    add_documents("user-b", "doc-9", "book.pdf", chunks)
    assert deleted == [("user-b", "doc-9")]
    assert stored[0][0].metadata_ == {
        "page": 1,
        "owner_id": "user-b",
        "document_id": "doc-9",
        "source": "book.pdf",
        "chunk_index": 0,
    }
    assert len(stored[0][0].embedding) == settings.embedding_dimension
    assert session.commit.called


# --------------------------- S3 temp files ---------------------------


def test_s3_download_uses_unique_temp_file_and_cleans_up(monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "s3")
    monkeypatch.setattr(settings, "s3_bucket", "crag-uploads")

    def _download(bucket, key, target):
        assert bucket == "crag-uploads"
        assert key in {"user-a/doc-1/notes.pdf", "user-b/doc-2/notes.pdf"}
        with open(target, "wb") as fh:
            fh.write(b"%PDF-1.4")

    monkeypatch.setattr("boto3.client", lambda *a, **kw: MagicMock(download_file=_download))
    p1 = local_path("user-a/doc-1/notes.pdf")
    p2 = local_path("user-b/doc-2/notes.pdf")
    assert p1 != p2
    assert p1.startswith(str(TEMP_UPLOAD_DIR))
    assert open(p1, "rb").read() == b"%PDF-1.4"
    cleanup_local_path(p1)
    cleanup_local_path(p2)
    assert not TEMP_UPLOAD_DIR.joinpath(p1.split("/")[-1]).exists()
    assert not TEMP_UPLOAD_DIR.joinpath(p2.split("/")[-1]).exists()

    # Persistent local upload paths must never be deleted by cleanup_local_path.
    monkeypatch.setattr(settings, "storage_backend", "local")
    cleanup_local_path("/data/uploads/notes.pdf")


# --------------------------- Redis queue ---------------------------


@pytest.mark.asyncio
async def test_ingest_queue_enqueue_dequeue_and_locks(monkeypatch):
    fake = MagicMock()
    fake.rpush = AsyncMock()
    fake.blpop = AsyncMock(
        return_value=(settings.ingest_queue_name, json.dumps({"document_id": "d1"}))
    )
    fake.set = AsyncMock(return_value=True)
    fake.delete = AsyncMock()
    fake.llen = AsyncMock(return_value=2)
    monkeypatch.setattr(ingest_queue, "_redis", lambda: fake)

    await ingest_queue.enqueue_ingest({"document_id": "d1"})
    assert fake.rpush.call_args.args[0] == settings.ingest_queue_name
    assert await ingest_queue.dequeue_ingest() == {"document_id": "d1"}
    assert await ingest_queue.acquire_job_lock("d1") is True
    await ingest_queue.release_job_lock("d1")
    assert fake.delete.call_args.args[0] == "crag:ingest:lock:d1"
    assert await ingest_queue.queue_depth() == 2


# --------------------------- worker ---------------------------


def _fake_session(row):
    session = MagicMock()
    session.get = AsyncMock(return_value=row)
    session.commit = AsyncMock()

    @asynccontextmanager
    async def _ctx():
        yield session

    return _ctx, session


@pytest.mark.asyncio
async def test_worker_process_job_success_and_failure(monkeypatch):
    row = MagicMock(status="processing", owner_id="user-a")
    ctx, session = _fake_session(row)
    monkeypatch.setattr(worker, "SessionLocal", ctx)
    monkeypatch.setattr(worker, "acquire_job_lock", AsyncMock(return_value=True))
    release = AsyncMock()
    monkeypatch.setattr(worker, "release_job_lock", release)
    monkeypatch.setattr(worker, "local_path", lambda key: "/tmp/crag-uploads/job.pdf")
    monkeypatch.setattr(worker, "cleanup_local_path", lambda path: None)
    monkeypatch.setattr(worker, "ingest_pdf", lambda *a, **k: 7)
    monkeypatch.setattr(worker, "ingest_pdf_images", lambda *a, **k: 0)
    removed_chunks = []
    deleted_objects = []
    monkeypatch.setattr(
        worker, "delete_document", lambda owner, doc_id: removed_chunks.append((owner, doc_id))
    )
    monkeypatch.setattr(
        worker, "delete_object", AsyncMock(side_effect=lambda k: deleted_objects.append(k))
    )

    job = {
        "document_id": "doc-1",
        "owner_id": "user-a",
        "storage_key": "user-a/doc-1/notes.pdf",
        "filename": "notes.pdf",
    }
    await worker.process_job(job)
    assert row.status == "indexed"
    assert row.chunk_count == 7
    assert session.commit.await_count == 1
    release.assert_awaited_once_with("doc-1")
    assert removed_chunks == []

    def _boom(*a, **k):
        raise RuntimeError("corrupt pdf")

    monkeypatch.setattr(worker, "ingest_pdf", _boom)
    row.status = "processing"
    await worker.process_job(job)
    assert row.status == "failed"
    assert "corrupt pdf" in row.error
    assert removed_chunks == [("user-a", "doc-1")]
    assert deleted_objects == ["user-a/doc-1/notes.pdf"]
