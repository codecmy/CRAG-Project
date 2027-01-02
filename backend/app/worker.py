"""Background PDF ingestion worker: `python -m app.worker`.

Consumes document IDs from the Redis queue so `POST /api/v1/documents` returns 202
immediately instead of holding an HTTP connection open for many minutes of CPU embedding.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from app.config import settings
from app.db.models import Document as DocumentRow
from app.db.postgres import SessionLocal, init_db
from app.rag.ingest_queue import (
    acquire_job_lock,
    close,
    dequeue_ingest,
    enqueue_ingest,
    release_job_lock,
)
from app.rag.image_ingestion import ingest_pdf_images
from app.rag.image_vectorstore import delete_document_images
from app.rag.ingestion import ingest_pdf
from app.rag.vectorstore import delete_document
from app.storage import cleanup_local_path, delete_object, delete_objects, local_path

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("crag.worker")
_stop = asyncio.Event()


def _job_for(row: DocumentRow) -> dict[str, Any]:
    return {
        "document_id": row.id,
        "owner_id": row.owner_id,
        "storage_key": row.storage_key,
        "filename": row.filename,
    }


async def recover_stale_jobs() -> int:
    """Re-enqueue rows stuck in `processing` after a worker crash/restart."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=settings.ingest_stale_after_minutes)
    async with SessionLocal() as session:
        rows = (
            (
                await session.execute(
                    select(DocumentRow).where(
                        DocumentRow.status == "processing",
                        DocumentRow.created_at < cutoff,
                    )
                )
            )
            .scalars()
            .all()
        )
    for row in rows:
        await release_job_lock(row.id)
        await enqueue_ingest(_job_for(row))
    if rows:
        logger.warning("Re-enqueued %d stale ingestion jobs", len(rows))
    return len(rows)


async def process_job(job: dict[str, Any]) -> None:
    doc_id = str(job.get("document_id") or "")
    owner_id = str(job.get("owner_id") or "")
    storage_key = str(job.get("storage_key") or "")
    filename = str(job.get("filename") or "document.pdf")
    if not (doc_id and owner_id and storage_key):
        logger.error("Discarding incomplete ingestion job: %s", job)
        return
    if not await acquire_job_lock(doc_id):
        logger.info("Skipping document %s: another worker holds the lock", doc_id)
        return

    path: str | None = None
    try:
        async with SessionLocal() as session:
            row = await session.get(DocumentRow, doc_id)
            if row is None or row.status != "processing" or row.owner_id != owner_id:
                logger.info("Skipping document %s: missing or no longer processing", doc_id)
                return

        path = await asyncio.to_thread(local_path, storage_key)

        # 1) Text chunks -> pgvector (existing CRAG path)
        chunk_count = await asyncio.to_thread(
            ingest_pdf,
            owner_id,
            doc_id,
            path,
            filename,
            book_id=str(job.get("book_id") or "") or None,
            version_number=int(job["version_number"]) if job.get("version_number") is not None else None,
            version_label=str(job.get("version_label") or "") or None,
            book_title=str(job.get("book_title") or "") or None,
        )

        # 2) Extract PDF images -> separate image storage + CLIP embedding pipeline.
        #    Best-effort: image failures do not fail text indexing.
        image_count = 0
        try:
            image_count = await asyncio.to_thread(
                ingest_pdf_images,
                owner_id,
                doc_id,
                path,
                filename,
                book_id=str(job.get("book_id") or "") or None,
                version_number=int(job["version_number"]) if job.get("version_number") is not None else None,
                version_label=str(job.get("version_label") or "") or None,
                book_title=str(job.get("book_title") or "") or None,
            )
        except Exception:
            logger.exception("Image extraction/indexing failed for document %s (text indexed)", doc_id)
            try:
                keys = await asyncio.to_thread(delete_document_images, owner_id, doc_id)
                if keys:
                    await delete_objects(keys)
            except Exception:
                logger.exception("Failed to clean up partial image data for document %s", doc_id)

        async with SessionLocal() as session:
            row = await session.get(DocumentRow, doc_id)
            if row is not None:
                row.status = "indexed"
                row.chunk_count = chunk_count
                row.error = None
                await session.commit()
        logger.info(
            "Indexed document %s (%d chunks, %d images)", doc_id, chunk_count, image_count
        )
    except Exception as exc:
        logger.exception("Ingestion failed for document %s", doc_id)
        await asyncio.to_thread(delete_document, owner_id, doc_id)
        try:
            keys = await asyncio.to_thread(delete_document_images, owner_id, doc_id)
            if keys:
                await delete_objects(keys)
        except Exception:
            logger.exception("Failed to clean up image data for failed document %s", doc_id)
        async with SessionLocal() as session:
            row = await session.get(DocumentRow, doc_id)
            if row is not None:
                row.status = "failed"
                row.error = str(exc)[:1000]
                await session.commit()
        await delete_object(storage_key)
    finally:
        if path:
            await asyncio.to_thread(cleanup_local_path, path)
        await release_job_lock(doc_id)


async def run() -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _stop.set)
        except NotImplementedError:  # Windows
            pass

    await init_db()
    await recover_stale_jobs()
    logger.info("CRAG ingestion worker ready (queue=%s)", settings.ingest_queue_name)

    try:
        while not _stop.is_set():
            job = await dequeue_ingest()
            if job is None:
                continue
            await process_job(job)
    finally:
        await close()
        logger.info("CRAG ingestion worker stopped")


if __name__ == "__main__":
    asyncio.run(run())
