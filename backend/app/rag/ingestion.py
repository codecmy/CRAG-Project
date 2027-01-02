"""PDF ingestion faithful to campusx-official/corrective-rag notebook 6_ambiguous.ipynb."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.rag.vectorstore import add_documents


class IngestionError(Exception):
    """Raised when a PDF violates ingestion limits or cannot be processed."""


def ingest_pdf(
    owner_id: str,
    document_id: str,
    file_path: str | Path,
    filename: str,
    *,
    book_id: str | None = None,
    version_number: int | None = None,
    version_label: str | None = None,
    book_title: str | None = None,
) -> int:
    docs = PyPDFLoader(str(file_path)).load()
    if len(docs) > settings.max_pdf_pages:
        raise IngestionError(
            f"PDF has {len(docs)} pages, exceeding the {settings.max_pdf_pages}-page limit"
        )

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    ).split_documents(docs)

    # Sanitize invalid utf-8 exactly as in the reference notebook.
    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    if not chunks or not any(c.page_content.strip() for c in chunks):
        raise IngestionError("PDF contains no extractable text")
    if len(chunks) > settings.max_chunks_per_document:
        raise IngestionError(
            f"PDF produced {len(chunks)} chunks, exceeding the "
            f"{settings.max_chunks_per_document}-chunk limit"
        )

    add_documents(
        owner_id,
        document_id,
        filename,
        chunks,
        book_id=book_id,
        version_number=version_number,
        version_label=version_label,
        book_title=book_title,
    )
    return len(chunks)
