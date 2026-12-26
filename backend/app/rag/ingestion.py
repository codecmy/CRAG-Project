"""PDF ingestion faithful to campusx-official/corrective-rag notebook 6_ambiguous.ipynb."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.rag.vectorstore import add_documents


def ingest_pdf(owner_id: str, document_id: str, file_path: str | Path, filename: str) -> int:
    docs = PyPDFLoader(str(file_path)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    ).split_documents(docs)

    # Sanitize invalid utf-8 exactly as in the reference notebook.
    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    if chunks:
        add_documents(owner_id, document_id, filename, chunks)
    return len(chunks)
