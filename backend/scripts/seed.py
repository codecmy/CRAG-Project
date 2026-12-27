"""Seed local Postgres pgvector with the sample PDF for development (REQUIRE_AUTH=false)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.rag.ingestion import ingest_pdf


def main() -> None:
    owner_id = sys.argv[1] if len(sys.argv) > 1 else "dev-user"
    pdf = Path(__file__).resolve().parents[2] / "designing-data-intensive-applications.pdf"
    if not pdf.exists():
        raise SystemExit(f"Sample PDF not found at {pdf}")
    doc_id = str(uuid.uuid4())
    chunks = ingest_pdf(owner_id, doc_id, pdf, pdf.name)
    print(f"Indexed {chunks} chunks from {pdf.name} for owner={owner_id} (document_id={doc_id})")
    print(f"Vector store: Postgres pgvector @ {settings.postgres_host}:{settings.postgres_port}")


if __name__ == "__main__":
    main()
