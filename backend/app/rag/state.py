"""CRAG LangGraph state — mirrors 6_ambiguous.ipynb with added trace/budget fields."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.documents import Document


class CRAGState(TypedDict, total=False):
    question: str
    user_id: str
    conversation_id: str
    run_id: str

    # Pre-authorized document/version IDs defining retrieval scope (personal library selection).
    selected_document_ids: list[str]

    docs: list[Document]
    doc_scores: list[dict[str, Any]]
    good_docs: list[Document]

    verdict: str
    reason: str

    strips: list[str]
    kept_strips: list[str]
    refined_context: str

    web_query: str
    web_docs: list[Document]

    # Semantic image matches (CLIP embeddings over images extracted from uploaded PDFs)
    image_results: list[dict[str, Any]]

    answer: str
    budget: dict[str, Any]
    status: str
