from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.rag.nodes import decompose_to_sentences, refine
from app.rag.state import CRAGState


pytestmark = pytest.mark.smoke


def test_decompose_to_sentences_filters_short_fragments():
    text = "Short. This sentence is long enough to survive. Also this one should survive too! Ok?"
    parts = decompose_to_sentences(text)
    assert "Short." not in parts
    assert any("long enough" in p for p in parts)


@pytest.mark.asyncio
async def test_refine_correct_fallback_uses_top_scored_chunk(monkeypatch):
    # No strips survive (empty context / no sentence passes) but evidence exists -> fallback to top doc
    state = CRAGState(
        question="What is X?",
        user_id="u",
        conversation_id="c",
        verdict="CORRECT",
        docs=[Document(page_content="Top scored chunk content that is relevant.")],
        good_docs=[Document(page_content="Top scored chunk content that is relevant.")],
        doc_scores=[{"index": 0, "score": 0.9, "kept": True}],
    )

    # Force no strips by making decompose return empty
    monkeypatch.setattr("app.rag.nodes.decompose_to_sentences", lambda _: [])
    out = await refine(state)
    assert out["kept_strips"] == []
    assert "Top scored chunk content" in out["refined_context"]
    assert any("filter fallback" in n for n in out["budget"]["notes"])


@pytest.mark.asyncio
async def test_refine_returns_empty_when_no_docs():
    state = CRAGState(question="q", user_id="u", conversation_id="c", verdict="CORRECT", good_docs=[])
    out = await refine(state)
    assert out["refined_context"] == ""
