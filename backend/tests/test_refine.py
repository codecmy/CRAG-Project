"""Regression tests for the CORRECT verdict + 'I don't know.' refinement bug."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.config import settings
from app.rag import nodes


def _state(docs, scores):
    return {
        "question": "What is ReLU function??",
        "verdict": "CORRECT",
        "docs": docs,
        "doc_scores": scores,
        "good_docs": docs,
        "web_docs": [],
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "budget": {},
        "status": "",
    }


def _fixture_docs():
    weak = Document(
        page_content=" ".join(
            [
                "Biological neurons seem to implement a roughly sigmoid activation function.",
                "But it turns out that some variants generally work better in artificial neural nets.",
                "This is one of the cases where the biological analogy was misleading for researchers.",
                "Most importantly the lack of a maximum output helps reduce some gradient issues.",
                "These popular activation functions and their derivatives are shown in the figure.",
                "Why do we need activation functions in the first place for layered models?",
                "Well if you chain several linear transformations all you get is a linear transformation.",
                "For example say f(x) equals two x plus three and g(x) equals five x minus one today.",
            ]
        ),
        metadata={"page": 314},
    )
    strong = Document(
        page_content=" ".join(
            [
                "This often helps speed up convergence during the beginning of training.",
                "The Rectified Linear Unit function: ReLU(z) = max(0, z) is continuous and simple.",
                "It is unfortunately not differentiable at z = 0 because the slope changes abruptly.",
                "However in practice it works very well and has strong advantages for gradient descent.",
            ]
        ),
        metadata={"page": 313},
    )
    docs = [weak, strong]
    scores = [
        {"index": 0, "score": 0.4, "reason": "partial", "kept": True},
        {"index": 1, "score": 0.95, "reason": "direct definition", "kept": True},
    ]
    return docs, scores


@pytest.mark.asyncio
async def test_priority_ordering_and_strip_ranking_save_the_definition(monkeypatch):
    assert settings.max_filter_calls == 8
    docs, scores = _fixture_docs()
    state = _state(docs, scores)

    assert nodes._order_docs_by_score(state, docs) == [docs[1], docs[0]]
    assert nodes._query_terms("What is ReLU function??") == {"relu", "function"}

    judged_sentences = []

    async def fake_call(chain, payload, budget, kind, tokens):
        assert kind == "filter"
        judged_sentences.append(payload["sentence"])
        return SimpleNamespace(keep="ReLU(z) = max(0, z)" in payload["sentence"])

    monkeypatch.setattr(nodes, "_call_groq", fake_call)
    out = await nodes.refine(state)

    assert len(judged_sentences) == settings.max_filter_calls
    assert any("ReLU(z) = max(0, z)" in s for s in judged_sentences)
    assert any("ReLU(z) = max(0, z)" in s for s in out["kept_strips"])
    assert "ReLU(z) = max(0, z)" in out["refined_context"]
    assert not any("filter fallback" in n for n in out["budget"]["notes"])


@pytest.mark.asyncio
async def test_empty_refinement_falls_back_to_top_scored_chunk_and_generates(monkeypatch):
    docs, scores = _fixture_docs()
    state = _state(docs, scores)

    async def always_drop(chain, payload, budget, kind, tokens):
        return SimpleNamespace(keep=False)

    monkeypatch.setattr(nodes, "_call_groq", always_drop)
    refined = await nodes.refine(state)
    assert refined["kept_strips"] == []
    assert refined["refined_context"] == docs[1].page_content
    assert any("top-scored source chunk" in n.lower() for n in refined["budget"]["notes"])

    state.update(refined)
    async def answer(chain, payload, budget, kind, tokens):
        return SimpleNamespace(
            content="ReLU(z) = max(0, z): it returns z for positive inputs and 0 otherwise."
        )

    monkeypatch.setattr(nodes, "_call_groq", answer)
    generated = await nodes.generate(state)
    assert "max(0, z)" in generated["answer"]
    assert generated["status"] == "Answer generated"
