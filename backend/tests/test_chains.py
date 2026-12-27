"""Resilient structured-output parsing and graceful degradation tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from app.rag.chains import KeepOrDrop, get_chains, parse_structured
from app.rag.nodes import _call_groq, eval_each_doc_node, refine, rewrite_query_node
from app.rag.state import CRAGState
from app.rate_limit.budgets import RunBudget


def test_prompt_templates_escape_example_json_braces():
    chains = get_chains()
    cases = [
        ("doc_eval", {"question": "q", "chunk": "c"}),
        ("filter", {"question": "q", "sentence": "s"}),
        ("rewrite", {"question": "q"}),
        ("answer", {"question": "q", "context": "c"}),
    ]
    expected_vars = {
        "doc_eval": {"question", "chunk"},
        "filter": {"question", "sentence"},
        "rewrite": {"question"},
        "answer": {"question", "context"},
    }
    for name, payload in cases:
        prompt = chains[name].first
        assert set(prompt.input_variables) == expected_vars[name]
        messages = prompt.format_messages(**payload)
        if name != "answer":
            assert (
                '"score"' in messages[0].content
                or '"keep"' in messages[0].content
                or '"query"' in messages[0].content
            )
        assert messages[-1].content


def test_parse_structured_accepts_array_of_objects():
    completion = (
        '[{"keep": true, "sentence": "TCP/IP was designed in the 1970s to join different '
        'kinds of networks together, and its design is credited to Vinton Cerf and Robert Kahn."}, '
        '{"keep": true, "sentence": "TCP provides applications with a reliable, in-order stream of bytes."}]'
    )
    assert parse_structured(KeepOrDrop, completion) == KeepOrDrop(keep=True)


def test_parse_structured_accepts_plain_and_fenced_objects():
    assert parse_structured(KeepOrDrop, '{"keep": false, "extra": 1}') == KeepOrDrop(keep=False)
    assert parse_structured(KeepOrDrop, '```json\n{"keep": true}\n```') == KeepOrDrop(keep=True)


@pytest.mark.parametrize(
    "completion",
    ["not json", "[1, 2, 3]", '{"keep": "maybe"}'],
)
def test_parse_structured_rejects_invalid_json(completion: str):
    with pytest.raises(OutputParserException):
        parse_structured(KeepOrDrop, completion)


@pytest.mark.asyncio
async def test_call_groq_retries_once_with_correction_hint():
    chain = AsyncMock()
    chain.ainvoke.side_effect = [
        OutputParserException("array instead of object"),
        KeepOrDrop(keep=True),
    ]
    budget = RunBudget()

    out = await _call_groq(chain, {"question": "q"}, budget, "filter", tokens=200)

    assert out == KeepOrDrop(keep=True)
    assert chain.ainvoke.await_count == 2
    assert chain.ainvoke.await_args.kwargs["config"]["tags"] == ["crag:filter", "crag:retry"]
    assert "single JSON object" in chain.ainvoke.await_args.args[0]["format_hint"]
    assert budget.groq_calls == 1  # retry counted through check_groq_call inside _call_groq


@pytest.mark.asyncio
async def test_refine_skips_strip_when_retry_also_fails():
    chain = AsyncMock()
    chain.ainvoke.side_effect = OutputParserException("still invalid")
    state = CRAGState(
        question="q",
        user_id="u",
        conversation_id="c",
        verdict="CORRECT",
        good_docs=[Document(page_content="This sentence is long enough to be a refine strip.")],
    )

    with patch("app.rag.nodes.get_chains", return_value={"filter": chain}):
        out = await refine(state)

    assert chain.ainvoke.await_count == 2
    assert out["strips"] == ["This sentence is long enough to be a refine strip."]
    assert out["kept_strips"] == []
    # With evidence present, a failed filter falls back to the source chunk
    # instead of forcing generate() into a false "I don't know."
    assert out["refined_context"] == "This sentence is long enough to be a refine strip."
    assert any("filter parse failed" in n for n in out["budget"]["notes"])
    assert any("top-scored source chunk" in n for n in out["budget"]["notes"])


@pytest.mark.asyncio
async def test_eval_each_doc_skips_malformed_chunk():
    chain = AsyncMock()
    chain.ainvoke.side_effect = OutputParserException("bad score")
    state = CRAGState(
        question="q",
        user_id="u",
        conversation_id="c",
        docs=[Document(page_content="A chunk that cannot be scored.")],
    )

    with patch("app.rag.nodes.get_chains", return_value={"doc_eval": chain}):
        out = await eval_each_doc_node(state)

    assert out["doc_scores"] == []
    assert out["verdict"] == "AMBIGUOUS"
    assert any("doc_eval parse failed" in n for n in out["budget"]["notes"])


@pytest.mark.asyncio
async def test_rewrite_falls_back_to_original_question():
    chain = AsyncMock()
    chain.ainvoke.side_effect = OutputParserException("not json at all")
    state = CRAGState(question="original question", user_id="u", conversation_id="c")

    with patch("app.rag.nodes.get_chains", return_value={"rewrite": chain}):
        out = await rewrite_query_node(state)

    assert out["web_query"] == "original question"
    assert any("rewrite_query parse failed" in n for n in out["budget"]["notes"])
