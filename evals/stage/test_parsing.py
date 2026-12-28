from __future__ import annotations

import pytest

from app.rag.chains import KeepOrDrop, WebQuery, DocEvalScore, parse_structured


pytestmark = pytest.mark.smoke


def test_parse_structured_doc_eval():
    out = parse_structured(DocEvalScore, '{"score": 0.8, "reason": "relevant"}')
    assert out.score == 0.8
    assert out.reason == "relevant"


def test_parse_structured_web_query_from_array_shape():
    out = parse_structured(WebQuery, '[{"query": "postgres replication lag last 30 days"}]')
    assert "postgres" in out.query.lower()


def test_parse_structured_keep_or_drop_fenced():
    out = parse_structured(KeepOrDrop, "```json\n{\"keep\": false}\n```")
    assert out.keep is False
