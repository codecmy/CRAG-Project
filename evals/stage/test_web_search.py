from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from langchain_core.documents import Document

from app.rag.nodes import web_search_node
from app.rag.state import CRAGState


pytestmark = pytest.mark.smoke


@pytest.mark.asyncio
async def test_web_search_missing_key_returns_empty(monkeypatch):
    monkeypatch.setattr("app.rag.nodes.settings.tavily_api_key", "")
    state = CRAGState(question="q", web_query="q")
    out = await web_search_node(state)
    assert out["web_docs"] == []
    assert "TAVILY_API_KEY" in out["status"]


@pytest.mark.asyncio
async def test_web_search_handles_tavily_dict_shape(monkeypatch):
    monkeypatch.setattr("app.rag.nodes.settings.tavily_api_key", "tvly_test")
    fake = AsyncMock()
    fake.invoke = None

    class FakeTavily:
        def __init__(self, max_results=5):
            pass
        def invoke(self, payload):
            return {"results": [{"title": "T", "url": "https://example.com", "content": "C"}]}

    with patch("langchain_tavily.TavilySearch", FakeTavily):
        out = await web_search_node(CRAGState(question="q", web_query="q"))
    assert len(out["web_docs"]) == 1
    assert out["web_docs"][0].metadata["url"] == "https://example.com"
    assert out["budget"]["web_calls"] == 1
