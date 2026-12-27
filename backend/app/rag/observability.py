"""CRAG trace construction for API responses and the UI."""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.rag.state import CRAGState


def build_trace(state: CRAGState) -> dict[str, Any]:
    web_docs = state.get("web_docs", [])
    return {
        "verdict": state.get("verdict", ""),
        "reason": state.get("reason", ""),
        "thresholds": {"upper": settings.upper_th, "lower": settings.lower_th},
        "status": state.get("status", ""),
        "doc_scores": state.get("doc_scores", []),
        "internal_docs_kept": len(state.get("good_docs", [])),
        "web_query": state.get("web_query", ""),
        "web_sources": [
            {"title": d.metadata.get("title", ""), "url": d.metadata.get("url", "")}
            for d in web_docs
        ],
        "strips_total": len(state.get("strips", [])),
        "kept_strips": state.get("kept_strips", []),
        "budget": state.get("budget", {}),
    }
