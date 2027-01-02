"""CRAG trace construction for API responses and the UI."""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.rag.state import CRAGState


def build_trace(state: CRAGState) -> dict[str, Any]:
    web_docs = state.get("web_docs", [])
    budget = state.get("budget", {}) or {}
    return {
        "verdict": state.get("verdict", ""),
        "reason": state.get("reason", ""),
        "thresholds": {"upper": settings.upper_th, "lower": settings.lower_th},
        "status": state.get("status", ""),
        "doc_scores": state.get("doc_scores", []),
        "selected_document_ids": state.get("selected_document_ids", []),
        "internal_docs_kept": len(state.get("good_docs", [])),
        "web_query": state.get("web_query", ""),
        "web_sources": [
            {"title": d.metadata.get("title", ""), "url": d.metadata.get("url", "")}
            for d in web_docs
        ],
        "image_results": state.get("image_results", []),
        "strips_total": len(state.get("strips", [])),
        "kept_strips": state.get("kept_strips", []),
        "budget": budget,
        "timings_ms": budget.get("timings_ms", {}) if isinstance(budget, dict) else {},
        "call_counts": {
            "groq_calls": budget.get("groq_calls", 0) if isinstance(budget, dict) else 0,
            "doc_eval_calls": budget.get("doc_eval_calls", 0) if isinstance(budget, dict) else 0,
            "filter_calls": budget.get("filter_calls", 0) if isinstance(budget, dict) else 0,
            "web_calls": budget.get("web_calls", 0) if isinstance(budget, dict) else 0,
            "retries": budget.get("retries", 0) if isinstance(budget, dict) else 0,
            "parse_failures": budget.get("parse_failures", 0) if isinstance(budget, dict) else 0,
        },
    }
