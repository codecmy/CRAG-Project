"""LangSmith run capture and CRAG trace construction."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.config import settings
from app.rag.state import CRAGState


class LangSmithRunCollector(BaseCallbackHandler):
    """Captures the root LangGraph run ID so the UI can link directly to LangSmith."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.run_url: str | None = None

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None and self.run_id is None:
            self.run_id = str(run_id)
            if settings.langchain_tracing_v2 and settings.langchain_api_key:
                self.run_url = self._build_url(self.run_id)

    def _build_url(self, run_id: str) -> str:
        # LangSmith's /info payload does not carry an organization ID, and the
        # /runs/{id} route redirects to the run's workspace. Keeping this a pure
        # string build avoids a synchronous SDK call inside the callback thread.
        return f"https://smith.langchain.com/runs/{run_id}"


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
