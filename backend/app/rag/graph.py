"""Compile the Corrective RAG StateGraph with Postgres checkpointing."""


from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.rag import nodes
from app.rag.state import CRAGState

logger = logging.getLogger(__name__)


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> Any:
    g = StateGraph(CRAGState)

    g.add_node("retrieve", nodes.retrieve_node)
    g.add_node("retrieve_images", nodes.retrieve_images_node)
    g.add_node("eval_each_doc", nodes.eval_each_doc_node)
    g.add_node("rewrite_query", nodes.rewrite_query_node)
    g.add_node("web_search", nodes.web_search_node)
    g.add_node("refine", nodes.refine)
    g.add_node("generate", nodes.generate)

    # Retrieve text chunks and semantically matching images in parallel.
    # Image branch is independent so it doesn't double-trigger eval.
    g.add_edge(START, "retrieve")
    g.add_edge(START, "retrieve_images")
    g.add_edge("retrieve", "eval_each_doc")
    g.add_edge("retrieve_images", END)
    g.add_conditional_edges(
        "eval_each_doc",
        nodes.route_after_eval,
        {
            "refine": "refine",
            "rewrite_query": "rewrite_query",
        },
    )
    g.add_edge("rewrite_query", "web_search")
    g.add_edge("web_search", "refine")
    g.add_edge("refine", "generate")
    g.add_edge("generate", END)

    # LangGraph 0.3 emits LangChain callbacks for every node/chat model invocation;
    return g.compile(checkpointer=checkpointer, name="corrective_rag")
