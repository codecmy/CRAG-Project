from unittest.mock import MagicMock, patch

from app.rag.graph import build_graph
from app.rag.nodes import route_after_eval
from app.rag.vectorstore import delete_document, owner_filter


def test_route_after_eval_matches_notebook():
    assert route_after_eval({"verdict": "CORRECT"}) == "refine"
    assert route_after_eval({"verdict": "INCORRECT"}) == "rewrite_query"
    assert route_after_eval({"verdict": "AMBIGUOUS"}) == "rewrite_query"


def test_graph_compiles_with_expected_nodes():
    graph = build_graph(checkpointer=None)
    nodes = set(graph.get_graph().nodes.keys())
    assert {"retrieve", "eval_each_doc", "rewrite_query", "web_search", "refine", "generate"} <= nodes


def test_tenant_filters_match_langchain_qdrant_nested_metadata():
    # langchain-qdrant writes Document.metadata under the "metadata" payload key.
    filt = owner_filter("user-42")
    assert [c.key for c in filt.must] == ["metadata.owner_id"]
    assert filt.must[0].match.value == "user-42"

    client = MagicMock()
    with patch("app.rag.vectorstore.get_qdrant_client", return_value=client):
        delete_document("user-42", "doc-7")
    selector = client.delete.call_args.kwargs["points_selector"].filter
    assert [c.key for c in selector.must] == ["metadata.owner_id", "metadata.document_id"]
    assert [c.match.value for c in selector.must] == ["user-42", "doc-7"]
