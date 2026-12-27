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


def test_tenant_filters_scope_pgvector_queries():
    filt = owner_filter("user-42")
    compiled = filt.compile()
    assert "document_chunks.owner_id" in str(compiled)
    assert compiled.params["owner_id_1"] == "user-42"

    session = MagicMock()
    session_cm = MagicMock()
    session_cm.__enter__.return_value = session
    with patch("app.rag.vectorstore._sync_session", return_value=session_cm):
        delete_document("user-42", "doc-7")
    stmt = session.execute.call_args.args[0]
    compiled_delete = stmt.compile()
    assert "DELETE FROM document_chunks" in str(compiled_delete)
    assert "document_chunks.owner_id = " in str(compiled_delete)
    assert "document_chunks.document_id = " in str(compiled_delete)
    assert compiled_delete.params["owner_id_1"] == "user-42"
    assert compiled_delete.params["document_id_1"] == "doc-7"
