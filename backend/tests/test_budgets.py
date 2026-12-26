import pytest

from app.config import settings
from app.rate_limit.budgets import BudgetExceeded, RunBudget


def test_groq_call_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(settings, "max_groq_calls_per_run", 2)
    b = RunBudget()
    b.check_groq_call()
    b.check_groq_call()
    with pytest.raises(BudgetExceeded):
        b.check_groq_call()


def test_doc_eval_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(settings, "max_docs_per_query", 2)
    b = RunBudget()
    b.check_doc_eval()
    b.check_doc_eval()
    assert b.doc_eval_calls == 2
    with pytest.raises(BudgetExceeded):
        b.check_doc_eval()


def test_filter_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(settings, "max_filter_calls", 3)
    b = RunBudget()
    for _ in range(3):
        b.check_filter()
    assert b.filter_calls == 3
    with pytest.raises(BudgetExceeded):
        b.check_filter()


def test_to_dict_includes_latency():
    b = RunBudget()
    d = b.to_dict()
    assert "latency_ms" in d and d["latency_ms"] >= 0
