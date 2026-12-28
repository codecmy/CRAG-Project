from __future__ import annotations

import pytest

from app.rate_limit.budgets import BudgetExceeded, RunBudget


pytestmark = pytest.mark.smoke


def test_budget_timings_and_call_log():
    b = RunBudget()
    b.check_groq_call(tokens=100)
    b.record_call(kind="doc_eval", latency_ms=12.3, tokens_estimate=100, ok=True)
    b.timings_ms["retrieve"] = 5.0
    d = b.to_dict()
    assert d["groq_calls"] == 1
    assert d["timings_ms"]["retrieve"] == 5.0
    assert d["call_log"][0]["kind"] == "doc_eval"


def test_budget_retry_fields_present():
    b = RunBudget()
    b.retries = 1
    b.parse_failures = 1
    d = b.to_dict()
    assert d["retries"] == 1
    assert d["parse_failures"] == 1
