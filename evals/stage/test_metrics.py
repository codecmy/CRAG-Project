from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.harness.metrics import (
    abstention_correct,
    aggregate_case_results,
    contains_expected,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    retrieval_hit_at_k,
    summarize_latency,
    tps_from_stream,
    verdict_accuracy,
)


pytestmark = pytest.mark.smoke


def test_retrieval_metrics_basic():
    relevant = {"d1", "d3"}
    retrieved = ["d2", "d3", "d1", "d4"]
    assert retrieval_hit_at_k(relevant, retrieved, 1) == 0.0
    assert retrieval_hit_at_k(relevant, retrieved, 2) == 1.0
    assert precision_at_k(relevant, retrieved, 4) == 0.5
    assert recall_at_k(relevant, retrieved, 2) == 0.5
    assert mrr(relevant, retrieved) == 0.5


def test_ndcg_at_k():
    rel = {"d1": 3, "d2": 2, "d3": 1}
    retrieved = ["d2", "d1", "d3"]
    score = ndcg_at_k(rel, retrieved, 3)
    assert 0.0 <= score <= 1.0
    assert score < 1.0


def test_latency_summary_and_tps():
    vals = [10, 20, 30, 40, 100]
    s = summarize_latency(vals)
    assert s["count"] == 5
    assert s["p50_ms"] == 30
    assert s["max_ms"] == 100
    out = tps_from_stream(output_text="one two three four five", first_token_ms=100, total_ms=1100)
    assert out["ttft_ms"] == 100
    assert out["output_tokens_est"] == 5
    assert out["tps"] == 5.0


def test_verdict_accuracy_and_abstention():
    report = verdict_accuracy([
        {"expected_verdict": "CORRECT", "actual_verdict": "CORRECT"},
        {"expected_verdict": "INCORRECT", "actual_verdict": "AMBIGUOUS"},
    ])
    assert report["total"] == 2
    assert report["accuracy"] == 0.5
    assert abstention_correct("I don't know.", True) is True
    assert abstention_correct("It is 42.", True) is False
    assert abstention_correct("It is 42.", False) is True


def test_aggregate_contains():
    agg = aggregate_case_results([
        {"stage": "routing", "passed": True},
        {"stage": "routing", "passed": False},
        {"stage": "retrieval", "passed": True},
    ])
    assert agg["total"] == 3
    assert agg["passed"] == 2
    assert contains_expected("The capital is Paris.", ["paris"]) == 1.0
