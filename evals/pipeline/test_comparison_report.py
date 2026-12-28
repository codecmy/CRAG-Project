"""Offline verification of the Naive RAG vs CRAG comparison report builder.

Uses recorded Groq LLM-as-a-Judge verdicts from a live run so report structure,
aggregate scoring, category breakdown, and Markdown rendering are tested without
spending Groq quota or requiring external services.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.harness.comparison import (
    DIMENSIONS,
    build_report,
    load_cases,
    load_corpus,
    render_comparison_markdown,
    write_comparison_report,
)
from evals.harness.metrics import load_jsonl

pytestmark = [pytest.mark.offline, pytest.mark.smoke]

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "comparison_judged.jsonl"


def test_comparison_report_offline(tmp_path):
    rows = load_jsonl(str(FIXTURE))
    corpus = load_corpus()
    cases = load_cases(limit=len(rows))
    assert len(rows) == len(cases) == 7
    assert {r["id"] for r in rows} == {c["id"] for c in cases}

    # Every recorded verdict must be internally consistent (blind A/B mapped correctly).
    for r in rows:
        j = r["judge"]
        assert sum(j["crag_scores"].values()) == j["crag_total"]
        assert sum(j["naive_scores"].values()) == j["naive_total"]
        assert set(j["crag_scores"]) == set(DIMENSIONS)
        assert set(j["naive_scores"]) == set(DIMENSIONS)
        assert j["winner"] in {"crag", "naive", "tie"}
        assert j["blind_order"]["A"] != j["blind_order"]["B"]

    report = build_report(
        name="offline-comparison-check",
        started_at=datetime.now(timezone.utc),
        corpus=corpus,
        cases=cases,
        rows=rows,
        cache_hits=len(rows),
    )
    s = report["summary"]
    assert s["cases"] == len(rows)
    assert s["crag_wins"] + s["naive_wins"] + s["ties"] == len(rows)
    assert s["score_delta"] == round(s["mean_crag_score"] - s["mean_naive_score"], 3)
    assert sum(b["cases"] for b in report["by_category"].values()) == len(rows)
    assert set(report["parameters_tested"]) >= {
        "retriever",
        "embedding_model",
        "retriever_k",
        "shared_answer_model",
        "judge_model",
        "judge_rubric",
        "datasets",
        "corpus",
        "answer_cache",
    }

    json_path, md_path = write_comparison_report(report, out_dir=tmp_path)
    assert json_path.exists() and md_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["summary"] == s

    md = render_comparison_markdown(report)
    for section in (
        "What is being tested",
        "Parameters tested",
        "Aggregate results",
        "Per-case comparison (Groq judge)",
        "Methodology",
    ):
        assert section in md
    assert "CRAG" in md and "Naive" in md
    for r in rows:
        assert r["id"] in md
