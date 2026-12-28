"""Eval test config.

Makes `app` (backend) and `evals` package importable, sets safe defaults for deterministic
evals, and auto-writes JSON/Markdown reports in `evals/reports/` for every pytest run
under `evals/`.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for p in (str(ROOT), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("REQUIRE_AUTH", "false")
os.environ.setdefault("REQUIRE_REDIS", "false")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("GROQ_API_KEY", "gsk_test_key")
os.environ.setdefault("TAVILY_API_KEY", "tvly_test_key")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

import pytest

from evals.harness.metrics import summarize_latency
from evals.harness.reporters import new_report, write_report_pair

_ACTIVE_CONFIG: pytest.Config | None = None
_EVAL_CASES: list[dict[str, Any]] = []
_EVAL_METRICS: dict[str, dict[str, Any]] = {}
_EVAL_STARTED: datetime = datetime.now(timezone.utc)


def record_eval_metrics(case_id: str, metrics: dict[str, Any]) -> None:
    """Attach per-case eval/operational metrics to the auto-generated report."""
    _EVAL_METRICS[case_id] = metrics


def pytest_configure(config: pytest.Config) -> None:
    global _ACTIVE_CONFIG, _EVAL_CASES, _EVAL_METRICS, _EVAL_STARTED
    _ACTIVE_CONFIG = config
    _EVAL_CASES = []
    _EVAL_METRICS = {}
    _EVAL_STARTED = datetime.now(timezone.utc)
    for name, desc in [
        ("smoke", "fast deterministic evals (no external services)"),
        ("integration", "needs running Postgres/Redis/pgvector services"),
        ("live_llm", "calls real LLM/web providers; cost/quota bearing"),
        ("load", "load/soak tests; manual/nightly"),
        ("offline", "recorded-fixture offline eval pipeline (no external services)"),
        ("comparison", "Naive RAG vs CRAG comparison judged by Groq LLM-as-a-Judge"),
    ]:
        config.addinivalue_line("markers", f"{name}: {desc}")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call" and not (report.when == "setup" and report.outcome == "failed"):
        return
    if _ACTIVE_CONFIG is None:
        return

    marker = report.nodeid.split("::")[-1].split("[")[0]
    parts = Path(report.nodeid.split("::")[0]).parts
    stage = parts[-2] if len(parts) > 1 else "evals"
    summary = None
    if report.failed:
        lines = (report.longreprtext or "").strip().splitlines()
        summary = lines[-1] if lines else "failed"
    _EVAL_CASES.append(
        {
            "case_id": marker,
            "stage": stage,
            "passed": report.passed,
            "metrics": _EVAL_METRICS.get(marker, {}),
            "error": None if report.passed else summary,
            "duration_ms": round(getattr(report, "duration", 0.0) * 1000, 2),
            "nodeid": report.nodeid,
        }
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    cases = _EVAL_CASES
    if not cases:
        return
    name = os.getenv("EVAL_REPORT_NAME") or "eval-run"
    ttft = [c["metrics"]["ttft_ms"] for c in cases if isinstance(c.get("metrics"), dict) and c["metrics"].get("ttft_ms") is not None]
    total = [c["metrics"]["total_ms"] for c in cases if isinstance(c.get("metrics"), dict) and c["metrics"].get("total_ms") is not None]
    tps = [c["metrics"]["tps"] or c["metrics"].get("tps_est") for c in cases if isinstance(c.get("metrics"), dict) and (c["metrics"].get("tps") is not None or c["metrics"].get("tps_est") is not None)]
    summary: dict[str, Any] = {
        "total": len(cases),
        "passed": sum(1 for c in cases if c["passed"]),
        "failed": sum(1 for c in cases if not c["passed"]),
        "pass_rate": round(sum(1 for c in cases if c["passed"]) / len(cases), 4),
        "pytest_exitstatus": int(exitstatus),
    }
    if ttft or total or tps:
        summary["ttft_ms"] = summarize_latency(ttft)
        summary["total_ms"] = summarize_latency(total)
        summary["tps"] = summarize_latency(tps)
    rep = new_report(name, [], summary, _EVAL_STARTED)
    rep.cases = cases
    json_path, md_path = write_report_pair(rep)
    print(f"\nEval report JSON: {json_path}")
    print(f"Eval report MD:   {md_path}")
