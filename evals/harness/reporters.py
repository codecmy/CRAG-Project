"""Eval report generation for CRAG.

Writes JSON/Markdown reports into `evals/reports/` with config snapshot, case results, and
aggregate summary.
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def config_snapshot() -> dict[str, Any]:
    return {
        "app_env": settings.app_env,
        "groq_model": settings.groq_model,
        "groq_fast_model": settings.groq_fast_model,
        "embedding_model": settings.embedding_model,
        "upper_th": settings.upper_th,
        "lower_th": settings.lower_th,
        "retriever_k": settings.retriever_k,
        "max_docs_per_query": settings.max_docs_per_query,
        "max_filter_calls": settings.max_filter_calls,
        "max_web_results": settings.max_web_results,
        "max_run_seconds": settings.max_run_seconds,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": _git_sha(),
    }


@dataclass
class CaseResult:
    case_id: str
    stage: str
    passed: bool
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    actual: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    name: str
    started_at: str
    finished_at: str
    config: dict[str, Any]
    summary: dict[str, Any]
    cases: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def new_report(
    name: str, case_results: list[CaseResult], summary: dict[str, Any], started_at: datetime
) -> EvalReport:
    finished = datetime.now(timezone.utc)
    return EvalReport(
        name=name,
        started_at=started_at.isoformat(),
        finished_at=finished.isoformat(),
        config=config_snapshot(),
        summary=summary,
        cases=[asdict(c) for c in case_results],
    )


def reports_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "reports"


def write_report(report: EvalReport, reports_path: str | Path | None = None) -> Path:
    base = Path(reports_path) if reports_path else reports_dir()
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in report.name)[:80]
    path = base / f"{ts}-{safe}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
    return path


def write_report_pair(report: EvalReport, reports_path: str | Path | None = None) -> tuple[Path, Path]:
    json_path = write_report(report, reports_path)
    md_path = json_path.with_suffix(".md")
    md_path.write_text(render_markdown_summary(report), encoding="utf-8")
    return json_path, md_path


def render_markdown_summary(report: EvalReport) -> str:
    lines = [
        f"# Eval report: {report.name}",
        "",
        f"- Started: {report.started_at}",
        f"- Finished: {report.finished_at}",
        f"- Git SHA: {report.config.get('git_sha')}",
        f"- Model: {report.config.get('groq_model')} / fast={report.config.get('groq_fast_model')}",
        "",
        "## Summary",
        "```json",
        json.dumps(report.summary, indent=2, default=str),
        "```",
        "",
        "## Parameters tested (system configuration)",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    for k, v in report.config.items():
        lines.append(f"| `{k}` | {json.dumps(v, default=str) if isinstance(v, (dict, list)) else v} |")

    by_stage: dict[str, list[dict[str, Any]]] = {}
    for c in report.cases:
        by_stage.setdefault(c.get("stage", "evals"), []).append(c)
    lines += ["", "## What was tested (by stage)"]
    for stage, cases in by_stage.items():
        passed = sum(1 for c in cases if c.get("passed"))
        lines.append(f"- `{stage}`: {len(cases)} case(s), {passed} passed — {', '.join('`'+c['case_id']+'`' for c in cases[:8])}" + (" ..." if len(cases) > 8 else ""))

    lines += ["", "## Case results", "| Case | Stage | Status | Duration (ms) | Metrics / error |", "| --- | --- | --- | --- | --- |"]
    for c in report.cases:
        detail = c.get("error") or c.get("metrics") or ""
        if isinstance(detail, dict):
            detail = json.dumps(detail, default=str)
        lines.append(f"| `{c.get('case_id')}` | {c.get('stage')} | {'PASS' if c.get('passed') else 'FAIL'} | {c.get('duration_ms', 0)} | {str(detail)[:240]} |")

    perf = report.summary.get("latency") or report.summary.get("ttft") or report.summary.get("tps")
    if perf:
        lines += ["", "## Operational metrics", "```json", json.dumps(perf, indent=2, default=str), "```"]
    lines += ["", "## Failed cases"]
    failed = [c for c in report.cases if not c.get("passed")]
    if not failed:
        lines.append("- none")
    else:
        for c in failed[:50]:
            lines.append(
                f"- `{c.get('case_id')}` ({c.get('stage')}): {c.get('error') or c.get('metrics')}"
            )
    return "\n".join(lines) + "\n"
