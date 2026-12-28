"""Structured, detailed eval reports (parameters, what is tested, model performance)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.harness.reporters import config_snapshot, reports_dir


@dataclass
class MetricResult:
    name: str
    what_is_tested: str
    how_measured: str
    parameters: dict[str, Any]
    target: str
    observed: Any
    status: str  # PASS | WARN | FAIL
    interpretation: str = ""


@dataclass
class CaseDetail:
    case_id: str
    passed: bool
    summary: str
    expected: dict[str, Any] = field(default_factory=dict)
    actual: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class StageReport:
    stage: str
    title: str
    what_is_tested: str
    model_under_test: str
    dataset: str
    parameters_tested: dict[str, Any]
    cases_count: int
    metrics: list[MetricResult] = field(default_factory=list)
    model_performance: dict[str, Any] = field(default_factory=dict)
    notable_cases: list[CaseDetail] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RichEvalReport:
    name: str
    run_mode: str
    started_at: str
    finished_at: str
    config: dict[str, Any]
    datasets: dict[str, dict[str, Any]]
    executive_summary: dict[str, Any]
    stages: list[dict[str, Any]]
    model_performance_summary: dict[str, Any]
    operational: dict[str, Any]
    watchlist: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_fingerprint(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    lines = [
        line for line in raw.decode("utf-8-sig").splitlines() if line.strip() and not line.startswith("#")
    ]
    return {
        "file": path.name,
        "cases": len(lines),
        "sha256": hashlib.sha256(raw).hexdigest()[:16],
    }


def build_rich_report(
    *,
    name: str,
    started_at: datetime,
    datasets: dict[str, dict[str, Any]],
    stages: list[StageReport],
    operational: dict[str, Any],
    model_performance_summary: dict[str, Any],
) -> RichEvalReport:
    all_metrics = [m for s in stages for m in s.metrics]
    op_metrics = list(operational.get("metrics", []))
    fails = [m for m in all_metrics if m.status == "FAIL"] + [m for m in op_metrics if m.get("status") == "FAIL"]
    warns = [m for m in all_metrics if m.status == "WARN"] + [m for m in op_metrics if m.get("status") == "WARN"]
    passes = [m for m in all_metrics if m.status == "PASS"] + [m for m in op_metrics if m.get("status") == "PASS"]
    total_cases = sum(s.cases_count for s in stages) + operational.get("cases_count", 0)
    watchlist = [
        {"stage": s.stage, "metric": m.name, "status": m.status, "observed": m.observed, "target": m.target, "interpretation": m.interpretation}
        for s in stages
        for m in s.metrics
        if m.status != "PASS"
    ] + [
        {"stage": "operational", "metric": m["name"], "status": m["status"], "observed": m["observed"], "target": m["target"], "interpretation": m.get("how_measured", "")}
        for m in op_metrics
        if m.get("status") != "PASS"
    ]
    watchlist += [
        {"stage": s.stage, "case_id": c.case_id, "status": "CASE", "observed": c.summary}
        for s in stages
        for c in s.notable_cases
        if not c.passed
    ]
    return RichEvalReport(
        name=name,
        run_mode="offline (recorded fixtures; no API keys or external services)",
        started_at=started_at.isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        config=config_snapshot(),
        datasets=datasets,
        executive_summary={
            "overall_status": "FAIL" if fails else ("PASS_WITH_WARNINGS" if warns else "PASS"),
            "stages_evaluated": [s.stage for s in stages],
            "total_cases": total_cases,
            "total_metrics": len(all_metrics) + len(op_metrics),
            "metrics_pass": len(passes),
            "metrics_warn": len(warns),
            "metrics_fail": len(fails),
            "headline": (
                "All offline stages met target thresholds."
                if not fails and not warns
                else (
                    f"{len(fails)} metric gate(s) failed; {len(warns)} metric(s) need attention."
                    if fails
                    else f"All hard gates passed; {len(warns)} metric(s) are on the watchlist."
                )
            ),
        },
        stages=[s.to_dict() for s in stages],
        model_performance_summary=model_performance_summary,
        operational=operational,
        watchlist=watchlist,
    )


def write_rich_report(report: RichEvalReport, out_dir: str | Path | None = None) -> tuple[Path, Path]:
    base = Path(out_dir) if out_dir else reports_dir()
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in report.name)[:80]
    if not safe.endswith("-rich"):
        safe = f"{safe}-rich"
    json_path = base / f"{ts}-{safe}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_rich_markdown(report), encoding="utf-8")
    return json_path, md_path


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=str)
    return str(v)


def render_rich_markdown(report: RichEvalReport) -> str:
    es = report.executive_summary
    lines = [
        f"# CRAG Offline Eval Report: {report.name}",
        "",
        f"- **Mode:** {report.run_mode}",
        f"- **Started:** {report.started_at} | **Finished:** {report.finished_at}",
        f"- **Git SHA:** {report.config.get('git_sha')} | **Python:** {report.config.get('python')}",
        f"- **Overall status:** **{es['overall_status']}** -- {es['headline']}",
        "",
        "## 1. Executive summary",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Stages evaluated | {', '.join(es['stages_evaluated'])} |",
        f"| Total recorded cases | {es['total_cases']} |",
        f"| Metrics evaluated | {es['total_metrics']} (PASS {es['metrics_pass']} / WARN {es['metrics_warn']} / FAIL {es['metrics_fail']}) |",
        "",
        "## 2. Parameters tested & system configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    for k, v in report.config.items():
        lines.append(f"| `{k}` | {_fmt(v)} |")

    lines += ["", "### Recorded datasets", "", "| Dataset | Cases | SHA-256 (16) |", "| --- | --- | --- |"]
    for k, v in report.datasets.items():
        lines.append(f"| `{v['file']}` | {v['cases']} | `{v['sha256']}` |")

    lines += ["", "## 3. Stage-by-stage results (what is tested & model performance)", ""]
    for idx, s in enumerate(report.stages, start=1):
        lines += [f"### 3.{idx} `{s['stage']}` -- {s['title']}", ""]
        lines += [f"**What is being tested:** {s['what_is_tested']}", ""]
        lines += [f"**Model / component under test:** {s['model_under_test']} | **Dataset:** `{s['dataset']}` | **Cases:** {s['cases_count']}", ""]
        lines += ["**Parameters tested:**", "```json", json.dumps(s["parameters_tested"], indent=2, default=str), "```", ""]
        lines += ["| Metric | Target | Observed | Status | How measured / interpretation |", "| --- | --- | --- | --- | --- |"]
        for m in s["metrics"]:
            lines.append(
                f"| {m['name']} | {m['target']} | {_fmt(m['observed'])} | **{m['status']}** | {m['how_measured']} {m['interpretation']} |"
            )
        if s.get("model_performance"):
            lines += ["", "**Model performance on this stage:**", "```json", json.dumps(s["model_performance"], indent=2, default=str), "```"]
        if s.get("notable_cases"):
            lines += ["", "**Notable cases:**"]
            for c in s["notable_cases"][:10]:
                lines.append(f"- `{c['case_id']}` ({'PASS' if c['passed'] else 'ISSUE'}): {c['summary']}")
        lines.append("")

    lines += ["## 4. End-to-end pipeline & model performance summary", ""]
    lines += ["```json", json.dumps(report.model_performance_summary, indent=2, default=str), "```", ""]

    lines += ["## 5. Operational metrics (offline recorded SSE runs)", ""]
    lines += ["| Metric | Target | Observed | Status | How measured |", "| --- | --- | --- | --- | --- |"]
    for m in report.operational.get("metrics", []):
        lines.append(
            f"| {m['name']} | {m['target']} | {_fmt(m['observed'])} | **{m['status']}** | {m['how_measured']} |"
        )
    if report.operational.get("stage_latency_breakdown"):
        lines += ["", "**Stage latency breakdown (ms, p50 / p95):**", "```json", json.dumps(report.operational["stage_latency_breakdown"], indent=2, default=str), "```"]
    lines.append("")

    lines += ["## 6. Watchlist / failing metrics & cases", ""]
    if not report.watchlist:
        lines.append("- none")
    else:
        for w in report.watchlist:
            if w["status"] == "CASE":
                lines.append(f"- **CASE** `{w['stage']}/{w.get('case_id')}`: {_fmt(w['observed'])}")
            else:
                lines.append(
                    f"- **{w['status']}** `{w['stage']}/{w.get('metric')}`: observed `{_fmt(w['observed'])}` "
                    f"vs target `{w.get('target')}` -- {w.get('interpretation', '')}"
                )
    lines += [
        "",
        "## 7. Methodology",
        "",
        "- Offline mode replays recorded fixtures (`evals/fixtures/*.jsonl`) captured from real CRAG runs or hand-labeled sets.",
        "- No LLM, vector DB, Redis, or Tavily calls are made; scores are computed deterministically from recorded outputs.",
        "- `PASS` = meets hard gate, `WARN` = below target but above hard floor (watchlist), `FAIL` = gate missed.",
        "- TTFT = first SSE `token` event - request start; TPS = output tokens / (done - first token); stage timings from `RunBudget.timings_ms`.",
        "",
    ]
    return "\n".join(lines)
