"""Full offline eval pipeline: replay recorded fixtures for every CRAG stage + ops."""

from __future__ import annotations

import pytest

from evals.harness.offline_eval import run_offline_eval

pytestmark = [pytest.mark.smoke, pytest.mark.offline]


def test_offline_full_pipeline_report():
    report, paths = run_offline_eval(name="offline-full-pipeline")
    assert paths is not None
    json_path, md_path = paths
    assert json_path.exists()
    assert md_path.exists()

    es = report.executive_summary
    assert es["total_cases"] > 20
    assert set(es["stages_evaluated"]) >= {
        "retrieval",
        "doc_eval",
        "routing",
        "rewrite",
        "web_search",
        "refine",
        "generate",
        "pipeline",
    }
    assert es["metrics_fail"] == 0, f"hard gates failed: {report.watchlist}"
    assert report.operational.get("metrics"), "operational metrics missing"

    # Rich report contract: parameters, what-is-tested, and model performance present
    for stage in report.stages:
        assert stage["parameters_tested"], f"missing parameters for {stage['stage']}"
        assert stage["what_is_tested"], f"missing what_is_tested for {stage['stage']}"
        assert stage["model_under_test"], f"missing model_under_test for {stage['stage']}"
        assert stage["metrics"], f"missing metrics for {stage['stage']}"
        assert all(m["status"] in {"PASS", "WARN", "FAIL"} for m in stage["metrics"])
    assert report.model_performance_summary["by_stage"]

    # Attach summary to the standard pytest report as well
    import evals.conftest as eval_cfg

    eval_cfg.record_eval_metrics(
        "test_offline_full_pipeline_report",
        {
            "overall_status": es["overall_status"],
            "total_cases": es["total_cases"],
            "metrics_pass": es["metrics_pass"],
            "metrics_warn": es["metrics_warn"],
            "metrics_fail": es["metrics_fail"],
            "ttft_p95_ms": report.operational["ttft_ms"]["p95_ms"],
            "total_p95_ms": report.operational["total_ms"]["p95_ms"],
            "tps_p50": report.operational["tps"]["p50_ms"],
            "rich_report_json": str(json_path),
            "rich_report_md": str(md_path),
        },
    )
