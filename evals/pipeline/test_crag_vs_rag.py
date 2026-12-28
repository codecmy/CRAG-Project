"""Live Naive RAG vs CRAG comparison judged by Groq LLM-as-a-Judge.

Requires: RUN_LIVE_EVALS=1 and a real GROQ_API_KEY (root .env is loaded automatically).
Optional: TAVILY_API_KEY for CRAG's web fallback (enabled by default).
Writes `<timestamp>-<name>-comparison.json` and `.md` into evals/reports/.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.live_llm, pytest.mark.integration, pytest.mark.comparison]

ROOT = Path(__file__).resolve().parents[2]


def _enabled() -> bool:
    return os.getenv("RUN_LIVE_EVALS") == "1"


def _configure_live_keys() -> bool:
    """Promote real keys from root .env over the dummy defaults in evals/conftest.py."""
    from dotenv import dotenv_values

    file_env = dotenv_values(ROOT / ".env")
    for key in ("GROQ_API_KEY", "TAVILY_API_KEY", "GROQ_MODEL", "GROQ_FAST_MODEL"):
        val = file_env.get(key)
        current = os.getenv(key, "")
        if val and (not current or "test_key" in current):
            os.environ[key] = val

    from app.config import settings

    settings.groq_api_key = os.getenv("GROQ_API_KEY", "")
    settings.tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    settings.rate_limit_enabled = False
    settings.require_redis = False
    # Optional Groq model overrides for free-tier or alternate-model runs.
    if os.getenv("EVAL_COMPARISON_MODEL"):
        settings.groq_model = os.environ["EVAL_COMPARISON_MODEL"]
    if os.getenv("EVAL_COMPARISON_FAST_MODEL"):
        settings.groq_fast_model = os.environ["EVAL_COMPARISON_FAST_MODEL"]

    from app.rag.chains import get_chains

    get_chains.cache_clear()

    key = settings.groq_api_key
    return bool(key.startswith("gsk_") and "test_key" not in key)


@pytest.mark.asyncio
async def test_crag_vs_rag_groq_judge():
    if not _enabled():
        pytest.skip("Set RUN_LIVE_EVALS=1 to run the live Groq LLM-as-a-Judge comparison")
    if not _configure_live_keys():
        pytest.skip("A real GROQ_API_KEY is required for the LLM-as-a-Judge comparison")

    import evals.conftest as eval_cfg
    from evals.harness.comparison import run_comparison

    limit = int(os.getenv("EVAL_COMPARISON_LIMIT", "0")) or None
    name = os.getenv("EVAL_REPORT_NAME") or "crag-vs-naive-rag"
    report, paths = await run_comparison(name=name, limit=limit, pause_s=1.0)

    assert paths is not None
    json_path, md_path = paths
    assert json_path.exists() and md_path.exists()

    s = report["summary"]
    assert s["cases"] > 0
    assert s["mean_crag_score"] >= s["mean_naive_score"], (
        f"CRAG did not beat Naive RAG: mean {s['mean_crag_score']} vs {s['mean_naive_score']}, "
        f"wins {s['crag_wins']}/{s['cases']}"
    )
    assert s["score_delta"] >= 0.5, f"CRAG score improvement too small: {s['score_delta']}"
    web = report["by_category"].get("web_required", {})
    assert web.get("crag_wins", 0) > web.get("naive_wins", 0), (
        f"CRAG should win web-required cases (core CRAG value prop): {report['by_category']}"
    )

    eval_cfg.record_eval_metrics(
        "test_crag_vs_rag_groq_judge",
        {
            "cases": s["cases"],
            "crag_wins": s["crag_wins"],
            "naive_wins": s["naive_wins"],
            "ties": s["ties"],
            "mean_crag_score": s["mean_crag_score"],
            "mean_naive_score": s["mean_naive_score"],
            "score_delta": s["score_delta"],
            "hard_crag_win_rate": s["hard_crag_win_rate"],
            "comparison_json": str(json_path),
            "comparison_md": str(md_path),
        },
    )
