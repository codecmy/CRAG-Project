from __future__ import annotations

import os
from pathlib import Path

import pytest

from evals.harness.metrics import load_jsonl

pytestmark = [pytest.mark.live_llm, pytest.mark.integration]


def _enabled():
    return os.getenv("RUN_LIVE_EVALS") == "1"


@pytest.mark.asyncio
async def test_live_golden_qa_subset():
    if not _enabled():
        pytest.skip("Set RUN_LIVE_EVALS=1 to run live API evals")
    import evals.conftest as eval_cfg
    from evals.harness.runner import compute_stream_metrics, run_chat_stream

    base_url = os.getenv("EVAL_BASE_URL", "http://localhost:8000")
    headers = {}
    token = os.getenv("EVAL_AUTH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    cases = [
        c
        for c in load_jsonl(str(Path(__file__).resolve().parents[1] / "datasets" / "golden_qa.jsonl"))
        if "golden" in c.get("tags", [])
    ]
    # only first case by default to limit quota/cost
    for case in cases[:1]:
        result = await run_chat_stream(base_url=base_url, question=case["question"], headers=headers, timeout_s=180)
        metrics = compute_stream_metrics(result)
        eval_cfg.record_eval_metrics(f"test_live_golden_qa_subset[{case['id']}]", metrics)
        assert result.done is not None
        answer = result.answer or (result.done.get("answer") or "")
        assert isinstance(answer, str)
