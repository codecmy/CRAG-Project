from __future__ import annotations

import os
import pytest

# Live end-to-end eval: runs against a deployed/local CRAG API.
# Requires: RUN_LIVE_EVALS=1 and a reachable BASE_URL (default http://localhost:8000)
# Optional: EVAL_AUTH_TOKEN for Bearer auth.

pytestmark = [pytest.mark.live_llm, pytest.mark.integration]


def _enabled():
    return os.getenv("RUN_LIVE_EVALS") == "1"


@pytest.mark.asyncio
async def test_live_smoke_chat_stream(request):
    if not _enabled():
        pytest.skip("Set RUN_LIVE_EVALS=1 to run live API evals")
    import evals.conftest as eval_cfg
    from evals.harness.runner import run_chat_stream, compute_stream_metrics

    base_url = os.getenv("EVAL_BASE_URL", "http://localhost:8000")
    headers = {}
    token = os.getenv("EVAL_AUTH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    result = await run_chat_stream(base_url=base_url, question="What is this document about?", headers=headers, timeout_s=180)
    metrics = compute_stream_metrics(result)
    eval_cfg.record_eval_metrics("test_live_smoke_chat_stream", metrics)
    assert result.done is not None
    assert (result.answer or result.done.get("answer"))
    assert metrics["total_ms"] is not None
    # TTFT should exist when answer streamed
    if result.answer:
        assert metrics["ttft_ms"] is not None
        assert metrics["ttft_ms"] >= 0
