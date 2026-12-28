from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from evals.harness.metrics import tps_from_stream


@dataclass
class StreamResult:
    answer: str
    done: dict[str, Any] | None
    events: list[dict[str, Any]]
    ttft_ms: float | None
    first_status_ms: float | None
    total_ms: float
    status_codes: list[int]


async def run_chat_stream(
    *,
    base_url: str,
    question: str,
    thread_id: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 120.0,
) -> StreamResult:
    payload = {"question": question}
    if thread_id:
        payload["thread_id"] = thread_id
    started = time.perf_counter()
    first_token_ms: float | None = None
    first_status_ms: float | None = None
    answer_parts: list[str] = []
    events: list[dict[str, Any]] = []
    done: dict[str, Any] | None = None
    status_codes: list[int] = []

    async with httpx.AsyncClient(base_url=base_url, timeout=timeout_s, headers=headers) as client:
        async with client.stream("POST", "/api/v1/chat/stream", json=payload) as res:
            status_codes.append(res.status_code)
            res.raise_for_status()
            event_name = None
            data_lines: list[str] = []
            async for line in res.aiter_lines():
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_lines.append(line.split(":", 1)[1].strip())
                elif line == "":
                    if not data_lines:
                        event_name = None
                        continue
                    data = json.loads("\n".join(data_lines))
                    events.append({"event": event_name, "data": data})
                    if event_name == "status" and first_status_ms is None:
                        first_status_ms = (time.perf_counter() - started) * 1000
                    if event_name == "token":
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                        answer_parts.append(data.get("text", ""))
                    if event_name == "done":
                        done = data
                    event_name = None
                    data_lines = []

    total_ms = (time.perf_counter() - started) * 1000
    return StreamResult(
        answer="".join(answer_parts),
        done=done,
        events=events,
        ttft_ms=first_token_ms,
        first_status_ms=first_status_ms,
        total_ms=total_ms,
        status_codes=status_codes,
    )


def compute_stream_metrics(result: StreamResult) -> dict[str, Any]:
    output = result.answer or ((result.done or {}).get("answer") or "")
    metrics = tps_from_stream(output_text=output, first_token_ms=result.ttft_ms, total_ms=result.total_ms)
    metrics["first_status_ms"] = round(result.first_status_ms, 2) if result.first_status_ms is not None else None
    # also expose server-reported timings if present
    server = (result.done or {}).get("timings") or {}
    metrics["server_timings"] = server
    return metrics
