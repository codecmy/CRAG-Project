from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Iterable, Sequence


def _tokens(text: str) -> list[str]:
    cleaned = (text or "").lower().replace("'", "").replace("’", "")
    return re.findall(r"[a-z0-9]+", cleaned)


def normalize_text(text: str) -> str:
    return " ".join(_tokens(text))


def contains_expected(answer: str, expected: Sequence[str]) -> float:
    if not expected:
        return 1.0
    ans = normalize_text(answer)
    hits = sum(1 for e in expected if normalize_text(e) in ans)
    return hits / len(expected)


def exact_or_contains_match(answer: str, reference: str) -> bool:
    a = normalize_text(answer)
    r = normalize_text(reference)
    return bool(r) and (a == r or r in a or a in r)


def abstention_correct(answer: str, should_abstain: bool) -> bool:
    normalized = normalize_text(answer)
    abstained = normalized in {"i dont know", "i do not know"} or normalized.startswith("i dont know")
    return abstained if should_abstain else not abstained


def retrieval_hit_at_k(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return 1.0 if relevant_ids.intersection(retrieved_ids[:k]) else 0.0


def precision_at_k(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int) -> float:
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return sum(1 for x in top if x in relevant_ids) / len(top)


def recall_at_k(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return sum(1 for x in retrieved_ids[:k] if x in relevant_ids) / len(relevant_ids)


def mrr(relevant_ids: set[str], retrieved_ids: Sequence[str]) -> float:
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevance_scores: dict[str, float], retrieved_ids: Sequence[str], k: int) -> float:
    def dcg(ids: Sequence[str]) -> float:
        total = 0.0
        for i, rid in enumerate(ids[:k], start=1):
            rel = float(relevance_scores.get(rid, 0.0))
            total += (2**rel - 1) / math.log2(i + 1)
        return total

    ideal = sorted(relevance_scores.values(), reverse=True)
    ideal_ids = [f"i{i}" for i in range(len(ideal))]
    ideal_scores = {f"i{i}": v for i, v in enumerate(ideal)}
    denom = dcg_ids(ideal_ids, ideal_scores, k)
    if denom == 0:
        return 0.0
    return dcg_ids(retrieved_ids[:k], relevance_scores, k) / denom


def dcg_ids(ids: Sequence[str], relevance_scores: dict[str, float], k: int) -> float:
    total = 0.0
    for i, rid in enumerate(ids[:k], start=1):
        rel = float(relevance_scores.get(rid, 0.0))
        total += (2**rel - 1) / math.log2(i + 1)
    return total


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return vals[0]
    rank = (p / 100) * (len(vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)


def summarize_latency(values_ms: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values_ms if v is not None]
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(vals),
        "p50_ms": round(percentile(vals, 50), 2),
        "p95_ms": round(percentile(vals, 95), 2),
        "p99_ms": round(percentile(vals, 99), 2),
        "mean_ms": round(sum(vals) / len(vals), 2),
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


def tps_from_stream(*, output_text: str, first_token_ms: float | None, total_ms: float | None, output_tokens: int | None = None) -> dict[str, float | int | None]:
    toks = output_tokens if output_tokens is not None else len(_tokens(output_text))
    ttft = first_token_ms
    gen_window_ms = None
    tps = None
    if first_token_ms is not None and total_ms is not None and total_ms > first_token_ms:
        gen_window_ms = total_ms - first_token_ms
        if gen_window_ms > 0:
            tps = toks / (gen_window_ms / 1000.0)
    return {
        "ttft_ms": round(ttft, 2) if ttft is not None else None,
        "total_ms": round(total_ms, 2) if total_ms is not None else None,
        "generation_window_ms": round(gen_window_ms, 2) if gen_window_ms is not None else None,
        "output_tokens_est": toks,
        "tps": round(tps, 3) if tps is not None else None,
    }


def verdict_accuracy(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    confusion: Counter[tuple[str, str]] = Counter()
    for c in cases:
        exp = (c.get("expected_verdict") or "").upper()
        act = (c.get("actual_verdict") or "").upper()
        if not exp:
            continue
        total += 1
        confusion[(exp, act)] += 1
        if exp == act:
            correct += 1
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "confusion": {f"{e}->{a}": n for (e, a), n in sorted(confusion.items())},
    }


def score_band(score: float) -> str:
    if score > 0.7:
        return "high"
    if score < 0.3:
        return "low"
    return "mid"


def aggregate_case_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    by_stage: dict[str, dict[str, int]] = {}
    for r in results:
        stage = r.get("stage", "unknown")
        s = by_stage.setdefault(stage, {"total": 0, "passed": 0})
        s["total"] += 1
        s["passed"] += 1 if r.get("passed") else 0
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_stage": by_stage,
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
    return rows
