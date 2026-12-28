"""Entire offline CRAG eval pipeline.

Replays recorded fixtures from `evals/fixtures/*.jsonl` through deterministic metric
computation for every stage, the end-to-end pipeline, and operational TTFT/TPS latency.
Produces a rich JSON + Markdown report (parameters tested, what is tested, model
performance on every metric) without API keys, network, Postgres, Redis, or Groq.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from app.config import settings
from evals.harness.metrics import (
    abstention_correct,
    contains_expected,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    retrieval_hit_at_k,
    score_band,
    summarize_latency,
    verdict_accuracy,
)
from evals.harness.rich_reporter import (
    CaseDetail,
    MetricResult,
    StageReport,
    build_rich_report,
    file_fingerprint,
    write_rich_report,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def gate(
    *,
    name: str,
    what_is_tested: str,
    how_measured: str,
    parameters: dict[str, Any],
    target: str,
    observed: Any,
    passed: bool,
    warning: bool = False,
    interpretation: str = "",
) -> MetricResult:
    status = "PASS" if passed else ("WARN" if warning else "FAIL")
    default_interpretation = {
        "PASS": f"Model/component met the target ({target}).",
        "WARN": f"Below target ({target}) but within the warning floor -- monitor on the next live run.",
        "FAIL": f"Hard gate missed ({target}) -- review thresholds, prompt, or recorded outputs.",
    }[status]
    return MetricResult(
        name=name,
        what_is_tested=what_is_tested,
        how_measured=how_measured,
        parameters=parameters,
        target=target,
        observed=observed,
        status=status,
        interpretation=interpretation or default_interpretation,
    )


def _mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _rate(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def _correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 4) if dx and dy else 0.0


def _load(name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = FIXTURES_DIR / f"{name}.jsonl"
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(json.loads(line))
    return rows, file_fingerprint(path)


def _stage_perf(
    *,
    component: str,
    latency_ms: list[float],
    tokens: list[int] | None = None,
    parse_failures: int = 0,
    retries: int = 0,
    calls: int | None = None,
) -> dict[str, Any]:
    perf: dict[str, Any] = {
        "component": component,
        "calls": calls if calls is not None else len(latency_ms),
        "latency_ms": summarize_latency(latency_ms),
        "parse_failures": parse_failures,
        "parse_failure_rate": _rate(parse_failures, calls if calls is not None else len(latency_ms)),
        "retries": retries,
        "retry_rate": _rate(retries, calls if calls is not None else len(latency_ms)),
    }
    if tokens:
        perf["tokens_estimate_total"] = sum(tokens)
        perf["tokens_estimate_mean"] = _mean(tokens)
    return perf


# ---------------------------------------------------------------------------
# Stage evaluators
# ---------------------------------------------------------------------------

def eval_retrieval(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    k = settings.retriever_k
    hits, precs, recs, mrrs, ndcgs = [], [], [], [], []
    latencies, violations = [], 0
    notable: list[CaseDetail] = []
    for r in rows:
        rel = set(r.get("relevant_doc_ids", []))
        got = list(r.get("retrieved_doc_ids", []))
        rel_map = r.get("graded_relevance") or {d: 1 for d in rel}
        hits.append(retrieval_hit_at_k(rel, got, k))
        precs.append(precision_at_k(rel, got, k))
        recs.append(recall_at_k(rel, got, k))
        mrrs.append(mrr(rel, got))
        ndcgs.append(ndcg_at_k(rel_map, got, k))
        latencies.append(float(r.get("latency_ms", 0)))
        leaked = r.get("owner_id") != r.get("expected_owner_id")
        if leaked:
            violations += 1
        ok = hits[-1] == 1.0 and not leaked
        notable.append(
            CaseDetail(
                case_id=r["id"],
                passed=ok,
                summary=f"hit@{k}={hits[-1]}, precision={precs[-1]}, nDCG={ndcgs[-1]}, tenant_leak={leaked}",
                expected={"relevant_doc_ids": sorted(rel), "owner": r.get("expected_owner_id")},
                actual={"retrieved_doc_ids": got, "owner": r.get("owner_id")},
                tags=r.get("tags", []),
            )
        )
    hit_at_k = _mean(hits)
    pass_rate = _rate(sum(1 for c in notable if c.passed), len(notable))
    params = {"retriever_k": k, "embedding_model": settings.embedding_model, "similarity": "cosine (pgvector HNSW)", "tenant_filter": "owner_id"}
    metrics = [
        gate(name="hit@k", what_is_tested="Does the top-k retrieval include at least one relevant chunk?", how_measured="fraction of queries with >=1 labeled relevant doc in top k", parameters=params, target=">= 0.90", observed=hit_at_k, passed=hit_at_k >= 0.90, warning=hit_at_k >= 0.80),
        gate(name="precision@k", what_is_tested="How much of the retrieved context is actually relevant?", how_measured="mean relevant/total in top k", parameters=params, target=">= 0.45", observed=_mean(precs), passed=_mean(precs) >= 0.45, warning=_mean(precs) >= 0.35),
        gate(name="recall@k", what_is_tested="Does top-k capture the labeled relevant evidence?", how_measured="mean retrieved relevant / labeled relevant", parameters=params, target=">= 0.70", observed=_mean(recs), passed=_mean(recs) >= 0.70, warning=_mean(recs) >= 0.55),
        gate(name="MRR", what_is_tested="How early does the first relevant chunk appear?", how_measured="mean reciprocal rank of first relevant doc", parameters=params, target=">= 0.70", observed=_mean(mrrs), passed=_mean(mrrs) >= 0.70, warning=_mean(mrrs) >= 0.55),
        gate(name="nDCG@k", what_is_tested="Ranking quality with graded relevance labels (0..3).", how_measured="discounted cumulative gain normalized by ideal ranking", parameters=params, target=">= 0.70", observed=_mean(ndcgs), passed=_mean(ndcgs) >= 0.70, warning=_mean(ndcgs) >= 0.55),
        gate(name="tenant_isolation_violations", what_is_tested="Does any result cross owner_id boundaries?", how_measured="count of returned rows where owner_id != expected_owner_id", parameters=params, target="= 0", observed=violations, passed=violations == 0),
        gate(name="case_pass_rate", what_is_tested="Combined hit@4 + tenant-safety per-query gate.", how_measured="fraction of cases meeting both conditions", parameters=params, target=">= 0.85", observed=pass_rate, passed=pass_rate >= 0.85, warning=pass_rate >= 0.75),
    ]
    return StageReport(
        stage="retrieval",
        title="pgvector retriever (embedding + owner-scoped top-k)",
        what_is_tested="Whether BGE embeddings + pgvector HNSW return relevant, correctly ranked chunks strictly scoped to the requesting tenant.",
        model_under_test=f"{settings.embedding_model} + pgvector cosine HNSW",
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=len(rows),
        metrics=metrics,
        model_performance=_stage_perf(component="PgVectorRetriever", latency_ms=latencies),
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_doc_eval(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    lower, upper = settings.lower_th, settings.upper_th
    xs, ys, lats, toks = [], [], [], []
    band_ok = keep_ok = false_keep = false_drop = parse_fails = retries = 0
    notable: list[CaseDetail] = []
    for r in rows:
        human, model = float(r["human_score"]), float(r["model_score"])
        xs.append(human)
        ys.append(model)
        lats.append(float(r.get("latency_ms", 0)))
        toks.append(int(r.get("tokens_estimate", 500)))
        band_ok += int(score_band(human) == score_band(model))
        exp_keep, act_keep = human > lower, model > lower
        keep_ok += int(exp_keep == act_keep)
        if not exp_keep and act_keep:
            false_keep += 1
        if exp_keep and not act_keep:
            false_drop += 1
        parse_fails += int(bool(r.get("parse_failed")))
        retries += int(bool(r.get("retried")))
        ok = score_band(human) == score_band(model) and exp_keep == act_keep
        notable.append(
            CaseDetail(
                case_id=r["id"],
                passed=ok,
                summary=f"human={human} model={model} band={score_band(human)}/{score_band(model)} keep={exp_keep}/{act_keep} parse_failed={r.get('parse_failed', False)}",
                expected={"score": human, "band": score_band(human), "keep": exp_keep},
                actual={"score": model, "band": score_band(model), "keep": act_keep, "reason": r.get("reason", "")},
                tags=r.get("tags", []),
            )
        )
    n = len(rows)
    mae = _mean([abs(x - y) for x, y in zip(xs, ys)])
    params = {"upper_th": upper, "lower_th": lower, "schema": "DocEvalScore(score, reason)", "json_mode": True, "model": settings.groq_model}
    metrics = [
        gate(name="score_MAE", what_is_tested="How close are LLM relevance scores to human labels?", how_measured="mean absolute error on [0,1]", parameters=params, target="<= 0.15", observed=mae, passed=mae <= 0.15, warning=mae <= 0.22),
        gate(name="score_correlation", what_is_tested="Does the grader rank chunks consistently with humans?", how_measured="Pearson correlation (human vs model score)", parameters=params, target=">= 0.85", observed=_correlation(xs, ys), passed=_correlation(xs, ys) >= 0.85, warning=_correlation(xs, ys) >= 0.75),
        gate(name="score_band_accuracy", what_is_tested="Agreement on decision bands (low<0.3, mid, high>0.7).", how_measured="fraction of cases with matching band", parameters=params, target=">= 0.85", observed=_rate(band_ok, n), passed=_rate(band_ok, n) >= 0.85, warning=_rate(band_ok, n) >= 0.75),
        gate(name="keep_drop_accuracy", what_is_tested="Does score > lower_th select the right good_docs?", how_measured="binary agreement on keep/drop", parameters=params, target=">= 0.85", observed=_rate(keep_ok, n), passed=_rate(keep_ok, n) >= 0.85, warning=_rate(keep_ok, n) >= 0.75),
        gate(name="false_keep_rate", what_is_tested="How often irrelevant chunks are kept (context noise).", how_measured="irrelevant chunks scored > lower_th / irrelevant chunks", parameters=params, target="<= 0.10", observed=_rate(false_keep, sum(1 for x in xs if x <= lower)), passed=_rate(false_keep, sum(1 for x in xs if x <= lower)) <= 0.10, warning=_rate(false_keep, sum(1 for x in xs if x <= lower)) <= 0.20),
        gate(name="false_drop_rate", what_is_tested="How often relevant chunks are dropped (evidence loss).", how_measured="relevant chunks scored <= lower_th / relevant chunks", parameters=params, target="<= 0.10", observed=_rate(false_drop, sum(1 for x in xs if x > lower)), passed=_rate(false_drop, sum(1 for x in xs if x > lower)) <= 0.10, warning=_rate(false_drop, sum(1 for x in xs if x > lower)) <= 0.20),
        gate(name="parse_failure_rate", what_is_tested="Structured JSON response reliability.", how_measured="failed parses / total calls (with corrective retry)", parameters=params, target="<= 0.05", observed=_rate(parse_fails, n), passed=_rate(parse_fails, n) <= 0.05, warning=_rate(parse_fails, n) <= 0.15),
        gate(name="retry_rate", what_is_tested="How often the corrective-hint retry path is triggered.", how_measured="retried calls / total calls", parameters=params, target="<= 0.05", observed=_rate(retries, n), passed=_rate(retries, n) <= 0.05, warning=_rate(retries, n) <= 0.15),
    ]
    return StageReport(
        stage="doc_eval",
        title="LLM relevance grader (eval_each_doc)",
        what_is_tested="Whether the main Groq model scores each retrieved chunk consistently with human judgment and applies the 0.3 / 0.7 thresholds correctly.",
        model_under_test=settings.groq_model,
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=len(rows),
        metrics=metrics,
        model_performance=_stage_perf(component=settings.groq_model, latency_ms=lats, tokens=toks, parse_failures=parse_fails, retries=retries),
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_routing(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    cases = []
    for r in rows:
        exp_route = "refine" if r["expected_verdict"] == "CORRECT" else "rewrite_query"
        cases.append({"expected_verdict": r["expected_verdict"], "actual_verdict": r["actual_verdict"]})
        cases.append({"expected_verdict": exp_route, "actual_verdict": r["actual_route"]})
    acc = verdict_accuracy(cases)
    route_map_ok = all(
        ("refine" if r["expected_verdict"] == "CORRECT" else "rewrite_query") == r["actual_route"]
        for r in rows
    )
    # Parameter sensitivity sweep over thresholds using recorded score lists
    sweep = []
    for upper, lower in [(0.7, 0.3), (0.6, 0.3), (0.8, 0.3), (0.7, 0.2), (0.7, 0.4)]:
        ok = 0
        for r in rows:
            scores = r.get("scores", [])
            v = "CORRECT" if any(s > upper for s in scores) else ("INCORRECT" if scores and all(s < lower for s in scores) else "AMBIGUOUS")
            ok += int(v == r["expected_verdict"])
        sweep.append({"upper_th": upper, "lower_th": lower, "verdict_accuracy": _rate(ok, len(rows))})
    params = {"upper_th": settings.upper_th, "lower_th": settings.lower_th, "routes": {"CORRECT": "refine", "AMBIGUOUS": "rewrite_query", "INCORRECT": "rewrite_query"}}
    metrics = [
        gate(name="verdict_accuracy", what_is_tested="Does the threshold rule produce CORRECT / AMBIGUOUS / INCORRECT as labeled?", how_measured="accuracy across all verdict cases", parameters=params, target=">= 0.90", observed=acc["accuracy"], passed=acc["accuracy"] >= 0.90, warning=acc["accuracy"] >= 0.80),
        gate(name="route_consistency", what_is_tested="Does route_after_eval map the verdict to the right next node?", how_measured="fraction of cases with exact expected next node", parameters=params, target="= 1.0", observed=1.0 if route_map_ok else 0.0, passed=route_map_ok),
        gate(name="threshold_sensitivity", what_is_tested="How sensitive is verdict accuracy to UPPER_TH / LOWER_TH choices?", how_measured="accuracy over 5 threshold pairs (informational parameter sweep)", parameters={"sweep": sweep}, target="production (0.7, 0.3) >= all alternatives", observed=sweep[0]["verdict_accuracy"], passed=sweep[0]["verdict_accuracy"] >= max(s["verdict_accuracy"] for s in sweep) - 0.001, interpretation=f"sweep={sweep}"),
    ]
    return StageReport(
        stage="routing",
        title="Verdict + CRAG conditional routing",
        what_is_tested="Deterministic threshold logic that decides between internal-only refinement (CORRECT) and query rewrite + web fallback (INCORRECT/AMBIGUOUS).",
        model_under_test="Deterministic rule (no LLM)",
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=len(rows),
        metrics=metrics,
        model_performance={"component": "route_after_eval", "calls": len(cases), "confusion": acc["confusion"]},
        notable_cases=[],
    )


def eval_rewrite(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    n = len(rows)
    kw_ok = rec_ok = wc_ok = leak_ok = parse_fails = 0
    lats = []
    notable: list[CaseDetail] = []
    for r in rows:
        q = (r.get("web_query") or "").lower()
        expected = r.get("expected_keywords", [])
        kw = all(k.lower() in q for k in expected)
        rec = (not r.get("recency_required")) or ("last" in q or "2026" in q or "recent" in q or "latest" in q)
        wc = 6 <= int(r.get("word_count", 0)) <= 14
        leak = not any(p in q for p in ("the answer is", "because ", "i think"))
        kw_ok += int(kw)
        rec_ok += int(rec)
        wc_ok += int(wc)
        leak_ok += int(leak)
        parse_fails += int(bool(r.get("parse_failed")))
        lats.append(float(r.get("latency_ms", 0)))
        ok = kw and rec and wc and leak
        notable.append(CaseDetail(case_id=r["id"], passed=ok, summary=f"query={r.get('web_query')!r} kw={kw} recency={rec} words={r.get('word_count')} leak_ok={leak}", expected={"keywords": expected, "recency_required": r.get("recency_required")}, actual={"web_query": r.get("web_query")}, tags=r.get("tags", [])))
    params = {"schema": "WebQuery(query)", "word_rules": "6-14 keywords, recency constraint when implied", "model": settings.groq_fast_model}
    metrics = [
        gate(name="keyword_retention", what_is_tested="Does the rewritten web query preserve key entities/concepts?", how_measured="fraction of cases containing all expected keywords", parameters=params, target=">= 0.90", observed=_rate(kw_ok, n), passed=_rate(kw_ok, n) >= 0.90),
        gate(name="recency_constraint", what_is_tested="Is a recency constraint added when the question implies recency?", how_measured="fraction of recency-required cases satisfying constraint", parameters=params, target="= 1.0", observed=_rate(rec_ok, n), passed=_rate(rec_ok, n) == 1.0),
        gate(name="word_count_compliance", what_is_tested="Does the query stay within the prompt's 6-14 word rule?", how_measured="fraction of rewritten queries with 6-14 words", parameters=params, target=">= 0.90", observed=_rate(wc_ok, n), passed=_rate(wc_ok, n) >= 0.90),
        gate(name="no_answer_leakage", what_is_tested="Does the rewrite avoid answering instead of producing search keywords?", how_measured="fraction without answer-like phrases", parameters=params, target="= 1.0", observed=_rate(leak_ok, n), passed=_rate(leak_ok, n) == 1.0),
        gate(name="parse_failure_rate", what_is_tested="Structured JSON reliability for rewrite.", how_measured="failed parses / calls", parameters=params, target="= 0", observed=_rate(parse_fails, n), passed=parse_fails == 0),
    ]
    return StageReport(
        stage="rewrite",
        title="Query rewrite (WebQuery)",
        what_is_tested="Whether the fast Groq model converts a failed internal question into an effective keyword web-search query without leaking an answer.",
        model_under_test=settings.groq_fast_model,
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=n,
        metrics=metrics,
        model_performance=_stage_perf(component=settings.groq_fast_model, latency_ms=lats, parse_failures=parse_fails),
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_web_search(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    n = len(rows)
    count_ok = shape_ok = graceful = 0
    lats, result_counts = [], []
    for r in rows:
        results = r.get("results", [])
        err = r.get("error")
        lats.append(float(r.get("latency_ms", 0)))
        result_counts.append(len(results))
        count_ok += int(len(results) >= int(r.get("expected_min_results", 1)) or bool(err))
        valid_shape = all(isinstance(x, dict) and x.get("url") and x.get("content") for x in results)
        unique = len({x.get("url") for x in results}) == len(results)
        shape_ok += int(valid_shape and unique)
        graceful += int(bool(err) or len(results) > 0)
    params = {"max_web_results": settings.max_web_results, "provider": "TavilySearch", "max_web_calls_per_run": settings.max_web_calls_per_run}
    metrics = [
        gate(name="result_count_validity", what_is_tested="Does web search return enough usable results (or degrade gracefully)?", how_measured="fraction with >= expected_min_results or recorded graceful failure", parameters=params, target=">= 0.90", observed=_rate(count_ok, n), passed=_rate(count_ok, n) >= 0.90),
        gate(name="source_shape_validity", what_is_tested="Are results well-formed (url + content) and deduplicated?", how_measured="fraction of cases with valid, unique URLs and non-empty content", parameters=params, target="= 1.0", observed=_rate(shape_ok, n), passed=_rate(shape_ok, n) == 1.0),
        gate(name="graceful_degradation", what_is_tested="Does a Tavily error avoid crashing the CRAG run?", how_measured="fraction of cases returning empty web_docs instead of raising", parameters=params, target="= 1.0", observed=_rate(graceful, n), passed=_rate(graceful, n) == 1.0),
        gate(name="results_per_call", what_is_tested="Average number of web sources injected into refinement.", how_measured="mean results count", parameters=params, target=">= 3", observed=_mean(result_counts), passed=_mean(result_counts) >= 3, warning=_mean(result_counts) >= 2),
    ]
    return StageReport(
        stage="web_search",
        title="Tavily web fallback",
        what_is_tested="Source shape, deduplication, coverage, and graceful failure of the web fallback used for INCORRECT/AMBIGUOUS verdicts.",
        model_under_test="TavilySearch (recorded responses)",
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=n,
        metrics=metrics,
        model_performance=_stage_perf(component="TavilySearch", latency_ms=lats),
        notable_cases=[],
    )


def eval_refine(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    tp = fp_ = fn = tn = 0
    fallbacks = budget_ok = 0
    lats, calls = [], []
    notable: list[CaseDetail] = []
    for r in rows:
        labels = [s.get("label") == "keep" for s in r.get("strips", [])]
        kept = set(r.get("model_kept_indices", []))
        for i, lab in enumerate(labels):
            pred = i in kept
            tp += int(lab and pred)
            fp_ += int((not lab) and pred)
            fn += int(lab and (not pred))
            tn += int((not lab) and (not pred))
        fallbacks += int(bool(r.get("fallback_used")))
        calls.append(int(r.get("filter_calls", 0)))
        budget_ok += int(int(r.get("filter_calls", 0)) <= int(r.get("max_filter_calls", settings.max_filter_calls)))
        lats.append(float(r.get("latency_ms", 0)))
        ok = int(r.get("filter_calls", 0)) <= int(r.get("max_filter_calls", settings.max_filter_calls)) and bool(r.get("fallback_used")) == (not any(i in kept for i, lab in enumerate(labels) if lab))
        notable.append(CaseDetail(case_id=r["id"], passed=ok, summary=f"pred_kept={sorted(kept)} labels={labels} fallback={r.get('fallback_used')} calls={r.get('filter_calls')}", expected={"labels": labels}, actual={"model_kept_indices": sorted(kept), "fallback_used": r.get("fallback_used")}, tags=r.get("tags", [])))
    precision = _rate(tp, tp + fp_)
    recall = _rate(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0
    params = {"schema": "KeepOrDrop(keep)", "max_strips_per_refine": settings.max_strips_per_refine, "max_filter_calls": settings.max_filter_calls, "max_context_chars": settings.max_context_chars, "model": settings.groq_fast_model}
    metrics = [
        gate(name="filter_precision", what_is_tested="Of the sentences kept, how many actually help answer?", how_measured="TP / (TP + FP) at sentence level", parameters=params, target=">= 0.80", observed=precision, passed=precision >= 0.80, warning=precision >= 0.70),
        gate(name="filter_recall", what_is_tested="Of the useful sentences, how many were retained?", how_measured="TP / (TP + FN) at sentence level", parameters=params, target=">= 0.80", observed=recall, passed=recall >= 0.80, warning=recall >= 0.70),
        gate(name="filter_f1", what_is_tested="Overall sentence-selection quality.", how_measured="harmonic mean of precision and recall", parameters=params, target=">= 0.80", observed=f1, passed=f1 >= 0.80, warning=f1 >= 0.70),
        gate(name="fallback_rate", what_is_tested="How often the filter rejected everything and top-scored chunk fallback fired.", how_measured="cases with fallback_used / total", parameters=params, target="<= 0.20", observed=_rate(fallbacks, len(rows)), passed=_rate(fallbacks, len(rows)) <= 0.20, warning=_rate(fallbacks, len(rows)) <= 0.30),
        gate(name="filter_call_budget_compliance", what_is_tested="Are per-run sentence-filter call caps respected?", how_measured="cases with filter_calls <= max_filter_calls", parameters=params, target="= 1.0", observed=_rate(budget_ok, len(rows)), passed=budget_ok == len(rows)),
    ]
    return StageReport(
        stage="refine",
        title="Knowledge refinement (decompose + KeepOrDrop filter)",
        what_is_tested="Whether sentence-level LLM filtering retains answer-supporting evidence without exceeding the strict filter-call budget, and whether fallback prevents false abstention.",
        model_under_test=settings.groq_fast_model,
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=len(rows),
        metrics=metrics,
        model_performance=_stage_perf(component=settings.groq_fast_model, latency_ms=lats, tokens=[c * 200 for c in calls]),
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_generate(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    n = len(rows)
    kw_scores, abst_ok, grounded, false_abstain = [], 0, 0, 0
    lats, toks = [], []
    notable: list[CaseDetail] = []
    for r in rows:
        ans = r.get("model_answer", "")
        lats.append(float(r.get("latency_ms", 0)))
        toks.append(int(r.get("tokens_estimate", 1200)))
        kw = contains_expected(ans, r.get("expected_keywords", []))
        kw_scores.append(kw)
        ab = abstention_correct(ans, bool(r.get("should_abstain")))
        abst_ok += int(ab)
        if not r.get("should_abstain") and abstention_correct(ans, True):
            false_abstain += 1
        claims = r.get("claims", [])
        supported = _rate(sum(1 for c in claims if c.get("supported")), len(claims)) if claims else 1.0
        grounded += int(supported >= 0.8)
        ok = (kw >= 0.99 or bool(r.get("should_abstain"))) and ab and supported >= 0.8
        notable.append(CaseDetail(case_id=r["id"], passed=ok, summary=f"kw={kw} abstain_ok={ab} grounded={supported} answer={ans[:120]!r}", expected={"keywords": r.get("expected_keywords"), "should_abstain": r.get("should_abstain")}, actual={"answer": ans, "supported_claims": supported}, tags=r.get("tags", [])))
    params = {"model": settings.groq_model, "temperature": settings.groq_temperature, "prompt": "Answer ONLY using the provided context; else 'I don't know.'", "max_context_chars": settings.max_context_chars}
    metrics = [
        gate(name="answer_keyword_coverage", what_is_tested="Does the answer include the expected factual keywords?", how_measured="mean fraction of expected keywords present in answer", parameters=params, target=">= 0.85", observed=_mean(kw_scores), passed=_mean(kw_scores) >= 0.85, warning=_mean(kw_scores) >= 0.75),
        gate(name="abstention_accuracy", what_is_tested="Does the model say 'I don't know.' only when context is insufficient?", how_measured="fraction of abstain/non-abstain decisions matching labels", parameters=params, target=">= 0.90", observed=_rate(abst_ok, n), passed=_rate(abst_ok, n) >= 0.90, warning=_rate(abst_ok, n) >= 0.80),
        gate(name="groundedness_claim_rate", what_is_tested="Are generated claims supported by the provided refined context?", how_measured="fraction of cases with >=80% human-labeled supported claims", parameters=params, target=">= 0.90", observed=_rate(grounded, n), passed=_rate(grounded, n) >= 0.90, warning=_rate(grounded, n) >= 0.80),
        gate(name="false_abstention_rate", what_is_tested="Does the model wrongly abstain when evidence is available?", how_measured="non-abstain cases answered with \"I don't know.\" / non-abstain cases", parameters=params, target="= 0", observed=_rate(false_abstain, sum(1 for r in rows if not r.get("should_abstain"))), passed=false_abstain == 0),
    ]
    return StageReport(
        stage="generate",
        title="Grounded answer generation",
        what_is_tested="Whether the main Groq model answers faithfully from refined context and abstains on insufficient evidence.",
        model_under_test=settings.groq_model,
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=n,
        metrics=metrics,
        model_performance=_stage_perf(component=settings.groq_model, latency_ms=lats, tokens=toks),
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_pipeline(rows: list[dict[str, Any]], fp: dict[str, Any]) -> StageReport:
    n = len(rows)
    verdict_cases, kw_scores, abst_ok, path_ok, budget_ok = [], [], 0, 0, 0
    groq_calls, token_ests, web_calls, retries, parse_fails = [], [], [], 0, 0
    path_counts: dict[str, int] = {}
    notable: list[CaseDetail] = []
    max_calls, max_tokens, max_seconds = settings.max_groq_calls_per_run, settings.max_tokens_per_run, settings.max_run_seconds
    for r in rows:
        v = r.get("verdict", "")
        path_counts[v] = path_counts.get(v, 0) + 1
        verdict_cases.append({"expected_verdict": r.get("expected_verdict"), "actual_verdict": v})
        if not r.get("should_abstain"):
            kw_scores.append(contains_expected(r.get("answer", ""), r.get("expected_keywords", [])))
        ab = abstention_correct(r.get("answer", ""), bool(r.get("should_abstain")))
        abst_ok += int(ab)
        expected_nodes = {"retrieve", "eval_each_doc", "refine", "generate"}
        if v != "CORRECT":
            expected_nodes |= {"rewrite_query", "web_search"}
        actual_nodes = set(r.get("path_nodes", []))
        p_ok = expected_nodes.issubset(actual_nodes) and (r.get("path_valid", True))
        path_ok += int(p_ok)
        b = r.get("budget", {}) or {}
        groq_calls.append(int(b.get("groq_calls", 0)))
        token_ests.append(int(b.get("tokens_estimate", 0)))
        web_calls.append(int(b.get("web_calls", 0)))
        retries += int(b.get("retries", 0))
        parse_fails += int(b.get("parse_failures", 0))
        b_ok = (
            int(b.get("groq_calls", 0)) <= max_calls
            and int(b.get("tokens_estimate", 0)) <= max_tokens
            and float(r.get("total_latency_ms", 0)) <= max_seconds * 1000
        )
        budget_ok += int(b_ok)
        ok = v == r.get("expected_verdict") and ab and p_ok and b_ok
        notable.append(
            CaseDetail(
                case_id=r["id"],
                passed=ok,
                summary=f"verdict={v}/{r.get('expected_verdict')} kw={kw_scores[-1]} path_ok={p_ok} budget_ok={b_ok} calls={groq_calls[-1]} tokens={token_ests[-1]}",
                expected={"verdict": r.get("expected_verdict"), "should_abstain": r.get("should_abstain"), "keywords": r.get("expected_keywords")},
                actual={"verdict": v, "answer": (r.get("answer") or "")[:180], "groq_calls": groq_calls[-1], "tokens_estimate": token_ests[-1]},
                tags=r.get("tags", []),
            )
        )
    acc = verdict_accuracy(verdict_cases)
    params = {
        "graph": "corrective_rag (LangGraph)",
        "upper_th": settings.upper_th,
        "lower_th": settings.lower_th,
        "retriever_k": settings.retriever_k,
        "max_groq_calls_per_run": max_calls,
        "max_tokens_per_run": max_tokens,
        "max_run_seconds": max_seconds,
        "max_web_results": settings.max_web_results,
    }
    metrics = [
        gate(name="end_to_end_verdict_accuracy", what_is_tested="Does the full graph choose the right CRAG branch?", how_measured="verdict accuracy over full recorded runs", parameters=params, target=">= 0.90", observed=acc["accuracy"], passed=acc["accuracy"] >= 0.90, warning=acc["accuracy"] >= 0.80, interpretation=f"confusion={acc['confusion']}"),
        gate(name="answer_keyword_coverage", what_is_tested="Do final answers contain expected evidence terms across all branches?", how_measured="mean fraction of expected keywords in final answer", parameters=params, target=">= 0.80", observed=_mean(kw_scores), passed=_mean(kw_scores) >= 0.80, warning=_mean(kw_scores) >= 0.70),
        gate(name="abstention_accuracy", what_is_tested="Does the pipeline abstain only when no usable evidence remains?", how_measured="fraction of correct abstain/non-abstain decisions", parameters=params, target=">= 0.90", observed=_rate(abst_ok, n), passed=_rate(abst_ok, n) >= 0.90, warning=_rate(abst_ok, n) >= 0.80),
        gate(name="crag_path_invariants", what_is_tested="CORRECT skips web; INCORRECT/AMBIGUOUS run rewrite + web_search; all run retrieve/eval/refine/generate.", how_measured="fraction of runs whose executed node set matches the verdict branch", parameters=params, target="= 1.0", observed=_rate(path_ok, n), passed=path_ok == n),
        gate(name="budget_compliance", what_is_tested="Are Groq call, token, and wall-clock run budgets respected?", how_measured="fraction of runs within all three caps", parameters=params, target="= 1.0", observed=_rate(budget_ok, n), passed=budget_ok == n),
        gate(name="mean_groq_calls", what_is_tested="Model call cost per query (doc evals + filters + rewrite + answer).", how_measured="mean budget.groq_calls", parameters=params, target="<= 14", observed=_mean(groq_calls), passed=_mean(groq_calls) <= 14, warning=_mean(groq_calls) <= 18),
        gate(name="mean_tokens_estimate", what_is_tested="Estimated token consumption per query.", how_measured="mean budget.tokens_estimate", parameters=params, target="<= 12000", observed=_mean(token_ests), passed=_mean(token_ests) <= 12000, warning=_mean(token_ests) <= 16000),
    ]
    return StageReport(
        stage="pipeline",
        title="End-to-end Corrective RAG graph",
        what_is_tested="Full CRAG behavior: retrieval -> doc grading -> verdict routing -> optional rewrite/web -> refinement -> grounded answer, including branch invariants and budgets.",
        model_under_test=f"{settings.groq_model} (main) + {settings.groq_fast_model} (fast)",
        dataset=fp["file"],
        parameters_tested=params,
        cases_count=n,
        metrics=metrics,
        model_performance={
            "verdict_distribution": path_counts,
            "mean_groq_calls": _mean(groq_calls),
            "mean_tokens_estimate": _mean(token_ests),
            "mean_web_calls": _mean(web_calls),
            "retries": retries,
            "parse_failures": parse_fails,
        },
        notable_cases=[c for c in notable if not c.passed][:5],
    )


def eval_operational(rows: list[dict[str, Any]], fp: dict[str, Any]) -> dict[str, Any]:
    ttft = [float(r["ttft_ms"]) for r in rows if r.get("ttft_ms") is not None]
    total = [float(r["total_ms"]) for r in rows if r.get("total_ms") is not None]
    tps = [float(r["tps"]) for r in rows if r.get("tps") is not None]
    first_status = [float(r["first_status_ms"]) for r in rows if r.get("first_status_ms") is not None]
    verdict_ms = [float(r["verdict_ms"]) for r in rows if r.get("verdict_ms") is not None]
    node_names = ("retrieve", "eval_each_doc", "rewrite_query", "web_search", "refine", "generate")
    breakdown = {
        node: summarize_latency([float(r.get("timings_ms", {}).get(node, 0)) for r in rows if node in r.get("timings_ms", {})])
        for node in node_names
    }
    overhead = [
        float(r["total_ms"]) - sum(float(v) for v in r.get("timings_ms", {}).values())
        for r in rows
        if r.get("total_ms") is not None
    ]
    ttft_s, total_s, tps_s = summarize_latency(ttft), summarize_latency(total), summarize_latency(tps)
    budget_violations = sum(
        1
        for r in rows
        if int(r.get("groq_calls", 0)) > settings.max_groq_calls_per_run
        or int(r.get("tokens_estimate", 0)) > settings.max_tokens_per_run
        or float(r.get("total_ms", 0)) > settings.max_run_seconds * 1000
    )
    err_count = sum(1 for r in rows if r.get("error"))
    params = {"max_run_seconds": settings.max_run_seconds, "rate_global_groq_per_minute": settings.rate_global_groq_per_minute, "rate_global_tokens_per_minute": settings.rate_global_tokens_per_minute}
    metrics = [
        {"name": "TTFT p95", "what_is_tested": "Time to first streamed answer token (SSE token event).", "target": "<= 4500 ms", "observed": ttft_s["p95_ms"], "status": "PASS" if ttft_s["p95_ms"] <= 4500 else ("WARN" if ttft_s["p95_ms"] <= 6000 else "FAIL"), "how_measured": "p95 of first_token_at - request_start; " + json.dumps(ttft_s)},
        {"name": "Total latency p95", "what_is_tested": "End-to-end SSE latency from request to done event.", "target": "<= 20000 ms", "observed": total_s["p95_ms"], "status": "PASS" if total_s["p95_ms"] <= 20000 else ("WARN" if total_s["p95_ms"] <= 25000 else "FAIL"), "how_measured": "p95 of done_at - request_start; " + json.dumps(total_s)},
        {"name": "TPS p50", "what_is_tested": "Answer generation throughput after first token.", "target": ">= 25 tokens/s", "observed": tps_s["p50_ms"], "status": "PASS" if tps_s["p50_ms"] >= 25 else ("WARN" if tps_s["p50_ms"] >= 20 else "FAIL"), "how_measured": "p50 of output_tokens / (done - first_token); " + json.dumps(tps_s)},
        {"name": "Time to first status p95", "what_is_tested": "Perceived responsiveness before answer generation.", "target": "<= 1500 ms", "observed": summarize_latency(first_status)["p95_ms"], "status": "PASS" if summarize_latency(first_status)["p95_ms"] <= 1500 else "WARN", "how_measured": "p95 of first status SSE event"},
        {"name": "Time to verdict p95", "what_is_tested": "How quickly doc evaluation reaches a CRAG verdict.", "target": "<= 3000 ms", "observed": summarize_latency(verdict_ms)["p95_ms"], "status": "PASS" if summarize_latency(verdict_ms)["p95_ms"] <= 3000 else "WARN", "how_measured": "p95 of eval_each_doc status event"},
        {"name": "Framework/DB overhead p95", "what_is_tested": "Latency outside graph nodes (auth, checkpointer, SSE, persistence).", "target": "<= 1500 ms", "observed": summarize_latency(overhead)["p95_ms"], "status": "PASS" if summarize_latency(overhead)["p95_ms"] <= 1500 else "WARN", "how_measured": "p95 of (total_ms - sum(node timings_ms))"},
        {"name": "Budget violation count", "what_is_tested": "No recorded run exceeded Groq call/token/wall-clock caps.", "target": "= 0", "observed": budget_violations, "status": "PASS" if budget_violations == 0 else "FAIL", "how_measured": "count of runs > caps"},
        {"name": "SSE error rate", "what_is_tested": "Operational reliability of recorded streams.", "target": "<= 0.05", "observed": _rate(err_count, len(rows)), "status": "PASS" if _rate(err_count, len(rows)) <= 0.05 else "WARN", "how_measured": "fraction of streams with error event"},
    ]
    return {
        "dataset": fp,
        "cases_count": len(rows),
        "parameters_tested": params,
        "metrics": metrics,
        "stage_latency_breakdown": breakdown,
        "ttft_ms": ttft_s,
        "total_ms": total_s,
        "tps": tps_s,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_offline_eval(name: str = "offline-full-pipeline", write: bool = True) -> tuple[RichEvalReport, tuple[Path, Path] | None]:
    started = datetime.now(timezone.utc)
    sources = [
        ("retrieval", eval_retrieval),
        ("doc_eval", eval_doc_eval),
        ("routing", eval_routing),
        ("rewrite", eval_rewrite),
        ("web_search", eval_web_search),
        ("refine", eval_refine),
        ("generate", eval_generate),
        ("pipeline", eval_pipeline),
    ]
    stages: list[StageReport] = []
    datasets: dict[str, dict[str, Any]] = {}
    for file_name, fn in sources:
        rows, fp = _load(file_name)
        datasets[file_name] = fp
        if rows:
            stages.append(fn(rows, fp))
    op_rows, op_fp = _load("operational")
    datasets["operational"] = op_fp
    operational = eval_operational(op_rows, op_fp) if op_rows else {"metrics": [], "stage_latency_breakdown": {}}

    model_perf_summary = {
        "main_model": settings.groq_model,
        "fast_model": settings.groq_fast_model,
        "embedding_model": settings.embedding_model,
        "by_stage": {
            s.stage: {"model_under_test": s.model_under_test, "performance": s.model_performance}
            for s in stages
        },
        "totals": {
            "llm_calls_recorded": sum(
                s.model_performance.get("calls", 0) for s in stages if s.stage in {"doc_eval", "rewrite", "refine", "generate"}
            ),
            "parse_failures": sum(s.model_performance.get("parse_failures", 0) for s in stages),
            "retries": sum(s.model_performance.get("retries", 0) for s in stages),
            "tokens_estimate": sum(s.model_performance.get("tokens_estimate_total", 0) for s in stages),
        },
    }

    report = build_rich_report(
        name=name,
        started_at=started,
        datasets=datasets,
        stages=stages,
        operational=operational,
        model_performance_summary=model_perf_summary,
    )
    paths = write_rich_report(report) if write else None
    return report, paths
