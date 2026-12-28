"""Naive RAG vs Corrective RAG comparison judged by a Groq LLM-as-a-Judge.

Both pipelines share the exact same in-memory vector retriever (BGE-small cosine top-k)
and the exact same production answer chain/prompt (`app.rag.chains.get_chains()["answer"]`).
The only difference is the CRAG corrective machinery: per-doc relevance grading,
verdict routing, query rewrite + Tavily web fallback, and sentence-level refinement.

Runs with Groq (and optionally Tavily) only -- no Postgres/Redis required.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, Field

from app.config import settings
from evals.harness.metrics import load_jsonl
from evals.harness.reporters import config_snapshot, reports_dir

EVALS_DIR = Path(__file__).resolve().parents[1]
DATASET = EVALS_DIR / "datasets" / "crag_vs_rag.jsonl"
CORPUS = EVALS_DIR / "fixtures" / "comparison_corpus.jsonl"
DIMENSIONS = ("correctness", "groundedness", "abstention", "completeness")


class SideScore(BaseModel):
    correctness: int = Field(ge=0, le=5)
    groundedness: int = Field(ge=0, le=5)
    abstention: int = Field(ge=0, le=5)
    completeness: int = Field(ge=0, le=5)


class JudgeVerdict(BaseModel):
    score_a: SideScore
    score_b: SideScore
    winner: Literal["A", "B", "tie"]
    reason: str


class InMemoryRetriever(BaseRetriever):
    """Cosine-similarity top-k retriever over the eval corpus (mirrors PgVectorRetriever)."""

    docs: list[Document]
    k: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None, **kwargs: Any) -> list[Document]:
        raise NotImplementedError("Use ainvoke(); retrieval is async")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: Any = None, **kwargs: Any
    ) -> list[Document]:
        import numpy as np

        from app.rag.vectorstore import get_embeddings

        qvec = np.asarray(await asyncio.to_thread(get_embeddings().embed_query, query), dtype=float)
        qvec = qvec / (np.linalg.norm(qvec) or 1.0)
        texts = [d.page_content for d in self.docs]
        matrix = np.asarray(await asyncio.to_thread(get_embeddings().embed_documents, texts), dtype=float)
        norms = np.maximum(np.linalg.norm(matrix, axis=1), 1e-9)
        scores = (matrix / norms[:, None]) @ qvec
        order = np.argsort(-scores)[: self.k]
        return [
            Document(
                page_content=self.docs[i].page_content,
                metadata={**self.docs[i].metadata, "distance": round(float(1.0 - scores[i]), 4)},
            )
            for i in order
        ]


def load_corpus() -> list[Document]:
    rows = load_jsonl(str(CORPUS))
    return [
        Document(
            page_content=r["content"],
            metadata={"doc_id": r["doc_id"], "source": r["title"]},
        )
        for r in rows
    ]


def load_cases(limit: int | None = None) -> list[dict[str, Any]]:
    cases = load_jsonl(str(DATASET))
    return cases[:limit] if limit else cases


def comparison_cache_path() -> Path:
    return reports_dir() / ".cache" / "comparison-cases.json"


def _case_key(case: dict[str, Any], corpus: list[Document]) -> str:
    """Invalidate cached answers/judge verdict when the case, corpus, or models change."""
    payload = {
        "case": case,
        "corpus": [d.page_content for d in corpus],
        "models": {
            "answer": settings.groq_model,
            "fast": settings.groq_fast_model,
            "judge": os.getenv("EVAL_COMPARISON_JUDGE_MODEL") or settings.groq_model,
            "embedding": settings.embedding_model,
            "groq_temperature": settings.groq_temperature,
            "retriever_k": settings.retriever_k,
            "upper_th": settings.upper_th,
            "lower_th": settings.lower_th,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _load_case_cache(refresh: bool) -> dict[str, dict[str, Any]]:
    path = comparison_cache_path()
    if refresh or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def _save_case_cache(cache: dict[str, dict[str, Any]]) -> None:
    path = comparison_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, default=str), encoding="utf-8")


class GroqPacer:
    """Serialize Groq calls per model tier to respect free-tier RPM limits (10 RPM main)."""

    def __init__(self, main_interval_s: float = 6.4, fast_interval_s: float = 2.2) -> None:
        self.intervals = {"main": main_interval_s, "fast": fast_interval_s}
        self._last: dict[str, float] = {"main": 0.0, "fast": 0.0}
        self._lock = asyncio.Lock()

    async def acquire(self, model_name: str) -> None:
        tier = "main" if model_name == settings.groq_model else "fast"
        async with self._lock:
            wait = self._last[tier] + self.intervals[tier] - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last[tier] = time.monotonic()


async def _with_retry(fn, *, retries: int = 3):
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if attempt >= retries or not any(s in msg.lower() for s in ("429", "rate_limit", "ratelimit", "capacity", "timeout")):
                raise
            await asyncio.sleep(2 ** (attempt + 1))
    assert last_exc is not None
    raise last_exc


async def run_naive_rag(question: str, retriever: BaseRetriever) -> dict[str, Any]:
    """Standard RAG: top-k retrieval -> verbatim context -> same production answer chain."""
    from app.rag.chains import get_chains

    started = time.perf_counter()
    docs = await retriever.ainvoke(question)
    context = "\n\n".join(d.page_content for d in docs).strip()[: settings.max_context_chars]
    response = await _with_retry(
        lambda: get_chains()["answer"].ainvoke({"question": question, "context": context})
    )
    return {
        "answer": str(getattr(response, "content", response)),
        "retrieved_doc_ids": [d.metadata.get("doc_id") for d in docs],
        "context_chars": len(context),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def run_crag(question: str, retriever: BaseRetriever, run_id: str) -> dict[str, Any]:
    """Real production CRAG graph, with only the retriever swapped for the in-memory corpus."""
    from app.rag import nodes
    from app.rag.graph import build_graph

    original = nodes.get_retriever
    original_max_seconds = settings.max_run_seconds
    nodes.get_retriever = lambda user_id, k=None: retriever
    # Eval-side Groq pacing adds wall-clock wait that is not part of production latency.
    settings.max_run_seconds = max(original_max_seconds, 300)
    try:
        graph = build_graph()
        started = time.perf_counter()
        state = await _with_retry(
            lambda: graph.ainvoke(
                {
                    "question": question,
                    "user_id": "eval-comparison",
                    "run_id": run_id,
                    "budget": nodes.RunBudget().to_dict(),
                },
                config={"configurable": {"thread_id": run_id}},
            )
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
    finally:
        nodes.get_retriever = original
        settings.max_run_seconds = original_max_seconds

    budget = state.get("budget") or {}
    if not isinstance(budget, dict):
        budget = {}
    doc_scores = state.get("doc_scores") or []
    return {
        "answer": state.get("answer", ""),
        "verdict": state.get("verdict", ""),
        "reason": state.get("reason", ""),
        "retrieved_doc_ids": [d.metadata.get("doc_id") for d in state.get("docs", [])],
        "good_doc_ids": [d.metadata.get("doc_id") for d in state.get("good_docs", [])],
        "doc_scores": [
            {"index": s.get("index"), "score": s.get("score"), "kept": s.get("kept")}
            for s in doc_scores
        ],
        "web_query": state.get("web_query", ""),
        "web_docs_count": len(state.get("web_docs") or []),
        "refined_context": state.get("refined_context", ""),
        "context_chars": len(state.get("refined_context", "")),
        "groq_calls": budget.get("groq_calls", 0),
        "filter_calls": budget.get("filter_calls", 0),
        "doc_eval_calls": budget.get("doc_eval_calls", 0),
        "timings_ms": budget.get("timings_ms", {}),
        "latency_ms": latency_ms,
    }


JUDGE_PROMPT = """You are an impartial judge evaluating two RAG system answers to the same question.
Score each answer from 0 to 5 on these dimensions:
- correctness: factual accuracy compared to the reference answer
- groundedness: claims supported by the evidence, no hallucinated details
- abstention: saying "I don't know." when no answer exists is CORRECT and should score 5;
  fabricating an answer when the reference is "I don't know." should score 0 on correctness and abstention
- completeness: covers the key points of the reference answer

Be strict and unbiased. Do not favor either answer based on style or length.
Then declare winner "A", "B", or "tie" based on the total scores (A and B are randomly ordered).

Question: {question}
Reference answer: {reference}
Evidence available to the systems:
{evidence}

Answer A:
{answer_a}

Answer B:
{answer_b}

Return ONLY a single JSON object with keys:
{{"score_a": {{"correctness": int, "groundedness": int, "abstention": int, "completeness": int}},
  "score_b": {{"correctness": int, "groundedness": int, "abstention": int, "completeness": int}},
  "winner": "A" | "B" | "tie",
  "reason": "short explanation"}}
"""


async def judge_pair(
    *,
    question: str,
    reference: str,
    crag_answer: str,
    naive_answer: str,
    evidence: str,
    swap: bool,
) -> dict[str, Any]:
    """Groq LLM-as-a-Judge; returns per-pipeline scores, winner, and reasoning."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    from app.rag.chains import _groq, _message_text, parse_structured

    answer_a, answer_b = (naive_answer, crag_answer) if swap else (crag_answer, naive_answer)
    prompt = ChatPromptTemplate.from_messages([("human", JUDGE_PROMPT)])
    judge_model = os.getenv("EVAL_COMPARISON_JUDGE_MODEL") or settings.groq_model
    chain = prompt | _groq(judge_model).bind(
        response_format={"type": "json_object"}
    ) | RunnableLambda(lambda m: parse_structured(JudgeVerdict, _message_text(m)))

    verdict = await _with_retry(
        lambda: chain.ainvoke(
            {
                "question": question,
                "reference": reference,
                "evidence": evidence[:6000] or "(none)",
                "answer_a": answer_a or "(empty)",
                "answer_b": answer_b or "(empty)",
            }
        )
    )
    crag = verdict.score_a if not swap else verdict.score_b
    naive = verdict.score_b if not swap else verdict.score_a
    winner = (
        "crag"
        if verdict.winner == ("A" if not swap else "B")
        else ("naive" if verdict.winner == ("B" if not swap else "A") else "tie")
    )
    return {
        "crag_scores": crag.model_dump(),
        "naive_scores": naive.model_dump(),
        "crag_total": sum(crag.model_dump().values()),
        "naive_total": sum(naive.model_dump().values()),
        "winner": winner,
        "reason": verdict.reason,
        "blind_order": {"A": "naive" if swap else "crag", "B": "crag" if swap else "naive"},
    }


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _category_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in rows:
        cat = r["category"]
        b = out.setdefault(
            cat,
            {"cases": 0, "crag_wins": 0, "naive_wins": 0, "ties": 0, "crag_total": [], "naive_total": []},
        )
        b["cases"] += 1
        b[f"{r['judge']['winner']}_wins" if r["judge"]["winner"] != "tie" else "ties"] += 1
        b["crag_total"].append(r["judge"]["crag_total"])
        b["naive_total"].append(r["judge"]["naive_total"])
    for b in out.values():
        b["mean_crag_score"] = _mean(b.pop("crag_total"))
        b["mean_naive_score"] = _mean(b.pop("naive_total"))
        b["crag_win_rate"] = round(b["crag_wins"] / b["cases"], 4) if b["cases"] else 0.0
    return out


def build_report(
    *,
    name: str,
    started_at: datetime,
    corpus: list[Document],
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    cache_hits: int = 0,
) -> dict[str, Any]:
    wins = sum(1 for r in rows if r["judge"]["winner"] == "crag")
    losses = sum(1 for r in rows if r["judge"]["winner"] == "naive")
    ties = sum(1 for r in rows if r["judge"]["winner"] == "tie")
    crag_totals = [r["judge"]["crag_total"] for r in rows]
    naive_totals = [r["judge"]["naive_total"] for r in rows]
    mean_crag, mean_naive = _mean(crag_totals), _mean(naive_totals)
    dim_means = {
        dim: {
            "crag": _mean([r["judge"]["crag_scores"][dim] for r in rows]),
            "naive": _mean([r["judge"]["naive_scores"][dim] for r in rows]),
        }
        for dim in DIMENSIONS
    }
    hard = [r for r in rows if r["category"] != "control"]
    hard_wins = sum(1 for r in hard if r["judge"]["winner"] == "crag")
    corpus_hash = hashlib.sha256(CORPUS.read_bytes()).hexdigest()[:16]
    dataset_hash = hashlib.sha256(DATASET.read_bytes()).hexdigest()[:16]

    return {
        "name": name,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            **config_snapshot(),
            "judge_model": os.getenv("EVAL_COMPARISON_JUDGE_MODEL") or settings.groq_model,
            "judge_temperature": settings.groq_temperature,
            "judge_jitter": "A/B answers randomized per case to remove position bias",
            "cache_hits": cache_hits,
        },
        "what_is_tested": (
            "Whether the Corrective RAG pipeline (doc relevance grading, verdict routing, "
            "query rewrite + Tavily web fallback, sentence-level refinement) produces "
            "materially better answers than a Naive RAG baseline (same top-k retriever, "
            "raw concatenated context, same production answer prompt/model)."
        ),
        "parameters_tested": {
            "retriever": f"In-memory cosine top-k over {len(corpus)} internal chunks (mirrors PgVectorRetriever)",
            "embedding_model": settings.embedding_model,
            "retriever_k": settings.retriever_k,
            "shared_answer_model": settings.groq_model,
            "shared_answer_temperature": settings.groq_temperature,
            "crag_thresholds": {"upper_th": settings.upper_th, "lower_th": settings.lower_th},
            "crag_max_filter_calls": settings.max_filter_calls,
            "crag_max_web_results": settings.max_web_results,
            "judge_model": os.getenv("EVAL_COMPARISON_JUDGE_MODEL") or settings.groq_model,
            "judge_rubric": "0-5 on correctness, groundedness, abstention, completeness (total 20)",
            "answer_cache": f"{comparison_cache_path().relative_to(EVALS_DIR)} ({cache_hits}/{len(rows)} cases reused)",
            "eval_max_run_seconds": max(300, settings.max_run_seconds),
            "eval_max_run_seconds_note": "Relaxed from production 45s to absorb eval-side Groq RPM pacing; latency_ms is wall-clock including pacing, not production latency.",
            "datasets": {"questions": DATASET.name, "sha256": dataset_hash, "cases": len(cases)},
            "corpus": {"file": CORPUS.name, "sha256": corpus_hash, "chunks": len(corpus)},
        },
        "summary": {
            "cases": len(rows),
            "crag_wins": wins,
            "naive_wins": losses,
            "ties": ties,
            "crag_win_rate": round(wins / len(rows), 4) if rows else 0.0,
            "hard_cases": len(hard),
            "hard_crag_wins": hard_wins,
            "hard_crag_win_rate": round(hard_wins / len(hard), 4) if hard else 0.0,
            "mean_crag_score": mean_crag,
            "mean_naive_score": mean_naive,
            "score_delta": round(mean_crag - mean_naive, 3),
            "mean_score_by_dimension": dim_means,
            "crag_superior": bool(mean_crag > mean_naive and wins > losses),
        },
        "by_category": _category_breakdown(rows),
        "cases": rows,
        "methodology": [
            "Both pipelines share the identical retriever, top-k, embedding model, and answer chain/prompt; only CRAG's corrective stages differ.",
            "Answers are anonymized as A/B in randomized order per case before Groq LLM-as-a-Judge scoring.",
            "The judge sees the question, reference answer, and available evidence, and scores 0-5 on correctness, groundedness, abstention, and completeness.",
            "Saying 'I don't know.' when no answer exists is scored as correct abstention (5), fabrication as 0.",
            "Groq calls use temperature 0 and a structured JSON verdict schema with tolerant parsing and 429 retry/backoff.",
            "Per-case answers and judge verdicts are cached on disk keyed by case, corpus, and model config; set EVAL_COMPARISON_REFRESH=1 to force re-running.",
        ],
    }


def write_comparison_report(report: dict[str, Any], out_dir: str | Path | None = None) -> tuple[Path, Path]:
    base = Path(out_dir) if out_dir else reports_dir()
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in report["name"])[:80]
    if not safe.endswith("-comparison"):
        safe = f"{safe}-comparison"
    json_path = base / f"{ts}-{safe}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_comparison_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_comparison_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    p = report["parameters_tested"]
    lines = [
        f"# Naive RAG vs CRAG -- Groq LLM-as-a-Judge Report: {report['name']}",
        "",
        f"- **Started:** {report['started_at']} | **Finished:** {report['finished_at']}",
        f"- **Git SHA:** {report['config'].get('git_sha')} | **Judge:** {p['judge_model']} (temperature {report['config'].get('judge_temperature')})",
        f"- **Verdict:** **{'CRAG SUPERIOR' if s['crag_superior'] else 'CRAG NOT SUPERIOR'}** "
        f"(mean {s['mean_crag_score']}/20 vs {s['mean_naive_score']}/20, delta +{s['score_delta']})",
        "",
        "## 1. What is being tested",
        "",
        report["what_is_tested"],
        "",
        "## 2. Parameters tested",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    for k, v in p.items():
        lines.append(f"| `{k}` | {json.dumps(v, default=str) if isinstance(v, (dict, list)) else v} |")

    lines += [
        "",
        "## 3. Aggregate results",
        "",
        "| Outcome | Count |",
        "| --- | --- |",
        f"| CRAG wins | {s['crag_wins']} / {s['cases']} ({s['crag_win_rate']:.1%}) |",
        f"| Naive RAG wins | {s['naive_wins']} / {s['cases']} |",
        f"| Ties | {s['ties']} / {s['cases']} |",
        f"| Hard cases (non-control) CRAG wins | {s['hard_crag_wins']} / {s['hard_cases']} ({s['hard_crag_win_rate']:.1%}) |",
        "",
        "| Dimension (0-5) | Naive RAG | CRAG | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for dim, vals in s["mean_score_by_dimension"].items():
        lines.append(f"| {dim} | {vals['naive']} | {vals['crag']} | {round(vals['crag'] - vals['naive'], 3)} |")

    lines += ["", "### By category", "", "| Category | Cases | CRAG wins | Naive wins | Ties | Mean naive | Mean CRAG |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for cat, b in report["by_category"].items():
        lines.append(
            f"| `{cat}` | {b['cases']} | {b['crag_wins']} | {b['naive_wins']} | {b['ties']} | {b['mean_naive_score']} | {b['mean_crag_score']} |"
        )

    lines += ["", "## 4. Per-case comparison (Groq judge)", ""]
    for r in report["cases"]:
        j = r["judge"]
        lines += [
            f"### `{r['id']}` [{r['category']}] -- winner: **{j['winner'].upper()}** "
            f"(CRAG {j['crag_total']}/20 vs Naive {j['naive_total']}/20)",
            "",
            f"**Question:** {r['question']}",
            f"- **Reference:** {r['reference_answer']}",
            f"- **Retrieved (top-{p['retriever_k']}):** {r['naive']['retrieved_doc_ids']} | CRAG verdict: `{r['crag']['verdict']}` | web query: `{r['crag']['web_query'] or '-'}`",
            f"- **Naive RAG ({r['naive']['latency_ms']} ms):** {r['naive']['answer']}",
            f"- **CRAG ({r['crag']['latency_ms']} ms):** {r['crag']['answer']}",
            f"- **Judge reason:** {j['reason']}",
            f"- **Scores:** naive={j['naive_scores']} | crag={j['crag_scores']}",
            "",
        ]

    lines += ["## 5. Methodology", ""]
    lines += [f"- {m}" for m in report["methodology"]]
    lines.append("")
    return "\n".join(lines)


@asynccontextmanager
async def pace_groq():
    """Apply per-model pacing to all ChatGroq calls during a comparison run."""
    from langchain_groq.chat_models import ChatGroq

    pacer = GroqPacer()
    original = ChatGroq._agenerate

    async def paced(self, messages, stop=None, run_manager=None, **kwargs):
        for attempt in range(4):
            await pacer.acquire(self.model_name)
            try:
                return await original(self, messages, stop=stop, run_manager=run_manager, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                transient = any(
                    s in msg
                    for s in ("json_validate_failed", "429", "rate_limit", "ratelimit", "timeout", "capacity")
                )
                if attempt >= 3 or not transient:
                    raise
                await asyncio.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    ChatGroq._agenerate = paced
    try:
        yield pacer
    finally:
        ChatGroq._agenerate = original


async def run_comparison(
    *,
    name: str = "crag-vs-naive-rag",
    limit: int | None = None,
    pause_s: float = 1.0,
    write: bool = True,
    refresh: bool | None = None,
) -> tuple[dict[str, Any], tuple[Path, Path] | None]:
    started = datetime.now(timezone.utc)
    corpus = load_corpus()
    cases = load_cases(limit)
    retriever = InMemoryRetriever(docs=corpus, k=settings.retriever_k)
    if refresh is None:
        refresh = os.getenv("EVAL_COMPARISON_REFRESH", "0") == "1"
    cache = _load_case_cache(refresh)
    rows: list[dict[str, Any]] = []
    cache_hits = 0

    async with pace_groq():
        for i, case in enumerate(cases):
            q = case["question"]
            key = _case_key(case, corpus)
            hit = cache.get(key)
            if hit and all(k in hit for k in ("naive", "crag", "judge")):
                naive, crag, judged = hit["naive"], hit["crag"], hit["judge"]
                cache_hits += 1
            else:
                naive = await run_naive_rag(q, retriever)
                crag = await run_crag(q, retriever, run_id=f"eval-cmp-{case['id']}")
                evidence = "\n\n".join(
                    [f"[internal:{d}]" for d in crag["good_doc_ids"]]
                    + [f"[web doc {n}]" for n in range(crag["web_docs_count"])]
                )
                # Deterministic blind A/B swap keyed by case id (removes position bias).
                swap = int(hashlib.md5(case["id"].encode()).hexdigest(), 16) % 2 == 0
                judged = await judge_pair(
                    question=q,
                    reference=case["reference_answer"],
                    crag_answer=crag["answer"],
                    naive_answer=naive["answer"],
                    evidence=evidence,
                    swap=swap,
                )
                cache[key] = {"naive": naive, "crag": crag, "judge": judged}
                _save_case_cache(cache)

            rows.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "question": q,
                    "reference_answer": case["reference_answer"],
                    "should_abstain": case["should_abstain"],
                    "naive": naive,
                    "crag": crag,
                    "judge": judged,
                }
            )
            if i < len(cases) - 1 and pause_s > 0 and cache_hits <= i:
                await asyncio.sleep(pause_s)

    report = build_report(
        name=name, started_at=started, corpus=corpus, cases=cases, rows=rows, cache_hits=cache_hits
    )
    paths = write_comparison_report(report) if write else None
    return report, paths
