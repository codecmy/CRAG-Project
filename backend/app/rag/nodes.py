"""Corrective RAG graph nodes - faithful to 6_ambiguous.ipynb with strict budgets."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable

from app.config import settings
from app.rag.chains import CORRECTION_HINT, get_chains
from app.rag.image_vectorstore import search_images
from app.rag.state import CRAGState
from app.rag.vectorstore import get_retriever
from app.rate_limit.budgets import BudgetExceeded, RunBudget
from app.rate_limit.limiter import limiter

logger = logging.getLogger(__name__)


def _budget(state: CRAGState) -> RunBudget:
    raw = state.get("budget")
    if isinstance(raw, RunBudget):
        return raw
    if isinstance(raw, dict):
        data = {k: v for k, v in raw.items() if k in RunBudget.__dataclass_fields__}
        return RunBudget(**data)
    return RunBudget()


def _note_once(budget: RunBudget, marker: str, note: str) -> None:
    if not any(marker in n for n in budget.notes):
        budget.notes.append(note)


def _timed_node(name: str):
    def deco(fn):
        async def wrapped(state: CRAGState) -> dict[str, Any]:
            budget = _budget(state)
            started = time.perf_counter()
            try:
                out = await fn(state)
                return out
            finally:
                elapsed = (time.perf_counter() - started) * 1000
                # out may not exist on exception; best-effort timing is stored on budget object
                # which is already referenced by state in most cases.
                b = budget
                b.timings_ms[name] = round(b.timings_ms.get(name, 0.0) + elapsed, 2)
        return wrapped
    return deco


async def _call_groq(
    chain: Runnable, payload: dict[str, Any], budget: RunBudget, kind: str, tokens: int
) -> Any:
    """Single choke point enforcing global Groq RPM/TPM across all replicas."""
    budget.check_time()
    await limiter.consume_groq_call(tokens=tokens, kind=kind)
    started = time.perf_counter()
    try:
        out = await chain.ainvoke(payload, config={"tags": [f"crag:{kind}"]})
        budget.record_call(kind=kind, latency_ms=(time.perf_counter() - started) * 1000, tokens_estimate=tokens, ok=True)
        return out
    except OutputParserException:
        # One corrective retry, still inside the run and global budgets.
        budget.retries += 1
        budget.parse_failures += 1
        budget.record_call(
            kind=kind,
            latency_ms=(time.perf_counter() - started) * 1000,
            tokens_estimate=tokens,
            ok=False,
            retried=True,
            error="OutputParserException",
        )
        budget.check_groq_call(tokens=tokens)
        await limiter.consume_groq_call(tokens=tokens, kind=kind)
        retry_payload = {**payload, "format_hint": CORRECTION_HINT}
        started2 = time.perf_counter()
        try:
            out = await chain.ainvoke(retry_payload, config={"tags": [f"crag:{kind}", "crag:retry"]})
            budget.record_call(kind=kind, latency_ms=(time.perf_counter() - started2) * 1000, tokens_estimate=tokens, ok=True, retried=True)
            return out
        except OutputParserException:
            budget.parse_failures += 1
            budget.record_call(
                kind=kind,
                latency_ms=(time.perf_counter() - started2) * 1000,
                tokens_estimate=tokens,
                ok=False,
                retried=True,
                error="OutputParserException_retry",
            )
            raise


_QUERY_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
        "which", "does", "did", "are", "was", "were", "how", "why", "who", "can",
        "you", "your", "about", "into", "have", "has", "been", "they", "their",
    }
)


def decompose_to_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def _query_terms(question: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", question.lower())
        if len(word) > 2 and word not in _QUERY_STOPWORDS
    }


def _order_docs_by_score(state: CRAGState, docs: list[Document]) -> list[Document]:
    """Put the highest-scoring evidence first so strict filter budgets never starve it."""
    retrieved = state.get("docs", [])
    score_by_content: dict[str, float] = {}
    for item in state.get("doc_scores", []):
        if not isinstance(item, dict) or "index" not in item:
            continue
        idx = item["index"]
        if isinstance(idx, int) and 0 <= idx < len(retrieved):
            score_by_content[retrieved[idx].page_content] = float(item.get("score", 0.0))
    return sorted(docs, key=lambda d: score_by_content.get(d.page_content, 0.0), reverse=True)


def _strip_priority(sentence: str, terms: set[str]) -> int:
    return len(set(re.findall(r"[a-z0-9]+", sentence.lower())) & terms)


async def retrieve_node(state: CRAGState) -> dict[str, Any]:
    budget = _budget(state)
    budget.check_time()
    started = time.perf_counter()
    k = min(settings.retriever_k, settings.max_docs_per_query)
    selected_document_ids = state.get("selected_document_ids")
    retriever = get_retriever(state["user_id"], k=k, document_ids=selected_document_ids)
    docs = await retriever.ainvoke(state["question"])
    budget.timings_ms["retrieve"] = round(budget.timings_ms.get("retrieve", 0.0) + (time.perf_counter() - started) * 1000, 2)
    scope_note = ""
    if selected_document_ids is not None:
        scope_note = f" (scoped to {len([d for d in selected_document_ids if str(d).strip()])} selected version(s))"
    return {
        "docs": docs[:k],
        "budget": budget.to_dict(),
        "status": f"Retrieved {len(docs[:k])} chunks from personal library{scope_note}",
    }


async def retrieve_images_node(state: CRAGState) -> dict[str, Any]:
    """Semantic image retrieval over CLIP-embedded images extracted from the user's PDFs.

    Runs as a best-effort side channel: failures never block the text CRAG answer.
    Runs in parallel with text retrieval, so it must not write shared keys (budget/status).
    """
    try:
        results = await search_images(
            owner_id=state["user_id"],
            query=state["question"],
            k=settings.image_retriever_k,
            min_score=settings.image_min_score,
            document_ids=state.get("selected_document_ids"),
        )
    except asyncio.CancelledError:
        # Request/graph cancellation should not surface as an image-retrieval error.
        logger.info("Image retrieval cancelled (non-fatal)")
        return {"image_results": []}
    except Exception as exc:
        logger.warning("Image retrieval failed (non-fatal): %s", exc)
        return {"image_results": []}

    return {"image_results": results}


async def eval_each_doc_node(state: CRAGState) -> dict[str, Any]:
    """Score each chunk; CORRECT / INCORRECT / AMBIGUOUS via UPPER_TH / LOWER_TH."""
    budget = _budget(state)
    started = time.perf_counter()
    chains = get_chains()
    q = state["question"]
    docs = state.get("docs", [])
    sem = asyncio.Semaphore(4)

    async def score_one(idx: int, doc: Document) -> dict[str, Any] | None:
        async with sem:
            budget.check_doc_eval()
            try:
                out = await _call_groq(
                    chains["doc_eval"],
                    {"question": q, "chunk": doc.page_content},
                    budget,
                    "doc_eval",
                    tokens=500,
                )
            except OutputParserException as exc:
                logger.warning("doc_eval parse failed for chunk %s: %s", idx, exc)
                _note_once(
                    budget,
                    "doc_eval parse failed",
                    "doc_eval parse failed; skipped malformed completion",
                )
                return None
            except Exception as exc:
                if isinstance(exc, BudgetExceeded):
                    budget.notes.append(f"doc_eval stopped early: {exc.message}")
                    return None
                raise
            score = float(out.score)
            kept = score > settings.lower_th
            return {
                "index": idx,
                "score": score,
                "reason": out.reason,
                "kept": kept,
                "source": doc.metadata.get("source") or doc.metadata.get("url") or "unknown",
                "page": doc.metadata.get("page"),
                "preview": doc.page_content[:220],
                "document_id": doc.metadata.get("document_id"),
                "book_id": doc.metadata.get("book_id"),
                "book_title": doc.metadata.get("book_title"),
                "version_label": doc.metadata.get("version_label") or (f"v{doc.metadata.get('version_number')}" if doc.metadata.get('version_number') else None),
                "owner_id": doc.metadata.get("owner_id"),
            }

    results = await asyncio.gather(*(score_one(i, d) for i, d in enumerate(docs)))
    scored = [r for r in results if r is not None]
    scores = [r["score"] for r in scored]
    good_docs = [docs[r["index"]] for r in scored if r["kept"]]

    if any(s > settings.upper_th for s in scores):
        verdict = "CORRECT"
        reason = f"At least one retrieved chunk scored > {settings.upper_th}."
    elif scores and all(s < settings.lower_th for s in scores):
        verdict = "INCORRECT"
        reason = f"All retrieved chunks scored < {settings.lower_th}."
    else:
        verdict = "AMBIGUOUS"
        reason = f"No chunk scored > {settings.upper_th}, but not all were < {settings.lower_th}."

    budget.timings_ms["eval_each_doc"] = round(budget.timings_ms.get("eval_each_doc", 0.0) + (time.perf_counter() - started) * 1000, 2)
    return {
        "doc_scores": scored,
        "good_docs": good_docs,
        "verdict": verdict,
        "reason": reason,
        "budget": budget.to_dict(),
        "status": f"Retrieval verdict: {verdict}",
    }


def route_after_eval(state: CRAGState) -> str:
    return "refine" if state["verdict"] == "CORRECT" else "rewrite_query"


async def rewrite_query_node(state: CRAGState) -> dict[str, Any]:
    budget = _budget(state)
    started = time.perf_counter()
    budget.check_groq_call(tokens=300)
    try:
        out = await _call_groq(
            get_chains()["rewrite"],
            {"question": state["question"]},
            budget,
            "rewrite",
            tokens=300,
        )
        web_query = out.query
    except OutputParserException as exc:
        logger.warning("rewrite_query parse failed, falling back to original question: %s", exc)
        budget.notes.append("rewrite_query parse failed; using original question")
        web_query = state["question"]
    budget.timings_ms["rewrite_query"] = round(budget.timings_ms.get("rewrite_query", 0.0) + (time.perf_counter() - started) * 1000, 2)
    return {
        "web_query": web_query,
        "budget": budget.to_dict(),
        "status": f"Rewritten web query: {web_query}",
    }


async def web_search_node(state: CRAGState) -> dict[str, Any]:
    budget = _budget(state)
    started = time.perf_counter()
    budget.check_web()

    if not settings.tavily_api_key:
        budget.notes.append("TAVILY_API_KEY not configured; web search skipped")
        budget.timings_ms["web_search"] = round(budget.timings_ms.get("web_search", 0.0) + (time.perf_counter() - started) * 1000, 2)
        return {
            "web_docs": [],
            "budget": budget.to_dict(),
            "status": "Web search unavailable (TAVILY_API_KEY missing)",
        }

    from langchain_tavily import TavilySearch

    tavily = TavilySearch(max_results=settings.max_web_results)
    q = state.get("web_query") or state["question"]
    try:
        results = await asyncio.to_thread(tavily.invoke, {"query": q})
    except Exception as exc:
        logger.warning("Tavily search failed: %s", exc)
        budget.notes.append(f"Web search failed: {exc}")
        budget.timings_ms["web_search"] = round(budget.timings_ms.get("web_search", 0.0) + (time.perf_counter() - started) * 1000, 2)
        return {
            "web_docs": [],
            "budget": budget.to_dict(),
            "status": "Web search failed; continuing with internal context",
        }

    # langchain-tavily returns a dict with a "results" list; handle list outputs too.
    raw_results = results.get("results", []) if isinstance(results, dict) else (results or [])

    web_docs: list[Document] = []
    for r in raw_results:
        if not isinstance(r, dict):
            continue
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    budget.timings_ms["web_search"] = round(budget.timings_ms.get("web_search", 0.0) + (time.perf_counter() - started) * 1000, 2)
    return {
        "web_docs": web_docs[: settings.max_web_results],
        "budget": budget.to_dict(),
        "status": f"Web search returned {len(web_docs[:settings.max_web_results])} results",
    }


async def refine(state: CRAGState) -> dict[str, Any]:
    """Decompose -> sentence-level LLM filter -> recompose (notebook's knowledge refinement)."""
    budget = _budget(state)
    started = time.perf_counter()
    q = state["question"]
    verdict = state.get("verdict")

    if verdict == "CORRECT":
        docs_to_use = state.get("good_docs", [])
    elif verdict == "INCORRECT":
        docs_to_use = state.get("web_docs", [])
    else:  # AMBIGUOUS => internal + web
        docs_to_use = state.get("good_docs", []) + state.get("web_docs", [])

    docs_to_use = _order_docs_by_score(state, docs_to_use)
    context = "\n\n".join(d.page_content for d in docs_to_use).strip()
    strips = decompose_to_sentences(context)[: settings.max_strips_per_refine]
    terms = _query_terms(q)
    # When strips outnumber the filter-call budget, judge the most query-relevant
    # sentences first instead of blindly consuming the cap on the first chunk.
    judge_order = sorted(
        range(len(strips)),
        key=lambda i: (-_strip_priority(strips[i], terms), i),
    )[: settings.max_filter_calls]
    if len(strips) > len(judge_order):
        _note_once(
            budget,
            "filter cap",
            f"judged top {len(judge_order)} of {len(strips)} sentences by query relevance",
        )
    chains = get_chains()
    sem = asyncio.Semaphore(8)

    async def judge(idx: int) -> tuple[int, bool] | None:
        async with sem:
            try:
                budget.check_filter()
            except BudgetExceeded as exc:
                _note_once(
                    budget,
                    "sentence filter stopped",
                    f"sentence filter stopped at {idx}: {exc.message}",
                )
                return None
            try:
                out = await _call_groq(
                    chains["filter"],
                    {"question": q, "sentence": strips[idx]},
                    budget,
                    "filter",
                    tokens=200,
                )
            except OutputParserException as exc:
                logger.warning("filter parse failed for strip %s: %s", idx, exc)
                _note_once(
                    budget,
                    "filter parse failed",
                    "filter parse failed; skipped malformed completion",
                )
                return None
            return (idx, bool(out.keep))

    judged = await asyncio.gather(*(judge(i) for i in judge_order))
    keep_set = {item[0] for item in judged if item is not None and item[1]}
    kept = [s for i, s in enumerate(strips) if i in keep_set]

    if not kept and docs_to_use:
        # Never answer "I don't know." when a >= 0.7 chunk exists but the
        # sentence filter rejected or ran out of budget before reaching it.
        fallback = docs_to_use[0].page_content.strip()
        _note_once(
            budget,
            "filter fallback",
            "filter fallback: sentence filter kept no strips; using top-scored source chunk verbatim",
        )
        budget.timings_ms["refine"] = round(budget.timings_ms.get("refine", 0.0) + (time.perf_counter() - started) * 1000, 2)
        return {
            "strips": strips,
            "kept_strips": [],
            "refined_context": fallback[: settings.max_context_chars],
            "budget": budget.to_dict(),
            "status": f"Refined {len(strips)} sentences -> kept 0; used top-scored source chunk",
        }

    refined_context = "\n".join(kept).strip()[: settings.max_context_chars]
    budget.timings_ms["refine"] = round(budget.timings_ms.get("refine", 0.0) + (time.perf_counter() - started) * 1000, 2)
    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
        "budget": budget.to_dict(),
        "status": f"Refined {len(strips)} sentences -> kept {len(kept)}",
    }


async def generate(state: CRAGState) -> dict[str, Any]:
    budget = _budget(state)
    started = time.perf_counter()
    context = state.get("refined_context", "").strip()
    if not context:
        budget.timings_ms["generate"] = round(budget.timings_ms.get("generate", 0.0) + (time.perf_counter() - started) * 1000, 2)
        return {
            "answer": "I don't know.",
            "budget": budget.to_dict(),
            "status": "Empty refined context -> 'I don't know.'",
        }

    budget.check_groq_call(tokens=1200)
    response = await _call_groq(
        get_chains()["answer"],
        {"question": state["question"], "context": context},
        budget,
        "answer",
        tokens=1200,
    )
    budget.timings_ms["generate"] = round(budget.timings_ms.get("generate", 0.0) + (time.perf_counter() - started) * 1000, 2)
    return {
        "answer": response.content,
        "budget": budget.to_dict(),
        "status": "Answer generated",
    }
