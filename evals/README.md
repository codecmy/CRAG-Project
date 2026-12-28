# CRAG evals

Full offline evaluation pipeline for the Corrective RAG system: replays recorded fixtures through deterministic metrics for every stage (retriever -> doc evaluator -> routing -> query rewrite -> web search -> refine -> generate), the end-to-end pipeline, and operational TTFT/TPS/latency/budgets. Produces a detailed JSON + Markdown report with **parameters tested, what is being tested, how each metric is measured, and how the model performed**, with no API keys, network, Postgres, Redis, or Groq calls.

## Layout

- `fixtures/` - recorded offline JSONL runs (one file per stage + `pipeline.jsonl` + `operational.jsonl`)
- `datasets/` - versioned golden QA / retrieval label JSONL fixtures for unit evals
- `harness/offline_eval.py` - entire offline pipeline (stage scorers, gates, thresholds, orchestration)
- `harness/rich_reporter.py` - rich JSON/Markdown report builder with parameters, metric interpretations, and watchlist
- `harness/` - runner, metrics, judges, reporters, artifact schema
- `stage/` - per-node deterministic evals (pytest)
- `pipeline/` - offline pipeline eval + full-graph live golden eval
- `operational/` - live SSE TTFT/TPS/latency eval
- `reports/` - generated JSON + Markdown reports (gitignored)
- `run_evals.py` - single command runner that always writes reports

## Quick start

From repo root:

```powershell
# Entire offline pipeline (fixtures -> 8 stages + ops -> rich JSON + MD report)
python evals/run_evals.py --suite offline --name offline-full-pipeline

# All deterministic pytest evals (CI-safe, no keys/services)
python evals/run_evals.py --suite all

# Named report for PRs
python evals/run_evals.py --suite smoke --name pr-smoke

# Live API/LLM evals (quota-bearing; requires RUN_LIVE_EVALS=1 and running stack)
$env:RUN_LIVE_EVALS='1'
$env:EVAL_BASE_URL='http://localhost:8000'
python evals/run_evals.py --suite live --name nightly-live
```

You can also run pytest directly; `evals/conftest.py` auto-writes reports for any run under `evals/`:

```powershell
cd backend
python -m pytest ../evals -m "not live_llm and not integration and not load" -q
```

## Where to see reports

`python evals/run_evals.py --suite offline` writes **two pairs** of files to `evals/reports/`:

- `<UTC-timestamp>-<name>-rich.json` / `-rich.md` -- **full offline pipeline report**:
  1. Executive summary (stages evaluated, case count, metric counts, overall status `PASS` / `PASS_WITH_WARNINGS` / `FAIL`)
  2. Parameters tested & system configuration (Groq models, embedding model, thresholds, budgets, git SHA, dataset hashes)
  3. Stage-by-stage results: what is being tested, model/component under test, parameters tested, metric table (target / observed / PASS-WARN-FAIL / how measured + interpretation), stage model performance (latency p50/p95, parse failures, retries, token estimates)
  4. End-to-end pipeline & model performance summary (verdict distribution, call/token totals)
  5. Operational metrics (TTFT, total latency, TPS, time to first status/verdict, framework overhead, budget violations, SSE error rate) + per-node latency breakdown
  6. Watchlist of WARN/FAIL metrics and notable failing cases
  7. Methodology
- `<UTC-timestamp>-<name>.json` / `.md` -- pytest run report (config snapshot, per-case pass/fail, durations, metrics, failure details)

Default report name is `<suite>-evals`; override with `--name <name>` or `EVAL_REPORT_NAME=<name>`.

Report paths are printed at the end of pytest, e.g.:

```
Eval report JSON: C:\...\CRAG Project\evals\reports\20261228T040221Z-offline-full-pipeline.json
Eval report MD:   C:\...\CRAG Project\evals\reports\20261228T040221Z-offline-full-pipeline.md
```

The rich report paths are also embedded in the pytest report's `test_offline_full_pipeline_report` case metrics.

Live/API run metrics are also visible in:
- the SSE `done` event: `timings` (`ttft_ms`, `first_status_ms`, `verdict_ms`, `total_ms`, `tps_est`)
- Postgres `query_runs.trace` / `latency_ms` (includes `timings_ms` and `call_counts`)

## Suites & markers

| Suite | Command | Requires |
| --- | --- | --- |
| `offline` | `python evals/run_evals.py --suite offline` | nothing (recorded fixtures) |
| `smoke` | `python evals/run_evals.py --suite smoke` | nothing |
| `all` | `python evals/run_evals.py --suite all` | nothing |
| `live` | `python evals/run_evals.py --suite live` | `RUN_LIVE_EVALS=1`, running API + real keys |
| `operational` | `python evals/run_evals.py --suite operational` | same as `live` |
| `pipeline` | `python evals/run_evals.py --suite pipeline` | same as `live` |
| `compare` | `$env:RUN_LIVE_EVALS='1'; python evals/run_evals.py --suite compare --name crag-vs-naive-rag` | real `GROQ_API_KEY` (+ optional `TAVILY_API_KEY`); no Postgres/Redis |

Markers: `offline`, `smoke`, `integration`, `live_llm`, `load`, `comparison`.

## Naive RAG vs CRAG comparison (Groq LLM-as-a-Judge)

`evals/pipeline/test_crag_vs_rag.py` runs a live, head-to-head comparison to prove CRAG's value over plain retrieval+generation:

- **Naive RAG baseline:** same in-memory cosine top-k retriever + same production answer prompt/model, but **no** doc grading, routing, rewrite, web fallback, or refinement (raw top-k context).
- **CRAG:** the real `build_graph()` pipeline (per-doc relevance grading -> verdict routing -> query rewrite + Tavily web fallback -> sentence-level refinement -> generate), with only the retriever swapped to the same in-memory corpus (no Postgres/Redis needed).
- **Judge (Groq):** a structured JSON LLM-as-a-Judge scores each answer 0-5 on correctness, groundedness, abstention, and completeness (total 20) with randomized A/B ordering to remove position bias. Uses `GROQ_API_KEY` from `.env` (the eval promotes real keys over conftest dummy keys) and `settings.groq_model` by default.
- **Datasets:** `evals/datasets/crag_vs_rag.jsonl` (cases: irrelevant-retrieval noise, no-evidence/abstain, web-required, control) over `evals/fixtures/comparison_corpus.jsonl` (includes intentionally misleading decoy chunks).
- **Report:** writes `<timestamp>-<name>-comparison.json/.md` with parameters tested, per-case side-by-side answers, judge scores/reasoning, and aggregate win-rate/score delta. Per-case results are cached in `evals/reports/.cache/` (gitignored) to avoid burning Groq quota; set `EVAL_COMPARISON_REFRESH=1` to re-run. Optional env: `EVAL_COMPARISON_LIMIT`, `EVAL_COMPARISON_MODEL`/`_FAST_MODEL`/`_JUDGE_MODEL`.

Offline verification (no Groq): `cd backend; python -m pytest ../evals/pipeline/test_comparison_report.py -q` validates the report/aggregation logic against recorded judge verdicts (`evals/fixtures/comparison_judged.jsonl`).

## Offline fixtures (`evals/fixtures/`)

| File | What is recorded |
| --- | --- |
| `retrieval.jsonl` | pgvector top-k doc ids, distances, relevance labels, owner ids, latency |
| `doc_eval.jsonl` | human vs model relevance scores, reasons, parse failures, retries |
| `routing.jsonl` | doc score vectors, expected/actual verdict and next node |
| `rewrite.jsonl` | rewritten web queries, expected keywords, recency constraints, word counts |
| `web_search.jsonl` | Tavily results, source shape/dedup, graceful errors, latency |
| `refine.jsonl` | KeepOrDrop strip labels vs model kept indices, fallback usage, filter-call budget |
| `generate.jsonl` | answers, reference keywords, abstention labels, claim groundedness |
| `pipeline.jsonl` | full CRAG runs: verdicts, executed nodes, budgets, answers, abstention labels |
| `operational.jsonl` | SSE TTFT, TPS, total/first-status/verdict latency, per-node timings, budgets |

Each file starts with `#` comment lines; lines are JSON objects with stable `id` and `tags`. To add cases, append a line to the relevant file and re-run `--suite offline`.

## Environment

Deterministic/offline evals set safe defaults in `evals/conftest.py` (`REQUIRE_AUTH=false`, `REQUIRE_REDIS=false`, `RATE_LIMIT_ENABLED=false`, dummy keys).

Live evals require real env (`GROQ_API_KEY`, `TAVILY_API_KEY`, running services for pipeline/operational API evals). Use the same `.env` as backend. Optional: `EVAL_BASE_URL` (default `http://localhost:8000`) and `EVAL_AUTH_TOKEN`.

## Notes

- `PASS` = meets hard gate; `WARN` = below target but above floor (listed in watchlist); `FAIL` = gate missed.
- The CRAG system under test uses production-configured Groq models; eval judges/scorers are deterministic by default. Add an LLM judge only for explicitly marked `live_llm` answer-quality checks.
- Operational TTFT/TPS are measured from SSE `/api/v1/chat/stream`: `TTFT = first token event - request start`; `TPS = output_tokens / (done - first_token)` with word-count fallback when token usage is unavailable.
