# CRAG Implementation Plan & Status

Reference: `campusx-official/corrective-rag/6_ambiguous.ipynb` (+ `5_query_rewrite.ipynb` for query rewrite / INCORRECT branch).

## Stack decisions (confirmed with user)
- Frontend: React (Vite) + Tailwind, deployed as static SPA behind nginx on ECS Fargate
- Backend: FastAPI + LangGraph/LangChain, deployed on ECS Fargate
- Vector store: Qdrant (local Docker image; EFS-backed on AWS)
- LLM: Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`); embeddings local `fastembed` BGE (Groq has no embeddings API)
- Web fallback: Tavily (`TavilySearch(max_results=5)`)
- Auth: Clerk Core 3 (`@clerk/react` v6.22.4; session JWT verified via JWKS, `owner_id = sub`)
- Chat history: PostgreSQL (app tables + LangGraph `PostgresSaver` checkpointer)
- Observability: LangSmith tracing + direct run links in UI, CloudWatch logs/metrics/alarms
- Rate limiting: strict, layered, Redis-backed (ElastiCache on AWS) + per-run node budgets
- AWS compatibility: ECS Fargate, ALB, EFS for Qdrant, RDS Postgres 16, ElastiCache Redis, S3, Secrets Manager, Cloud Map, CDK (Python)

## Build order (status)
1. [x] Monorepo scaffold: FastAPI backend, React/Vite frontend, `.env.example`, `docker-compose.yml`
2. [x] Faithful CRAG graph port: `state.py`, `chains.py`, `nodes.py`, `graph.py`, `vectorstore.py`, `ingestion.py`
   - `UPPER_TH=0.7`, `LOWER_TH=0.3`, `k=4`, `DocEvalScore`, `KeepOrDrop`, `WebQuery`
   - `CORRECT` → `refine(good_docs)`; `INCORRECT`/`AMBIGUOUS` → `rewrite_query → web_search → refine`
   - `RecursiveCharacterTextSplitter(900, 150)`, utf-8 sanitize
3. [x] Clerk JWT verification + `owner_id` tenant scoping in Qdrant/Postgres/S3; `AsyncPostgresSaver` checkpointer; `query_runs` trace table
4. [x] Redis Lua sliding-window limits (user/IP/global Groq RPM+TPM) + `RunBudget` per-node caps + 429 headers + fail-closed behavior
5. [x] LangSmith tracing (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_CALLBACKS_BACKGROUND=false`), `LangSmithRunCollector`, structured logs
6. [x] React UI: SSE streaming, verdict badge, doc scores, rewritten query, refined strips, sources, thread history, PDF upload, LangSmith link
7. [x] Dockerfiles + AWS CDK stacks (network, data, services) + README runbook
8. [~] Verification:
   - [x] Backend pytest (20/20 passing), frontend TS/Vite build passing, `compileall`, `docker compose config --quiet`
   - [x] `cdk synth` passing for both `env=dev` and `env=prod` (aws-cdk-lib 2.279.0)
   - [x] Docker Compose full stack healthy (`/healthz`, `/readyz`: Postgres + Qdrant + Redis); host ports adjusted to avoid collisions with existing containers
   - [x] Clerk auth enabled → 401 without Bearer token; dev bypass verified with `REQUIRE_AUTH=false`
   - [x] PDF upload/ingestion/Qdrant indexing, tenant-scoped retrieval (`metadata.owner_id`), document deletion, Postgres threads/messages/checkpoints
   - [x] Redis rate limits verified: 10 query/min + 5 upload/min → 429 with `Retry-After` / `X-RateLimit-*` headers and `rate_limit_exceeded` CloudWatch log
   - [x] Live Groq SSE: `retrieve` (4 chunks) + `eval_each_doc` → `CORRECT` verdict with per-doc scores (0.9/0.4/0.2/0.2), and direct LangSmith run URL persisted
   - [x] Global per-model Groq rate-limit SSE event (`rate_limit`, `retry_after`) verified
   - [x] Clerk Core 3 upgrade (`@clerk/react` v6.22.4, `Show`, Core 3 `getToken` handling) via `@clerk/upgrade`; `frontend/.env` populated
   - [x] Live Groq full-answer E2E for all three verdicts:
     - `CORRECT` (0.9/0.4/0.2/0.2, 2 kept docs, 3 refined strips, streamed final answer)
     - `INCORRECT` (all 0.0 → rewritten query → 5 Tavily web sources → 2 refined strips → streamed answer)
     - `AMBIGUOUS` (0.2/0.6/0.25/0.55 → rewritten query → 5 Tavily web sources → "I don't know." on empty refined context)
   - [x] Fixed Groq gpt-oss structured output (`json_mode`) and Tavily dict-with-`results` handling found during live INCORRECT E2E

## Verification checklist (with real keys)
- [x] Seed/upload `designing-data-intensive-applications.pdf`; ask questions via UI
- [x] Trigger CORRECT, AMBIGUOUS, and INCORRECT verdicts and inspect trace panel
- [x] Confirm global Groq RPM/TPM 429s and per-run budget stops
- [x] Confirm Postgres chat history + LangGraph checkpoints reload across restarts (`conversations`, `messages`, `query_runs`, `checkpoints`, `checkpoint_writes`)
- [ ] Confirm LangSmith run links resolve to nested node/LLM traces (current LangSmith key returns HTTP 403 on ingest/read APIs — credential/permissions issue on LangSmith side; run URLs are generated and persisted)
- [x] `cdk synth` (dev + prod); deploy in an AWS account optional
