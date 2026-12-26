# Corrective RAG (CRAG) — Full-Stack Reference Implementation

A production-shaped, AWS-compatible Corrective RAG application ported faithfully from
[`campusx-official/corrective-rag/6_ambiguous.ipynb`](https://github.com/campusx-official/corrective-rag/blob/main/6_ambiguous.ipynb).

- **Graph / orchestration:** LangGraph + LangChain (`StateGraph`, `PostgresSaver` checkpointer, LangSmith callback tracing)
- **LLM:** Groq (`openai/gpt-oss-120b` main, `openai/gpt-oss-20b` fast; override with `GROQ_MODEL` / `GROQ_FAST_MODEL`), all three structured chains use `json_mode`
- **Embeddings:** local `fastembed` / `BAAI/bge-small-en-v1.5` (384-dim, ONNX; Groq has no embeddings API; weights baked into the backend image)
- **Vector store:** Qdrant with `owner_id` payload index for per-user tenant isolation
- **Web fallback:** Tavily (`TavilySearch(max_results=5)`) for `INCORRECT` / `AMBIGUOUS` verdicts
- **Auth:** Clerk Core 3 (`@clerk/react` v6) session JWT verified against Clerk JWKS (RS256), `owner_id = sub`
- **History:** PostgreSQL (app tables + LangGraph checkpoints)
- **Ingestion:** asynchronous Redis job queue + dedicated worker (`python -m app.worker`), 202 upload response, `GET /api/v1/documents/{id}` status polling, `%PDF-` validation, page/chunk/account quotas
- **Rate limiting:** Redis atomic sliding-window Lua, fail-closed across replicas, plus per-run node budgets
- **Observability:** LangSmith traces (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_CALLBACKS_BACKGROUND=false` in production) + CloudWatch logs/metrics/alarms
- **Frontend:** React + Vite + Tailwind, SSE streaming answers, live CRAG verdict/scores/strips/source trace panel, thread history, PDF upload with status polling
- **AWS:** ECS Fargate (backend, worker, frontend, Qdrant), ALB, EFS for Qdrant, RDS Postgres 16, ElastiCache Redis, S3 uploads, Secrets Manager, Cloud Map service discovery, CDK stacks

## Architecture

```
                    Clerk (JWKS / Core 3)
                             │ Bearer JWT
                             ▼
   ┌──────────────────┐   HTTPS/HTTP   ┌─────────────────────────────┐
   │ React + Vite SPA │ ─────────────► │ nginx / ALB                 │
   │ (port 3001)      │ ◄── SSE ────── │                             │
   └──────────────────┘                └──────────────┬──────────────┘
                                                      │
                            ┌─────────────────────────┴─────────────────────────┐
                            ▼                                                   ▼
                  ┌──────────────────┐                              ┌──────────────────┐
                  │ FastAPI backend  │◄─── rate-limit / job queue ─►│ Redis            │
                  │ /api/v1/*        │                              │ Lua windows +    │
                  │ LangGraph CRAG   │                              │ ingest:queue     │
                  └───┬──────┬───┬───┘                              └────────┬─────────┘
                      │      │   │                                           │ BLPOP
        ┌─────────────┘      │   └──────────────┐                            ▼
        ▼                    ▼                  ▼                  ┌──────────────────┐
┌───────────────┐   ┌────────────────┐  ┌────────────────┐         │ app.worker       │
│ Postgres 16   │   │ Qdrant         │  │ Groq + Tavily  │         │ PyPDFLoader →    │
│ app tables +  │   │ crag_documents │  │ (LLM + web)    │         │ chunk → fastembed│
│ checkpoints   │   │ owner_id index │  └────────────────┘         │ → Qdrant upsert  │
└───────────────┘   └────────────────┘                             └────────┬─────────┘
                            ▲                                              │
                            └──────────────────────────────────────────────┘
                    S3 (AWS) / Docker volume (local) holds raw PDFs
```

All state is scoped by the Clerk `sub` claim (`owner_id`): Postgres rows, Qdrant payload filters
(`metadata.owner_id`), and S3/local storage keys (`{user_id}/{doc_id}/{filename}`). `owner_filter()`
rejects empty tenant IDs so a filtered query can never become a global one.

## How it works, end to end

1. **Sign in.** Clerk Core 3 issues a session JWT; `getToken()` is wrapped for `ClerkOfflineError`, and the frontend sends the token as `Authorization: Bearer <jwt>`. The backend verifies the signature against Clerk JWKS (RS256) and checks issuer/audience. `REQUIRE_AUTH=true` in production (`REQUIRE_AUTH=false` only for local dev).
2. **Upload a PDF (async).** `POST /api/v1/documents` applies the user's ingest rate limit (5/min, 20/day), enforces the `.pdf` extension plus `%PDF-` magic-byte header (within the first 1024 bytes, per PDF spec) and 32 MB cap, then locks the user's Postgres row to serialize concurrent uploads and enforce per-account quotas (50 documents / 100 MB). Accepted uploads are saved to S3 or the local Docker volume, a `documents` row is inserted with `status="processing"`, a small JSON job (storage key only — never PDF bytes) is pushed to Redis `crag:ingest:queue`, and the API returns **202 Accepted** with the document record immediately.
3. **Background ingestion.** `app.worker` pops jobs with `BLPOP`, takes a per-document Redis lock, and runs `PyPDFLoader` → page cap (500) → `RecursiveCharacterTextSplitter(900, 150)` → utf-8 sanitization → chunk cap (1600) → local `fastembed` BGE embeddings → idempotent Qdrant upsert (stale points for that `(owner_id, document_id)` are deleted first). On success the row becomes `indexed` with `chunk_count`; on failure Qdrant points and the stored object are removed, the row becomes `failed` with the error message, and the storage quota is freed. S3 downloads use unique `/tmp/crag-uploads/<uuid>.pdf` files that are always cleaned up. On worker restart, `recover_stale_jobs()` re-enqueues `processing` rows older than 45 minutes.
4. **Watch status.** The upload dialog polls `GET /api/v1/documents/{id}` every 2.5 s (up to 45 min) and the sidebar refreshes any `processing` documents every 3 s; each row shows `processing` / `indexed` / `failed`.
5. **Ask a question.** `POST /api/v1/chat/stream` (SSE) or `POST /api/v1/chat` (JSON) checks layered Redis rate limits, loads the thread's prior messages from Postgres, and runs the LangGraph CRAG graph with `PostgresSaver` checkpoints and a `RunBudget`. Nodes stream `status`, `token`, `rate_limit`, `error`, and `done` events; the response includes the verdict, document scores, kept strips, web sources, budget, latency, and a direct LangSmith run URL.
6. **Persist & trace.** Conversations, messages, `query_runs` (full trace + budget + LangSmith URL), `documents`, and LangGraph checkpoints live in Postgres. Deleting a thread removes its messages, runs, and checkpoints; deleting a document removes its Qdrant points and stored PDF.

## CRAG algorithm (exact notebook semantics)

| Step | Behavior |
| --- | --- |
| Retrieve | Top `k=4` Qdrant chunks filtered by `owner_id` |
| Doc eval | `DocEvalScore(score, reason)` via `ChatGroq.with_structured_output`, one call per chunk |
| Verdict | `CORRECT` if any `score > 0.7`; `INCORRECT` if all `score < 0.3`; else `AMBIGUOUS` |
| `good_docs` | Chunks with `score > 0.3` |
| `CORRECT` | `refine(good_docs)` → `generate` |
| `INCORRECT` | `rewrite_query → web_search → refine(web_docs) → generate` |
| `AMBIGUOUS` | `rewrite_query → web_search → refine(good_docs + web_docs) → generate` |
| Refine | `decompose_to_sentences` (`(?<=[.!?])\s+`, len > 20), `KeepOrDrop(keep)` LLM filter with parse/retry fallback, recompose |
| Rewrite | `WebQuery(query)`: 6–14 keyword words, recency constraint when implied |
| Answer | "Answer ONLY using the provided context. If the context is empty or insufficient, say: 'I don't know.'" |

## Strict rate limiting and ingestion caps (every level)

| Layer | Default | Enforcement |
| --- | --- | --- |
| User queries | 10/min, 60/hour, 200/day | Redis Lua sliding window |
| User uploads | 5/min, 20/day | Redis Lua sliding window |
| Client IP | 30/min | Redis Lua sliding window |
| Global Groq calls | 16/min total; 8/min main + 9/min fast model | Shared across all replicas; per-model windows keep free-tier keys under Groq's 10 RPM/model cap |
| Global Groq tokens | 60,000/min | Shared across all replicas |
| Per-query retrieval | max 4 chunks / 4 doc evals | `RunBudget` inside nodes |
| Per-query refinement | max 60 strips / 8 filter calls / 24k context chars | `RunBudget` (8 filter + 1 rewrite fits Groq's 10 RPM/model free tier) |
| Per-query web | max 1 search / 5 results | `RunBudget` |
| Per-query total | max 60 Groq calls / 30k est. tokens / 45 s | `RunBudget` + `asyncio.timeout` |
| Upload size | 32 MB PDF | FastAPI + nginx (`34m`) |
| PDF structure | `%PDF-` header, ≤ 500 pages, ≤ 1600 chunks | Upload magic-byte check + `ingest_pdf` worker limits |
| Account storage | ≤ 50 documents, ≤ 100 MB | Postgres row lock + quota check |

Redis failure is **fail-closed** (`REQUIRE_REDIS=true` → HTTP 503) rather than silently opening the limits. If the ingestion queue is unavailable, the upload is rolled back with HTTP 503. 429 responses include `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Scope`.

## Local quickstart

1. Copy `.env.example` to `.env`, `backend/.env`, and `frontend/.env`, then fill in:
   - Clerk: `CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY`, `VITE_CLERK_PUBLISHABLE_KEY`
   - Groq: `GROQ_API_KEY`
   - Tavily: `TAVILY_API_KEY`
   - LangSmith (optional but recommended): `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`
   - Or set `REQUIRE_AUTH=false` for local development without Clerk (never in production).
2. Start the stack (includes the ingestion `worker` service):
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost:3001`, sign in with Clerk, upload a PDF, wait for `indexed` in the sidebar, and ask a question.
4. To seed the sample PDF directly into Qdrant without Clerk:
   ```bash
   REQUIRE_AUTH=false python backend/scripts/seed.py dev-user
   ```
5. Run backend tests:
   ```bash
   cd backend && pytest -q
   ```

### Local ports
Host ports default to non-conflicting values (override in `.env` with `*_HOST_PORT` if needed); internal container ports stay unchanged.

| Service | URL |
| --- | --- |
| Frontend | http://localhost:3001 (`FRONTEND_HOST_PORT`) |
| Backend API docs | http://localhost:8000/docs (`BACKEND_HOST_PORT`) |
| Health / readiness | http://localhost:8000/healthz , /readyz |
| Qdrant | http://localhost:6335 (`QDRANT_HOST_PORT`), gRPC 6336 |
| Postgres | localhost:5432 (`POSTGRES_HOST_PORT`) |
| Redis | localhost:6380 (`REDIS_HOST_PORT`) |

## API surface

- `GET /healthz`, `GET /readyz` — probes (Postgres, Qdrant, Redis)
- `POST /api/v1/chat/stream` — SSE: `status`, `token`, `rate_limit`, `error`, `done`
- `POST /api/v1/chat` — non-streaming JSON with full trace
- `GET /api/v1/threads`, `GET /api/v1/threads/{id}/messages`, `DELETE /api/v1/threads/{id}` — chat history
- `GET /api/v1/runs/{id}` — persisted CRAG trace, budget, and LangSmith run URL
- `POST /api/v1/documents` — returns **202 Accepted** with `status: "processing"`; validates `%PDF-`, size, quotas, enqueues ingestion
- `GET /api/v1/documents` — list the current user's documents with status/chunk_count/error
- `GET /api/v1/documents/{id}` — poll ingestion status (`processing` / `indexed` / `failed`)
- `DELETE /api/v1/documents/{id}` — delete Qdrant points, stored PDF, and document row

Every query and document is scoped by the Clerk `sub` claim (`owner_id`) in Postgres, Qdrant payload filters, and S3 object keys.

## Observability

- LangGraph runs are named `corrective_rag` and tagged with `crag`, `clerk_user_id`, `conversation_id`, `run_id`, and `app_env`, so every node/LLM call appears in LangSmith under `LANGCHAIN_PROJECT`.
- `LANGCHAIN_CALLBACKS_BACKGROUND=false` is set in `app/config.py` when tracing is enabled so callback context (and run URLs) are not lost on request completion.
- `LangSmithRunCollector` captures the root run ID and stores its direct LangSmith URL in `query_runs`, surfaced in both the chat bubble and the trace panel.
- CloudWatch receives structured backend/worker/frontend/Qdrant logs, `CRAG/RateLimitExceeded` and `CRAG/IngestionFailed` metric filters + alarms, ALB 5xx alarm, and ECS container insights.

## AWS deployment (CDK)

```bash
cd infra/cdk
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cdk bootstrap
cdk deploy --all -c env=dev -c clerk_publishable_key=pk_live...
```

After deploy:
1. Populate the four Secrets Manager secrets (`crag/.../GroqKey`, `TavilyKey`, `LangSmithKey`, `ClerkSecretKey`). The backend and worker's `CLERK_PUBLISHABLE_KEY` is injected from the `-c clerk_publishable_key=...` context; build the frontend image with `--build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_live_...`.
2. Build and push `backend`, `frontend`, and `qdrant` images to the ECR repositories printed by CDK. The **same backend image** powers both the API and the ingestion worker (`command: ["python", "-m", "app.worker"]`), so only one backend image push is needed:
   ```bash
   docker build -t backend ./backend
   docker push <backend-repo>:latest
   docker build --build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_live_... -t frontend ./frontend
   docker push <frontend-repo>:latest
   docker pull qdrant/qdrant:v1.21.0
   docker tag qdrant/qdrant:v1.21.0 <qdrant-repo>:latest
   docker push <qdrant-repo>:latest
   ```
3. Force new ECS deployments (`aws ecs update-service --force-new-deployment ...`) if services were created before the images.
4. Point Clerk allowed origins and `https://<alb-dns>` / custom domain + HTTPS listener at the ALB.

Qdrant data lives on EFS mounted at `/qdrant/storage` with encryption at rest and an access point (uid/gid 1000). In AWS, `STORAGE_BACKEND=s3` uses the encrypted `CragUploads` bucket; both the backend and worker task roles receive read/write access. For higher scale, replace the Qdrant Fargate service with Qdrant Cloud and set `QDRANT_URL` + `QDRANT_API_KEY` in the backend and worker task definitions, with the collection pre-provisioned (384-dim cosine).

## Project layout

```
backend/
  app/
    auth/clerk.py        Clerk JWKS JWT verification
    config.py            env-driven settings, strict budgets/limits
    db/                  SQLAlchemy models, history helpers, PostgresSaver
    rag/                 state, chains, nodes, graph, vectorstore, ingestion,
                         ingest_queue (Redis), observability
    rate_limit/          Redis Lua limiter, per-run RunBudget
    routers/             chat (SSE), documents (async 202 + status), health
    storage.py           local volume / S3 + unique S3 temp download files
    worker.py            background PDF ingestion consumer + stale job recovery
    main.py              FastAPI app, CORS, 429 handler, lifespan
  scripts/seed.py        local PDF seed
  tests/                 pytest suite
  Dockerfile             bakes fastembed BGE weights into image
frontend/
  src/components/        ChatWindow, TracePanel, ThreadSidebar, UploadDialog (polling)
  src/lib/api.ts         SSE parser, Clerk bearer injection, document status API
  Dockerfile             Vite build + nginx (compose & ECS templates)
infra/cdk/stacks/        network, data, service stacks (backend + worker + frontend + Qdrant)
docker-compose.yml       local full stack (6 services incl. worker)
.env.example             all tunables
```
