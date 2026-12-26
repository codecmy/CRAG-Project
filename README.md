# Corrective RAG (CRAG) — Full-Stack Reference Implementation

A production-shaped, AWS-compatible Corrective RAG application ported faithfully from
[`campusx-official/corrective-rag/6_ambiguous.ipynb`](https://github.com/campusx-official/corrective-rag/blob/main/6_ambiguous.ipynb).

- **Graph / orchestration:** LangGraph + LangChain (`StateGraph`, `PostgresSaver` checkpointer, LangSmith callback tracing)
- **LLM:** Groq (`openai/gpt-oss-120b` main, `openai/gpt-oss-20b` fast; override with `GROQ_MODEL` / `GROQ_FAST_MODEL`)
- **Embeddings:** local `fastembed` / `BAAI/bge-small-en-v1.5` (Groq has no embeddings API; weights baked into the backend image)
- **Vector store:** Qdrant with `owner_id` payload index for per-user tenant isolation
- **Web fallback:** Tavily (`TavilySearch(max_results=5)`) for `INCORRECT` / `AMBIGUOUS` verdicts
- **Auth:** Clerk Core 3 (`@clerk/react` v6) session JWT verified against Clerk JWKS (RS256), `owner_id = sub`
- **History:** PostgreSQL (app tables + LangGraph checkpoints)
- **Rate limiting:** Redis atomic sliding-window Lua, fail-closed across replicas, plus per-run node budgets
- **Observability:** LangSmith traces (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_CALLBACKS_BACKGROUND=false` in production) + CloudWatch logs/metrics/alarms
- **Frontend:** React + Vite + Tailwind, SSE streaming answers, live CRAG verdict/scores/strips/source trace panel, thread history, PDF upload
- **AWS:** ECS Fargate (backend, frontend, Qdrant), ALB, EFS for Qdrant, RDS Postgres 16, ElastiCache Redis, S3 uploads, Secrets Manager, Cloud Map service discovery, CDK stacks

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
| Refine | `decompose_to_sentences` (`(?<=[.!?])\s+`, len > 20), `KeepOrDrop(keep)` LLM filter, recompose |
| Rewrite | `WebQuery(query)`: 6–14 keyword words, recency constraint when implied |
| Answer | "Answer ONLY using the provided context. If the context is empty or insufficient, say: 'I don't know.'" |

Ingestion uses `PyPDFLoader` + `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)` + utf-8 sanitization, matching the notebook. Embedding runs on CPU inside the backend image (`fastembed` / ONNX), so indexing a large PDF (e.g. the 25 MB, 613-page sample) takes several minutes; the upload endpoint stays responsive while indexing runs in a worker thread. Tune `FASTEMBED_THREADS` and ECS task CPU for faster indexing.

## Strict rate limiting (every level)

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

Redis failure is **fail-closed** (`REQUIRE_REDIS=true` → HTTP 503) rather than silently opening the limits.
429 responses include `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Scope`.

## Local quickstart

1. Copy `.env.example` to `.env`, `backend/.env`, and `frontend/.env`, then fill in:
   - Clerk: `CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY`, `VITE_CLERK_PUBLISHABLE_KEY`
   - Groq: `GROQ_API_KEY`
   - Tavily: `TAVILY_API_KEY`
   - LangSmith (optional but recommended): `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`
   - Or set `REQUIRE_AUTH=false` for local development without Clerk (never in production).
2. Start the stack:
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost:3001`, sign in with Clerk, upload `designing-data-intensive-applications.pdf`, and ask a question.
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
- `POST /api/v1/documents`, `GET /api/v1/documents`, `DELETE /api/v1/documents/{id}` — tenant-scoped PDFs

Every query and document is scoped by the Clerk `sub` claim (`owner_id`) in Postgres, Qdrant payload filters, and S3 object keys.

## Observability

- LangGraph runs are named `corrective_rag` and tagged with `crag`, `clerk_user_id`, `conversation_id`, `run_id`, and `app_env`, so every node/LLM call appears in LangSmith under `LANGCHAIN_PROJECT`.
- `LANGCHAIN_CALLBACKS_BACKGROUND=false` is set in `app/config.py` when tracing is enabled so callback context (and run URLs) are not lost on request completion.
- `LangSmithRunCollector` captures the root run ID and stores its direct LangSmith URL in `query_runs`, surfaced in both the chat bubble and the trace panel.
- CloudWatch receives structured backend/frontend/Qdrant logs, `CRAG/RateLimitExceeded` metric filter + alarm, ALB 5xx alarm, and ECS container insights.

## AWS deployment (CDK)

```bash
cd infra/cdk
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cdk bootstrap
cdk deploy --all -c env=dev -c clerk_publishable_key=pk_live_...
```

After deploy:
1. Populate the four Secrets Manager secrets (`crag/.../GroqKey`, `TavilyKey`, `LangSmithKey`, `ClerkSecretKey`). The backend's `CLERK_PUBLISHABLE_KEY` is injected from the `-c clerk_publishable_key=...` context; build the frontend image with `--build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_live_...`.
2. Build and push `backend`, `frontend`, and `qdrant` images to the ECR repositories printed by CDK:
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

Qdrant data lives on EFS mounted at `/qdrant/storage` with encryption at rest and an access point (uid/gid 1000). For higher scale, replace the Qdrant Fargate service with Qdrant Cloud and set `QDRANT_URL` + `QDRANT_API_KEY` in the backend task definition.

## Project layout

```
backend/
  app/
    auth/clerk.py        Clerk JWKS JWT verification
    config.py            env-driven settings, strict budgets/limits
    db/                  SQLAlchemy models, history helpers, PostgresSaver
    rag/                 state, chains, nodes, graph, vectorstore, ingestion, observability
    rate_limit/          Redis Lua limiter, per-run RunBudget
    routers/             chat (SSE), documents, health
    main.py              FastAPI app, CORS, 429 handler, lifespan
  scripts/seed.py        local PDF seed
  tests/                 pytest suite
  Dockerfile             bakes fastembed BGE weights into image
frontend/
  src/components/        ChatWindow, TracePanel, ThreadSidebar, UploadDialog
  src/lib/api.ts         SSE parser + Clerk bearer injection
  Dockerfile             Vite build + nginx (compose & ECS templates)
infra/cdk/stacks/        network, data, service stacks
docker-compose.yml       local full stack
.env.example             all tunables
```
