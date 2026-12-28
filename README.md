# Corrective RAG (CRAG) — Full-Stack Reference Implementation

A production-shaped, AWS-compatible Corrective RAG application

- **Graph / orchestration:** LangGraph + LangChain (`StateGraph`, `PostgresSaver` checkpointer)
- **LLM:** Groq (`openai/gpt-oss-120b` main, `openai/gpt-oss-20b` fast; override with `GROQ_MODEL` / `GROQ_FAST_MODEL`), all three structured chains use `json_mode`
- **Embeddings:** local `fastembed` / `BAAI/bge-small-en-v1.5` (384-dim, ONNX; Groq has no embeddings API; weights baked into the backend image)
- **Vector store:** PostgreSQL `pgvector` (`document_chunks` table with HNSW cosine index) with `owner_id` filtering for per-user tenant isolation
- **Web fallback:** Tavily (`TavilySearch(max_results=5)`) for `INCORRECT` / `AMBIGUOUS` verdicts
- **Auth:** Clerk Core 3 (`@clerk/react` v6) session JWT verified against Clerk JWKS (RS256), `owner_id = sub`
- **History & checkpoints:** PostgreSQL (app tables, `document_chunks`, and LangGraph checkpoints)
- **Ingestion:** asynchronous Redis job queue + dedicated worker (`python -m app.worker`), 202 upload response, `GET /api/v1/documents/{id}` status polling, `%PDF-` validation, page/chunk/account quotas
- **Rate limiting:** Redis atomic sliding-window Lua, fail-closed across replicas, plus per-run node budgets
- **Observability:** LangSmith tracing (`langsmith==0.18.3`, optional via `LANGCHAIN_TRACING_V2`) + structured logs + CloudWatch logs/metrics/alarms
- **Frontend:** React + Vite + Tailwind, SSE streaming answers, live CRAG verdict/scores/strips/source trace panel, thread history, PDF upload with status polling
- **AWS:** ECS Fargate (backend, worker, frontend), ALB, RDS PostgreSQL 16.13 (`pgvector`), ElastiCache Redis, S3 uploads, Secrets Manager, Cloud Map service discovery, CDK stacks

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
                  └───┬──────────┬───┘                              └────────┬─────────┘
                      │          │                                           │ BLPOP
        ┌─────────────┘          └──────────────┐                            ▼
        ▼                                       ▼                  ┌──────────────────┐
┌───────────────────────────┐         ┌────────────────┐           │ app.worker       │
│ Postgres 16 + pgvector    │◄────────│ Groq + Tavily  │           │ PyPDFLoader →    │
│ app tables + checkpoints  │         │ (LLM + web)    │           │ chunk → fastembed│
│ + document_chunks (HNSW)  │         └────────────────┘           │ → pgvector insert│
└───────────────────────────┘                                      └────────┬─────────┘
                            ▲                                               │
                            └───────────────────────────────────────────────┘
                    S3 (AWS) / Docker volume (local) holds raw PDFs
```

All state is scoped by the Clerk `sub` claim (`owner_id`): Postgres rows (including `document_chunks.owner_id`) and S3/local storage keys (`{user_id}/{doc_id}/{filename}`). `owner_filter()` rejects empty tenant IDs so a filtered query can never become a global one.

## How it works, end to end

1. **Sign in.** Clerk Core 3 issues a session JWT; `getToken()` is wrapped for `ClerkOfflineError`, and the frontend sends the token as `Authorization: Bearer <jwt>`. The backend verifies the signature against Clerk JWKS (RS256) and checks issuer/audience. `REQUIRE_AUTH=true` in production (`REQUIRE_AUTH=false` only for local dev).
2. **Upload a PDF (async).** `POST /api/v1/documents` applies the user's ingest rate limit (5/min, 20/day), enforces the `.pdf` extension plus `%PDF-` magic-byte header (within the first 1024 bytes, per PDF spec) and 32 MB cap, then locks the user's Postgres row to serialize concurrent uploads and enforce per-account quotas (50 documents / 100 MB). Accepted uploads are saved to S3 or the local Docker volume, a `documents` row is inserted with `status="processing"`, a small JSON job (storage key only — never PDF bytes) is pushed to Redis `crag:ingest:queue`, and the API returns **202 Accepted** with the document record immediately.
3. **Background ingestion.** `app.worker` pops jobs with `BLPOP`, takes a per-document Redis lock, and runs `PyPDFLoader` → page cap (500) → `RecursiveCharacterTextSplitter(900, 150)` → utf-8 sanitization → chunk cap (1600) → local `fastembed` BGE embeddings → idempotent `document_chunks` insert (stale rows for that `(owner_id, document_id)` are deleted first). On success the row becomes `indexed` with `chunk_count`; on failure the chunks and stored object are removed, the row becomes `failed` with the error message, and the storage quota is freed. S3 downloads use unique `/tmp/crag-uploads/<uuid>.pdf` files that are always cleaned up. On worker restart, `recover_stale_jobs()` re-enqueues `processing` rows older than 45 minutes.
4. **Watch status.** The upload dialog polls `GET /api/v1/documents/{id}` every 2.5 s (up to 45 min) and the sidebar refreshes any `processing` documents every 3 s; each row shows `processing` / `indexed` / `failed`.
5. **Ask a question.** `POST /api/v1/chat/stream` (SSE) or `POST /api/v1/chat` (JSON) checks layered Redis rate limits, loads the thread's prior messages from Postgres, and runs the LangGraph CRAG graph with `PostgresSaver` checkpoints and a `RunBudget`. Nodes stream `status`, `token`, `rate_limit`, `error`, and `done` events; the response includes the answer, verdict, evidence summary, and sources.
6. **Persist & trace.** Conversations, messages, `query_runs` (full trace + budget), `documents`, `document_chunks`, and LangGraph checkpoints all live in Postgres. Deleting a thread removes its messages, runs, and checkpoints; deleting a document removes its `document_chunks` rows and stored PDF. When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` is set, LangGraph/LangChain traces are exported to LangSmith (`LANGCHAIN_CALLBACKS_BACKGROUND=false` so spans flush before the request completes).

### Database schema initialization

There is no separate migration tool (e.g. Alembic) for initial setup. On startup:
- Both the FastAPI backend (`app.main`) and ingestion worker (`app.worker`) call `init_db()`, which runs `CREATE EXTENSION IF NOT EXISTS vector` and `Base.metadata.create_all` for `users`, `documents`, `conversations`, `messages`, `query_runs`, and `document_chunks`.
- The FastAPI backend calls `AsyncPostgresSaver.setup()` inside `checkpointer()` to create/update LangGraph's checkpoint tables.

Note: `create_all` only creates missing tables — for future column/type/dimension changes against an existing RDS database, introduce Alembic or run explicit `ALTER TABLE` scripts.

## CRAG algorithm (exact notebook semantics)

![CRAG LangGraph Agent Workflow](./docs/crag-langgraph-workflow.png)

| Step | Behavior |
| --- | --- |
| Retrieve | Top `k=4` `pgvector` chunks (cosine distance via HNSW) filtered by `owner_id` |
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
   - Optional LangSmith tracing: `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT=crag-dev`, `LANGSMITH_ENDPOINT=https://api.smith.langchain.com`
   - Embedding model override (if needed): `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`
   - Or set `REQUIRE_AUTH=false` for local development without Clerk (never in production).
2. Start the stack (`postgres` using `pgvector/pgvector:pg16`, `redis`, `backend`, `worker`, `frontend`):
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost:3001`, sign in with Clerk, upload a PDF, wait for `indexed` in the sidebar, and ask a question.
4. To seed the sample PDF directly into Postgres `pgvector` without Clerk:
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
| Postgres (`pgvector`) | localhost:5432 (`POSTGRES_HOST_PORT`) |
| Redis | localhost:6380 (`REDIS_HOST_PORT`) |

## API surface

- `GET /healthz`, `GET /readyz` — probes (`postgres`, `vector_store` checking `document_chunks`, `redis`)
- `POST /api/v1/chat/stream` — SSE: `status`, `token`, `rate_limit`, `error`, `done`
- `POST /api/v1/chat` — non-streaming JSON with full trace
- `GET /api/v1/threads`, `GET /api/v1/threads/{id}/messages`, `DELETE /api/v1/threads/{id}` — chat history
- `GET /api/v1/runs/{id}` — persisted CRAG trace and budget
- `POST /api/v1/documents` — returns **202 Accepted** with `status: "processing"`; validates `%PDF-`, size, quotas, enqueues ingestion
- `GET /api/v1/documents` — list the current user's documents with status/chunk_count/error
- `GET /api/v1/documents/{id}` — poll ingestion status (`processing` / `indexed` / `failed`)
- `DELETE /api/v1/documents/{id}` — delete `document_chunks` rows, stored PDF, and document row

Every query and document is scoped by the Clerk `sub` claim (`owner_id`) in Postgres and S3 object keys.

## Observability

- **LangSmith:** enabled in ECS (`LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_PROJECT=crag-<env>`, `LANGCHAIN_CALLBACKS_BACKGROUND=false`) and optional locally. Traces LangGraph runs (`corrective_rag`) and all child LLM/retriever spans.
- **CloudWatch:** receives structured backend/worker/frontend logs, `CRAG/RateLimitExceeded` and `CRAG/IngestionFailed` metric filters + alarms, ALB 5xx alarm, and ECS container insights.

## AWS deployment (CDK) — detailed steps

The infrastructure is defined as Python AWS CDK in `infra/cdk/` and deploys three stacks:
- `CragNetwork-<env>` — VPC (2 AZs; 1 NAT in dev, 2 in prod), public/private/isolated subnets, and security groups (ALB, backend, frontend, data). *(Legacy `QdrantSg` remains defined in the network stack for existing deployments.)*
- `CragData-<env>` — RDS PostgreSQL `16.13` (generated credentials in Secrets Manager, isolated subnets, encrypted, hosts app tables + checkpoints + `pgvector`), ElastiCache Redis 7.1, S3 uploads bucket (encrypted, public access blocked, SSL enforced). *(Legacy EFS and placeholder secrets `GroqKey`/`TavilyKey`/`ClerkSecretKey` remain defined in `data_stack.py`.)*
- `CragService-<env>` — ECS Fargate cluster (Container Insights), ALB + target groups/routing, Cloud Map namespace (`crag-<env>.local`), and services with deployment circuit breaker rollback: **backend** (FastAPI, port 8000), **worker** (same backend image, `python -m app.worker`), **frontend** (nginx, port 80, proxies `/api/` to backend). Includes autoscaling and CloudWatch alarms.

### 0. Prerequisites

- An AWS account and an IAM identity with permissions to create VPC/ECS/ECR/ALB/RDS/ElastiCache/S3/SecretsManager/CloudWatch/IAM/Cloud Map resources (AdministratorAccess is simplest for first bootstrap).
- AWS CLI v2 configured (`aws configure` / SSO) for the target account/region.
- Node.js (for the CDK CLI) and Docker (to build/push images).
- Python 3.11+.
- API keys/accounts ready: Clerk publishable + secret key, Groq API key, Tavily API key, LangSmith API key.
- Decide: `<env>` = `dev` or `prod`, `<region>` (example `ap-south-1` or `us-east-1`), and a Clerk publishable key (`pk_live_...` for a real deployment).

```bash
# confirm identity/region
aws sts get-caller-identity
aws configure get region
```

Install the CDK CLI (once):
```bash
npm install -g aws-cdk
cdk --version
```

### 1. Bootstrap CDK (once per account/region)

```bash
cd infra/cdk
python -m venv .venv
# Windows PowerShell:
. .venv/Scripts/Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# bootstrap (replace account/region)
cdk bootstrap aws://<ACCOUNT_ID>/<REGION>
```

### 2. Provision API secrets in Secrets Manager

`CragServiceStack` reads pre-provisioned **plain-string** secrets in Secrets Manager (not the placeholder secrets generated by `CragDataStack`). Pass their ARNs via CDK context if deploying to a different account/region:
- `-c groq_secret_arn=<ARN>` (`GROQ_API_KEY`)
- `-c tavily_secret_arn=<ARN>` (`TAVILY_API_KEY`)
- `-c clerk_secret_arn=<ARN>` (`CLERK_SECRET_KEY`)
- `-c langsmith_secret_arn=<ARN>` (`LANGSMITH_API_KEY`)

The RDS Postgres secret is generated and wired automatically by `CragDataStack`.

### 3. Deploy the stacks

```bash
# from infra/cdk (venv active)
cdk synth -c env=dev -c clerk_publishable_key=pk_live_xxx
cdk deploy --all -c env=dev -c clerk_publishable_key=pk_live_xxx
```

Notes:
- Use `-c env=prod` for production sizing/retention (Multi-AZ RDS, larger tasks, deletion protection/retain on data resources, 2 NAT gateways).
- The command prints stack outputs you will need: `AlbDns` / `ApplicationUrl`, `BackendRepoUri`, `FrontendRepoUri`, Postgres/Redis endpoints, uploads bucket.
- First deploy creates the ECS services; they will not become healthy until valid images and secrets are in place.
- Note: `CragAlb` uses the auto-generated ALB DNS name (`*.elb.amazonaws.com`). Destroying and redeploying the stack generates a new ALB URL; add a custom domain (e.g. Route 53 Alias record) if you want a permanent URL.

### 4. Build and push container images to ECR

The **same backend image** is used by both the API service and the ingestion worker (`command: ["python", "-m", "app.worker"]`), so you only build/push backend once.

```bash
# from the repo root
ACCOUNT_ID=<ACCOUNT_ID>
REGION=<REGION>
REGISTRY=$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com

aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REGISTRY

# backend (also used by the worker)
docker build -t crag-backend ./backend
docker tag crag-backend:latest <BackendRepoUri>:latest
docker push <BackendRepoUri>:latest

# frontend (Vite bakes the Clerk publishable key at build time)
docker build --build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_live_xxx -t crag-frontend ./frontend
docker tag crag-frontend:latest <FrontendRepoUri>:latest
docker push <FrontendRepoUri>:latest
```

PowerShell equivalent for ECR login:
```powershell
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"
```

### 5. Force new ECS deployments

If the services were created before the images/secrets were ready, roll them so they pull `:latest` and the current task definitions:

```bash
CLUSTER=crag-<env>
aws ecs update-service --cluster $CLUSTER --service <BACKEND_SERVICE_NAME>  --force-new-deployment
aws ecs update-service --cluster $CLUSTER --service <WORKER_SERVICE_NAME>   --force-new-deployment
aws ecs update-service --cluster $CLUSTER --service <FRONTEND_SERVICE_NAME> --force-new-deployment
```

### 6. Configure Clerk, DNS, and HTTPS

- In the Clerk dashboard, add your deployed origin to allowed origins/redirect URLs (e.g. `https://app.example.com`, and the ALB DNS during testing).
- The ALB serves **HTTP :80** by default (CDK output `ApplicationUrl`). For production, add an ACM certificate + HTTPS (:443) listener and redirect HTTP->HTTPS, then point your domain (Route 53/your DNS) at the ALB DNS.
- The backend enforces `REQUIRE_AUTH=true` and `REQUIRE_REDIS=true` in this deployment; ensure Clerk keys are valid.

### 7. Verify the deployment

```bash
# frontend / ALB
curl -I http://<ALB_DNS>/
```

Note: ALB only forwards `/api/*` to the backend target group; `/healthz` and `/readyz` are probed directly by the ALB and container health checks against port `8000` (hitting them via the ALB URL returns the frontend SPA HTML).

Sign in via Clerk in the browser, upload a small PDF, confirm it transitions `processing -> indexed`, and ask a question (SSE stream should return an answer with evidence). If LangSmith is enabled, check the `crag-<env>` project for the `corrective_rag` trace.

### 8. How the deployed runtime is wired (reference)

- **Routing:** ALB forwards `/api/*` to backend target group (`/healthz` health check); default to frontend. ALB idle timeout is 10 minutes (large uploads/streaming).
- **Service discovery:** Cloud Map private namespace `crag-<env>.local` — backend at `backend.crag-<env>.local:8000`.
- **Backend/worker env:** `REQUIRE_AUTH=true`, `REQUIRE_REDIS=true`, `STORAGE_BACKEND=s3`, `S3_BUCKET=<uploads bucket>`, `REDIS_URL=redis://<elasticache-endpoint>/0`, `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_PROJECT=crag-<env>`, `LANGCHAIN_CALLBACKS_BACKGROUND=false`, `LANGSMITH_ENDPOINT=https://api.smith.langchain.com`, Postgres host/port/db/user/password from the RDS secret. Backend receives `GROQ_API_KEY`, `TAVILY_API_KEY`, `CLERK_SECRET_KEY`, and `LANGCHAIN_API_KEY` from Secrets Manager; worker receives `LANGCHAIN_API_KEY`.
- **Storage:** uploads go to the encrypted S3 bucket (both backend and worker task roles have read/write). Vectors and app state live in RDS PostgreSQL 16.13 with `pgvector`.
- **Scaling/alarms:** backend autoscales on CPU (70%) and ALB request count; CloudWatch alarms for ALB 5xx, rate-limit spikes, and ingestion failures.

### 9. Updating a running deployment

- **App code change:** rebuild/push the affected image(s) and `update-service --force-new-deployment`. Remember: backend image change requires rolling **both** backend and worker.
- **Frontend Clerk key change:** rebuild the frontend image with the new `--build-arg VITE_CLERK_PUBLISHABLE_KEY=...` and redeploy frontend (the key is baked into the static bundle).
- **Infra change:** edit stacks under `infra/cdk/stacks/`, `cdk diff -c env=<env> -c clerk_publishable_key=...`, then `cdk deploy --all ...`.
- **Secret rotation:** `put-secret-value` then force a new deployment so tasks pick up refreshed values.

### 10. Troubleshooting

- **Tasks keep restarting / unhealthy:** check ECS service Events and CloudWatch logs. Confirm secrets are populated as plain strings, ECR images exist, and security groups allow backend->RDS(5432) and backend->Redis(6379).
- **`/readyz` fails:** indicates Postgres, the `document_chunks` table/`pgvector` extension, or Redis is unreachable from the backend task (SG/VPC/endpoint/creds).
- **Uploads stuck `processing`:** check worker logs; worker needs S3 read/write, Redis reachability, Postgres reachability, and the queue (`crag:ingest:queue`). Stale jobs are re-enqueued after 45 minutes.
- **401 auth errors:** verify Clerk secret key in Secrets Manager, `CLERK_PUBLISHABLE_KEY` context, frontend built with the matching `VITE_CLERK_PUBLISHABLE_KEY`, and Clerk allowed origins include your domain.
- **401 Groq errors:** verify the `GROQ_API_KEY` secret value in Secrets Manager matches a valid key and isn't pointing to a placeholder secret.
- **No traces in LangSmith:** confirm `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_CALLBACKS_BACKGROUND=false`, `LANGCHAIN_PROJECT=crag-<env>`, and that `LANGCHAIN_API_KEY` is populated and at least one chat request has executed after deployment.
- **CORS/browser origin issues:** set `CORS_ORIGINS` to your exact frontend origin(s) if needed.
- **Embedding dimension mismatch:** `document_chunks.embedding` is created at 384 dims (`BAAI/bge-small-en-v1.5`); if you change `EMBEDDING_MODEL` to a different dimension, recreate/migrate the table and HNSW index.

### 11. Teardown (non-prod)

```bash
cd infra/cdk
cdk destroy --all -c env=dev -c clerk_publishable_key=pk_live_xxx
```

`dev` is configured to destroy some resources (and auto-delete the uploads bucket objects) while prod retains/deletion-protects data resources (RDS, EFS, bucket, secrets). Always verify retained resources and ECR images manually to avoid ongoing charges. Also remove the CDK bootstrap stack only if no other CDK apps use it.

## Project layout

```
backend/
  app/
    auth/clerk.py        Clerk JWKS JWT verification
    config.py            env-driven settings, LangSmith mirroring, strict budgets/limits
    db/                  SQLAlchemy models (incl. DocumentChunk/pgvector), history helpers, PostgresSaver
    rag/                 state, chains, nodes, graph, vectorstore (pgvector), ingestion,
                         ingest_queue (Redis), observability
    rate_limit/          Redis Lua limiter, per-run RunBudget
    routers/             chat (SSE), documents (async 202 + status), health
    storage.py           local volume / S3 + unique S3 temp download files
    worker.py            background PDF ingestion consumer + stale job recovery
    main.py              FastAPI app, CORS, 429 handler, lifespan
  scripts/seed.py        local PDF seed into Postgres pgvector
  tests/                 pytest suite
  Dockerfile             bakes fastembed BGE weights into image
frontend/
  src/components/        ChatWindow, TracePanel, ThreadSidebar, UploadDialog (polling)
  src/lib/api.ts         SSE parser, Clerk bearer injection, document status API
  Dockerfile             Vite build + nginx (compose & ECS templates)
infra/cdk/stacks/        network, data, service stacks (backend + worker + frontend)
infra/architecture.eraser Eraser.io diagram-as-code source
docker-compose.yml       local full stack (5 services incl. worker and pgvector/pg16)
.env.example             all tunables
```

## AWS Cloud Architecture

![Corrective RAG (CRAG) — AWS Architecture (ap-south-1)](./Corrective%20RAG%20%28CRAG%29%20%E2%80%94%20AWS%20Architecture%20ap-south-1.png)

Source diagram-as-code for [eraser.io](https://www.eraser.io): [infra/architecture.eraser](./infra/architecture.eraser).
