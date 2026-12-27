# Corrective RAG (CRAG) — Full-Stack Reference Implementation

A production-shaped, AWS-compatible Corrective RAG application

- **Graph / orchestration:** LangGraph + LangChain (`StateGraph`, `PostgresSaver` checkpointer)
- **LLM:** Groq (`openai/gpt-oss-120b` main, `openai/gpt-oss-20b` fast; override with `GROQ_MODEL` / `GROQ_FAST_MODEL`), all three structured chains use `json_mode`
- **Embeddings:** local `fastembed` / `BAAI/bge-small-en-v1.5` (384-dim, ONNX; Groq has no embeddings API; weights baked into the backend image)
- **Vector store:** Qdrant with `owner_id` payload index for per-user tenant isolation
- **Web fallback:** Tavily (`TavilySearch(max_results=5)`) for `INCORRECT` / `AMBIGUOUS` verdicts
- **Auth:** Clerk Core 3 (`@clerk/react` v6) session JWT verified against Clerk JWKS (RS256), `owner_id = sub`
- **History:** PostgreSQL (app tables + LangGraph checkpoints)
- **Ingestion:** asynchronous Redis job queue + dedicated worker (`python -m app.worker`), 202 upload response, `GET /api/v1/documents/{id}` status polling, `%PDF-` validation, page/chunk/account quotas
- **Rate limiting:** Redis atomic sliding-window Lua, fail-closed across replicas, plus per-run node budgets
- **Observability:** Structured JSON logs + CloudWatch logs/metrics/alarms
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
5. **Ask a question.** `POST /api/v1/chat/stream` (SSE) or `POST /api/v1/chat` (JSON) checks layered Redis rate limits, loads the thread's prior messages from Postgres, and runs the LangGraph CRAG graph with `PostgresSaver` checkpoints and a `RunBudget`. Nodes stream `status`, `token`, `rate_limit`, `error`, and `done` events; the response includes the answer, verdict, evidence summary, and sources.
6. **Persist & trace.** Conversations, messages, `query_runs` (full trace + budget), `documents`, and LangGraph checkpoints live in Postgres. Deleting a thread removes its messages, runs, and checkpoints; deleting a document removes its Qdrant points and stored PDF.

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
- `GET /api/v1/runs/{id}` — persisted CRAG trace and budget
- `POST /api/v1/documents` — returns **202 Accepted** with `status: "processing"`; validates `%PDF-`, size, quotas, enqueues ingestion
- `GET /api/v1/documents` — list the current user's documents with status/chunk_count/error
- `GET /api/v1/documents/{id}` — poll ingestion status (`processing` / `indexed` / `failed`)
- `DELETE /api/v1/documents/{id}` — delete Qdrant points, stored PDF, and document row

Every query and document is scoped by the Clerk `sub` claim (`owner_id`) in Postgres, Qdrant payload filters, and S3 object keys.

## Observability

- CloudWatch receives structured backend/worker/frontend/Qdrant logs, `CRAG/RateLimitExceeded` and `CRAG/IngestionFailed` metric filters + alarms, ALB 5xx alarm, and ECS container insights.

## AWS deployment (CDK) — detailed steps

The infrastructure is defined as Python AWS CDK in `infra/cdk/` and deploys three stacks:
- `CragNetwork-<env>` — VPC (2 AZs; 1 NAT in dev, 2 in prod), public/private/isolated subnets, and security groups (ALB, backend, frontend, Qdrant, data).
- `CragData-<env>` — RDS PostgreSQL 16 (generated credentials in Secrets Manager, isolated subnets, encrypted), ElastiCache Redis 7.1, EFS for Qdrant storage (encrypted, access point `uid/gid 1000`), S3 uploads bucket (encrypted, public access blocked, SSL enforced), and Secrets Manager secrets for Groq/Tavily/Clerk (created empty, retained).
- `CragService-<env>` — ECS Fargate cluster (Container Insights), ECR repos, ALB + target groups/routing, Cloud Map namespace (`crag-<env>.local`), and services: **backend** (FastAPI, port 8000), **worker** (same backend image, `python -m app.worker`), **qdrant** (port 6333, EFS mounted at `/qdrant/storage`), **frontend** (nginx, port 80, proxies `/api/` to backend). Includes autoscaling and CloudWatch alarms.

### 0. Prerequisites

- An AWS account and an IAM identity with permissions to create VPC/ECS/ECR/ALB/RDS/ElastiCache/EFS/S3/SecretsManager/CloudWatch/IAM/Cloud Map resources (AdministratorAccess is simplest for first bootstrap).
- AWS CLI v2 configured (`aws configure` / SSO) for the target account/region.
- Node.js (for the CDK CLI) and Docker (to build/push images).
- Python 3.11+.
- API keys/accounts ready: Clerk publishable + secret key, Groq API key, Tavily API key.
- Decide: `<env>` = `dev` or `prod`, `<region>` (example `us-east-1`), and a Clerk publishable key (`pk_live_...` for a real deployment).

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

CDK needs a bootstrap stack (staging bucket/roles) in the target account+region.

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

### 2. Deploy the stacks

`app.py` reads two context values:
- `env` — `dev` or `prod` (defaults to `dev`).
- `clerk_publishable_key` — injected into backend/worker as `CLERK_PUBLISHABLE_KEY` (also required as a frontend build arg in step 4).

```bash
# from infra/cdk (venv active)
cdk synth -c env=dev -c clerk_publishable_key=pk_live_xxx
cdk deploy --all -c env=dev -c clerk_publishable_key=pk_live_xxx
```

Notes:
- Use `-c env=prod` for production sizing/retention (Multi-AZ RDS, larger tasks, deletion protection/retain on data resources, 2 NAT gateways).
- The command prints stack outputs you will need: `AlbDns` / `ApplicationUrl`, `BackendRepoUri`, `FrontendRepoUri`, `QdrantRepoUri`, Postgres/Redis endpoints, uploads bucket.
- First deploy creates the ECS services; they will not become healthy until valid images/secrets are in place (steps 3–5).

### 3. Populate Secrets Manager values

CDK creates these secrets (names include the stack/deploy env; confirm in the AWS console/CLI): `crag/.../GroqKey`, `crag/.../TavilyKey`, `crag/.../ClerkSecretKey`. The RDS secret is generated and wired automatically.

Set the secret values (plain string secrets) before/when rolling the services:

```bash
aws secretsmanager put-secret-value --secret-id <GROQ_SECRET_NAME_OR_ARN>   --secret-string "<GROQ_API_KEY>"
aws secretsmanager put-secret-value --secret-id <TAVILY_SECRET_NAME_OR_ARN> --secret-string "<TAVILY_API_KEY>"
aws secretsmanager put-secret-value --secret-id <CLERK_SECRET_NAME_OR_ARN>  --secret-string "<CLERK_SECRET_KEY>"
```

Important: the Clerk **publishable** key is not a secret here — it is passed as CDK context (`clerk_publishable_key`) for the backend/worker and baked into the frontend image at build time (step 4). Keep real keys out of git.

### 4. Build and push container images to ECR

Log in to ECR, then build/push the three images. The **same backend image** is used by both the API service and the ingestion worker (`command: ["python", "-m", "app.worker"]`), so you only build/push backend once.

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

# qdrant (pin the version to match local/dev)
docker pull qdrant/qdrant:v1.21.0
docker tag qdrant/qdrant:v1.21.0 <QdrantRepoUri>:latest
docker push <QdrantRepoUri>:latest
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
aws ecs update-service --cluster $CLUSTER --service <QDRANT_SERVICE_NAME>   --force-new-deployment
```

Find the exact service names in the ECS console or:
```bash
aws ecs list-services --cluster crag-<env>
```

### 6. Configure Clerk, DNS, and HTTPS

- In the Clerk dashboard, add your deployed origin to allowed origins/redirect URLs (e.g. `https://app.example.com`, and the ALB DNS during testing).
- The ALB serves **HTTP :80** by default (CDK output `ApplicationUrl`). For production, add an ACM certificate + HTTPS (:443) listener and redirect HTTP->HTTPS (extend `service_stack.py` or configure in the console), then point your domain (Route 53/your DNS) at the ALB DNS.
- The backend enforces `REQUIRE_AUTH=true` and `REQUIRE_REDIS=true` in this deployment; ensure Clerk keys are valid.

### 7. Verify the deployment

```bash
# ALB health (backend)
curl -i http://<ALB_DNS>/healthz
curl -i http://<ALB_DNS>/readyz

# frontend
curl -I http://<ALB_DNS>/
```

Then sign in via Clerk in the browser, upload a small PDF, confirm it transitions `processing -> indexed`, and ask a question (SSE stream should return an answer with evidence).

Check logs in CloudWatch log groups `/` prefixed per service (`crag` backend/worker/frontend/qdrant log groups created by the stack) and ECS service events for rollout issues.

### 8. How the deployed runtime is wired (reference)

- **Routing:** ALB forwards `/api/*` to backend target group (`/healthz` health check); default to frontend. ALB idle timeout is 10 minutes (large uploads/streaming).
- **Service discovery:** Cloud Map private namespace `crag-<env>.local` — backend at `backend.crag-<env>.local:8000`, qdrant at `qdrant.crag-<env>.local:6333`.
- **Backend/worker env:** `REQUIRE_AUTH=true`, `REQUIRE_REDIS=true`, `STORAGE_BACKEND=s3`, `S3_BUCKET=<uploads bucket>`, `QDRANT_URL=http://qdrant.crag-<env>.local:6333`, `REDIS_URL=redis://<elasticache-endpoint>/0`, Postgres host/port/db/user/password from the RDS secret. Backend also receives `GROQ_API_KEY`, `TAVILY_API_KEY`, `CLERK_SECRET_KEY` from Secrets Manager.
- **Storage:** uploads go to the encrypted S3 bucket (both backend and worker task roles have read/write). Qdrant data persists on EFS (`/qdrant/storage`).
- **Scaling/alarms:** backend autoscales on CPU (70%) and ALB request count; CloudWatch alarms for ALB 5xx, rate-limit spikes, and ingestion failures.

### 9. Updating a running deployment

- **App code change:** rebuild/push the affected image(s) and `update-service --force-new-deployment`. Remember: backend image change requires rolling **both** backend and worker.
- **Frontend Clerk key change:** rebuild the frontend image with the new `--build-arg VITE_CLERK_PUBLISHABLE_KEY=...` and redeploy frontend (the key is baked into the static bundle).
- **Infra change:** edit stacks under `infra/cdk/stacks/`, `cdk diff -c env=<env> -c clerk_publishable_key=...`, then `cdk deploy --all ...`.
- **Secret rotation:** `put-secret-value` then force a new deployment so tasks pick up refreshed values.

### 10. Troubleshooting

- **Tasks keep restarting / unhealthy:** check ECS service Events and CloudWatch logs. Confirm secrets are populated, ECR images exist, and security groups allow backend->RDS(5432)/Redis(6379)/Qdrant(6333) and Qdrant->EFS(2049).
- **`/readyz` fails:** indicates Postgres, Redis, or Qdrant is unreachable from the backend task (SG/VPC/endpoint/creds).
- **Uploads stuck `processing`:** check worker logs; worker needs S3 read/write, Redis reachability, Qdrant reachability, and the queue (`crag:ingest:queue`). Stale jobs are re-enqueued after 45 minutes.
- **401 auth errors:** verify Clerk secret key in Secrets Manager, `CLERK_PUBLISHABLE_KEY` context, frontend built with the matching `VITE_CLERK_PUBLISHABLE_KEY`, and Clerk allowed origins include your domain.
- **CORS/browser origin issues:** set `CORS_ORIGINS` to your exact frontend origin(s) if needed.
- **Qdrant collection/dimension issues:** collection is auto-created at 384 dims (`BAAI/bge-small-en-v1.5`); if you change embedding model/dimension, provision a compatible collection.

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
