# Corrective RAG (CRAG) — Full-Stack Reference Implementation

A production-shaped, AWS-compatible Corrective RAG application

- **Graph / orchestration:** LangGraph + LangChain (`StateGraph`, `PostgresSaver` checkpointer)
- **LLM:** Groq (`openai/gpt-oss-120b` main, `openai/gpt-oss-20b` fast; override with `GROQ_MODEL` / `GROQ_FAST_MODEL`), all three structured chains use `json_mode`
- **Embeddings:** local `fastembed` / `BAAI/bge-small-en-v1.5` (384-dim, ONNX; Groq has no embeddings API; weights baked into the backend image) + CLIP (`Qdrant/clip-ViT-B-32-*`, 512-dim) for image embeddings
- **Vector store:** PostgreSQL `pgvector` (`document_chunks` table with HNSW cosine index) with `owner_id` filtering for per-user tenant isolation, plus separate `image_assets`/`image_embeddings` tables for semantic image search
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
          S3 (AWS) / Docker volume `uploads` (local) holds raw PDFs and extracted PNGs
```

All state is scoped by the Clerk `sub` claim (`owner_id`): Postgres rows (including `document_chunks.owner_id`) and S3/local storage keys (`{user_id}/{doc_id}/{filename}` for PDFs, `{owner_id}/images/{document_id}/...` for extracted images). `owner_filter()` rejects empty tenant IDs so a filtered query can never become a global one.

## How it works, end to end

1. **Sign in.** Clerk Core 3 issues a session JWT; `getToken()` is wrapped for `ClerkOfflineError`, and the frontend sends the token as `Authorization: Bearer <jwt>`. The backend verifies the signature against Clerk JWKS (RS256) and checks issuer/audience. `REQUIRE_AUTH=true` in production (`REQUIRE_AUTH=false` only for local dev).
2. **Upload a PDF (async).** `POST /api/v1/documents` applies the user's ingest rate limit (5/min, 20/day), enforces the `.pdf` extension plus `%PDF-` magic-byte header (within the first 1024 bytes, per PDF spec) and 32 MB cap, then locks the user's Postgres row to serialize concurrent uploads and enforce per-account quotas (50 documents / 100 MB). Accepted uploads are saved to S3 or the local Docker volume, a `documents` row is inserted with `status="processing"`, a small JSON job (storage key only - never PDF bytes) is pushed to Redis `crag:ingest:queue`, and the API returns **202 Accepted** with the document record immediately.
3. **Background ingestion (two pipelines: text + images).** `app.worker` pops jobs with `BLPOP`, takes a per-document Redis lock, and runs:
   - **Text (RAG) pipeline:** `PyPDFLoader` -> page cap (500) -> `RecursiveCharacterTextSplitter(900, 150)` -> utf-8 sanitization -> chunk cap (1600) -> local `fastembed` BGE embeddings (`BAAI/bge-small-en-v1.5`, 384-dim) -> idempotent `document_chunks` insert (stale rows for that `(owner_id, document_id)` are deleted first).
   - **Image pipeline (best-effort, separate):** extract embedded images from the PDF, normalize/store them under a separate image prefix, embed each image with a CLIP vision model, and store metadata + vectors in `image_assets` / `image_embeddings` (512-dim). Image failures do **not** fail text indexing. See [Image processing pipeline (CLIP + Hugging Face)](#image-processing-pipeline-clip--hugging-face).
   On success the row becomes `indexed` with `chunk_count`; on failure the chunks/images/objects are cleaned up, the row becomes `failed` with the error message, and the storage quota is freed. S3 downloads use unique `/tmp/crag-uploads/<uuid>.pdf` files that are always cleaned up. On worker restart, `recover_stale_jobs()` re-enqueues `processing` rows older than 45 minutes.
4. **Watch status.** The upload dialog polls `GET /api/v1/documents/{id}` every 2.5 s (up to 45 min) and the sidebar refreshes any `processing` documents every 3 s; each row shows `processing` / `indexed` / `failed`.
5. **Ask a question.** `POST /api/v1/chat/stream` (SSE) or `POST /api/v1/chat` (JSON) checks layered Redis rate limits, loads the thread's prior messages from Postgres, and runs the LangGraph CRAG graph with `PostgresSaver` checkpoints and a `RunBudget`. Text chunks and semantically matching PDF images are retrieved in parallel (`retrieve` + `retrieve_images`); the response includes the answer, verdict, evidence summary, web sources, and matched images (when any).
6. **Persist & trace.** Conversations, messages, `query_runs` (full trace + budget), `documents`, `document_chunks`, `image_assets`, `image_embeddings`, and LangGraph checkpoints all live in Postgres. Deleting a thread removes its messages, runs, and checkpoints; deleting a document removes its text chunks, image rows/vectors, stored image objects, and the stored PDF. When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` is set, LangGraph/LangChain traces are exported to LangSmith (`LANGCHAIN_CALLBACKS_BACKGROUND=false` so spans flush before the request completes).

### Database schema initialization (Alembic migrations)

Schema changes are managed with Alembic (production-style), not `create_all`.
- Migrations live in `backend/migrations/` (config: `backend/alembic.ini`). The baseline revision `0001_initial_schema` creates `vector` + the app tables (`users`, `documents`, `conversations`, `messages`, `query_runs`, `document_chunks`, `image_assets`, `image_embeddings`) and their indexes.
- Both the FastAPI backend (`app.main`) and the ingestion worker (`app.worker`) run `alembic upgrade head` on startup via `init_db()` / `app.db.migrate` (guarded by a Postgres advisory lock so concurrent starters are safe).
- The FastAPI backend also calls `AsyncPostgresSaver.setup()` inside `checkpointer()` to create/update LangGraph's checkpoint tables.
- Manual run: `cd backend && alembic -c alembic.ini upgrade head` (or `python -m app.db.migrate`). Use `alembic revision --autogenerate -m "..."` for future schema changes, then review and apply.
- For an existing DB previously created via `create_all`, stamp the baseline once (tables already exist) before normal upgrades: `cd backend && alembic -c alembic.ini stamp 0001_initial_schema`. (The baseline `0001_initial_schema` is also idempotent — it skips tables/indexes that already exist — and `downgrade()` is intentionally a no-op to avoid dropping production data.)
- Alembic connects with `sync_sqlalchemy_url` (`postgresql+psycopg://...`, psycopg3), while LangGraph's checkpointer keeps using `POSTGRES_DSN`. Future column/type/dimension changes should be added as new `alembic revision` migrations.

## CRAG algorithm (exact notebook semantics)

![CRAG LangGraph Agent Workflow](./docs/crag-langgraph-workflow.png)

| Step | Behavior |
| --- | --- |
| Retrieve (parallel) | Text: top `k=4` `pgvector` chunks (cosine distance via HNSW) filtered by `owner_id`. Images: top `IMAGE_RETRIEVER_K` CLIP-matched PDF images (cosine distance, `IMAGE_MIN_SCORE` threshold), also owner-scoped; image retrieval is best-effort and never blocks the answer. |
| Doc eval | `DocEvalScore(score, reason)` via `ChatGroq.with_structured_output`, one call per chunk |
| Verdict | `CORRECT` if any `score > 0.7`; `INCORRECT` if all `score < 0.3`; else `AMBIGUOUS` |
| `good_docs` | Chunks with `score > 0.3` |
| `CORRECT` | `refine(good_docs)` -> `generate` |
| `INCORRECT` | `rewrite_query -> web_search -> refine(web_docs) -> generate` |
| `AMBIGUOUS` | `rewrite_query -> web_search -> refine(good_docs + web_docs) -> generate` |
| Refine | `decompose_to_sentences` (`(?<=[.!?])\s+`, len > 20), `KeepOrDrop(keep)` LLM filter with parse/retry fallback, recompose |
| Rewrite | `WebQuery(query)`: 6-14 keyword words, recency constraint when implied |
| Answer | "Answer ONLY using the provided context. If the context is empty or insufficient, say: 'I don't know.'" (matched images are surfaced alongside the answer/trace). |

## Image processing pipeline (CLIP + Hugging Face)

This feature lets a user upload a PDF and later ask image-related questions (e.g. "show the diagram about..."). The system returns semantically matched images that were **extracted from the uploaded PDFs** (the user does not upload an image to search with).

### Models / Hugging Face role
- **CLIP models (via `fastembed`, ONNX):**
  - Vision (image -> vector): `Qdrant/clip-ViT-B-32-vision`
  - Text (query -> vector): `Qdrant/clip-ViT-B-32-text`
  - Both map into the same 512-dim embedding space (`IMAGE_EMBEDDING_DIMENSION=512`), which is what makes text-to-image semantic search work.
- **How Hugging Face is involved:** `fastembed` downloads the ONNX model files from the Hugging Face Hub (the `Qdrant/clip-ViT-B-32-*` model repos) using `huggingface_hub` and caches them locally. The cache location is controlled by `FASTEMBED_CACHE_PATH` (default: a temp fastembed cache). `HF_HOME` is also set for Hugging Face assets.
- **Production/Docker:** the backend image bakes the BGE text-embedding model at build time. `Dockerfile` defaults `BAKE_IMAGE_MODELS=1` (plain `docker build` / ECS bakes CLIP weights into the image so cold starts don't download them), while `docker-compose.yml` defaults `BAKE_IMAGE_MODELS` to `0` for fast local builds (set `BAKE_IMAGE_MODELS=1` in `.env` before `docker compose build` if you want CLIP pre-baked locally; otherwise CLIP models download on first image use into `FASTEMBED_CACHE_PATH`, which can exceed the 45 s run budget on that very first query — retry once the download finishes). The image sets `HF_HOME=/opt/models/huggingface` and `FASTEMBED_CACHE_PATH=/opt/models/fastembed` and `chown`s `/opt/models` to the non-root `crag` user.

### Ingestion (PDF upload -> stored images + vectors)
Runs in the ingestion worker (`app.worker`) after the PDF is saved and the text-chunk pipeline succeeds (best-effort; image failures do not fail text indexing):

1. **Extract embedded images** from the PDF with `pypdf` (`page.images`) (`backend/app/rag/image_ingestion.py`).
2. **Filter/normalize:** skip empty/oversized images (`MAX_IMAGE_BYTES`), decode with Pillow, skip tiny images (`MIN_IMAGE_PIXELS`), normalize to RGB (alpha flattened onto white), then re-encode as PNG for consistent storage/serving. Per-document cap: `MAX_IMAGES_PER_DOCUMENT`.
3. **Store image files (separate "image directory"/prefix):** each image is saved under `{owner_id}/images/{document_id}/p{page}-{image_id}.png` (`backend/app/storage.py`) - separate from the PDF path (`{owner_id}/{document_id}/{filename}`). Locally this is inside the Docker named volume `uploads` mounted at `/data/uploads` in `backend`/`worker` (i.e. `/data/uploads/{owner_id}/images/{document_id}/...png` inside containers; not a host Desktop folder); in AWS it is `s3://<uploads-bucket>/<owner_id>/images/<document_id>/...png`. Raw PNG bytes are **not** stored in Postgres — Postgres stores only metadata (`image_assets.storage_key`) and vectors.
4. **Embed with CLIP (vision):** `fastembed.ImageEmbedding` (`Qdrant/clip-ViT-B-32-vision`) converts each normalized PIL image into a 512-dim vector (`backend/app/rag/image_vectorstore.py`).
5. **Persist metadata + vectors:** insert an `image_assets` row (owner, document, storage key, page, dimensions, content type, status) and an `image_embeddings` row (pgvector `Vector(512)` + owner/document/image metadata) in Postgres. The embedding index is HNSW (`vector_cosine_ops`), owner-scoped at query time.
6. **Idempotent/cleanup:** re-ingest deletes prior image rows/vectors and stored objects for that document; on failure, stored image objects/partial rows are cleaned up.

### Query-time retrieval (question -> matching images)
1. The LangGraph graph runs `retrieve` (text chunks) and `retrieve_images` **in parallel** (`backend/app/rag/graph.py` / `nodes.py`).
2. `retrieve_images` embeds the user's question with the CLIP **text** model (`Qdrant/clip-ViT-B-32-text`, `query_embed`) so the query vector is in the same space as image vectors.
3. Postgres `pgvector` searches `image_embeddings` by cosine distance, filtered by `owner_id` (tenant isolation), returning top `IMAGE_RETRIEVER_K` above `IMAGE_MIN_SCORE`.
4. Matches are returned as `image_results` (image id, document id, page, score, URL). The API serves bytes via `GET /api/v1/images/{id}/content` (owner-checked, reads from the stored object, `Cache-Control: private, max-age=3600`). The frontend renders matched images alongside the answer and in the trace panel.
5. This branch is **best-effort**: retrieval errors are logged and do not block the text CRAG answer (the branch only writes `image_results` to graph state so parallel nodes never conflict on shared keys like `budget`).

### Authenticated image rendering in the frontend (important)

`/api/v1/images/{image_id}/content` requires `Authorization: Bearer <Clerk JWT>` just like every other protected endpoint. A plain `<img src="/api/v1/images/...">` tag or `<a href="...">` link **cannot** attach that header, so using one causes `401 {"detail":"Missing Bearer token"}`.

- **How the SPA renders images:** `frontend/src/components/AuthImage.tsx` fetches the image bytes via `fetchImageBlob()` / `apiFetch()` in `frontend/src/lib/api.ts` (which injects the Clerk token), turns the response into a `Blob`, and renders a local object URL (`blob:...`) via `URL.createObjectURL`. A shared session cache deduplicates downloads between the answer bubble and the trace panel; loading spinners and error states with a **Retry** button are built in.
- **Enlarging/saving images:** clicking an image card in `ChatWindow` or `TracePanel` opens `ImageLightbox` (full-size preview, source/page/similarity caption, Save/download button, `Esc`/backdrop to close) instead of navigating to the raw API URL.
- **Why pasting the `/content` URL into a browser tab still shows `Missing Bearer token`:** address-bar navigation never sends an `Authorization` header, and JWTs are intentionally **not** accepted via URL query parameters (they would leak into logs/history). View images inside the signed-in SPA; programmatic access must send `Authorization: Bearer <token>` (through nginx on `:3001` or the ALB `/api/*` path, both of which forward the header).

### Relevant configuration
- `IMAGE_TEXT_EMBEDDING_MODEL`, `IMAGE_VISION_EMBEDDING_MODEL`, `IMAGE_EMBEDDING_DIMENSION`
- `IMAGE_RETRIEVER_K`, `IMAGE_MIN_SCORE`
- `MAX_IMAGES_PER_DOCUMENT`, `MAX_IMAGE_BYTES`, `MIN_IMAGE_PIXELS`
- `FASTEMBED_CACHE_PATH`, `FASTEMBED_THREADS`, `HF_HOME`

### Notes / limits
- Extraction targets embedded raster images in the PDF (`pypdf` page images). Vector-only drawings not embedded as images may not be extracted.
- Image search is semantic (CLIP) over extracted PDF images, not OCR and not user-uploaded query images.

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

- `GET /healthz`, `GET /readyz` - probes (`postgres`, `vector_store` checking `document_chunks`, `redis`)
- `POST /api/v1/chat/stream` - SSE: `status`, `token`, `rate_limit`, `error`, `done` (trace includes `image_results`)
- `POST /api/v1/chat` - non-streaming JSON with full trace (includes matched images)
- `GET /api/v1/threads`, `GET /api/v1/threads/{id}/messages`, `DELETE /api/v1/threads/{id}` - chat history
- `GET /api/v1/runs/{id}` - persisted CRAG trace and budget
- `POST /api/v1/documents` - returns **202 Accepted** with `status: "processing"`; validates `%PDF-`, size, quotas, enqueues ingestion
- `GET /api/v1/documents` - list the current user's documents with status/chunk_count/error
- `GET /api/v1/documents/{id}` - poll ingestion status (`processing` / `indexed` / `failed`)
- `DELETE /api/v1/documents/{id}` - delete text chunks, image assets/vectors, stored image objects, stored PDF, and document row
- `GET /api/v1/images/search?q=...&k=...` - semantic (CLIP) search over images extracted from the user's PDFs
- `GET /api/v1/images` - list extracted image assets (optional `document_id`)
- `GET /api/v1/images/{image_id}/content` - serve PNG bytes (owner-checked, requires `Authorization: Bearer <token>`; frontend loads via authenticated `fetch` -> blob URL)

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
- **401 `Missing Bearer token` on `/api/v1/images/.../content`:** expected if you open that URL directly in a browser tab or raw `<img src>`; the SPA loads images via authenticated `fetch` and renders `blob:` URLs (`AuthImage.tsx`).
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
  alembic.ini            Alembic config (uses sync_sqlalchemy_url)
  migrations/            Alembic env + baseline 0001_initial_schema migration
  app/
    auth/clerk.py        Clerk JWKS JWT verification
    config.py            env-driven settings, LangSmith mirroring, strict budgets/limits, CLIP settings
    db/                  SQLAlchemy models (incl. DocumentChunk, ImageAsset, ImageEmbedding),
                         migrate.py (Alembic runner with advisory lock), PostgresSaver
    rag/                 state, chains, nodes, graph, vectorstore (pgvector), ingestion,
                         image_ingestion.py (PDF image extraction -> storage),
                         image_vectorstore.py (CLIP embed + pgvector image search),
                         ingest_queue (Redis), observability
    rate_limit/          Redis Lua limiter, per-run RunBudget
    routers/             chat (SSE), documents (async 202 + status), images (search + content), health
    storage.py           local volume / S3 nested keys, read_object, bulk delete, temp downloads
    worker.py            background PDF text + image ingestion consumer + stale job recovery
    main.py              FastAPI app, CORS, 429 handler, lifespan (runs Alembic migrations)
  scripts/seed.py        local PDF seed into Postgres pgvector
  tests/                 pytest suite
  Dockerfile             bakes BGE weights (+ optional CLIP via BAKE_IMAGE_MODELS) into image
frontend/
  src/components/        ChatWindow, TracePanel, AuthImage (Bearer fetch + blob URL + lightbox),
                         ThreadSidebar, UploadDialog (polling)
  src/lib/api.ts         SSE parser, Clerk bearer injection, fetchImageBlob, document status API
  Dockerfile             Vite build + nginx (compose & ECS templates)
infra/cdk/stacks/        network, data, service stacks (backend + worker + frontend)
infra/architecture.eraser Eraser.io diagram-as-code source
docker-compose.yml       local full stack (5 services incl. worker and pgvector/pg16)
.env.example             all tunables
```

## AWS Cloud Architecture

![Corrective RAG (CRAG) — AWS Architecture (ap-south-1)](./Corrective%20RAG%20%28CRAG%29%20%E2%80%94%20AWS%20Architecture%20ap-south-1.png)

Source diagram-as-code for [eraser.io](https://www.eraser.io): [infra/architecture.eraser](./infra/architecture.eraser).
