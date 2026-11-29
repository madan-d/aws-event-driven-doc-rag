# "Client-in-a-Box" Enterprise AI & Data Ingestion Pipeline

![Client-in-a-Box Architecture](docs/architecture.svg)

> Editable architecture source: [docs/architecture.drawio](docs/architecture.drawio) (open in [diagrams.net](https://app.diagrams.net/)).

A single-tenant, event-driven Retrieval-Augmented Generation (RAG) platform engineered for **Forward Deployed Engineer (FDE)** and **Cloud Integration** workflows. Drop raw PDFs, CSVs, Markdown, or JSON documents into an encrypted Amazon S3 bucket and an automated pipeline parses, chunks, embeds, and indexes them into **PostgreSQL (`pgvector`)** inside a zero-egress customer VPC—exposed via a containerized **FastAPI** service on **ECS Fargate**.

> **Resume Angle:** *"Engineered a single-tenant, event-driven document ingestion and RAG API using AWS S3, EventBridge, Lambda, ECS Fargate, and Terraform, featuring automated secret rotation, least-privilege IAM policies, and k6 load-testing benchmarks."*

---

## Key Engineering Features

- **Zero-Egress Customer VPC (`enable_airgapped_mode = true`)**: Omits Internet and NAT Gateways in air-gapped mode. Compute tiers (`Lambda` and `ECS Fargate`) talk to S3, Secrets Manager, Bedrock, ECR, SQS, and CloudWatch Logs exclusively over **AWS PrivateLink VPC Endpoints**.
- **Event-Driven Ingestion with Idempotency**: S3 emits `Object Created` / `Object Deleted` events to **Amazon EventBridge**, invoking a containerized **Python Lambda** (with an encrypted **SQS Dead-Letter Queue**). Documents are hashed (`SHA-256`) before embedding so duplicate event deliveries skip redundant Bedrock/Gemini calls.
- **Automated Secret Rotation (Zero Downtime)**:
  - **RDS PostgreSQL** uses AWS-managed Secrets Manager master password rotation encrypted with a customer-managed KMS CMK.
  - **Application API Keys** rotate automatically on a 30-day schedule via a dedicated rotation Lambda maintaining a dual-key grace window (`api_key` + `previous_api_key`), backed by an in-memory TTL cache (`SecretsManagerCache`) that refreshes automatically on auth mismatch or `psycopg.OperationalError`.
- **Strict Least-Privilege IAM**:
  - Ingestion Lambda can only `s3:GetObject` on `${bucket}/raw/*`, decrypt via `kms:ViaService`, read its two scoped secret ARNs, and invoke the single configured Bedrock embedding model ARN.
  - ECS Task Role has zero S3 write permissions and is scoped strictly to its secrets and Bedrock model ARNs.
- **Single-Command Deployment & Local Parity**: Deploy the full AWS VPC stack in one command (`./scripts/deploy.sh`) or run the entire event-driven pipeline locally with `docker compose up` (using `pgvector` + `LocalStack`).

---

## Repository Structure

```text
.
├── api/                         # Containerized FastAPI RAG query, Agentic RAG & Chat UI service (ECS Fargate)
│   ├── app/
│   │   └── static/index.html    # Zero-build responsive Chatbox Web UI (GET /)
│   ├── tests/
│   └── Dockerfile               # Multi-stage non-root production image
├── ingestion/                   # EventBridge -> Lambda container image for PDF/CSV/MD/JSON ingestion
│   ├── src/
│   ├── tests/
│   └── Dockerfile               # AWS Lambda Python 3.12 container image
├── shared/                      # Shared `client-box-core` library (config, secret cache, providers, pgvector, chunking)
│   ├── client_box_core/
│   └── tests/
├── terraform/
│   ├── modules/
│   │   ├── vpc/                 # Private/isolated subnets, S3 Gateway + PrivateLink Interface Endpoints
│   │   ├── storage/             # Customer KMS CMK, TLS-enforced S3 bucket + EventBridge, immutable ECR repos
│   │   ├── secrets/             # Secrets Manager + automated 30-day rotation Lambda
│   │   ├── database/            # Isolated RDS PostgreSQL 16 + automated master secret rotation
│   │   ├── ingestion/           # EventBridge rule, Lambda, SQS DLQ, least-privilege IAM
│   │   └── api_ecs/             # ECS Fargate cluster, internal ALB, autoscaling, least-privilege IAM
│   └── environments/
│       └── client-box/          # Turnkey single-tenant composition
├── scripts/
│   ├── deploy.sh                # Single-command AWS bootstrap, ECR build/push, and Terraform apply
│   ├── destroy.sh               # Version-aware S3 cleanup and Terraform teardown
│   ├── init-db.sql              # pgvector extension + HNSW cosine index DDL
│   └── local-ingest-watcher.py  # LocalStack S3-to-Lambda EventBridge simulator
├── tests/
│   ├── evals/
│   │   └── test_agent_eval.py   # Golden multi-hop & negative Agentic RAG eval suite
│   ├── load/
│   │   ├── k6-rag-benchmark.js  # k6 latency & throughput benchmark (p95/p99 thresholds)
│   │   └── sample_docs/         # Sample enterprise Markdown & CSV files
│   └── postman/
│       └── client-in-a-box-rag.postman_collection.json
├── docs/
│   ├── architecture.drawio      # Editable Draw.io diagram
│   └── architecture.svg         # Rendered vector architecture diagram
└── docker-compose.yml           # Local pgvector + LocalStack S3 + API + ingestion watcher
```

---

## Quickstart

### 1. Local Full-Stack (Docker Compose + LocalStack)

Run PostgreSQL (`pgvector`), LocalStack (`S3` + `Secrets Manager`), the FastAPI service, and the local EventBridge ingestion simulator with zero cloud cost:

```bash
cp .env.example .env
docker compose up --build -d
```

Verify the API and upload a document either directly or via LocalStack S3:

```bash
# Health & pgvector readiness
curl http://localhost:8000/health
curl http://localhost:8000/ready

# Upload via LocalStack S3 (triggers local-ingest-watcher -> Lambda handler -> pgvector)
aws --endpoint-url=http://localhost:4566 s3 cp \
  tests/load/sample_docs/enterprise_security_policy.md \
  s3://client-box-raw-docs/raw/enterprise_security_policy.md

# Or ingest directly via API
curl -X POST "http://localhost:8000/v1/documents/ingest?s3_key=raw/vendor_sla_matrix.csv" \
  -F "file=@tests/load/sample_docs/vendor_sla_matrix.csv"

# Query the single-pass RAG assistant
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the P1 SLA for Tier-1 vendors and how are secrets rotated?", "top_k": 4}'

# Query the multi-step Agentic RAG assistant (tool calls + citation grounding)
curl -X POST http://localhost:8000/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the P1 SLA for Tier-1 vendors and how are secrets rotated?", "max_steps": 5, "include_trace": true}'
```

Open the built-in **Chatbox Web UI** at [http://localhost:8000/](http://localhost:8000/) to switch between `Agentic` and `Standard` modes, inspect collapsible tool-call traces, upload/browse documents, and click inline `[1]`/`[2]` citations.

For a zero-setup live portfolio demo, enable sample document seeding and per-IP rate limiting:

```bash
DEMO_SEED_SAMPLE_DOCS=true DEMO_RATE_LIMIT_RPM=30 docker compose up --build -d
```

### 2. Hosting on Render + Vercel (`projects.madan.me/agentic-rag`)

The repository includes [render.yaml](render.yaml) for zero-cost portfolio hosting with **Bring-Your-Own Gemini API Key (BYO Key)** enabled in the Web UI:

1. **Deploy the Backend + UI Container on Render:**
   - Connect this repository on Render as a **Blueprint** (auto-reads `render.yaml`) or a **Docker Web Service** using `api/Dockerfile`.
   - `render.yaml` configures:
     - `VECTOR_STORE_BACKEND=pgvector` with `DATABASE_URL` (`sync: false` — paste your **Supabase** connection string in Render's env vars)
     - **Supabase tip (IPv4 + Pooler):** Render services use IPv4 outbound networking, so in Supabase click **Connect** -> **Connection string** -> **Session pooler** or **Transaction pooler** (`aws-0-<region>.pooler.supabase.com:6543` or `:5432`). `PgVectorStore` automatically enables `sslmode=require` and disables prepared statements (`prepare_threshold=None`) for Supabase's transaction pooler, and creates the `vector` extension, tables, and HNSW index on startup.
     - `AI_PROVIDER=gemini` and `ALLOW_BYO_GEMINI_KEY=true` (visitors enter their own Gemini API key in the UI, stored only in browser `sessionStorage` and sent via `X-Gemini-API-Key`)
     - `DEMO_SEED_SAMPLE_DOCS=true` & `DEMO_RATE_LIMIT_RPM=30`
     - `APP_BASE_PATH=/agentic-rag` & `CORS_ALLOW_ORIGINS=https://projects.madan.me`
   - Note your Render URL, e.g. `https://client-box-agentic-rag.onrender.com`.

2. **Expose at `https://projects.madan.me/agentic-rag` via Vercel Rewrites:**
   - In the Vercel project for `projects.madan.me`, add these `rewrites` to `vercel.json`:
     ```json
     {
       "rewrites": [
         {
           "source": "/agentic-rag",
           "destination": "https://client-box-agentic-rag.onrender.com/"
         },
         {
           "source": "/agentic-rag/:path*",
           "destination": "https://client-box-agentic-rag.onrender.com/:path*"
         }
       ]
     }
     ```
   - The UI automatically detects `/agentic-rag` from `window.location.pathname` so all API requests route through `https://projects.madan.me/agentic-rag/...` with zero CORS issues.

### 3. Single-Command Client AWS Deployment

Provision the isolated VPC, KMS keys, S3 bucket, ECR repositories, RDS PostgreSQL, Secrets Manager rotation, EventBridge + Lambda, and ECS Fargate in one command:

```bash
chmod +x scripts/deploy.sh scripts/destroy.sh
./scripts/deploy.sh --client acme-corp --region us-east-1 --provider bedrock
```

Pass `--public-alb` if you want an internet-facing ALB for demo verification instead of an internal VPC-only ALB.

### 4. Teardown (Cost-Safe)

```bash
./scripts/destroy.sh acme-corp prod us-east-1
```

---

## Testing & Load Benchmarking

### Unit, Integration & Agent Eval Tests (`pytest` + `ruff`)

```bash
pip install -e ./shared
pip install -r api/requirements.txt pytest ruff
ruff check shared api ingestion
pytest -v shared/tests ingestion/tests api/tests tests/evals
```

### k6 Latency & Throughput Benchmarks

Import [tests/postman/client-in-a-box-rag.postman_collection.json](tests/postman/client-in-a-box-rag.postman_collection.json) for manual API inspection, or run the [k6 benchmark script](tests/load/k6-rag-benchmark.js) against a running API:

```bash
k6 run -e BASE_URL=http://localhost:8000 -e API_KEY=local-dev-key tests/load/k6-rag-benchmark.js
```

Configured SLA thresholds in `k6-rag-benchmark.js`:
- `http_req_failed < 1%`
- `http_req_duration`: `p(95) < 400ms`, `p(99) < 750ms`
- `rag_retrieval_ms`: `p(95) < 120ms`
- `rag_citation_hit_rate > 95%`

---

## Challenges & Trade-offs

### 1. Why ECS Fargate over EKS for "Client-in-a-Box"?
- **Operational & Cost Fit for Single-Tenant Deployments:** Deploying EKS into every customer's AWS account adds a fixed `~$73/month` control-plane fee, VPC CNI IP-exhaustion planning, managed node-group patching, ALB controller add-ons, and Kubernetes version upgrades. For a single stateless FastAPI service paired with serverless Lambda ingestion, **ECS Fargate** gives hard tenant isolation, IAM task roles, and zero node management at a fraction of the footprint.
- **When we'd switch to EKS:** If a client deployment expands to 10+ tightly coupled microservices, custom GPU inference sidecars, or requires an existing enterprise Kubernetes platform standard.

### 2. Solving the Terraform + ECR Chicken-and-Egg Bootstrap Problem
- **The Challenge:** `aws_lambda_function` (`package_type = "Image"`) and `aws_ecs_service` validate that container image digests exist in ECR during `terraform apply`. On a fresh client AWS account, ECR repositories don't exist yet, causing single-pass `terraform apply` to fail before Docker images can be pushed.
- **The Fix:** `scripts/deploy.sh` executes a deterministic 3-stage pipeline:
  1. `terraform apply -target=module.storage` creates the KMS key, S3 bucket, and ECR repositories.
  2. Docker builds `api/Dockerfile` and `ingestion/Dockerfile` with an immutable Git-SHA tag and pushes them to ECR.
  3. Full `terraform apply` brings up the VPC, RDS, Secrets Manager, Lambda, and ECS Fargate cleanly.

### 3. Zero-Downtime Secret Rotation in Long-Lived ECS Containers
- **The Challenge:** ECS Fargate tasks normally inject secrets once at container startup via task-definition `secrets`. When AWS Secrets Manager rotates RDS passwords or API keys every 30 days, running containers fail authentication until forced to redeploy.
- **The Fix:** Tasks receive only secret **ARNs** (`DB_SECRET_ARN`, `API_SECRET_ARN`) and resolve values at runtime through `SecretsManagerCache` (`shared/client_box_core/config.py`):
  - **Database Connections:** On `psycopg.OperationalError`, `PgVectorStore` invalidates the cached DB secret, rebuilds the `ConnectionPool` with the newly rotated credential, and retries transparently.
  - **API Keys:** The rotation Lambda retains `previous_api_key` alongside `api_key`, and FastAPI's `verify_api_key` dependency invalidates and refreshes the cache once on mismatch before returning `401`.

### 4. Air-Gapped VPC Networking & Breaking Security Group Cycles in Terraform
- **The Challenge:** Enterprise clients often prohibit outbound internet access (`0.0.0.0/0` via NAT Gateway) to guarantee data residency. Meanwhile, wiring `database` -> `allowed_security_group_ids` from `ingestion` and `api_ecs` while passing `db_endpoint` back to those modules creates a Terraform dependency cycle.
- **The Fix:**
  - `terraform/modules/vpc` defaults to `enable_airgapped_mode = true`, replacing IGW/NAT with an **S3 Gateway Endpoint** and **PrivateLink Interface Endpoints** (`bedrock-runtime`, `secretsmanager`, `ecr.*`, `logs`, `sqs`).
  - `terraform/environments/client-box/main.tf` decouples the SG dependency using standalone `aws_vpc_security_group_ingress_rule` resources attached after both compute and DB modules resolve.
