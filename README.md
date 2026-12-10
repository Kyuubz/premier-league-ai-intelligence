# Tactical Football AI Engine

An event-driven telemetry and tactical analysis service that ingests match events with idempotent persistence, processes per-match streams sequentially, and serves SQL-grounded tactical briefings over Server-Sent Events (SSE).

## System Overview

1. **Ingestion (`src/messaging/`):** Consumes match event streams via Azure Service Bus FIFO sessions (`session_id = match_id`) for single-writer per-match concurrency while isolating malformed payloads into the Dead-Letter Queue (`$deadletterqueue`).
2. **Persistence (`src/db/`):** Stores canonical match events, aggregated match state snapshots, and vector embeddings in PostgreSQL 17 with `pgvector`. Events are deduplicated via composite natural key `UNIQUE(match_id, event_id)` and canonical SHA-256 payload hashing before mutating match scores or event share counters.
3. **Tactical Synthesis & API (`src/agent/`, `src/api/`):** Runs a 6-node LangGraph workflow (`fetch_facts`, `retrieve_moments`, `attacker_lens`, `defender_lens`, `synthesizer`, `verify_claims`) that fetches SQL-verified match statistics, retrieves historical tactical context via `pgvector` HNSW similarity search, applies deterministic Attacker and Defender analytical lenses, and synthesizes commentary via an **optional Foundry path with a deterministic fallback** (`deterministic_grounded`) over `/api/v1/matches/{match_id}/stream`.
4. **Observability & Operations (`src/observability/`, `scripts/`):** Propagates W3C Trace Context (`traceparent`) headers across HTTP requests via OpenTelemetry and provides a CLI utility (`scripts/replay_dlq.py`) to inspect and replay dead-lettered events.

## Latency & Benchmark Methodology

Local latency is measured against the deterministic fallback path (`FOUNDRY_PROJECT_ENDPOINT` unset) so SQL and `pgvector` retrieval overhead is isolated from external model inference. `locustfile.py` splits `/api/v1/matches/{match_id}/stream` traffic into two tasks:

- **Cached path (`/api/v1/matches/[id]/stream (cached)`):** Sends a fixed `question` parameter to benchmark TTL cache hits.
- **Cold graph path (`/api/v1/matches/[id]/stream (cold)`):** Appends a unique `uuid4()` per request to bypass the response cache and execute the full 6-node LangGraph SQL + `pgvector` workflow on every request.

Run the API with `STREAM_RATE_LIMIT_PER_MIN=0` when load-testing (the default limit of `20` requests/minute per client IP intentionally returns HTTP `429` under Locust concurrency). Because Locust uses `stream=True`, reported response times measure time-to-headers / first-byte, consistent with `X-Process-Time-Ms`:

~~~bash
STREAM_RATE_LIMIT_PER_MIN=0 uvicorn src.api.main:app --host 0.0.0.0 --port 8000
locust -f locustfile.py --headless -u 10 -r 2 -t 30s --host http://localhost:8000
~~~

| Workload | Endpoint & Mode | Environment | Measured Latency |
| :--- | :--- | :--- | :--- |
| **Local API + SQL/pgvector Retrieval** | `GET /api/v1/matches/{match_id}/stream` (`deterministic_grounded` fallback mode, `FOUNDRY_PROJECT_ENDPOINT` unset) | Local Docker `pgvector:pg17` + FastAPI (`locustfile.py`, time-to-headers / `X-Process-Time-Ms`) | **~61 ms p95** (cold graph first-byte; cached path is sub-10 ms) |

> **Note on Event Share vs. Possession:** Tactical state metrics report **event share** (percentage of tracked match events attributed to each team), not optical ball-in-play possession time.

## Implemented vs. Planned

| Capability | Status | Details |
| :--- | :--- | :--- |
| **Idempotent Event Ingestion & State Snapshots** | **Implemented** | Composite `(match_id, event_id)` uniqueness, SHA-256 payload deduplication, scoreline, and team event share counters in PostgreSQL 17. |
| **Service Bus FIFO Consumer & DLQ Replay** | **Implemented** | Session-locked per-match processing (`session_id = match_id`), explicit dead-lettering of malformed/NaN events, and `scripts/replay_dlq.py`. |
| **LangGraph Grounded Synthesis & Verification** | **Implemented** | 6-node graph with Attacker/Defender lenses, `pgvector` HNSW moment retrieval, optional Foundry path with a deterministic fallback (`deterministic_grounded`), and strict numeric/fact claim verification with retry-once guardrails. |
| **40-Scenario Offline & Live Eval Harness** | **Implemented** | `evals/run_eval.py` covering 32 seeded generator matches + 8 adversarial cases with `--strict` gating and live real-LLM rate checks. |
| **Azure Infrastructure-as-Code (Terraform)** | **Implemented (IaC)** | `infra/terraform/` defines Container Apps, Service Bus Premium FIFO, PostgreSQL Flexible Server, and Microsoft Foundry (`AIServices`) with Entra ID RBAC (`terraform validate` verified in CI). |
| **Live Production Foundry Benchmark & Telemetry** | **Planned** | Automated nightly workflow (`.github/workflows/eval-live.yml`) is wired for OIDC + Foundry credentials; live cloud p95 latency and production Azure Monitor dashboards are pending live environment deployment. |

## Project Structure

```text
├── alembic/                 # Database schema migrations
├── docs/adr/                # Architecture Decision Records
├── evals/                   # 40-scenario tactical evaluation harness and report
├── infra/terraform/         # Azure infrastructure definitions (ACA, Service Bus, PostgreSQL, Foundry)
├── scripts/                 # Operational utilities (generator, DLQ replay CLI, Locust load test)
├── src/
│   ├── agent/               # LangGraph hybrid RAG workflow, Foundry client, and deterministic fallback
│   ├── api/                 # FastAPI application and SSE endpoints
│   ├── db/                  # SQLAlchemy models, async session, and idempotent repository
│   ├── messaging/           # Service Bus FIFO session consumer and settlement logic
│   └── observability/       # OpenTelemetry W3C traceparent setup
└── tests/                   # Automated unit and integration test suite
