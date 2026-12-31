# Tactical Football AI Engine

An event-driven telemetry and tactical analysis service that ingests match events with idempotent persistence, processes per-match streams sequentially, and serves database-grounded tactical briefings over Server-Sent Events (SSE).

## Quickstart

```bash
docker compose up -d --wait
alembic upgrade head
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` for the broadcast dashboard and `http://localhost:8000/docs` for the API documentation.

## System Overview

1. **Ingestion (`src/messaging/`):** Consumes match event streams via Azure Service Bus FIFO sessions (`session_id = match_id`) for single-writer per-match concurrency while isolating malformed payloads into the Dead-Letter Queue (`$deadletterqueue`).
2. **Persistence (`src/db/`):** Stores canonical match events, aggregated match state snapshots, and vector embeddings in PostgreSQL 17 with `pgvector`. Events are deduplicated via composite natural key `UNIQUE(match_id, event_id)` and canonical SHA-256 payload hashing before mutating match scores or event share counters.
3. **Tactical Synthesis & API (`src/agent/`, `src/api/`):** Runs a 6-node LangGraph workflow (`fetch_facts`, `retrieve_moments`, `attacker_lens`, `defender_lens`, `synthesizer`, `verify_claims`). The scoreline and event counts are read from the match state snapshot, team event share is computed in application code, the Attacker and Defender analytical lenses are templated over verified match facts, and vector retrieval queries same-match tactical moments via `pgvector` HNSW similarity search. Synthesis runs through an **optional Foundry path with a deterministic fallback** (`deterministic_grounded`) and enforces a numeric/fact verification guardrail with retry-once fallback over `/api/v1/matches/{match_id}/stream`. The full verdict is generated before being emitted word by word as SSE token events.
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

- **Event Share vs. Possession:** Tactical state metrics report **event share** (percentage of tracked match events attributed to each team), not optical ball-in-play possession time.
- **Buffered Synthesis Delivery:** `/api/v1/matches/{match_id}/stream` generates and verifies the full tactical verdict before streaming word-by-word SSE chunks, so first-byte latency reflects complete graph execution on cache misses.

- **Best-Effort Summary Tasks:** High-impact summaries are in-memory, bounded background work. The worker drains pending summary tasks for up to 10 seconds when a Service Bus session is released; timed-out work is not recoverable automatically and is not acknowledged by the broker as summary work. Durable replay is a planned follow-up for missed work.

## Implemented vs. Planned

| Capability | Status | Details |
| :--- | :--- | :--- |
| **Idempotent Event Ingestion & State Snapshots** | **Implemented** | Composite `(match_id, event_id)` uniqueness, SHA-256 payload deduplication, scoreline, and team event share counters in PostgreSQL 17. |
| **Service Bus FIFO Consumer & DLQ Replay** | **Implemented** | Session-locked per-match processing (`session_id = match_id`), explicit dead-lettering of malformed/NaN events, and `scripts/replay_dlq.py`. |
| **LangGraph Grounded Synthesis & Guardrails** | **Implemented** | 6-node graph with templated Attacker/Defender lenses, same-match `pgvector` HNSW moment retrieval, optional Foundry path with a deterministic fallback (`deterministic_grounded`), and field-level numeric/context guardrails with retry-once fallback. Open-ended semantic style remains outside these guardrails. |
| **Endpoint Protection** | **Implemented** | Optional `STREAM_API_KEY` (`X-API-Key`) authentication, per-IP sliding-window rate limiting (`STREAM_RATE_LIMIT_PER_MIN`, `TRUSTED_PROXY_HOPS`), and a 200-character query length cap on `/api/v1/matches/{match_id}/stream`. |
| **40-Scenario Offline & Live Eval Harness** | **Implemented** | `evals/run_eval.py` covering 32 seeded generator matches + 8 adversarial cases with `--strict` gating and live real-LLM rate checks. |
| **Azure Infrastructure-as-Code (Terraform)** | **Implemented (IaC)** | `infra/terraform/` defines Container Apps, Service Bus Standard FIFO, PostgreSQL Flexible Server, and Microsoft Foundry (`AIServices`) with Entra ID RBAC (`terraform validate` verified in CI). |
| **Live Production Foundry Benchmark & Telemetry** | **Planned** | Automated nightly workflow (`.github/workflows/eval-live.yml`) is wired for OIDC + Foundry credentials; live cloud p95 latency and production Azure Monitor dashboards are pending live environment deployment. |
| **Token-Level Streaming** | **Planned** | Stream model output tokens incrementally from Foundry as they are generated rather than buffering the full verdict before SSE emission. |
| **Identity-Based Endpoint Auth** | **Planned** | Replace static shared `STREAM_API_KEY` header checks with Entra ID JWT / managed identity bearer authentication at ingress. |

Terraform owns the Container Apps image tag. After CI pushes `tactical-engine:<full-sha>`, deploy the API, worker, and migration job with the matching full Git SHA:

```bash
terraform apply -var image_tag=$(git rev-parse HEAD)
```

## Hackathon Reliability & Evaluation Notes

- **Live Foundry smoke deployment:** `smoke-chat` uses `gpt-4.1-mini` with the `Standard` SKU, capacity `1`, in `uksouth`; embeddings are disabled.
- **429 fallback:** Live `429` responses followed by SDK retry backoff can exceed the application timeout and surface `asyncio.TimeoutError`, which falls back to `deterministic_grounded` with `provider_fallback=true`.
- **Deterministic evaluation caveat:** The strict 40/40 deterministic run provides no live LLM evidence, retrieval isolation is metadata/SHA-256 based rather than semantic ranking, and tactical usefulness still requires a manual coaching rubric.

## Known Limitations

- **In-Memory Rate Limiter & Stream Cache:** `_RATE_LIMIT_BUCKETS` and `_STREAM_CACHE` live in process memory (`src/api/main.py`), so limits and TTL caches are per-replica rather than shared across horizontally scaled Container App instances.
- **Event Share Proxy:** Team control is derived from tracked event counts (`home_event_share_pct` / `away_event_share_pct`) rather than optical tracking possession duration.
- **Same-Match Vector Precedents:** `retrieve_moments` filters `pgvector` HNSW lookups to the active `match_id` and active `embedding_model`, so cross-fixture tactical retrieval is not yet enabled.
- **Infrastructure Credentials & Network Exposure:** Terraform uses the ACR admin user, exposes Service Bus through a connection string, and creates a public PostgreSQL server with an `0.0.0.0` firewall rule; production hardening should replace these defaults with managed identity/private connectivity.

## Project Structure

```text
├── alembic/                 # Database schema migrations
├── docs/adr/                # Architecture Decision Records
├── evals/                   # 40-scenario tactical evaluation harness and report
├── infra/terraform/         # Azure infrastructure definitions (ACA, Service Bus, PostgreSQL, Foundry)
├── scripts/                 # Operational utilities (generator, DLQ replay CLI)
├── src/
│   ├── agent/               # LangGraph hybrid RAG workflow, Foundry client, and deterministic fallback
│   ├── api/                 # FastAPI application and SSE endpoints
│   ├── db/                  # SQLAlchemy models, async session, and idempotent repository
│   ├── messaging/           # Service Bus FIFO session consumer and settlement logic
│   └── observability/       # OpenTelemetry W3C traceparent setup
├── static/                  # Broadcast tactical overlay UI (HTML/Canvas)
├── tests/                   # Automated unit and integration test suite
└── locustfile.py            # Locust load test (cached vs. cold SSE stream paths)
```
