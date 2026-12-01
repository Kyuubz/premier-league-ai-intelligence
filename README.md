# Tactical Football AI Engine

An event-driven telemetry and tactical analysis service that ingests live match events with exactly-once persistence, processes per-match streams sequentially, and serves grounded tactical briefings over Server-Sent Events (SSE).

## System Overview

1. **Ingestion (`src/messaging/`):** Consumes match event streams via Azure Service Bus FIFO sessions (`session_id = match_id`) for single-writer per-match concurrency while isolating malformed payloads into the Dead-Letter Queue (`$deadletterqueue`).
2. **Persistence (`src/db/`):** Stores canonical match events, aggregated match state snapshots, and vector embeddings in PostgreSQL 17 with `pgvector`. Events are deduplicated via composite natural key `UNIQUE(match_id, event_id)` and canonical SHA-256 payload hashing before mutating match scores or possession counts.
3. **Tactical Synthesis & API (`src/agent/`, `src/api/`):** Runs a 3-node LangGraph workflow that fetches SQL-verified match statistics, retrieves historical tactical context via `pgvector` HNSW similarity search, and streams grounded commentary over `/api/v1/matches/{match_id}/stream`.
4. **Observability & Operations (`src/observability/`, `scripts/`):** Propagates W3C Trace Context (`traceparent`) headers across HTTP requests via OpenTelemetry and provides a CLI utility (`scripts/replay_dlq.py`) to inspect and replay dead-lettered events.

## Latency & Benchmark Methodology

Benchmarks are separated by execution mode so local SQL/vector ground-truth retrieval is never conflated with external LLM token generation:

| Workload | Endpoint & Mode | Environment | Measured Latency |
| :--- | :--- | :--- | :--- |
| **Local API + SQL/pgvector Retrieval** | `GET /api/v1/matches/{match_id}/stream` (`deterministic_grounded` mode, `OPENAI_API_KEY` unset) | Local Docker `pgvector:pg17` + FastAPI (`scripts/locust.py`, measured via `X-Process-Time-Ms`) | **~61 ms p95** (graph execution / first-byte) |
| **Cloud End-to-End LLM Streaming** | `GET /api/v1/matches/{match_id}/stream` (`openai` mode, `OPENAI_API_KEY` enabled) | Azure Container Apps (ACA) + Azure PostgreSQL Flexible Server (`uksouth`) + external LLM API | **~400-900 ms TTFT** (dominated by external LLM inference + ~5-15 ms Azure DB RTT) |

## Project Structure

```text
├── alembic/                 # Database schema migrations
├── docs/adr/                # Architecture Decision Records
├── infra/terraform/         # Azure infrastructure definitions (ACA, Service Bus, PostgreSQL)
├── scripts/                 # Operational utilities (DLQ replay CLI, Locust load test)
├── src/
│   ├── agent/               # LangGraph hybrid RAG workflow
│   ├── api/                 # FastAPI application and SSE endpoints
│   ├── db/                  # SQLAlchemy models, async session, and idempotent repository
│   ├── messaging/           # Service Bus FIFO session consumer and settlement logic
│   └── observability/       # OpenTelemetry W3C traceparent setup
└── tests/                   # Automated unit and integration test suite



