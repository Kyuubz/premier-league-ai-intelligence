# Tactical Football AI Engine

An event-driven telemetry and tactical analysis service that ingests live match events with exactly-once persistence, processes per-match streams sequentially, and serves grounded tactical briefings over Server-Sent Events (SSE).

## System Overview

1. **Ingestion (`src/messaging/`):** Consumes match event streams via Azure Service Bus FIFO sessions (`session_id = match_id`) to preserve chronological event order per match while isolating malformed payloads into the Dead-Letter Queue (`$deadletterqueue`).
2. **Persistence (`src/db/`):** Stores canonical match events, aggregated match state snapshots, and vector embeddings in PostgreSQL 17 with `pgvector`. Each event is deduplicated using a canonical SHA-256 payload hash before mutating match scores or possession counts.
3. **Tactical Synthesis & API (`src/agent/`, `src/api/`):** Runs a 3-node LangGraph workflow that fetches SQL-verified match statistics, retrieves historical tactical context via `pgvector` HNSW similarity search, and streams grounded commentary over `/api/v1/matches/{match_id}/stream`.
4. **Observability & Operations (`src/observability/`, `scripts/`):** Emits OpenTelemetry trace spans (`X-Trace-ID`) on API requests and provides a CLI utility (`scripts/replay_dlq.py`) to inspect and replay dead-lettered events.


## Project Structure

```text
├── alembic/                 # Database schema migrations
├── docs/adr/                # Architecture Decision Records
├── infra/terraform/         # Azure infrastructure definitions (AKS, Service Bus, PostgreSQL)
├── scripts/                 # Operational utilities (DLQ replay CLI)
├── src/
│   ├── agent/               # LangGraph hybrid RAG workflow
│   ├── api/                 # FastAPI application and SSE endpoints
│   ├── db/                  # SQLAlchemy models, async session, and idempotent repository
│   ├── messaging/           # Service Bus FIFO session consumer and settlement logic
│   └── observability/       # OpenTelemetry tracing setup
└── tests/                   # Automated unit and integration test suite
```

- Python 3.10+
- Docker & Docker Compose (for local PostgreSQL 17 + `pgvector`)

## Getting Started

1. **Start PostgreSQL with `pgvector` and install dependencies:**

       docker compose up -d
       pip install -r requirements.txt

2. **Apply database migrations:**

       alembic upgrade head

3. **Start the API server:**

       uvicorn src.api.main:app --reload

## API Usage

- **Health Check:**

      curl http://localhost:8000/healthz

- **Stream Tactical Brief (SSE):**

      curl -N "http://localhost:8000/api/v1/matches/8658/stream?question=Analyze+current+momentum"

## Operations & Testing

- **Run linter and test suite:**

      ruff check src tests scripts
      pytest -v

- **Replay Dead-Letter Queue messages (dry run):**

      python -m scripts.replay_dlq --reason PoisonPillValidationError --dry-run

## Architecture Decisions

Detailed design trade-offs are documented in `docs/adr/`:
- `001-postgres-pgvector-idempotency.md`
- `002-service-bus-fifo-dlq.md`
- `003-langgraph-deterministic-guardrails.md`
