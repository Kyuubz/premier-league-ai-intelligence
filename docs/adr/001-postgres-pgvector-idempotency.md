# ADR-001: Single PostgreSQL + pgvector Store with Idempotent Natural-Key Persistence

## Status
Accepted

## Context
At-least-once broker delivery can redeliver identical match events during worker restarts or network timeouts. Using a separate vector database alongside a relational store introduces dual-write inconsistency between live scorelines and semantic embeddings.

## Decision
Use PostgreSQL 17 with the `pgvector` extension (`1536`-dim HNSW index) as a unified ACID store. Enforce `UNIQUE(match_id, event_id)` (alongside canonical `payload_sha256` storage) using `INSERT ... ON CONFLICT (match_id, event_id) DO NOTHING RETURNING id`, and mutate `match_state_snapshots` inside the same database transaction **only when the insert returns a row**. If an event with an already-ingested `(match_id, event_id)` is redelivered—even with modified payload fields—the conflict is ignored and snapshot state remains unchanged.

## Consequences
- Guarantees **effectively-once** state mutations under duplicate or mutated redelivery without cross-store synchronization lag.
- Preserves first-seen event immutability per `(match_id, event_id)` within a single ACID transaction.
