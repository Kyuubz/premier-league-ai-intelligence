# ADR-001: Single PostgreSQL + pgvector Store with Canonical SHA-256 Idempotency

## Status
Accepted

## Context
At-least-once broker delivery can redeliver identical match events during worker restarts or network timeouts. Using a separate vector database alongside a relational store introduces dual-write inconsistency between live scorelines and semantic embeddings.

## Decision
Use PostgreSQL 17 with the `pgvector` extension (`1536`-dim HNSW index) as a unified ACID store. Compute a canonical SHA-256 hash of each event payload and enforce a `UNIQUE` constraint inside the same database transaction that updates `match_state_snapshots`.

## Consequences
- Guarantees **exactly-once** state mutations (`0 double-writes`) under duplicate event delivery.
- Eliminates cross-database synchronization lag between structured match state and vector retrieval.
