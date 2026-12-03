# ADR-002: Azure Service Bus FIFO Sessions and Explicit Poison-Pill Dead-Lettering

## Status
Accepted

## Context
Match state mutations (goals, cards, possession share) require single-writer concurrency per fixture, while independent matches must scale horizontally across workers. Additionally, malformed upstream telemetry payloads must be quarantined without stalling live match ingestion.

## Decision
Partition ingestion via Azure Service Bus FIFO Sessions (`session_id = match_id`) and enforce three-way per-message settlement:
1. Valid payloads commit atomically to PostgreSQL (`UNIQUE(match_id, event_id)` + `payload_sha256`) and call `complete_message()`.
2. Malformed/schema-invalid payloads immediately call `dead_letter_message()` (`PoisonPillValidationError`).
3. Transient DB errors call `abandon_message()` for bounded retry (`max_delivery_count = 5`), paired with `scripts/replay_dlq.py` for operator recovery.

## Concurrency Control (Sessions) vs. Chronological Ordering (Database)
- **Service Bus FIFO Sessions (`session_id = match_id`):** Guarantees **single-writer concurrency** per match so only one worker holds the session lock for a fixture at any instant, eliminating concurrent read-modify-write races on `match_state_snapshots`.
- **Database Composite Key & Clock Ordering (`(match_id, event_id)` & `ORDER BY match_clock_sec, event_id`):** Guarantees **idempotent deduplication and deterministic chronological reconstruction** even if an upstream producer replays or emits out-of-order events.

## Alternatives Considered: Azure Event Hubs
Azure Event Hubs preserves partition ordering when events are keyed by `match_id`, so ordering alone was not the reason for choosing Service Bus. Event Hubs was rejected because it is an append-only offset stream lacking a broker-managed Dead-Letter Queue (DLQ) and per-message settlement (`complete` / `abandon` / `dead_letter`). Advancing a partition checkpoint past a corrupt payload silently drops data, whereas Service Bus isolates poison pills into `$deadletterqueue` (`max_delivery_count = 5`) while continuing to process valid events.

## Consequences
- Prevents concurrent state races within a match while preserving horizontal worker scalability across matches.
- Quarantines malformed poison-pill payloads into `$deadletterqueue` for deterministic replay without halting live match streams.
