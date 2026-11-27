# ADR-002: Azure Service Bus FIFO Sessions and Explicit Poison-Pill Dead-Lettering

## Status
Accepted

## Context
Match state mutations (goals, cards, possession share) are order-sensitive, whereas independent matches can be processed concurrently across horizontally scaled workers.

## Decision
Partition ingestion via Azure Service Bus FIFO Sessions (`session_id = match_id`) and enforce three-way settlement:
1. Valid payloads commit to PostgreSQL and call `complete_message()`.
2. Malformed/schema-invalid payloads immediately call `dead_letter_message()` (`PoisonPillValidationError`).
3. Transient DB errors call `abandon_message()` for bounded retry (`max_delivery_count = 5`), paired with `scripts/replay_dlq.py` for operator recovery.

## Consequences
- Prevents race conditions within a match while preserving horizontal worker scalability across matches.
- Prevents malformed poison-pill payloads from stalling a live match session.
