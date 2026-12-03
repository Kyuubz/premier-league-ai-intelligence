# ADR-003: Deterministic SQL Grounding Guardrails in LangGraph Hybrid RAG

## Status
Accepted

## Context
LLMs frequently hallucinate arithmetic or miscount cumulative match statistics when summarizing raw event logs.

## Decision
Separate numerical aggregation from natural-language synthesis in a 3-node `LangGraph` workflow (`fetch_match_facts` -> `retrieve_tactical_context` -> `synthesize_verdict`). Scorelines, event counts, and possession percentages are computed deterministically in SQL and injected as immutable facts into the final SSE stream.

## Consequences
- Zero arithmetic hallucination on verified match scorelines and possession shares.
- Sub-second Server-Sent Events (`text/event-stream`) delivery with structured metadata upfront.
