# ADR-003: Deterministic Grounding Guardrails in 6-Node LangGraph Hybrid RAG

## Status
Accepted (revised from initial 3-node design to 6-node graph with numeric/fact verification)

## Context
LLMs frequently hallucinate arithmetic, swap team scorelines, or introduce unverified statistics when summarizing raw match event logs.

## Decision
Separate deterministic fact extraction from natural-language synthesis in a 6-node `LangGraph` workflow (`fetch_facts` -> `retrieve_moments` -> `attacker_lens` -> `defender_lens` -> `synthesizer` -> `verify_claims`):
1. `fetch_facts` reads verified scorelines and event counts from `match_state_snapshots` and computes team event share (`home_event_share_pct` / `away_event_share_pct`) in application code.
2. `retrieve_moments` queries same-match historical summaries via `pgvector` HNSW cosine similarity filtered by `embedding_model`, skipping retrieval cleanly if remote embeddings are unavailable.
3. `attacker_lens` and `defender_lens` build templated analytical notes over the verified facts, feeding `synthesizer`.
4. `verify_claims` checks that both team names, the exact scoreline (rejecting swapped home/away scores), the home event share percentage, and every standalone numeric token in the verdict appear in `exact_facts` (or `retrieved_count`). On failure, the graph retries synthesis once with a strict prompt and falls back to `DeterministicLLM` if verification still fails.

## Consequences
- Prevents ungrounded numeric claims, missing team/score citations, and swapped-team scorelines in final SSE verdicts.
- Offline and live evaluations (`evals/run_eval.py`) verify 100% fact exactness across 32 seeded generator fixtures and 8 adversarial edge cases (0-0 draws, late equalizers, zero-event matches, unseen club names, red-card/penalty swings, and 100% event share dominance), though semantic style quality and cross-match tactical reasoning remain outside numeric fact checks.
