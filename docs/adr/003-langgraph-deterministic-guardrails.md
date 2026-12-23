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
4. `verify_claims` enforces **numeric and required-fact guardrails** (not comprehensive semantic fact verification): it validates each structured field in `factual_claims` against `exact_facts`, renders factual sentences directly from those validated fields while keeping interpretive `tactical_commentary` separate, and checks prose fields (`tactical_commentary`, `attacker_thesis`, `defender_thesis`) against team-percentage, metric-label, and numeric-token bindings. On failure, the graph retries synthesis once and falls back to `DeterministicLLM`.

## Consequences
- Enforces field-level structured claim equality and numeric/context-binding guardrails for scorelines, team event share, tracked action counts, and final-third entries, while avoiding false claims of being "hallucination-proof" over open-ended tactical prose.
- Offline and live evaluations (`evals/run_eval.py`) verify structured fact alignment across 32 seeded generator fixtures and 8 adversarial edge cases, while open-ended semantic style quality and cross-match tactical reasoning remain outside numeric fact guardrails.
