# ADR-004: Azure AI Foundry with Deterministic Fallback

## Status
Accepted

## Context
Tactical briefings require grounded natural-language synthesis over live match state and retrieved tactical snippets, while remaining resilient when Foundry credentials are unconfigured or rate-limited.

## Decision
Route inference through an optional Azure AI Foundry client (gpt-4o-mini and 	ext-embedding-3-small) with automatic fallback to deterministic grounded synthesis when endpoints are unset or transient errors occur.

## Consequences
- Live tactical briefings run end-to-end offline and in CI without external API keys.
- Production deployments gain LLM synthesis when Foundry environment variables are configured.