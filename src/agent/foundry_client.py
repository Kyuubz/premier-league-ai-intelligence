from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from typing import Any

from azure.ai.projects.aio import AIProjectClient
from azure.core.exceptions import AzureError
from azure.identity.aio import DefaultAzureCredential
from openai import AsyncOpenAI, OpenAIError

from src.agent.llm_seam import (
    DeterministicLLM,
    EmbeddingUnavailableError,
    TacticalBriefing,
    TacticalLLM,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the Head Match Intelligence Director for a Premier League tactical analytics engine. "
    "1. Populate factual_claims strictly and verbatim from exact_facts (scoreline, home_team, "
    "away_team, home_score, away_score, home_event_share_pct, away_event_share_pct, "
    "verified_event_count, and final_third_entries). Never swap or substitute numbers across metrics. "
    "2. Write qualitative, spatial, and structural analysis in attacker_thesis, defender_thesis, and "
    "tactical_commentary without inventing unverified statistics, minutes, or swapped percentages; "
    "the system renders factual sentences directly from validated factual_claims."
)


def _build_user_payload(
    question: str,
    exact_facts: dict[str, Any],
    similar_moments: list[dict[str, Any]],
    attacker_notes: str,
    defender_notes: str,
) -> str:
    return json.dumps(
        {
            "question": question,
            "exact_facts": exact_facts,
            "similar_moments": similar_moments,
            "attacker_notes": attacker_notes,
            "defender_notes": defender_notes,
        },
        ensure_ascii=False,
    )


class FoundryTacticalClient:
    """Async Microsoft Foundry client using a single long-lived Entra ID credential and OpenAI client."""

    def __init__(
        self,
        *,
        project_endpoint: str,
        chat_deployment: str = "gpt-4o-mini",
        embed_deployment: str = "text-embedding-3-small",
        timeout_sec: float = 15.0,
        fallback: TacticalLLM | None = None,
    ) -> None:
        self._project_endpoint = project_endpoint.strip()
        self._chat_deployment = chat_deployment.strip()
        self._embed_deployment = embed_deployment.strip()
        self._timeout_sec = timeout_sec
        self._fallback: TacticalLLM = fallback or DeterministicLLM()
        self._init_lock = asyncio.Lock()
        self._credential: DefaultAzureCredential | None = None
        self._project_client: AIProjectClient | None = None
        self._oai_client: AsyncOpenAI | None = None

    @property
    def model_name(self) -> str:
        return f"foundry:{self._embed_deployment}"

    @property
    def chat_deployment(self) -> str:
        return self._chat_deployment

    @property
    def embed_deployment(self) -> str:
        return self._embed_deployment

    async def _get_openai_client(self) -> AsyncOpenAI:
        if self._oai_client is not None:
            return self._oai_client
        async with self._init_lock:
            if self._oai_client is not None:
                return self._oai_client
            credential = DefaultAzureCredential()
            try:
                project_client = AIProjectClient(
                    endpoint=self._project_endpoint, credential=credential
                )
                oai_or_coro = project_client.get_openai_client()
                oai_client = (
                    await oai_or_coro if inspect.isawaitable(oai_or_coro) else oai_or_coro
                )
            except BaseException:
                await credential.close()
                raise
            self._credential = credential
            self._project_client = project_client
            self._oai_client = oai_client
            return oai_client

    async def aclose(self) -> None:
        async with self._init_lock:
            oai_client, self._oai_client = self._oai_client, None
            project_client, self._project_client = self._project_client, None
            credential, self._credential = self._credential, None

        for resource in (oai_client, project_client, credential):
            if resource is not None and hasattr(resource, "close"):
                try:
                    res = resource.close()
                    if inspect.isawaitable(res):
                        await res
                except Exception as exc:
                    logger.debug("Error closing Foundry resource (%s): %s", type(exc).__name__, exc)

    async def embed(self, text: str) -> list[float]:
        async def _call() -> list[float]:
            oai_client = await self._get_openai_client()
            resp = await oai_client.embeddings.create(
                model=self._embed_deployment,
                input=text,
            )
            return list(resp.data[0].embedding)

        try:
            return await asyncio.wait_for(_call(), timeout=self._timeout_sec)
        except (
            TimeoutError,
            asyncio.TimeoutError,
            AzureError,
            OpenAIError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning(
                "Foundry embed failed (%s: %s); refusing deterministic vector fallback.",
                type(exc).__name__,
                exc,
            )
            raise EmbeddingUnavailableError(
                f"Foundry embed unavailable ({type(exc).__name__}): {exc}"
            ) from exc

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict[str, Any],
        similar_moments: list[dict[str, Any]],
        attacker_notes: str,
        defender_notes: str,
    ) -> TacticalBriefing:
        user_payload = _build_user_payload(
            question, exact_facts, similar_moments, attacker_notes, defender_notes
        )

        async def _call() -> TacticalBriefing:
            oai_client = await self._get_openai_client()
            completion = await oai_client.beta.chat.completions.parse(
                model=self._chat_deployment,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                response_format=TacticalBriefing,
                temperature=0.2,
                max_tokens=450,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise ValueError("Foundry returned empty structured completion")
            return parsed.model_copy(update={"source_mode": "foundry_hybrid"})

        try:
            return await asyncio.wait_for(_call(), timeout=self._timeout_sec)
        except (
            TimeoutError,
            asyncio.TimeoutError,
            AzureError,
            OpenAIError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning(
                "Foundry synthesize failed (%s: %s); falling back to DeterministicLLM.",
                type(exc).__name__,
                exc,
            )
            fallback = await self._fallback.synthesize(
                question=question,
                exact_facts=exact_facts,
                similar_moments=similar_moments,
                attacker_notes=attacker_notes,
                defender_notes=defender_notes,
            )
            return fallback.model_copy(update={"provider_fallback": True})


class OpenAITacticalClient:
    """Async standard OpenAI client using OPENAI_API_KEY and structured JSON outputs."""

    def __init__(
        self,
        *,
        api_key: str,
        chat_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        timeout_sec: float = 15.0,
        fallback: TacticalLLM | None = None,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key.strip(), timeout=timeout_sec)
        self._chat_model = chat_model.strip()
        self._embed_model = embed_model.strip()
        self._fallback: TacticalLLM = fallback or DeterministicLLM()

    @property
    def model_name(self) -> str:
        return f"openai:{self._embed_model}"

    async def aclose(self) -> None:
        await self._client.close()

    async def embed(self, text: str) -> list[float]:
        try:
            resp = await self._client.embeddings.create(
                model=self._embed_model,
                input=text,
            )
            return list(resp.data[0].embedding)
        except (TimeoutError, OpenAIError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning(
                "OpenAI embed failed (%s: %s); refusing deterministic vector fallback.",
                type(exc).__name__,
                exc,
            )
            raise EmbeddingUnavailableError(
                f"OpenAI embed unavailable ({type(exc).__name__}): {exc}"
            ) from exc

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict[str, Any],
        similar_moments: list[dict[str, Any]],
        attacker_notes: str,
        defender_notes: str,
    ) -> TacticalBriefing:
        user_payload = _build_user_payload(
            question, exact_facts, similar_moments, attacker_notes, defender_notes
        )
        try:
            completion = await self._client.beta.chat.completions.parse(
                model=self._chat_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                response_format=TacticalBriefing,
                temperature=0.2,
                max_tokens=450,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise ValueError("OpenAI returned empty structured completion")
            return parsed.model_copy(update={"source_mode": "openai_hybrid"})
        except (TimeoutError, OpenAIError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning(
                "OpenAI synthesize failed (%s: %s); falling back to DeterministicLLM.",
                type(exc).__name__,
                exc,
            )
            fallback = await self._fallback.synthesize(
                question=question,
                exact_facts=exact_facts,
                similar_moments=similar_moments,
                attacker_notes=attacker_notes,
                defender_notes=defender_notes,
            )
            return fallback.model_copy(update={"provider_fallback": True})


_CACHED_LLM: TacticalLLM | None = None
_CACHED_KEY: tuple[str, str, str, str, float] | None = None


def get_tactical_llm() -> TacticalLLM:
    """Return a cached TacticalLLM instance keyed by active environment configuration."""
    global _CACHED_LLM, _CACHED_KEY
    timeout_sec = float(os.getenv("FOUNDRY_TIMEOUT_SEC", "15.0"))
    endpoint = os.getenv("FOUNDRY_PROJECT_ENDPOINT", "").strip()
    chat_dep = os.getenv("FOUNDRY_CHAT_DEPLOYMENT", "gpt-4o-mini").strip()
    embed_dep = os.getenv("FOUNDRY_EMBED_DEPLOYMENT", "text-embedding-3-small").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    key = (endpoint, chat_dep, embed_dep, openai_key, timeout_sec)
    if _CACHED_LLM is not None and _CACHED_KEY == key:
        return _CACHED_LLM

    if endpoint:
        llm: TacticalLLM = FoundryTacticalClient(
            project_endpoint=endpoint,
            chat_deployment=chat_dep,
            embed_deployment=embed_dep,
            timeout_sec=timeout_sec,
        )
    elif openai_key:
        llm = OpenAITacticalClient(
            api_key=openai_key,
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            timeout_sec=timeout_sec,
        )
    else:
        llm = DeterministicLLM()

    _CACHED_LLM = llm
    _CACHED_KEY = key
    return llm


async def close_tactical_llm() -> None:
    """Close any cached remote LLM client and Entra ID credential at application shutdown."""
    global _CACHED_LLM, _CACHED_KEY
    llm, _CACHED_LLM = _CACHED_LLM, None
    _CACHED_KEY = None
    if llm is not None and hasattr(llm, "aclose"):
        await llm.aclose()
