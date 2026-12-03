from __future__ import annotations

import asyncio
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
    "Synthesize the Attacker and Defender analyses into a concise tactical briefing. "
    "You MUST cite the exact scoreline, both team names, and home possession percentage from exact_facts."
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
    """Async Microsoft Foundry client using Entra ID Managed Identity and structured JSON outputs."""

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

    @property
    def model_name(self) -> str:
        return f"foundry:{self._embed_deployment}"

    @property
    def chat_deployment(self) -> str:
        return self._chat_deployment

    @property
    def embed_deployment(self) -> str:
        return self._embed_deployment

    async def embed(self, text: str) -> list[float]:
        async def _call() -> list[float]:
            async with (
                DefaultAzureCredential() as credential,
                AIProjectClient(endpoint=self._project_endpoint, credential=credential) as project_client,
                project_client.get_openai_client() as oai_client,
            ):
                resp = await oai_client.embeddings.create(
                    model=self._embed_deployment,
                    input=text,
                )
                return list(resp.data[0].embedding)

        try:
            return await asyncio.wait_for(_call(), timeout=self._timeout_sec)
        except (TimeoutError, AzureError, OpenAIError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Foundry embed failed (%s); refusing deterministic vector fallback.", exc)
            raise EmbeddingUnavailableError(f"Foundry embed unavailable: {exc}") from exc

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
            async with (
                DefaultAzureCredential() as credential,
                AIProjectClient(endpoint=self._project_endpoint, credential=credential) as project_client,
                project_client.get_openai_client() as oai_client,
            ):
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
        except (TimeoutError, AzureError, OpenAIError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Foundry synthesize failed (%s); falling back to DeterministicLLM.", exc)
            return await self._fallback.synthesize(
                question=question,
                exact_facts=exact_facts,
                similar_moments=similar_moments,
                attacker_notes=attacker_notes,
                defender_notes=defender_notes,
            )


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

    async def embed(self, text: str) -> list[float]:
        try:
            resp = await self._client.embeddings.create(
                model=self._embed_model,
                input=text,
            )
            return list(resp.data[0].embedding)
        except (TimeoutError, OpenAIError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("OpenAI embed failed (%s); refusing deterministic vector fallback.", exc)
            raise EmbeddingUnavailableError(f"OpenAI embed unavailable: {exc}") from exc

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
            logger.warning("OpenAI synthesize failed (%s); falling back to DeterministicLLM.", exc)
            return await self._fallback.synthesize(
                question=question,
                exact_facts=exact_facts,
                similar_moments=similar_moments,
                attacker_notes=attacker_notes,
                defender_notes=defender_notes,
            )


def get_tactical_llm() -> TacticalLLM:
    """Select FoundryTacticalClient (if FOUNDRY_PROJECT_ENDPOINT set), OpenAITacticalClient (if OPENAI_API_KEY set), or DeterministicLLM."""
    timeout_sec = float(os.getenv("FOUNDRY_TIMEOUT_SEC", "15.0"))

    endpoint = os.getenv("FOUNDRY_PROJECT_ENDPOINT", "").strip()
    if endpoint:
        return FoundryTacticalClient(
            project_endpoint=endpoint,
            chat_deployment=os.getenv("FOUNDRY_CHAT_DEPLOYMENT", "gpt-4o-mini"),
            embed_deployment=os.getenv("FOUNDRY_EMBED_DEPLOYMENT", "text-embedding-3-small"),
            timeout_sec=timeout_sec,
        )

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAITacticalClient(
            api_key=openai_key,
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            timeout_sec=timeout_sec,
        )

    return DeterministicLLM()
