from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from azure.ai.projects.aio import AIProjectClient
from azure.core.exceptions import AzureError
from azure.identity.aio import DefaultAzureCredential
from openai import OpenAIError

from src.agent.llm_seam import DeterministicLLM, TacticalBriefing, TacticalLLM

logger = logging.getLogger(__name__)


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
        except (TimeoutError, AzureError, OpenAIError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Foundry embed failed (%s); falling back to DeterministicLLM.", exc)
            return await self._fallback.embed(text)

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict[str, Any],
        similar_moments: list[dict[str, Any]],
        attacker_notes: str,
        defender_notes: str,
    ) -> TacticalBriefing:
        system_prompt = (
            "You are the Head Match Intelligence Director for a Premier League tactical analytics engine. "
            "Synthesize the Attacker and Defender analyses into a concise tactical briefing. "
            "You MUST cite the exact scoreline, both team names, and home possession percentage from exact_facts."
        )
        user_payload = json.dumps(
            {
                "question": question,
                "exact_facts": exact_facts,
                "similar_moments": similar_moments,
                "attacker_notes": attacker_notes,
                "defender_notes": defender_notes,
            },
            ensure_ascii=False,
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
                        {"role": "system", "content": system_prompt},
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
        except (TimeoutError, AzureError, OpenAIError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Foundry synthesize failed (%s); falling back to DeterministicLLM.", exc)
            return await self._fallback.synthesize(
                question=question,
                exact_facts=exact_facts,
                similar_moments=similar_moments,
                attacker_notes=attacker_notes,
                defender_notes=defender_notes,
            )


def get_tactical_llm() -> TacticalLLM:
    """Factory that selects FoundryTacticalClient when FOUNDRY_PROJECT_ENDPOINT is configured."""
    endpoint = os.getenv("FOUNDRY_PROJECT_ENDPOINT", "").strip()
    if not endpoint:
        return DeterministicLLM()

    chat_deployment = os.getenv("FOUNDRY_CHAT_DEPLOYMENT", "gpt-4o-mini").strip()
    embed_deployment = os.getenv("FOUNDRY_EMBED_DEPLOYMENT", "text-embedding-3-small").strip()
    timeout_sec = float(os.getenv("FOUNDRY_TIMEOUT_SEC", "15.0"))
    return FoundryTacticalClient(
        project_endpoint=endpoint,
        chat_deployment=chat_deployment,
        embed_deployment=embed_deployment,
        timeout_sec=timeout_sec,
    )