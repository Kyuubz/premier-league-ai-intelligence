from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any
from urllib.parse import urlparse

from azure.ai.projects.aio import AIProjectClient
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncOpenAI

from src.agent.foundry_client import FoundryTacticalClient


def derive_openai_v1_base_url(project_endpoint: str) -> str:
    """Derive https://<subdomain>.openai.azure.com/openai/v1/ from a Foundry project endpoint."""
    parsed = urlparse(project_endpoint.strip())
    host = parsed.netloc
    if ".services.ai.azure.com" in host:
        subdomain = host.split(".services.ai.azure.com")[0]
        return f"https://{subdomain}.openai.azure.com/openai/v1/"
    if ".openai.azure.com" in host:
        return f"https://{host}/openai/v1/"
    return f"{parsed.scheme}://{host}/openai/v1/"


async def test_project_openai_client(
    project_endpoint: str,
    chat_deployment: str,
    embed_deployment: str,
) -> dict[str, Any]:
    async with DefaultAzureCredential() as cred, AIProjectClient(
        endpoint=project_endpoint,
        credential=cred,
    ) as project:
        client = await project.get_openai_client()
        emb = await client.embeddings.create(
            model=embed_deployment,
            input="Arsenal 1-0 Chelsea tactical pressing trigger",
        )
        chat = await client.chat.completions.create(
            model=chat_deployment,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=8,
        )
        return {
            "route": "AIProjectClient.get_openai_client()",
            "ok": True,
            "embedding_dim": len(emb.data[0].embedding),
            "chat_reply": (chat.choices[0].message.content or "").strip(),
        }


async def test_plain_openai_v1_client(
    project_endpoint: str,
    chat_deployment: str,
    embed_deployment: str,
) -> dict[str, Any]:
    base_url = derive_openai_v1_base_url(project_endpoint)
    async with DefaultAzureCredential() as cred:
        token_provider = get_bearer_token_provider(
            cred, "https://cognitiveservices.azure.com/.default"
        )
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=token_provider,
        )
        emb = await client.embeddings.create(
            model=embed_deployment,
            input="Arsenal 1-0 Chelsea tactical pressing trigger",
        )
        chat = await client.chat.completions.create(
            model=chat_deployment,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=8,
        )
        return {
            "route": "AsyncOpenAI(base_url=.../openai/v1/)",
            "base_url": base_url,
            "ok": True,
            "embedding_dim": len(emb.data[0].embedding),
            "chat_reply": (chat.choices[0].message.content or "").strip(),
        }


async def run_spike(
    project_endpoint: str,
    chat_deployment: str,
    embed_deployment: str,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "region_expected": "uksouth",
        "project_endpoint": project_endpoint,
        "chat_deployment": chat_deployment,
        "embed_deployment": embed_deployment,
        "checks": [],
    }

    for fn in (test_project_openai_client, test_plain_openai_v1_client):
        try:
            res = await fn(project_endpoint, chat_deployment, embed_deployment)
            results["checks"].append(res)
        except Exception as exc:  # noqa: BLE001
            results["checks"].append({"route": fn.__name__, "ok": False, "error": str(exc)})

    foundry_client = FoundryTacticalClient(
        project_endpoint=project_endpoint,
        chat_deployment=chat_deployment,
        embed_deployment=embed_deployment,
    )
    vec = await foundry_client.embed("Verify FoundryTacticalClient Managed Identity route")
    briefing = await foundry_client.synthesize(
        question="Verify scoreline.",
        exact_facts={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "scoreline": "Arsenal 1-0 Chelsea",
            "home_event_share_pct": 54.0,
            "away_event_share_pct": 46.0,
            "verified_event_count": 12,
        },
        similar_moments=[],
        attacker_notes="High press active.",
        defender_notes="Compact mid-block.",
    )
    results["foundry_tactical_client"] = {
        "source_mode": briefing.source_mode,
        "embedding_dim": len(vec),
        "verdict_preview": briefing.verdict_text[:120],
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 8 Spike: Verify Azure AI Foundry routes & RBAC in uksouth."
    )
    parser.add_argument(
        "--endpoint",
        default=os.getenv("FOUNDRY_PROJECT_ENDPOINT", ""),
        help="Foundry project endpoint (https://<subdomain>.services.ai.azure.com/api/projects/<project>)",
    )
    parser.add_argument(
        "--chat-deployment",
        default=os.getenv("FOUNDRY_CHAT_DEPLOYMENT", "gpt-4o-mini"),
    )
    parser.add_argument(
        "--embed-deployment",
        default=os.getenv("FOUNDRY_EMBED_DEPLOYMENT", "text-embedding-3-small"),
    )
    args = parser.parse_args()

    if not args.endpoint:
        print(
            "Set FOUNDRY_PROJECT_ENDPOINT or pass --endpoint to run the uksouth Foundry spike.",
            file=sys.stderr,
        )
        sys.exit(1)

    report = asyncio.run(run_spike(args.endpoint, args.chat_deployment, args.embed_deployment))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()