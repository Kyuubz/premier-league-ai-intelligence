from __future__ import annotations

import argparse
import asyncio

from httpx import ASGITransport, AsyncClient

from src.api.main import app
from src.config import ensure_env_loaded


async def check_stream(match_id: str, question: str) -> None:
    ensure_env_loaded()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(
            f"/api/v1/matches/{match_id}/stream",
            params={"question": question},
        )
        response.raise_for_status()
        print(response.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify SSE tactical stream output for a match.")
    parser.add_argument("--match-id", default="SYNTH-8650", help="Canonical match ID (e.g. SYNTH-8650)")
    parser.add_argument(
        "--question",
        default="Summarize tactical momentum and verified scoreline",
        help="Tactical question to stream",
    )
    args = parser.parse_args()
    asyncio.run(check_stream(args.match_id, args.question))


if __name__ == "__main__":
    main()
