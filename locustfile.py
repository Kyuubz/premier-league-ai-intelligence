import os
import uuid

from locust import HttpUser, between, task


class TacticalAIUser(HttpUser):
    wait_time = between(0.2, 0.8)

    def _stream_headers(self) -> dict[str, str]:
        api_key = os.getenv("STREAM_API_KEY", "").strip()
        return {"X-API-Key": api_key} if api_key else {}

    def _consume_stream(self, url: str, name: str) -> None:
        with self.client.get(
            url,
            headers=self._stream_headers(),
            stream=True,
            catch_response=True,
            name=name,
        ) as resp:
            if resp.status_code == 200:
                for _ in resp.iter_lines():
                    pass
                resp.success()
            else:
                resp.failure(f"Status {resp.status_code}")

    @task(3)
    def health_check(self) -> None:
        self.client.get("/healthz")

    @task(2)
    def stream_tactical_verdict_cached(self) -> None:
        self._consume_stream(
            "/api/v1/matches/8658/stream?question=Analyze+current+momentum",
            name="/api/v1/matches/[id]/stream (cached)",
        )

    @task(1)
    def stream_tactical_verdict_cold(self) -> None:
        self._consume_stream(
            f"/api/v1/matches/8658/stream?question=Analyze+momentum+{uuid.uuid4()}",
            name="/api/v1/matches/[id]/stream (cold)",
        )