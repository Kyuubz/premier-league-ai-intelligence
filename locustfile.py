from locust import HttpUser, between, task


class TacticalAIUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task(3)
    def health_check(self):
        self.client.get("/healthz")

    @task(1)
    def stream_tactical_verdict(self):
        with self.client.get(
            "/api/v1/matches/8658/stream?question=Analyze+current+momentum",
            stream=True,
            catch_response=True,
            name="/api/v1/matches/[id]/stream",
        ) as resp:
            if resp.status_code == 200:
                # Consume stream until completion
                for _ in resp.iter_lines():
                    pass
                resp.success()
            else:
                resp.failure(f"Status {resp.status_code}")