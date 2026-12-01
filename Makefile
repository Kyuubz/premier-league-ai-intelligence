.PHONY: up migrate demo test lint

up:
    docker compose up -d --wait

migrate:
    alembic upgrade head

demo: up migrate
    python -m scripts.stream_servicebus --local --match-id 8650 --num-events 50
    python -c "import asyncio; from httpx import ASGITransport, AsyncClient; from src.api.main import app; \
async def check(): \
  async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as c: \
    r = await c.get('/api/v1/matches/SYNTH-8650/stream'); \
    print(r.text); \
asyncio.run(check())"

test:
    pytest -v

lint:
    ruff check src tests scripts