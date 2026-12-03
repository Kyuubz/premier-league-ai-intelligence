.PHONY: up migrate demo test lint

up:
	docker compose up -d --wait

migrate:
	alembic upgrade head

demo: up migrate
	python -m scripts.stream_servicebus --local --match-id 8650 --num-events 50
	python -m scripts.demo_check --match-id SYNTH-8650

test:
	pytest -v

lint:
	ruff check src tests scripts evals
