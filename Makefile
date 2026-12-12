.PHONY: up down migrate seed test eval demo loadtest lint

up:
	docker compose up -d --build

down:
	docker compose down

migrate:
	alembic upgrade head

seed:
	python -m scripts.seed

test:
	pytest

eval:
	python -m eval.run --providers mock --report eval/report.md

demo:
	@echo "demo: not implemented until Phase 8" >&2 && exit 1

loadtest:
	@echo "loadtest: not implemented until Phase 10" >&2 && exit 1

lint:
	ruff check .
	ruff format --check .
	mypy app tests eval sdk
