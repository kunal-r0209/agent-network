.PHONY: up down migrate seed test eval demo loadtest lint

up:
	docker compose up -d --build

down:
	docker compose down

migrate:
	@echo "migrate: not implemented until Phase 1" >&2 && exit 1

seed:
	@echo "seed: not implemented until Phase 5" >&2 && exit 1

test:
	pytest

eval:
	@echo "eval: not implemented until Phase 6" >&2 && exit 1

demo:
	@echo "demo: not implemented until Phase 8" >&2 && exit 1

loadtest:
	@echo "loadtest: not implemented until Phase 10" >&2 && exit 1

lint:
	ruff check .
	ruff format --check .
	mypy app tests
