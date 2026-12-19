.PHONY: sync migrate run test lint format

sync:
	uv sync

migrate:
	uv run alembic upgrade head

run:
	uv run uvicorn bootleg_honcho.main:app --reload --host 127.0.0.1 --port 8000

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests
