.PHONY: init sync test lint format typecheck check

init:
	uv sync
	uv run pre-commit install #pre-commit пока нет, но готовятся

sync:  # приводит окружение в соответствие с pyproject.toml и uv.lock
	uv sync --locked --all-groups

test:
	uv run --locked pytest -q #q - для краткой инфы, флаг --group убран, т. к. pytest входит в стандартную dev-группу

lint: #пока тоже этого нет, надо будет посмотреть, нужно ли переписать
	uv run ruff check --fix . 

format: #пока тоже этого нет, надо будет посмотреть, нужно ли переписать
	uv run isort .
	uv run black .

typecheck: #пока тоже этого нет, надо будет посмотреть, нужно ли переписать
	uv run mypy src/

check: #пока есть не все, надо будет переписать
	uv run ruff check .
	uv run isort --check-only .
	uv run black --check .
	uv run mypy src/
	uv run --locked pytest -q