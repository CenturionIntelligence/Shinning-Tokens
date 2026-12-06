# Shinning-Tokens / Tokenizer Lab — local task runner.
# CI runs the same commands; keep them in sync with .github/workflows/.
.PHONY: sync lint fmt types test integration cov audit build check

sync:
	uv sync --frozen --extra test --extra dev

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests

types:
	uv run pyright

test:
	uv run pytest -q -m "not integration"

integration:
	uv run pytest -q -m "integration"

cov:
	uv run coverage run -m pytest -q -m "not integration"
	uv run coverage report

audit:
	uv run --frozen python -m tokenizer_lab.publication audit --source-only

build:
	uv build

check: lint types test audit
