# Shinning-Tokens / Tokenizer Lab — local task runner.
# CI runs the same commands; keep them in sync with .github/workflows/ci.yml.
.PHONY: sync lint fmt fmt-check types release-check test integration cov audit paths secrets licenses build wheel check

sync:
	uv sync --frozen --extra test --extra dev

lint:
	uv run ruff check src tests tools

fmt:
	uv run ruff format src tests tools

fmt-check:
	uv run ruff format --check src tests tools

# Advisory until the 25 pre-existing pyright errors reach zero; CI runs the
# same command with continue-on-error. See docs/ENGINEERING_PLAN.md phase 1.
types:
	@uv run pyright || echo "target types: advisory, pre-existing pyright errors (gate opens when the count is zero)"

release-check:
	uv run python tools/release/bump.py --check

test:
	uv run pytest -q -m "not integration"

integration:
	uv run pytest -q -m "integration"

cov:
	uv run coverage run -m pytest -q -m "not integration"
	uv run coverage report

audit:
	uv run --frozen python -m tokenizer_lab.publish.publication audit --source-only

paths:
	uv run python tools/check_paths.py

secrets:
	uv run python tools/check_secrets.py

licenses:
	uv run python tools/check_licenses.py

build:
	uv build

wheel: build
	rm -rf /tmp/tokenizer-lab-wheel
	uv venv -q /tmp/tokenizer-lab-wheel
	# --no-deps keeps the smoke test fast; the test matrix installs the real deps.
	uv pip install -q --no-deps --python /tmp/tokenizer-lab-wheel/bin/python dist/*.whl
	cd /tmp && /tmp/tokenizer-lab-wheel/bin/tokenizer-lab --help

check: lint fmt-check types release-check test audit paths secrets licenses
