.PHONY: install test test-unit notebook lint format app

# Offline: use only the pinned revisions already in the HuggingFace cache.
OFFLINE := HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

install:            ## create .venv with the pinned dependencies
	uv sync

test:               ## every invariant, including the golden 0.93 check
	$(OFFLINE) uv run pytest

test-unit:          ## fast tests only (no real model)
	$(OFFLINE) uv run pytest -m "not integration"

notebook:           ## execute the notebook top to bottom, in place
	$(OFFLINE) uv run jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 notebooks/exploration.ipynb

PY_PATHS := src tests app scripts notebooks .claude/hooks

lint:               ## every static rule; fails on the first broken one
	uv run ruff check $(PY_PATHS)
	uv run ruff format --check $(PY_PATHS)
	uv run pyright
	uv run lint-imports
	uv run python scripts/check_rules.py

format:
	uv run ruff format $(PY_PATHS)
	uv run ruff check --fix $(PY_PATHS)

app:
	uv run streamlit run app/main.py
