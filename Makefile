.PHONY: install fetch test verify lint eval pr-check report baseline notebook format app sweep final-eval report-docx

# Offline: use only the pinned revisions already in the HuggingFace cache.
OFFLINE := HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY_PATHS := src tests app scripts notebooks .claude/hooks

install:            ## create .venv with the pinned dependencies
	uv sync

fetch:              ## download pinned models + dev data (the only online step)
	uv run python -m attnlab.fetch

test:               ## every pytest test, including the app smoke run
	$(OFFLINE) uv run pytest

verify:             ## lint + tests + Streamlit smoke run -> reports/verify.json
	uv run python -m attnlab.verify

lint:               ## static rules only (same commands as the verify lint step)
	uv run python -m attnlab.verify lint

eval:               ## metrics + figures -> reports/, compared with evals/baseline.json
	$(OFFLINE) uv run python -m attnlab.evaluate --split dev

sweep:              ## all 144 heads: ablation flip rate on dev -> reports/sweep.json
	$(OFFLINE) uv run python -m attnlab.sweep

final-eval:         ## ONCE, by a human, after docs/protocol.md is FROZEN: test split -> reports/final_eval.json
	$(OFFLINE) uv run python -m attnlab.final_eval

pr-check:           ## is the evidence fresh? did metrics move? low-risk eligible?
	uv run python -m attnlab.pr_check

report:             ## fill reports/drafts/*.md placeholders from reports/eval.json
	uv run python -m attnlab.report

report-docx: report ## Word version: Times New Roman 12, headings 14 bold, ruled tables, figures embedded
	pandoc reports/rendered/report.md -f markdown -o reports/rendered/report.docx --reference-doc=reports/templates/reference.docx --resource-path=.

baseline:          ## HUMAN ONLY: accept reports/eval.json as the new baseline
	@test -f reports/eval.json || { echo "Run 'make eval' first."; exit 1; }
	cp reports/eval.json evals/baseline.json
	@echo "Review 'git diff evals/baseline.json', then commit it yourself."

notebook:           ## execute the notebook top to bottom, in place
	$(OFFLINE) uv run jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 notebooks/exploration.ipynb

format:
	uv run ruff format $(PY_PATHS)
	uv run ruff check --fix $(PY_PATHS)

app:                ## run the app locally (live version: attention-explorer.streamlit.app)
	uv run streamlit run app/main.py
