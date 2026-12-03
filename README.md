# Understanding NLP by Exploring Attention Mechanisms in Transformer Models

McGill independent study project (1.5 credits). An interactive Streamlit tool
that visualizes attention in BERT (SST-2) and GPT-2 (WikiText-2), plus a
critical evaluation of one question:

> Do attention weights reliably explain model predictions?

**Live app:** <https://attention-explorer.streamlit.app/> (Streamlit Community
Cloud, deployed from `main`; it sleeps when unused and takes about a minute to
wake up).

## Where to start

| To see | Open |
|---|---|
| The final report | `reports/drafts/report.md` (source; numbers are filled in by `make report`, Word version by `make report-docx`) |
| The evaluation procedure, frozen before the test run | [`docs/protocol.md`](docs/protocol.md) |
| Held-out test results | `reports/final_eval.json` |
| Dev results and figures | `reports/eval.json`, `reports/figures/` |
| A guided walk-through | `notebooks/exploration.ipynb` |
| What every file in `reports/` is | [`reports/README.md`](reports/README.md) |

## Layout

```text
src/attnlab/        the library: everything below is tested
  config.py         frozen ExperimentConfig: seeds, pinned model/dataset revisions, splits
  data.py           sampling; the held-out test split is guarded
  models.py         load_track(track) -> (model, tokenizer); the only model loader, eager attention
  inference.py      forward passes -> predictions + attention as NumPy (layers, heads, q, k)
  attention.py      pure NumPy: aggregation, rollout
  ablation.py       attention-guided and random-token masking (never masks special tokens)
  attribution.py    Integrated Gradients for the BERT classifier
  agreement.py      rank agreement between attention and Integrated Gradients
  stats.py          paired percentile bootstrap over sentences
  protocol.py       the decision rule of docs/protocol.md, as code
  slices.py         results by correctness, length and confidence
  viz.py            plots from arrays/tables; returns matplotlib Figures
  evaluate.py       make eval: dev metrics + figures, gated against evals/baseline.json
  sweep.py          make sweep: masking effect of all 144 heads
  final_eval.py     make final-eval: the only entry point allowed to read the test split
  report.py         make report: fills report placeholders from result files
  verify.py, pr_check.py, baseline.py, gitstate.py, fetch.py   evidence and setup CLIs
app/                Streamlit UI (thin consumer of attnlab)
notebooks/          exploration.ipynb: narrative + calls into attnlab (no function definitions)
tests/              one test module per invariant; fixtures/ holds the golden baseline
docs/protocol.md    the frozen evaluation protocol
evals/              baseline metrics and tolerances (changed by a human only)
reports/            results, figures and the report (see reports/README.md)
scripts/            check_rules.py: project-specific lint rules
```

## Splits

The code only knows the logical splits `dev` and `test`. GLUE SST-2 test labels
are hidden, so for SST-2 both are carved from the labelled validation split
(872 rows, shuffled once with `partition_seed=42`): rows 0-435 are dev, rows
436-871 are held out. Reading `test` anywhere except `attnlab.final_eval`
raises `TestSplitAccessError`.

## Invariants (enforced by `make test`)

| Invariant | Tests |
|---|---|
| Test split is read only via `attnlab.final_eval` | `test_data.py`, check_rules R1 |
| Every model is loaded by `load_track`, eager attention, eval mode | `test_models.py`, check_rules R2 |
| `viz` never loads models or data, only plots arrays/tables | `test_viz.py`, import-linter |
| Attention and rollout rows sum to 1 (max-over-heads is documented as not normalized) | `test_attention.py`, `test_golden.py` |
| Ablation never masks a special token | `test_ablation.py` |
| Same seed gives the same samples and predictions (dev accuracy 0.93 on 100 SST-2 rows) | `test_data.py`, `test_golden.py` |

`tests/fixtures/sst2_val_seed42.json` was captured from the original notebook
code (commit `ddb5553`) and is the reference every refactor must reproduce.

## Static rules (enforced by `make lint`)

| Tool | What it enforces |
|---|---|
| `ruff` | style, likely bugs, pytest idioms, annotations; bans `datasets.load_dataset` outside `attnlab.data` |
| `pyright` (basic) | types across `src`, `tests`, `app`, `scripts` |
| `lint-imports` | `viz` imports no models/data/torch/transformers/datasets; `attention` is pure NumPy; `app` never imports transformers/datasets directly; only `attnlab.data` imports `datasets` |
| `scripts/check_rules.py` | R1 test split only in `final_eval`; R2 `from_pretrained` only in `models.py`; R3 notebooks never redefine an `attnlab` function; R4 no `.show()` |

`.claude/settings.json` adds a Claude Code `PreToolUse` hook
(`.claude/hooks/guard.py`) that blocks force pushes, `gh pr merge`,
`make baseline`, ad-hoc Python (`python -c`, heredocs, out-of-tree scripts),
and any agent edit to `evals/baseline.json`, `evals/tolerances.yaml` or
`tests/fixtures/sst2_val_seed42.json`. Agent rules are in `CLAUDE.md`.

## Verification: evidence, not diffs

| Command | What it does | Evidence |
|---|---|---|
| `make verify` | lint, tests, Streamlit smoke run (`AppTest`: app loads, each model selectable, a custom sentence renders heatmaps) | `reports/verify.json` |
| `make eval` | BERT/SST-2 dev metrics (accuracy, attention-guided vs random-token ablation, rollout vs last layer, Integrated Gradients agreement, comprehensiveness, slices) + figures, compared with `evals/baseline.json`; also writes `reports/protocol_dev.json` (the frozen decision rule applied to dev) | `reports/eval.json`, `reports/figures/` |
| `make baseline` | **human only**: accept `reports/eval.json` as the new baseline | `evals/baseline.json` |
| `make final-eval` | **human only, once**: applies the frozen `docs/protocol.md` to the held-out test split; refuses before the protocol is FROZEN or if a result exists | `reports/final_eval.json` |
| `make report` | fills `reports/drafts/*.md` placeholders from the result files (no hand-typed numbers) and draws the test figures | `reports/rendered/` |

`make eval` exits 1 if any metric moves beyond `evals/tolerances.yaml`, unless
it runs in CI for a PR labelled `metric-change` (then it prints the diff for
review). It exits 2 if there is no baseline or the protocol differs. Only the
`dev` split is accepted: GLUE validation also holds the held-out half.
CI (`.github/workflows/ci.yml`) runs `make lint`, `make verify` and `make eval` on every PR.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The numerical stack is pinned to the
versions that produced the golden fixture.

```bash
make install     # uv sync -> .venv
make fetch       # download pinned models + data (the only online step)
make verify      # lint + tests + app smoke run
make eval        # metrics + figures, gated against the baseline
make notebook    # execute notebooks/exploration.ipynb top to bottom
make app         # streamlit run app/main.py
make sweep       # all 144 heads on 100 dev rows -> reports/sweep.json
make report-docx # fill the report from the result files -> reports/rendered/report.docx
```

Everything except `make fetch` runs offline (`HF_HUB_OFFLINE=1`) against the
pinned revisions in the local HuggingFace cache.
