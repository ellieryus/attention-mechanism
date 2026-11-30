# attnlab: do attention weights explain predictions?

McGill independent study. A Streamlit tool visualizing attention in BERT
(SST-2) and GPT-2 (WikiText-2), plus a critical evaluation of whether attention
tracks model behaviour (ablation vs random, rollout, Integrated Gradients).
Graded on critical evaluation, the final report, and reliable code. The human
reviews **evidence, not diffs**.

## Package map (`src/attnlab/`)

| Module | Role |
|---|---|
| `config` | frozen experiment config, pinned model/dataset revisions, dev/test splits |
| `data` | sampling; refuses the test split outside `final_eval` |
| `models` | `load_track`: the only model loader (eager attention, eval mode) |
| `inference` | `forward_with_attention`: the only forward pass; attention as NumPy |
| `attention` | pure NumPy: aggregation, rollout |
| `ablation` | attention-guided and batched masked ablation |
| `viz` | plots from arrays only; returns Figures |
| `evaluate`, `baseline` | metrics, figures, gate against `evals/baseline.json` |
| `verify`, `pr_check`, `report` | evidence CLIs (below) |
| `final_eval` | the single held-out entry point |

`app/main.py` (Streamlit) and `notebooks/` only call `attnlab`.

## Before every PR

1. Commit, then `make verify` and `make eval`.
2. `make pr-check`: confirms the evidence is from this commit, shows the metric
   diff, says whether `low-risk` applies. Paste its output in the PR.
Skills: `verify-change`, `open-pr`, `new-experiment` (in `.claude/skills/`).

## Rules, and what enforces them

| Rule | Enforced by |
|---|---|
| Never touch the test split | `data` guard + check_rules R1 |
| Load models only via `load_track` | check_rules R2, import-linter |
| `viz` never loads models or data | import-linter |
| Attention/rollout rows sum to 1; ablation never masks special tokens | tests |
| Same seed gives same samples and predictions | golden test, `make eval` determinism |
| Never claim attention *is* an explanation; report evidence and limits | check_rules R5 (prose), `reviewer` agent |
| Never invent numbers: drafts use `{{metric}}` placeholders | check_rules R6, `make report` |
| No ad-hoc verification scripts (`python -c`, heredocs, scratch `.py`) | hook |
| Baseline, tolerances, golden fixture, `make baseline`: humans only | hook |
| `metric-change` label: humans only; `low-risk` only if `pr-check` allows | hook |
| No force push, no `gh pr merge` | hook |
| Merge: `lint`/`verify`/`eval` green; auto only if `low-risk` + clean reviewer verdict | branch protection, `merge_gate` (docs/merge-policy.md) |
| Agents on Actions: evidence, PR, label and verdict come from the workflow, not the agent | `agent.yml`, `agent_queue`, tests (docs/agents.md) |

If a metric moves on purpose, say so in the PR and ask the human for the
`metric-change` label and a new baseline.

## Writing about results

State what was measured, on which split and n, against which baseline
(random-token ablation), and the limits (one head, masking shifts the input
distribution, no confidence intervals yet). "Attention-guided masking flipped
more predictions than random masking" is evidence; "attention explains the
prediction" is a claim this project does not make.

## When the human corrects you

First ask: can this correction become a test, a lint rule (`check_rules.py`,
ruff, import-linter) or a hook check instead of a line here? Prefer that, add
a planted-violation test proving it fires, and only add prose when the rule
cannot be checked mechanically.
