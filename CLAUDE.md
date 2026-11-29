# Rules for agents working in this repo

The human reviews **evidence, not diffs**. Evidence comes only from the fixed
CLIs below; their output is what goes in a PR description.

## Verify with the fixed CLIs, never ad-hoc scripts

| Question | Command | Evidence |
|---|---|---|
| Does it lint, pass tests, and run? | `make verify` (`python -m attnlab.verify`) | `reports/verify.json` |
| Did any metric move? | `make eval` (`python -m attnlab.evaluate --split dev`) | `reports/eval.json`, `reports/figures/` |
| One step only | `make lint`, `make test` | |

- Do not write throwaway verification code (`python -c`, heredocs, scratch
  `.py` files). If something needs checking, add a test under `tests/` so it
  keeps being checked. The PreToolUse hook (`.claude/hooks/guard.py`) blocks
  inline and out-of-tree Python.
- `make fetch` is the only online step; everything else runs offline against
  the pinned revisions in `src/attnlab/config.py`.

## Humans only

- `evals/baseline.json`, `evals/tolerances.yaml` and
  `tests/fixtures/sst2_val_seed42.json`: never edit, move or regenerate them.
  `make baseline` is for humans. If `make eval` reports a metric change you
  intended, say so in the PR and ask for the `metric-change` label.
- No force pushes, no `gh pr merge`.

## Invariants (see README)

Test split only via `attnlab.final_eval`; models only via
`attnlab.models.load_track` (eager attention); `attnlab.viz` only plots arrays;
attention/rollout rows sum to 1; ablation never masks special tokens; same
seed gives the same samples and predictions.
