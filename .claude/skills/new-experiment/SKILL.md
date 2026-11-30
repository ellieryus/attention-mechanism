---
name: new-experiment
description: Add a new attention experiment or metric to attnlab (e.g. Integrated Gradients vs attention, a head sweep, a new ablation). Use when asked to add, implement or try an experiment, measure, or comparison. Produces a library function, its tests, an evaluate.py metric, and a notebook cell that only calls it.
---

# Add an experiment

An experiment is four pieces, always in this order. Skipping one leaves the
result unreproducible or unreviewable.

## 1. A function in `src/attnlab/`

- Put it in the module it belongs to (`attention.py` for pure attention math,
  `ablation.py` for masking, a new module such as `attribution.py` for IG).
- Inputs are arrays, or `model`/`tokenizer` passed in. Never load a model
  (`load_track` only), never read data (`data.py` only), never touch the test
  split. Get attention through `inference.forward_with_attention`.
- Compare like with like: drop special tokens from *every* vector before
  correlating, use the same token positions, the same target class (the
  predicted class unless the protocol says otherwise).
- Seeded randomness only: `np.random.default_rng([seed, example_idx])`.

## 2. Tests in `tests/`

- Unit tests on the tiny models in `tests/conftest.py` (no download).
- One test per invariant the function must keep (rows sum to 1, no special
  tokens, shapes aligned, same seed -> same output), plus an edge case
  (empty input, single content token).
- If the method has a known property, test it (for IG: completeness, the
  attributions sum to f(x) - f(baseline) within tolerance).

## 3. A metric in `src/attnlab/evaluate.py`

- Compute per example in `score_example`, aggregate in `aggregate`, and add
  the name to `METRIC_NAMES` (move it out of `NOT_IMPLEMENTED` if it was
  there). Add a figure in `save_figures` via a `viz` function.
- Report a comparison point, not a lone number (e.g. random-token baseline).
- `evals/tolerances.yaml` is human-only and
  `test_committed_tolerances_cover_every_reported_metric` will fail until the
  human adds the new metric. Say so in the PR and propose a tolerance.
- The baseline will report the metric as changed (null -> value). That is
  expected: ask the human for the `metric-change` label and a new baseline.

## 4. A notebook cell that only calls it

- Use NotebookEdit on `notebooks/exploration.ipynb`: a Markdown cell (what is
  measured, why, limits) and a code cell that imports from `attnlab` and
  calls the function. No `def` duplicating `attnlab` (check_rules R3).
- No claims that attention *is* an explanation (check_rules R5).

## Done when

`make verify` passes, `make eval` shows only the expected new metric, and the
`verify-change` skill has produced the evidence for the PR.
