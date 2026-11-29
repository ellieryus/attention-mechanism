---
name: verify-change
description: Produce the evidence for a change before it is reviewed - run make verify, make eval and make pr-check at the current commit and collect the eval diff and figures for the PR. Use after any code change and before opening or updating a pull request.
---

# Verify a change

The human reviews evidence, not diffs. Evidence comes only from these
commands; never write a script to check something (the hook blocks
`python -c`, heredocs and out-of-tree `.py` files). If a check is missing,
add a test.

## Steps

1. **Commit first.** Evidence is tied to a commit; anything run on
   uncommitted changes is reported as stale by `make pr-check`.
2. `make verify` - lint, tests, Streamlit smoke run. Must end in
   `VERIFIED: 3/3 steps passed`. If not, fix the cause; do not skip or
   weaken a check.
3. `make eval` - writes `reports/eval.json` and `reports/figures/`, then
   compares with `evals/baseline.json`.
   - exit 0: metrics within tolerance.
   - exit 1: a metric moved. Do not adjust tolerances or the baseline (the
     hook blocks it). Decide: bug (fix it) or intended (explain in the PR,
     ask the human for `metric-change`).
   - exit 2: no baseline or different protocol. Report it; the human runs
     `make baseline`.
4. `make pr-check` - confirms both reports are from this commit, prints the
   metric table and whether `low-risk` applies. Its Markdown output goes into
   the PR verbatim.

## Attaching to the PR

- Paste the `make pr-check` block (includes the metric diff table).
- Name the figures that matter and what they show, from
  `reports/figures/` (CI also uploads `reports/` as the `reports` artifact).
  Describe a figure only by what is visible in it and the metrics it plots.
- Quote numbers exactly as `eval.json` has them; never round silently or
  compute new numbers by hand.
- State limits next to results (n, split, single head, random baseline).
