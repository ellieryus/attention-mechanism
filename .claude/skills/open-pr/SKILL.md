---
name: open-pr
description: Open a small, reviewable pull request with a title, what changed, evidence and risks, and apply the low-risk label only when make pr-check allows it. Use when asked to open, create or prepare a PR.
---

# Open a PR

## Before writing anything

Run the `verify-change` skill. A PR without fresh `make pr-check` output is
not ready.

## Keep it small

One purpose per PR. If `git diff --stat main...HEAD` mixes unrelated work
(e.g. a refactor and a new metric), split it into separate branches. Notebook
output churn and generated files (`reports/`) never go in.

## Title

Imperative, under 70 characters, says what changes for the reader:
`Add Integrated Gradients vs attention Spearman metric`, not `updates`.

## Body

```markdown
## What changed
<2-5 bullets, behaviour not file lists>

## Evidence
<the `make pr-check` Markdown block, verbatim>
<figures that matter: file name + what it shows>

## Risks
<what could be wrong, what is not covered, metrics that moved and why>
```

Write findings as evidence with limits; never state that attention *is* an
explanation (check_rules R5 lints Markdown in the repo, the reviewer agent
reads the PR text).

## Labels

- `low-risk` only if `make pr-check` printed `low-risk label eligible: yes`
  for the current commit: no metric moved, nothing under `evals/`,
  `src/attnlab/final_eval.py` or the enforcement code
  (`merge_gate.HIGH_RISK_PATHS`) changed. The hook verifies this against
  `reports/pr-check.json` and blocks the label otherwise.
- Never apply `metric-change`: the human decides that (hook-enforced).

## Reviewer verdict (needed for auto-merge)

After pushing, run the `reviewer` subagent on the pushed head commit (give it
the SHA and `git diff main...HEAD`). Post its verdict unedited:

1. `uv run python -m attnlab.merge_gate verdict <clean|minors|not-ready>`
   prints the marker line for the current commit; use the verdict the
   reviewer gave, never a better one.
2. Append the reviewer's full report below it and post with
   `gh pr comment <N> --body-file <file>`.

A new push makes the verdict stale; review and post again. Only `low-risk`
PRs with a `clean` verdict and green `lint`/`verify`/`eval` auto-merge;
everything else waits for the human (docs/merge-policy.md).

## Creating it

- With the GitHub CLI: `gh pr create --title "..." --body-file <file>`
  (add `--label low-risk` only when eligible). Never `gh pr merge`.
- Without `gh` or push access: commit, then give the human the branch name,
  the compare URL, the title and the body to paste.
