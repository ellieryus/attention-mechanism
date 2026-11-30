# Merge policy for `main`

Every change reaches `main` through a pull request with three green checks.
A narrow class of PRs may merge on their own; everything else waits for the
repository owner. The rules below are enforced by GitHub settings and by
code (`src/attnlab/merge_gate.py`, tested in `tests/test_merge_gate.py`), not
by agents remembering them.

## Required checks

| Check | Job in `.github/workflows/ci.yml` | Fails when |
|---|---|---|
| `lint` | `make lint` | ruff, ruff format, pyright, import-linter or `check_rules.py` R1-R6 report anything |
| `verify` | `make verify` | lint, the pytest suite or the Streamlit smoke run fails |
| `eval` | `make eval` | a dev metric moves beyond `evals/tolerances.yaml`, unless the PR is labelled `metric-change`; or there is no baseline |

All three run on CPU (`ubuntu-latest`) for every PR event, including label
changes, and on pushes to `main`. The pinned HuggingFace models and dev data
are cached under `~/.cache/huggingface`, keyed on `config.py` and `fetch.py`,
so `make fetch` only runs when a pinned revision can have changed.

Branch protection (`docs/branch-protection.json`) requires all three, from
the GitHub Actions app only, on a branch that is up to date with `main`. It
also applies to admins, forbids force pushes and deletion of `main`, and
requires linear history (squash merges only).

## Auto-merge: all conditions, re-checked on every event

`.github/workflows/auto-merge.yml` enables squash auto-merge only when every
condition holds for the PR's current head commit:

1. Open, not a draft, from this repository (not a fork), into `main`.
2. Labelled `low-risk`, and not labelled `metric-change`.
3. No changed or renamed file under `merge_gate.HIGH_RISK_PATHS` (shared
   with `make pr-check`): `evals/`, `src/attnlab/final_eval.py`, and the
   enforcement itself: `.github/`, `.claude/`, `src/attnlab/merge_gate.py`,
   `agent_queue.py`, `pr_check.py`, `baseline.py` and the `Makefile`.
4. The latest `lint`, `verify` and `eval` runs on the head commit all
   concluded `success`.
5. The latest reviewer verdict comment for the head commit says `clean`, and
   was posted by someone with write access (owner, member or collaborator)
   or by `github-actions[bot]` (the agent workflow's separate reviewer run,
   see docs/agents.md).

It runs when the PR is opened, pushed to, labelled, unlabelled, marked ready
or draft, when a comment is added or edited, and when CI finishes. If any
condition stops holding (a new push, a removed label, a later `minors`
verdict) it disables auto-merge. The merge is pinned to the head commit it
checked (`--match-head-commit`).

The workflow runs from the default branch and never checks out PR code, so a
PR cannot change the gate that judges it, and a PR that edits the gate (or
the metric gate it relies on) is high-risk and always waits.

### The reviewer verdict comment

After the `reviewer` subagent reports on the pushed head commit, the agent
posts its verdict:

```sh
uv run python -m attnlab.merge_gate verdict clean > /tmp/verdict.md
# append the reviewer's report below the marker line, then:
gh pr comment <N> --body-file /tmp/verdict.md
```

The first line is a machine-readable marker,
`<!-- attnlab-reviewer verdict=clean sha=<40-hex head> -->`. Verdicts are
`clean` (no findings of any severity), `minors` or `not-ready`; only `clean`
qualifies, and only for the exact commit it names.

## Always waits for the owner

- Any PR without `low-risk` (the hook lets an agent apply it only when
  `make pr-check` reports eligibility at that commit).
- Any PR labelled `metric-change`: a metric moved on purpose. Only the owner
  applies this label and updates the baseline (`make baseline`).
- Any PR touching `evals/` (baseline, tolerances), `src/attnlab/final_eval.py`
  (the only test-split entry point), or the enforcement itself (`.github/`,
  `.claude/`, `merge_gate.py`, `pr_check.py`, `baseline.py`, `Makefile`).
- Any PR whose checks are red or whose reviewer verdict is missing, stale or
  not `clean`.

The owner merges these by hand (squash) after reading the evidence.

## Limits of this policy

- **The verdict comment is an audit trail, not proof the reviewer ran.**
  Agents act through the owner's GitHub account, so a comment posted by the
  agent carries the `OWNER` association. The conditions that are verified
  independently of any agent are the label eligibility, the file paths, the
  metric gate and the checks. Running the reviewer in CI under its own bot
  identity, and trusting only that author, would close this gap.
- **No approving review is required.** On a single-person repository the PR
  author cannot approve their own PR, so requiring one would block every
  merge, including auto-merge.
- **Merges by the workflow do not trigger CI on `main`** (GitHub does not
  start workflows from `GITHUB_TOKEN` events). The PR's checks already ran on
  the merge result with an up-to-date branch.
- **Up-to-date branches:** when `main` moves, an open PR must be updated,
  which creates a new head commit that needs a new verdict.
- **Plan requirements:** branch protection and auto-merge on a private
  repository need GitHub Pro, Team or Enterprise (Pro is free with the GitHub
  Student Developer Pack). On GitHub Free they work only on public
  repositories.

## Turning it on (owner, once)

See the commands in the PR that added this file, or:

```sh
REPO=ellieryus/attention-mechanism
gh label create low-risk --repo $REPO --color 0e8a16 \
  --description "Eligible per make pr-check; may auto-merge"
gh label create metric-change --repo $REPO --color d93f0b \
  --description "A metric moved on purpose; owner only"
gh repo edit $REPO --enable-auto-merge --enable-squash-merge \
  --enable-merge-commit=false --enable-rebase-merge=false \
  --delete-branch-on-merge
gh api -X PUT repos/$REPO/branches/main/protection \
  --input docs/branch-protection.json
```
