# Agents on GitHub Actions

`.github/workflows/agent.yml` runs one Claude Code agent per `agent-ready`
issue. It is **off** until you set the repository variable `AGENTS_ENABLED`
to `true`.

## What it does

1. **Pick.** The workflow runs when you add the `agent-ready` label to an
   issue (only your own labelling counts), and every night at 07:17 UTC.
   The nightly run takes up to 3 issues (`AGENT_MAX_ISSUES`).
   `attnlab.agent_queue` picks only open issues that meet all of these:
   - labelled `agent-ready` and not `agent-blocked`;
   - written by someone with write access, because the issue body becomes the
     agent's instructions;
   - with no open PR from `agent/issue-<n>`;
   - whose `Depends on #12, #15` lines name only closed issues, so the agent
     builds on merged work instead of starting before it exists.
2. **Implement.** `anthropics/claude-code-action@v1` gets the issue from a
   file, not pasted into the prompt.
   - It follows `CLAUDE.md` and the `new-experiment` and `verify-change` skills.
   - It commits and pushes to `agent/issue-<n>` as `claude[bot]`.
   - The project hook (`.claude/hooks/guard.py`) applies here as it does
     locally.
   - It cannot open PRs, comment or label. It returns a JSON report with
     status, title, what changed and risks.
3. **Evidence.** The workflow itself runs `make verify`, `make eval` and
   `make pr-check` at the pushed commit. It then opens the PR (`Closes #n`)
   with the `pr-check` block. It adds `low-risk` only if `pr-check` says the
   PR is eligible.
4. **Review.** A second, separate Claude Code run acts as the `reviewer`
   (`.claude/agents/reviewer.md`).
   - It has read-only tools: Read, Grep and Glob.
   - It returns `clean`, `minors` or `not-ready`.
   - The workflow posts that verdict as `github-actions[bot]`, pinned to the
     reviewed SHA. If the branch moved while the review ran, the verdict
     becomes `not-ready`.
5. **Gate.** The workflow starts `ci.yml` on the branch, waits for it, and
   runs `attnlab.merge_gate` from `main`. `auto-merge.yml` re-runs the gate on
   later events. A PR merges by itself only under every condition in
   [merge-policy.md](merge-policy.md). Otherwise it waits for you.
6. **Blocked.** If the agent reports `blocked`, pushes nothing, or the job
   fails, the issue gets a comment and the `agent-blocked` label. Fix the
   issue text, then remove the label to retry.

## One-time setup

Run these as the repository owner. Branch protection and auto-merge from
merge-policy.md come first.

```sh
REPO=ellieryus/attention-mechanism

# 1. Claude GitHub App: lets the action push as claude[bot] (OIDC token).
#    Install it on this repository only:
open https://github.com/apps/claude          # or run /install-github-app in Claude Code

# 2. API key as an encrypted Actions secret. gh prompts for the value, so it
#    is not stored in your shell history.
gh secret set ANTHROPIC_API_KEY --repo $REPO

# 3. Labels used by the workflow
gh label create agent-ready --repo $REPO --color 1d76db \
  --description "Scoped for an agent; acceptance criteria tied to make verify/eval"
gh label create agent-blocked --repo $REPO --color b60205 \
  --description "Agent gave up; fix the issue, then remove this label to retry"

# 4. Let workflows open PRs with GITHUB_TOKEN
gh api -X PUT repos/$REPO/actions/permissions/workflow \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=true

# 5. Optional knobs (defaults: claude-opus-5-5, 3 issues per night)
gh variable set AGENT_MODEL --repo $REPO --body claude-opus-5-5
gh variable set AGENT_MAX_ISSUES --repo $REPO --body 3

# 6. Turn it on
gh variable set AGENTS_ENABLED --repo $REPO --body true
```

The key is never written to a file. Rotate it with `gh secret set` again, or
remove it with `gh secret delete ANTHROPIC_API_KEY --repo $REPO`.

## Pausing and stopping

| To | Run |
|---|---|
| Pause all new runs (labels and cron) | `gh variable set AGENTS_ENABLED --repo $REPO --body false` |
| Disable the workflow entirely | `gh workflow disable agent.yml --repo $REPO` (undo: `gh workflow enable`) |
| Stop runs in progress | `gh run list --repo $REPO --workflow agent.yml --status in_progress`, then `gh run cancel <id> --repo $REPO` |
| Skip one issue | remove `agent-ready`, or add `agent-blocked` |
| Stop one PR from merging | remove `low-risk`, or comment a `minors` verdict (merge-policy.md); the gate turns auto-merge off |
| Cut off API spending | `gh secret delete ANTHROPIC_API_KEY --repo $REPO` |

`AGENTS_ENABLED=false` is the normal pause. The `pick` job checks it before
anything runs.

## Writing an agent-ready issue

Use the "Agent task" issue template. One issue should be one PR. Give
acceptance criteria that `make verify` / `make eval` can check. Say whether
metrics are expected to move:
- if they move, the PR will wait for your `metric-change` label;
- if they don't, the PR can be `low-risk`.

Leave `agent-ready` off any issue that needs a research decision (what to
measure, which split, which baseline) until you have written the decision
into the issue.

## Limits

- **Not yet run on GitHub.** The structure is pinned by
  `tests/test_workflows.py`, but the action's behaviour in automation mode is
  taken from its documentation. That includes the push wrapper, branch
  handling via `CLAUDE_BRANCH`, and whether `.claude/skills` and
  `.claude/agents` are loaded. The first runs should be watched.
- **Verdict trust.** The gate trusts `github-actions[bot]` verdicts. Any
  workflow in this repository with `pull-requests: write` could post as that
  bot. A PR that changes a workflow touches `.github/` and always waits for
  you, but its workflow could run before you review it.
- **Cost.** Each issue is up to two agent runs (`--max-turns` 80 and 40), plus
  up to about 2 hours of runner time for evidence (the full eval includes
  Integrated Gradients) and the CI wait. Nightly runs
  cost money even when no PR merges.
- **Issue text is instructions.** Only maintainers' issues are picked. Text
  added later in comments is not given to the agent.
