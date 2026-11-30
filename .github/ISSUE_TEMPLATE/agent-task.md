---
name: Agent task
about: One small, independently mergeable change an agent can do
labels: []
---

## Goal
<!-- One sentence: what changes for the project, and why. -->

## Scope
<!-- Files/modules expected to change. Out of scope: evals/, tests/fixtures/,
.github/, .claude/, the test split, `make baseline`. -->

## Acceptance criteria
- [ ] `make verify` ends with `VERIFIED: 3/3 steps passed`
- [ ] `make eval`: <exit 0, metrics unchanged | exit 1, only these metrics move: ...>
- [ ] <behaviour-level criteria, each checkable by a test or by `make eval` output>
- [ ] New code has tests; report text uses `{{placeholders}}`, no hand-written numbers

## Decisions already made
<!-- Research choices the agent must not make itself (layer/head, n, split,
baseline, metric definition). If something is undecided, leave
`agent-ready` off. -->
