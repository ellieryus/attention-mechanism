"""Which ``agent-ready`` issues an agent may work on: ``python -m attnlab.agent_queue``.

Run by ``.github/workflows/agent.yml`` (from the default branch). Prints a
JSON list of issue numbers, oldest first, at most ``--limit``. An issue
qualifies only if:

* it is open, an issue (not a PR), and labelled ``agent-ready``;
* its author has write access (owner, member, collaborator): the issue body
  becomes the agent's instructions, so text from anyone else never does;
* it is not labelled ``agent-blocked`` (a previous run gave up; a human
  removes the label after fixing the issue);
* no open PR already exists from its branch ``agent/issue-<n>``;
* every issue it names on a ``Depends on #12, #15`` line is closed (merged
  work is on ``main``, so the agent builds on it, not around it).

Stdlib only: the workflow runs it without installing the project.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

READY_LABEL = "agent-ready"
BLOCKED_LABEL = "agent-blocked"
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
DEFAULT_LIMIT = 3

Json = Mapping[str, Any]
DEPENDS_RE = re.compile(r"^\s*depends on\b(?P<refs>.*)$", re.IGNORECASE | re.MULTILINE)


def branch_for(number: int) -> str:
    return f"agent/issue-{number}"


def dependencies(issue: Json) -> list[int]:
    """Issue numbers on ``Depends on ...`` lines of the body."""
    refs = [m["refs"] for m in DEPENDS_RE.finditer(issue.get("body") or "")]
    return sorted({int(n) for ref in refs for n in re.findall(r"#(\d+)", ref)})


def skip_reason(
    issue: Json, open_pr_branches: set[str], open_issues: frozenset[int] = frozenset()
) -> str | None:
    labels = {label["name"] for label in issue.get("labels", [])}
    if "pull_request" in issue:
        return "is a pull request"
    if issue["state"] != "open":
        return f"is {issue['state']}"
    if READY_LABEL not in labels:
        return f"no `{READY_LABEL}` label"
    if BLOCKED_LABEL in labels:
        return f"labelled `{BLOCKED_LABEL}`"
    if issue.get("author_association") not in TRUSTED_ASSOCIATIONS:
        return f"author is {issue.get('author_association')}, not a maintainer"
    if branch_for(issue["number"]) in open_pr_branches:
        return f"an open PR from {branch_for(issue['number'])} exists"
    waiting = [n for n in dependencies(issue) if n in open_issues]
    if waiting:
        return "waits for " + ", ".join(f"#{n}" for n in waiting)
    return None


def pick(
    issues: Sequence[Json],
    open_pr_branches: set[str],
    limit: int = DEFAULT_LIMIT,
    open_issues: frozenset[int] = frozenset(),
) -> list[int]:
    eligible = [
        i for i in issues if skip_reason(i, open_pr_branches, open_issues) is None
    ]
    return sorted(issue["number"] for issue in eligible)[:limit]


def _gh_list(path: str) -> list[Any]:
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [item for page in json.loads(out) for item in page]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.agent_queue")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--issue", type=int, help="consider only this issue")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args(argv)
    if not args.repo:
        parser.error("--repo (or GITHUB_REPOSITORY) is required")

    if args.issue:
        out = subprocess.run(
            ["gh", "api", f"repos/{args.repo}/issues/{args.issue}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        issues = [json.loads(out)]
    else:
        issues = _gh_list(
            f"repos/{args.repo}/issues?state=open&labels={READY_LABEL}&per_page=100"
        )
    pulls = _gh_list(f"repos/{args.repo}/pulls?state=open&per_page=100")
    branches = {pr["head"]["ref"] for pr in pulls}
    open_issues = frozenset(
        i["number"]
        for i in _gh_list(f"repos/{args.repo}/issues?state=open&per_page=100")
        if "pull_request" not in i
    )

    for issue in issues:
        if reason := skip_reason(issue, branches, open_issues):
            print(f"skip #{issue['number']}: {reason}", file=sys.stderr)
    print(json.dumps(pick(issues, branches, args.limit, open_issues)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
