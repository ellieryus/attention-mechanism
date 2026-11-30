"""Auto-merge gate: ``python -m attnlab.merge_gate``.

``check --pr N`` (run by ``.github/workflows/auto-merge.yml``, from the default
branch, never from PR code) enables squash auto-merge only when *all* hold:

1. the PR is open, not a draft, from this repository, into ``main``;
2. it has the ``low-risk`` label and not ``metric-change``;
3. no changed (or renamed-from) file is under ``HIGH_RISK_PATHS``;
4. the latest ``lint``, ``verify`` and ``eval`` check runs on the head commit
   all concluded ``success``;
5. the latest reviewer verdict comment for the head commit, from someone with
   write access, says ``clean``.

Otherwise it disables auto-merge if it was on (e.g. after a new push). A PR
that fails any condition waits for the human.

``verdict clean|minors|not-ready`` prints the comment body that records the
reviewer subagent's verdict for the current local commit.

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
from dataclasses import dataclass, field
from typing import Any

# Changes here wait for the human. Beyond the baseline and the held-out entry
# point, these files ARE the enforcement (CI, this gate, the metric gate, the
# eligibility check, the hook and the reviewer agent): a low-risk PR must not
# be able to weaken the rules that let the next PR merge.
HIGH_RISK_PATHS = (
    "evals/",
    "src/attnlab/final_eval.py",
    ".github/",
    ".claude/",
    "src/attnlab/merge_gate.py",
    "src/attnlab/agent_queue.py",
    "src/attnlab/pr_check.py",
    "src/attnlab/baseline.py",
    "Makefile",
)
REQUIRED_CHECKS = ("lint", "verify", "eval")
LOW_RISK_LABEL = "low-risk"
METRIC_CHANGE_LABEL = "metric-change"
BASE_BRANCH = "main"
VERDICTS = ("clean", "minors", "not-ready")
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
# .github/workflows/agent.yml posts the verdict of a separate, read-only
# reviewer run with GITHUB_TOKEN, i.e. as github-actions[bot]. The
# implementing agent pushes as claude[bot] and is not trusted to post one.
TRUSTED_BOTS = frozenset({"github-actions[bot]"})
VERDICT_RE = re.compile(
    r"<!--\s*attnlab-reviewer\s+verdict=(?P<verdict>[\w-]+)\s+"
    r"sha=(?P<sha>[0-9a-f]{40})\s*-->"
)

Json = Mapping[str, Any]


@dataclass(frozen=True)
class Decision:
    enable: bool
    reasons: list[str] = field(default_factory=list)  # why not, when not enabled


def high_risk_files(files: Sequence[Json]) -> list[str]:
    names = {f["filename"] for f in files}
    names |= {f["previous_filename"] for f in files if f.get("previous_filename")}
    return sorted(name for name in names if name.startswith(HIGH_RISK_PATHS))


def failing_checks(check_runs: Sequence[Json]) -> list[str]:
    """Required checks whose latest run is missing, pending or not a success."""
    latest: dict[str, Json] = {}
    for run in check_runs:
        name = run["name"]
        if name in REQUIRED_CHECKS and run["id"] > latest.get(name, {"id": -1})["id"]:
            latest[name] = run
    problems = []
    for name in REQUIRED_CHECKS:
        run = latest.get(name)
        if run is None:
            problems.append(f"{name}: not run")
        elif run["status"] != "completed":
            problems.append(f"{name}: {run['status']}")
        elif run["conclusion"] != "success":
            problems.append(f"{name}: {run['conclusion']}")
    return problems


def reviewer_verdict(comments: Sequence[Json], head_sha: str) -> str | None:
    """The latest trusted verdict recorded for ``head_sha``, if any."""
    verdict = None
    for comment in sorted(comments, key=lambda c: c["id"]):
        login = (comment.get("user") or {}).get("login")
        trusted_bot = (
            login in TRUSTED_BOTS and (comment.get("user") or {}).get("type") == "Bot"
        )
        if not trusted_bot and comment.get("author_association") not in (
            TRUSTED_ASSOCIATIONS
        ):
            continue
        for match in VERDICT_RE.finditer(comment.get("body") or ""):
            if match["sha"] == head_sha:
                verdict = match["verdict"]
    return verdict


def decide(
    pr: Json,
    files: Sequence[Json],
    check_runs: Sequence[Json],
    comments: Sequence[Json],
) -> Decision:
    reasons = []
    head_sha = pr["head"]["sha"]
    if pr["state"] != "open":
        reasons.append(f"PR is {pr['state']}")
    if pr.get("draft"):
        reasons.append("PR is a draft")
    if (pr["head"].get("repo") or {}).get("full_name") != pr["base"]["repo"][
        "full_name"
    ]:
        reasons.append("PR comes from a fork")
    if pr["base"]["ref"] != BASE_BRANCH:
        reasons.append(f"base is {pr['base']['ref']}, not {BASE_BRANCH}")

    labels = {label["name"] for label in pr.get("labels", [])}
    if LOW_RISK_LABEL not in labels:
        reasons.append(f"no `{LOW_RISK_LABEL}` label")
    if METRIC_CHANGE_LABEL in labels:
        reasons.append(f"`{METRIC_CHANGE_LABEL}`: metrics moved, a human merges")

    risky = high_risk_files(files)
    if risky:
        reasons.append(f"touches {', '.join(risky)}")

    reasons += [f"check {problem}" for problem in failing_checks(check_runs)]

    verdict = reviewer_verdict(comments, head_sha)
    if verdict is None:
        reasons.append(f"no reviewer verdict for {head_sha[:10]}")
    elif verdict != "clean":
        reasons.append(f"reviewer verdict for {head_sha[:10]} is `{verdict}`")
    return Decision(enable=not reasons, reasons=reasons)


def merge_command(repo: str, pr: Json, decision: Decision) -> list[str] | None:
    """The gh command that applies ``decision``, or None if nothing to do."""
    number = str(pr["number"])
    if decision.enable:
        if pr.get("auto_merge"):
            return None
        return [
            "gh", "pr", "merge", number, "--repo", repo, "--auto", "--squash",
            "--match-head-commit", pr["head"]["sha"],
        ]  # fmt: skip
    if pr.get("auto_merge"):
        return ["gh", "pr", "merge", number, "--repo", repo, "--disable-auto"]
    return None


def verdict_comment(verdict: str, head_sha: str) -> str:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    return (
        f"<!-- attnlab-reviewer verdict={verdict} sha={head_sha} -->\n"
        f"**Reviewer subagent verdict: `{verdict}`** at `{head_sha[:10]}`\n"
    )


def _gh_json(*args: str) -> list[Any]:
    """All pages: items for list endpoints, one object per page otherwise."""
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pages = json.loads(out)
    if pages and isinstance(pages[0], list):  # list endpoints: concatenate
        return [item for page in pages for item in page]
    return pages


def _check(repo: str, number: str, sha: str) -> int:
    if not number:
        prs = _gh_json(f"repos/{repo}/commits/{sha}/pulls")
        open_prs = [p for p in prs if p["state"] == "open"]
        if not open_prs:
            print(f"No open PR for {sha}; nothing to do.")
            return 0
        number = str(open_prs[0]["number"])
    pr = _gh_json(f"repos/{repo}/pulls/{number}")[0]
    files = _gh_json(f"repos/{repo}/pulls/{number}/files")
    head = pr["head"]["sha"]
    runs = [
        run
        for page in _gh_json(f"repos/{repo}/commits/{head}/check-runs")
        for run in page["check_runs"]
    ]
    comments = _gh_json(f"repos/{repo}/issues/{number}/comments")

    decision = decide(pr, files, runs, comments)
    lines = [f"### Auto-merge gate: PR #{number} at `{head[:10]}`", ""]
    if decision.enable:
        lines.append("All conditions hold: squash auto-merge enabled.")
    else:
        lines.append("Waits for the human:")
        lines += [f"- {reason}" for reason in decision.reasons]
    summary = "\n".join(lines)
    print(summary)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as handle:  # noqa: PTH123
            handle.write(summary + "\n")

    command = merge_command(repo, pr, decision)
    if command:
        print("$", " ".join(command))
        subprocess.run(command, check=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.merge_gate")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="enable/disable auto-merge for one PR")
    check.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    check.add_argument("--pr", default="", help="PR number")
    check.add_argument("--sha", default="", help="find the open PR by head commit")
    verdict = sub.add_parser("verdict", help="print a reviewer verdict comment")
    verdict.add_argument("verdict", choices=VERDICTS)
    verdict.add_argument("--sha", default="", help="reviewed commit (default HEAD)")
    args = parser.parse_args(argv)

    if args.command == "verdict":
        head = (
            args.sha
            or subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        print(verdict_comment(args.verdict, head), end="")
        return 0
    if not args.repo or not (args.pr or args.sha):
        parser.error("check needs --repo (or GITHUB_REPOSITORY) and --pr or --sha")
    return _check(args.repo, args.pr, args.sha)


if __name__ == "__main__":
    sys.exit(main())
