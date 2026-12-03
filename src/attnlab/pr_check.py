"""Pre-PR evidence check: ``python -m attnlab.pr_check`` (``make pr-check``).

Answers, from files rather than from an agent's say-so:

1. Is the evidence complete and fresh?  ``reports/verify.json`` ran all steps,
   all passed, at the current commit with a clean tree; ``reports/eval.json``
   was produced at the same commit.
2. Did any metric move?  ``reports/eval.json`` vs ``evals/baseline.json``
   with ``evals/tolerances.yaml``.
3. Is the PR eligible for the ``low-risk`` label?  Only if no metric moved and
   no file under ``HIGH_RISK_PATHS`` changed (``evals/``,
   ``final_eval.py`` and the enforcement code itself).

Writes ``reports/pr-check.json`` (the Claude Code hook reads it before allowing
the ``low-risk`` label) and prints a Markdown block for the PR description.
Exit 0 when the evidence is complete and fresh, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from attnlab.baseline import (
    ProtocolMismatchError,
    compare,
    format_table,
    load_json,
    load_tolerances,
)
from attnlab.gitstate import ROOT, git, git_state

# Changes here wait for the human: the baseline, the held-out entry point and
# the files that enforce the rules (CI, this check, the metric gate, the hook
# and the reviewer agent), so a low-risk PR cannot weaken them.
HIGH_RISK_PATHS = (
    "evals/",
    "src/attnlab/final_eval.py",
    ".github/",
    ".claude/",
    "src/attnlab/pr_check.py",
    "src/attnlab/baseline.py",
    "Makefile",
)
REQUIRED_STEPS = ("lint", "tests", "app")


def default_base(root: Path) -> str:
    try:
        git("rev-parse", "--verify", "origin/main", root=root)
    except subprocess.CalledProcessError:
        return "main"
    return "origin/main"


def changed_files(base: str, root: Path) -> list[str]:
    """Committed and uncommitted changes since the branch left ``base``."""
    merge_base = git("merge-base", base, "HEAD", root=root)
    committed = git("diff", "--name-only", merge_base, root=root).splitlines()
    untracked = git(
        "ls-files", "--others", "--exclude-standard", root=root
    ).splitlines()
    return sorted({*committed, *untracked} - {""})


def assess(root: Path, base: str) -> dict[str, Any]:
    reports, problems, risk_reasons = root / "reports", [], []
    state = git_state(root)
    if state.dirty:
        problems.append("uncommitted changes: commit, then re-run verify and eval")

    verify_path = reports / "verify.json"
    if not verify_path.exists():
        problems.append("no reports/verify.json: run `make verify`")
    else:
        evidence = load_json(verify_path)
        steps = {step["name"]: step["passed"] for step in evidence.get("steps", [])}
        if evidence.get("git", {}).get("head") != state.head:
            problems.append("verify.json is from another commit: run `make verify`")
        elif evidence["git"].get("dirty"):
            problems.append("verify ran on uncommitted changes: re-run it")
        missing = [name for name in REQUIRED_STEPS if name not in steps]
        failed = [name for name, passed in steps.items() if not passed]
        if missing:
            problems.append(f"verify did not run: {', '.join(missing)}")
        if failed:
            problems.append(f"verify failed: {', '.join(failed)}")

    table, changed_metrics = "", None
    eval_path, meta_path = reports / "eval.json", reports / "eval.meta.json"
    baseline_path = root / "evals" / "baseline.json"
    if not eval_path.exists() or not meta_path.exists():
        problems.append("no reports/eval.json: run `make eval`")
    elif load_json(meta_path).get("git", {}).get("head") != state.head:
        problems.append("eval.json is from another commit: run `make eval`")
    elif not baseline_path.exists():
        problems.append("no evals/baseline.json: a human runs `make baseline`")
    else:
        try:
            diffs = compare(
                load_json(eval_path),
                load_json(baseline_path),
                load_tolerances(root / "evals" / "tolerances.yaml"),
            )
        except ProtocolMismatchError as error:
            problems.append(f"eval protocol differs from the baseline: {error}")
        else:
            table = format_table(diffs)
            changed_metrics = [diff.name for diff in diffs if diff.changed]

    files = changed_files(base, root)
    high_risk = [f for f in files if f.startswith(HIGH_RISK_PATHS)]
    if high_risk:
        risk_reasons.append(f"touches {', '.join(high_risk)}")
    if changed_metrics:
        risk_reasons.append(f"metrics moved: {', '.join(changed_metrics)}")
    if changed_metrics is None:
        risk_reasons.append("metric comparison unavailable")

    return {
        "git": state.as_dict(),
        "base": base,
        "changed_files": files,
        "evidence_complete": not problems,
        "problems": problems,
        "changed_metrics": changed_metrics,
        "low_risk_eligible": not problems and not risk_reasons,
        "risk_reasons": risk_reasons,
        "metrics_table": table,
    }


def markdown(result: dict[str, Any]) -> str:
    lines = ["### Evidence (`make pr-check`)", ""]
    lines.append(f"- Commit: `{result['git']['head'][:10]}`, base `{result['base']}`")
    lines.append(f"- Files changed: {len(result['changed_files'])}")
    status = "complete" if result["evidence_complete"] else "INCOMPLETE"
    lines.append(f"- Evidence: {status}")
    lines += [f"  - {problem}" for problem in result["problems"]]
    eligible = "yes" if result["low_risk_eligible"] else "no"
    lines.append(f"- `low-risk` label eligible: {eligible}")
    lines += [f"  - {reason}" for reason in result["risk_reasons"]]
    if result["metrics_table"]:
        lines += ["", "```", result["metrics_table"], "```"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.pr_check")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", default=None)
    args = parser.parse_args(argv)

    result = assess(args.root, args.base or default_base(args.root))
    out = args.root / "reports" / "pr-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(markdown(result))
    return 0 if result["evidence_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
