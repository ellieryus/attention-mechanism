"""Verification CLI: ``python -m attnlab.verify [lint|tests|app ...]``.

The fixed, reviewable answer to "does it work?". It runs, in order:

* ``lint``  - ruff, ruff format, pyright, import-linter, scripts/check_rules.py
* ``tests`` - pytest, except the app smoke tests
* ``app``   - Streamlit smoke run via ``streamlit.testing.v1.AppTest``
              (tests/test_app.py): the app loads, a model can be selected,
              and a custom sentence renders a heatmap without exceptions

and writes ``reports/verify.json``. Exit code 0 only if every step passed.
Agents run this; they never write ad-hoc verification scripts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from attnlab.gitstate import git_state

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(sys.executable).parent
PY_PATHS = ["src", "tests", "app", "scripts", "notebooks", ".claude/hooks"]

STEPS: dict[str, list[list[str]]] = {
    "lint": [
        [sys.executable, "-m", "ruff", "check", *PY_PATHS],
        [sys.executable, "-m", "ruff", "format", "--check", *PY_PATHS],
        [str(BIN / "pyright")],
        [str(BIN / "lint-imports")],
        [sys.executable, "scripts/check_rules.py"],
    ],
    "tests": [[sys.executable, "-m", "pytest", "-q", "-m", "not app"]],
    "app": [[sys.executable, "-m", "pytest", "-q", "-m", "app", "tests/test_app.py"]],
}
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


@dataclass(frozen=True)
class CommandResult:
    command: str
    returncode: int
    seconds: float
    output_tail: str


@dataclass(frozen=True)
class StepResult:
    name: str
    passed: bool
    seconds: float
    commands: list[CommandResult]


def run_step(name: str, commands: Sequence[Sequence[str]]) -> StepResult:
    results = []
    started = time.perf_counter()
    for command in commands:
        begin = time.perf_counter()
        completed = subprocess.run(
            list(command),
            cwd=ROOT,
            env={**os.environ, **OFFLINE},
            capture_output=True,
            text=True,
            check=False,
        )
        output = (completed.stdout + completed.stderr).strip().splitlines()
        results.append(
            CommandResult(
                command=" ".join(Path(command[0]).name if i == 0 else part
                                 for i, part in enumerate(command)),
                returncode=completed.returncode,
                seconds=round(time.perf_counter() - begin, 2),
                output_tail="\n".join(output[-15:]),
            )
        )  # fmt: skip
        if completed.returncode != 0:
            break  # later commands in a failed step add noise, not evidence
    passed = all(result.returncode == 0 for result in results)
    return StepResult(name, passed, round(time.perf_counter() - started, 2), results)


def render(results: Sequence[StepResult]) -> str:
    lines = []
    for step in results:
        lines.append(
            f"{'PASS' if step.passed else 'FAIL'}  {step.name:6s} {step.seconds:6.1f}s"
        )
        for command in step.commands:
            mark = "ok " if command.returncode == 0 else "ERR"
            last = command.output_tail.splitlines()[-1:] or [""]
            lines.append(f"      {mark} {command.command[:60]:60s} {last[0][:70]}")
            if command.returncode != 0:
                lines.extend(
                    "        | " + line for line in command.output_tail.splitlines()
                )
    verdict = "VERIFIED" if all(step.passed for step in results) else "NOT VERIFIED"
    lines.append(
        f"\n{verdict}: {sum(s.passed for s in results)}/{len(results)} steps passed"
    )
    return "\n".join(lines)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.verify")
    parser.add_argument("steps", nargs="*", choices=[*STEPS, []], default=[])
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "verify.json")
    args = parser.parse_args(argv)
    names = args.steps or list(STEPS)

    results = []
    for name in names:
        print(f"... {name}", flush=True)
        results.append(run_step(name, STEPS[name]))
    print(render(results))

    args.report.parent.mkdir(parents=True, exist_ok=True)
    evidence = {
        "git": git_state(ROOT).as_dict(),
        "steps": [asdict(step) for step in results],
    }
    args.report.write_text(json.dumps(evidence, indent=2) + "\n")
    return 0 if all(step.passed for step in results) else 1


if __name__ == "__main__":
    sys.exit(main())
