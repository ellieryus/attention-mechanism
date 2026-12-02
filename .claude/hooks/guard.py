#!/usr/bin/env python3
"""Claude Code PreToolUse hook: block actions only a human should take.

Claude Code sends the pending tool call as JSON on stdin. Exiting with code 2
blocks the call and shows stderr to the agent as the reason. Blocked:

* force pushes: ``git push --force``, ``-f``, ``--force-with-lease``,
  ``--force-if-includes``, combined short flags such as ``-uf``, and
  ``+refspec`` pushes;
* merging a pull request directly: ``gh pr merge`` and ``gh api .../merge``;
* PR labels that only a human or the evidence may grant: ``metric-change``
  always; ``low-risk`` unless reports/pr-check.json, written at the current
  commit by ``make pr-check``, says the PR is eligible;
* any change to the protected baselines and tolerances, whether through the
  Edit, Write, MultiEdit or NotebookEdit tools, a shell command that writes to
  them, or ``make baseline`` (humans accept new baselines, agents do not);
* reading the held-out test split: ``make final-eval`` or
  ``python -m attnlab.final_eval`` (run once, by a human, after the protocol
  is frozen);
* ad-hoc verification code: ``python -c``, Python fed from stdin or a
  heredoc, running a ``.py`` file outside the project's code directories, and
  writing new ``.py`` files outside them. Agents verify with the fixed CLIs
  (``make verify``, ``make eval``) or by adding a test under ``tests/``.

Limitation: a program that writes a baseline without naming it on the command
line (for example a script with a hard-coded output path) is not detected.
Standard library only, so it runs with any ``python3``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

PROTECTED = (
    "evals/baseline.json",
    "evals/tolerances.yaml",
    "tests/fixtures/sst2_val_seed42.json",
)
# Where Python code may live and be run from (everything else is ad hoc).
CODE_LOCATIONS = (
    "src/",
    "tests/",
    "app/",
    "scripts/check_rules.py",
    ".claude/hooks/guard.py",
)
PYTHON = re.compile(r"python(\d+(\.\d+)?)?")
UV_RUN_OPTIONS_WITH_VALUE = {"--with", "--python", "-p", "--extra", "--group"}
INTERPRETER_OPTIONS_WITH_VALUE = {"-W", "-X"}
ADHOC_MESSAGE = (
    "Ad-hoc Python is blocked. Verify with the fixed CLIs (`make verify`, "
    "`make eval`, `make test`), or add a test under tests/. See CLAUDE.md."
)
FILE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
SHELLS = {"sh", "bash", "zsh"}
WRAPPERS = {"sudo", "command", "env", "time", "nohup", "exec"}
READ_ONLY = {"cat", "less", "more", "head", "tail", "wc", "grep", "rg", "diff",
             "jq", "ls", "stat", "file", "md5", "shasum", "sha256sum", "python3",
             "python"}  # fmt: skip
READ_ONLY_GIT = {"diff", "log", "show", "status", "blame", "ls-files"}
FORCE_FLAGS = ("--force", "--force-with-lease", "--force-if-includes")
SEPARATORS = re.compile(r"&&|\|\||[;|\n&]")


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple commands, each as a token list."""
    segments = []
    for part in SEPARATORS.split(command):
        try:
            tokens = shlex.split(part, posix=True)
        except ValueError:  # unbalanced quotes: fall back to whitespace
            tokens = part.split()
        while tokens and (tokens[0] in WRAPPERS or re.fullmatch(r"\w+=\S*", tokens[0])):
            tokens = tokens[1:]
        if tokens:
            segments.append(tokens)
    return segments


def _is_force_push(tokens: list[str]) -> bool:
    if tokens[0] != "git" or "push" not in tokens:
        return False
    for token in tokens[tokens.index("push") + 1 :]:
        if token.startswith(FORCE_FLAGS):
            return True
        if re.fullmatch(r"-[a-zA-Z]*f[a-zA-Z]*", token):
            return True
        if token.startswith("+"):
            return True
    return False


def _is_pr_merge(tokens: list[str]) -> bool:
    if tokens[0] != "gh":
        return False
    if tokens[1:3] == ["pr", "merge"]:
        return True
    return (
        len(tokens) > 1
        and tokens[1] == "api"
        and any(re.search(r"/pulls/\d+/merge\b", token) for token in tokens)
    )


def _protected_in(text: str) -> str | None:
    for path in PROTECTED:
        if path in text or path.replace("/", os.sep) in text:
            return path
    return None


def _writes_protected(tokens: list[str], raw: str) -> str | None:
    path = _protected_in(raw)
    if path is None:
        return None
    if re.search(r">>?\s*\S*" + re.escape(path), raw) or "tee" in tokens:
        return path
    program = Path(tokens[0]).name
    if program == "git" and len(tokens) > 1 and tokens[1] in READ_ONLY_GIT:
        return None
    if program in READ_ONLY and not ({"-i", "--in-place"} & set(tokens)):
        if program.startswith("python") and "-c" in tokens:
            return path  # inline code could write anything
        return None
    return path


def _relative(path: str, project_dir: Path) -> str | None:
    """Project-relative POSIX path, or None if outside the project."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    try:
        return Path(os.path.normpath(candidate)).relative_to(project_dir).as_posix()
    except ValueError:
        return None


def _is_code_location(path: str, project_dir: Path) -> bool:
    relative = _relative(path, project_dir)
    return relative is not None and relative.startswith(CODE_LOCATIONS)


def _is_adhoc_python(tokens: list[str], project_dir: Path) -> bool:
    if tokens[:2] == ["uv", "run"]:
        tokens = tokens[2:]
        while tokens and tokens[0].startswith("-"):
            skip = 2 if tokens[0] in UV_RUN_OPTIONS_WITH_VALUE else 1
            tokens = tokens[skip:]
    if not tokens or not PYTHON.fullmatch(Path(tokens[0]).name):
        return False
    args = tokens[1:]
    while args and args[0].startswith("-"):
        if args[0] in ("-V", "--version", "-h", "--help"):
            return False  # prints information, runs no code
        if args[0] == "-m":
            return False  # running a module (attnlab.verify, pytest, ...) is fine
        if args[0] in ("-c", "-"):
            return True
        args = args[2:] if args[0] in INTERPRETER_OPTIONS_WITH_VALUE else args[1:]
    if not args:
        return True  # interactive, or code piped / heredoc'd on stdin
    return not _is_code_location(args[0], project_dir)


def _labels(tokens: list[str]) -> set[str]:
    """Labels a ``gh`` command would add (``--label``/``-l``/``--add-label``)."""
    labels: set[str] = set()
    for i, token in enumerate(tokens):
        name, _, inline = token.partition("=")
        if name in ("--label", "-l", "--add-label"):
            value = inline or (tokens[i + 1] if i + 1 < len(tokens) else "")
            labels.update(part.strip() for part in value.split(","))
    return labels


def _label_block_reason(tokens: list[str], project_dir: Path) -> str | None:
    if tokens[0] != "gh":
        return None
    labels = _labels(tokens)
    if "metric-change" in labels:
        return (
            "Only a human applies `metric-change`: it accepts moved metrics. "
            "Report the eval diff in the PR and ask for the label."
        )
    if "low-risk" not in labels:
        return None
    check = project_dir / "reports" / "pr-check.json"
    try:
        result = json.loads(check.read_text())
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return "`low-risk` needs reports/pr-check.json: run `make pr-check` first."
    if result.get("git", {}).get("head") != head:
        return "reports/pr-check.json is from another commit: run `make pr-check`."
    if not result.get("low_risk_eligible"):
        reasons = "; ".join(result.get("risk_reasons") or result.get("problems") or [])
        return f"Not eligible for `low-risk` ({reasons}). Leave it unlabelled."
    return None


def _is_make_baseline(tokens: list[str]) -> bool:
    return Path(tokens[0]).name in ("make", "gmake") and "baseline" in tokens[1:]


def _is_final_eval(tokens: list[str]) -> bool:
    if Path(tokens[0]).name in ("make", "gmake") and "final-eval" in tokens[1:]:
        return True
    return "attnlab.final_eval" in tokens


def check_bash(command: str, project_dir: Path, depth: int = 0) -> str | None:
    for part in SEPARATORS.split(command):
        for tokens in _segments(part):
            if Path(tokens[0]).name in SHELLS and "-c" in tokens and depth < 3:
                inner = tokens[tokens.index("-c") + 1 :]
                reason = check_bash(" ".join(inner), project_dir, depth + 1)
                if reason:
                    return reason
            if _is_adhoc_python(tokens, project_dir):
                return ADHOC_MESSAGE
            label_reason = _label_block_reason(tokens, project_dir)
            if label_reason:
                return label_reason
            if _is_make_baseline(tokens):
                return (
                    "`make baseline` accepts new metrics as the baseline: only a "
                    "human runs it. Report the eval diff and ask for review."
                )
            if _is_final_eval(tokens):
                return (
                    "The final evaluation reads the held-out test split: only a "
                    "human runs it, once, after docs/protocol.md is FROZEN."
                )
            if _is_force_push(tokens):
                return (
                    "Force-pushing is blocked: it rewrites shared history. "
                    "Push normally, or ask the human to force-push."
                )
            if _is_pr_merge(tokens):
                return (
                    "Merging a pull request directly is blocked. Leave the "
                    "merge to a human reviewer."
                )
            path = _writes_protected(tokens, part)
            if path:
                return (
                    f"{path} is a protected baseline: only a human changes it. "
                    "Reading it is fine; writing, moving or deleting it is not."
                )
    return None


def check_file_tool(tool_input: dict, project_dir: Path) -> str | None:
    target = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not target:
        return None
    resolved = Path(target)
    if not resolved.is_absolute():
        resolved = project_dir / resolved
    resolved = Path(os.path.normpath(resolved))
    for path in PROTECTED:
        if resolved == Path(os.path.normpath(project_dir / path)):
            return f"{path} is a protected baseline: only a human changes it."
    if resolved.suffix == ".py" and not _is_code_location(str(resolved), project_dir):
        return ADHOC_MESSAGE
    return None


def decide(event: dict, project_dir: Path) -> str | None:
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}
    if tool == "Bash":
        return check_bash(str(tool_input.get("command", "")), project_dir)
    if tool in FILE_TOOLS:
        return check_file_tool(tool_input, project_dir)
    return None


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0  # not a tool event we understand: do not block
    project_dir = Path(
        os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or Path.cwd()
    )
    reason = decide(event, project_dir)
    if reason:
        print(f"Blocked by .claude/hooks/guard.py: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
