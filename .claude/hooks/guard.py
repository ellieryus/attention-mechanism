#!/usr/bin/env python3
"""Claude Code PreToolUse hook: block actions only a human should take.

Claude Code sends the pending tool call as JSON on stdin. Exiting with code 2
blocks the call and shows stderr to the agent as the reason. Blocked:

* force pushes: ``git push --force``, ``-f``, ``--force-with-lease``,
  ``--force-if-includes``, combined short flags such as ``-uf``, and
  ``+refspec`` pushes;
* merging a pull request directly: ``gh pr merge`` and ``gh api .../merge``;
* any change to the protected baselines, whether through the Edit, Write,
  MultiEdit or NotebookEdit tools or a shell command that writes to them.

Limitation: a program that writes a baseline without naming it on the command
line (for example a script with a hard-coded output path) is not detected.
Standard library only, so it runs with any ``python3``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

PROTECTED = ("evals/baseline.json", "tests/fixtures/sst2_val_seed42.json")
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


def check_bash(command: str, depth: int = 0) -> str | None:
    for part in SEPARATORS.split(command):
        for tokens in _segments(part):
            if Path(tokens[0]).name in SHELLS and "-c" in tokens and depth < 3:
                inner = tokens[tokens.index("-c") + 1 :]
                reason = check_bash(" ".join(inner), depth + 1)
                if reason:
                    return reason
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
    return None


def decide(event: dict, project_dir: Path) -> str | None:
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}
    if tool == "Bash":
        return check_bash(str(tool_input.get("command", "")))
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
