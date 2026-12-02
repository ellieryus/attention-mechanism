"""Which commit produced a piece of evidence (verify.json, eval.json)."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Evidence written by the CLIs. Producing evidence must not make the tree
# "dirty", or running `make verify` would invalidate its own result.
GENERATED = (
    "reports/eval.json",
    "reports/eval.meta.json",
    "reports/verify.json",
    "reports/pr-check.json",
    "reports/agreement_layer_head.json",
    "reports/sweep.json",
    "reports/slices.csv",
    "reports/protocol_dev.json",
    "reports/figures/",
    "reports/rendered/",
)


def git(*args: str, root: Path = ROOT) -> str:
    output = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    # Only trailing newlines: `status --porcelain` lines start with a space.
    return output.rstrip("\n")


@dataclass(frozen=True)
class GitState:
    head: str
    dirty: bool  # uncommitted changes to tracked or untracked, non-ignored files

    def as_dict(self) -> dict[str, str | bool]:
        return asdict(self)


def uncommitted_paths(root: Path = ROOT) -> list[str]:
    """Changed or untracked paths, excluding generated evidence."""
    paths = []
    for line in git("status", "--porcelain", root=root).splitlines():
        path = line[3:].split(" -> ")[-1].strip('"')
        if not path.startswith(GENERATED):
            paths.append(path)
    return paths


def git_state(root: Path = ROOT) -> GitState:
    return GitState(
        head=git("rev-parse", "HEAD", root=root),
        dirty=bool(uncommitted_paths(root)),
    )
