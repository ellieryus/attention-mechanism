"""The CI workflow runs exactly the three checks, on the cached model setup.

These cannot run GitHub Actions; they pin the properties that, if they
drifted, would silently weaken CI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
REQUIRED_CHECKS = ["lint", "verify", "eval"]


def load(name: str) -> dict[str, Any]:
    workflow = yaml.safe_load((WORKFLOWS / name).read_text())
    workflow["on"] = workflow.pop(True, workflow.get("on"))  # YAML 1.1: on -> True
    return workflow


def steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return job["steps"]


def test_ci_is_the_only_workflow():
    assert sorted(p.name for p in WORKFLOWS.glob("*.yml")) == ["ci.yml"]


def test_ci_jobs_are_exactly_the_required_checks():
    ci = load("ci.yml")
    names = [job.get("name", key) for key, job in ci["jobs"].items()]
    assert names == REQUIRED_CHECKS
    runs = {
        job["name"]: [s.get("run") for s in steps(job)] for job in ci["jobs"].values()
    }
    assert runs == {
        "lint": [None, None, "make lint"],
        "verify": [None, None, "make verify", None],
        "eval": [None, None, "make eval", None],
    }  # fmt: skip


def test_ci_runs_on_every_pr_event_including_labels():
    ci = load("ci.yml")
    types = set(ci["on"]["pull_request"]["types"])
    assert {"opened", "synchronize", "reopened", "labeled", "unlabeled"} <= types
    assert ci["permissions"] == {"contents": "read"}


def test_model_steps_use_the_cached_setup():
    action = yaml.safe_load((ROOT / ".github/actions/setup/action.yml").read_text())
    cache = next(s for s in action["runs"]["steps"] if s.get("id") == "hf")
    assert cache["with"]["path"] == "~/.cache/huggingface"
    assert "config.py" in cache["with"]["key"]
    fetch = next(s for s in action["runs"]["steps"] if s.get("run") == "make fetch")
    assert "cache-hit != 'true'" in fetch["if"]
