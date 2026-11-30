"""CI workflows, branch protection and the merge policy doc agree with the code.

These cannot run GitHub Actions; they pin the properties that, if they
drifted, would silently weaken the merge policy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from attnlab import merge_gate

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def load(name: str) -> dict[str, Any]:
    workflow = yaml.safe_load((WORKFLOWS / name).read_text())
    workflow["on"] = workflow.pop(True, workflow.get("on"))  # YAML 1.1: on -> True
    return workflow


def steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return job["steps"]


def test_ci_jobs_are_exactly_the_required_checks():
    ci = load("ci.yml")
    names = [job.get("name", key) for key, job in ci["jobs"].items()]
    assert names == list(merge_gate.REQUIRED_CHECKS)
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


def test_auto_merge_never_runs_pr_code():
    workflow = load("auto-merge.yml")
    assert "pull_request" not in workflow["on"]  # would run the PR's own copy
    assert set(workflow["on"]) == {
        "pull_request_target",
        "issue_comment",
        "workflow_run",
    }
    assert workflow["on"]["workflow_run"]["workflows"] == [load("ci.yml")["name"]]
    (job,) = workflow["jobs"].values()
    checkout = next(s for s in steps(job) if "checkout" in s.get("uses", ""))
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert checkout["with"]["persist-credentials"] is False
    commands = [s["run"] for s in steps(job) if "run" in s]
    assert commands == [
        'PYTHONPATH=src python -m attnlab.merge_gate check --pr "$PR_NUMBER" '
        '--sha "$HEAD_SHA"'
    ]
    assert all("${{" not in command for command in commands)  # no script injection


def test_branch_protection_requires_the_ci_checks():
    protection = json.loads((ROOT / "docs" / "branch-protection.json").read_text())
    checks = protection["required_status_checks"]["checks"]
    assert [c["context"] for c in checks] == list(merge_gate.REQUIRED_CHECKS)
    assert {c["app_id"] for c in checks} == {15368}  # GitHub Actions only
    assert protection["required_status_checks"]["strict"] is True
    assert protection["allow_force_pushes"] is False
    assert protection["enforce_admins"] is True


def test_policy_doc_names_every_check_and_high_risk_path():
    doc = (ROOT / "docs" / "merge-policy.md").read_text()
    for name in (
        *merge_gate.REQUIRED_CHECKS,
        merge_gate.LOW_RISK_LABEL,
        merge_gate.METRIC_CHANGE_LABEL,
    ):
        assert f"`{name}`" in doc, name
    for path in merge_gate.HIGH_RISK_PATHS:
        assert Path(path).name.rstrip("/") in doc, path


def test_ci_can_be_dispatched_for_agent_branches():
    assert "workflow_dispatch" in load("ci.yml")["on"]


def agent_steps() -> dict[str, dict[str, Any]]:
    work = load("agent.yml")["jobs"]["work"]
    return {s.get("name", s.get("uses", "")): s for s in work["steps"]}


def claude_steps() -> list[dict[str, Any]]:
    return [
        s for s in agent_steps().values()
        if s.get("uses", "").startswith("anthropics/claude-code-action@")
    ]  # fmt: skip


def test_agent_is_opt_in_owner_triggered_and_bounded():
    agent = load("agent.yml")
    assert set(agent["on"]) == {"issues", "schedule", "workflow_dispatch"}
    assert agent["on"]["issues"]["types"] == ["labeled"]
    assert agent["permissions"] == {}
    pick_if = agent["jobs"]["pick"]["if"]
    assert "vars.AGENTS_ENABLED == 'true'" in pick_if
    assert "github.event.sender.login == github.repository_owner" in pick_if
    work = agent["jobs"]["work"]
    assert work["strategy"]["max-parallel"] == 3
    assert work["concurrency"]["group"] == "agent-issue-${{ matrix.issue }}"
    assert "attnlab.agent_queue" in agent["jobs"]["pick"]["steps"][-1]["run"]


def test_agent_never_holds_workflow_credentials():
    steps = agent_steps()
    (checkout,) = [s for s in steps.values() if "actions/checkout" in s.get("uses", "")]
    assert checkout["with"]["persist-credentials"] is False
    implement, review = claude_steps()
    for step in (implement, review):
        assert "github_token" not in step["with"]  # Claude App token, not GITHUB_TOKEN
        assert step["env"]["CLAUDE_BRANCH"] == "agent/issue-${{ matrix.issue }}"
        assert step["with"]["anthropic_api_key"] == "${{ secrets.ANTHROPIC_API_KEY }}"
    assert "issue.json" in implement["with"]["prompt"]
    assert (
        "${{ github.event.issue" not in implement["with"]["prompt"]
    )  # no body inlined


def test_reviewer_run_is_read_only_and_structured():
    _, review = claude_steps()
    args = review["with"]["claude_args"]
    assert '--allowedTools "Read,Grep,Glob"' in args
    assert "Bash" in args.split("--disallowedTools", 1)[1]
    assert '"enum":["clean","minors","not-ready"]' in args
    assert ".claude/agents/reviewer.md" in review["with"]["prompt"]


def test_workflow_not_agent_produces_evidence_label_and_verdict():
    steps = agent_steps()
    evidence = steps["Evidence (make verify, make eval, make pr-check)"]["run"]
    assert "make verify" in evidence
    assert "make eval" in evidence
    assert "attnlab.pr_check" in evidence
    pr = steps["Open the PR"]["run"]
    assert 'if [ "$LOW_RISK" = true ]; then set -- "$@" --label low-risk' in pr
    assert "gh workflow run ci.yml" in pr
    post = steps["Post the verdict (as github-actions[bot])"]["run"]
    assert 'merge_gate verdict "$verdict" --sha "$SHA"' in post
    assert 'if [ "$remote" != "$SHA" ]; then verdict=not-ready; fi' in post
    gate = steps["Wait for CI, then run the merge gate"]["run"]
    assert 'PYTHONPATH="$RUNNER_TEMP/gate/src"' in gate  # gate code from main
    assert "gh pr merge" not in "\n".join(s.get("run", "") for s in steps.values())


def test_agent_run_scripts_take_values_only_through_env():
    for step in agent_steps().values():
        assert "${{" not in step.get("run", ""), step.get("name")
