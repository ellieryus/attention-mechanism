"""attnlab.pr_check on a throwaway git repo: freshness, metrics, low-risk rule."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from attnlab import pr_check

ROOT = Path(__file__).resolve().parents[1]
EVAL = {
    "track": "bert_sst2",
    "split": "dev",
    "n_examples": 436,
    "protocol": {"seed": 42},
    "metrics": {"accuracy": 0.9174, "ablation_flip_rate": 0.0573},
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def commit(repo: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """main has a baseline; HEAD is a feature branch changing README."""
    git(tmp_path, "init", "-q", "-b", "main")
    tolerances = (ROOT / "evals" / "tolerances.yaml").read_text()
    commit(
        tmp_path,
        {
            ".gitignore": "reports/\n",
            "README.md": "v1\n",
            "evals/tolerances.yaml": tolerances,
            "evals/baseline.json": json.dumps(EVAL),
            "src/attnlab/final_eval.py": "# held-out entry point\n",
        },
        "base",
    )
    git(tmp_path, "switch", "-q", "-c", "feature")
    commit(tmp_path, {"README.md": "v2\n"}, "docs")
    return tmp_path


def write_evidence(repo: Path, metrics: dict | None = None, passed: bool = True):
    head = git(repo, "rev-parse", "HEAD")
    reports = repo / "reports"
    reports.mkdir(exist_ok=True)
    state = {"head": head, "dirty": False}
    steps = [{"name": n, "passed": passed} for n in pr_check.REQUIRED_STEPS]
    (reports / "verify.json").write_text(json.dumps({"git": state, "steps": steps}))
    run = {**EVAL, "metrics": {**EVAL["metrics"], **(metrics or {})}}
    (reports / "eval.json").write_text(json.dumps(run))
    (reports / "eval.meta.json").write_text(json.dumps({"git": state}))


def check(repo: Path) -> dict:
    return pr_check.assess(repo, "main")


def test_docs_change_with_unchanged_metrics_is_low_risk(repo):
    write_evidence(repo)
    result = check(repo)
    assert result["evidence_complete"], result["problems"]
    assert result["changed_metrics"] == []
    assert result["low_risk_eligible"] is True
    assert result["changed_files"] == ["README.md"]


def test_moved_metric_is_not_low_risk(repo):
    write_evidence(repo, metrics={"accuracy": 0.93})
    result = check(repo)
    assert result["evidence_complete"]
    assert result["changed_metrics"] == ["accuracy"]
    assert result["low_risk_eligible"] is False


@pytest.mark.parametrize(
    "path",
    [
        "evals/tolerances.yaml",
        "evals/new.json",
        "src/attnlab/final_eval.py",
        ".github/workflows/ci.yml",
    ],
)
def test_touching_evals_or_final_eval_is_not_low_risk(repo, path):
    existing = repo / path
    before = existing.read_text() if existing.exists() else ""
    commit(repo, {path: before + "# edited\n"}, "risky")
    write_evidence(repo)
    result = check(repo)
    assert result["low_risk_eligible"] is False
    assert any(path in reason for reason in result["risk_reasons"])


def test_stale_evidence_is_incomplete(repo):
    write_evidence(repo)
    commit(repo, {"README.md": "v3\n"}, "later change")
    result = check(repo)
    assert not result["evidence_complete"]
    assert any("another commit" in problem for problem in result["problems"])
    assert result["low_risk_eligible"] is False


def test_uncommitted_changes_are_incomplete(repo):
    write_evidence(repo)
    (repo / "README.md").write_text("edited, not committed\n")
    assert any("uncommitted" in p for p in check(repo)["problems"])


def test_tracked_evidence_files_do_not_make_the_tree_dirty(repo):
    """If reports/ outputs are committed, re-running the CLIs rewrites them;
    that must not mark the evidence as stale."""
    write_evidence(repo)
    git(repo, "add", "-f", "reports/verify.json", "reports/eval.json")
    git(repo, "commit", "-q", "-m", "track evidence")
    write_evidence(repo)  # re-run at the new HEAD: tracked files now differ
    (repo / "reports" / "verify.json").write_text(
        (repo / "reports" / "verify.json").read_text() + "\n"
    )
    result = check(repo)
    assert result["evidence_complete"], result["problems"]


def test_failed_verify_is_incomplete(repo):
    write_evidence(repo, passed=False)
    assert any("verify failed" in p for p in check(repo)["problems"])


def test_missing_baseline_is_incomplete(repo):
    git(repo, "rm", "-q", "evals/baseline.json")
    git(repo, "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "drop")
    write_evidence(repo)
    result = check(repo)
    assert any("make baseline" in p for p in result["problems"])
    assert result["low_risk_eligible"] is False


def test_cli_writes_json_and_markdown(repo, capsys):
    write_evidence(repo)
    assert pr_check.main(["--root", str(repo), "--base", "main"]) == 0
    saved = json.loads((repo / "reports" / "pr-check.json").read_text())
    assert saved["low_risk_eligible"] is True
    assert "`low-risk` label eligible: yes" in capsys.readouterr().out
    shutil.rmtree(repo / "reports")
    assert pr_check.main(["--root", str(repo), "--base", "main"]) == 1
