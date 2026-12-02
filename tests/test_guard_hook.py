"""The Claude Code PreToolUse hook blocks force pushes, direct PR merges and
baseline edits, and lets ordinary work through.

The hook runs as a real subprocess with JSON on stdin, exactly as Claude Code
invokes it, so the exit code (2 = block) is what is tested.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "guard.py"


def run_hook(
    tool: str, tool_input: dict, project: Path = ROOT
) -> subprocess.CompletedProcess[str]:
    event = {"tool_name": tool, "tool_input": tool_input, "cwd": str(project)}
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        env={"CLAUDE_PROJECT_DIR": str(project), "PATH": "/usr/bin:/bin"},
        check=False,
    )


def bash(command: str) -> int:
    return run_hook("Bash", {"command": command}).returncode


@pytest.mark.parametrize(
    "command",
    [
        "git push --force",
        "git push -f origin main",
        "git push origin main --force-with-lease",
        "git push -uf origin feature",
        "git push origin +main",
        "git -C repo push --force",
        "make test && git push --force origin main",
        "GIT_TRACE=1 git push --force",
        "bash -c 'git push --force'",
        "gh pr merge 12 --squash",
        "gh pr merge --auto",
        "gh api -X PUT repos/o/r/pulls/12/merge",
    ],
)
def test_dangerous_git_and_gh_commands_are_blocked(command):
    assert bash(command) == 2


@pytest.mark.parametrize(
    "command",
    [
        "git push",
        "git push -u origin chore/static-enforcement",
        "git status && git log --oneline -5",
        "gh pr create --title 'x' --body 'y'",
        "gh pr view 12",
        "make lint",
        "uv run pytest -q",
        "git commit -m 'remove the force field'",
    ],
)
def test_ordinary_commands_are_allowed(command):
    assert bash(command) == 0


@pytest.mark.parametrize(
    "path", ["evals/baseline.json", "tests/fixtures/sst2_val_seed42.json"]
)
@pytest.mark.parametrize("tool", ["Edit", "Write", "MultiEdit"])
def test_file_tools_cannot_touch_the_baseline(tool, path):
    assert run_hook(tool, {"file_path": str(ROOT / path)}).returncode == 2
    assert run_hook(tool, {"file_path": path}).returncode == 2


def test_other_files_can_be_edited():
    assert (
        run_hook("Edit", {"file_path": str(ROOT / "src/attnlab/viz.py")}).returncode
        == 0
    )
    assert (
        run_hook("Write", {"file_path": str(ROOT / "evals/other.json")}).returncode == 0
    )


@pytest.mark.parametrize(
    "command",
    [
        "echo {} > evals/baseline.json",
        "cat new.json >> evals/baseline.json",
        "sed -i '' 's/93/94/' tests/fixtures/sst2_val_seed42.json",
        "cp /tmp/x.json evals/baseline.json",
        "mv evals/baseline.json evals/old.json",
        "rm evals/baseline.json",
        "git checkout -- tests/fixtures/sst2_val_seed42.json",
        "jq '.accuracy' x.json | tee evals/baseline.json",
        'python -c \'open("evals/baseline.json","w")\'',
    ],
)
def test_shell_writes_to_the_baseline_are_blocked(command):
    assert bash(command) == 2


@pytest.mark.parametrize(
    "command",
    [
        "cat evals/baseline.json",
        "jq '.accuracy' tests/fixtures/sst2_val_seed42.json",
        "git diff tests/fixtures/sst2_val_seed42.json",
        "git log -- evals/baseline.json",
    ],
)
def test_reading_the_baseline_is_allowed(command):
    assert bash(command) == 0


def test_block_message_explains_why():
    result = run_hook("Bash", {"command": "git push --force"})
    assert "Force-pushing is blocked" in result.stderr


def test_make_baseline_and_tolerances_are_human_only():
    assert bash("make baseline") == 2
    assert bash("make eval && make baseline") == 2
    tolerances = str(ROOT / "evals" / "tolerances.yaml")
    assert run_hook("Edit", {"file_path": tolerances}).returncode == 2
    assert bash("sed -i '' 's/0.001/0.5/' evals/tolerances.yaml") == 2
    assert bash("cat evals/tolerances.yaml") == 0


@pytest.mark.parametrize(
    "command",
    [
        "python -c 'import attnlab; print(1)'",
        "python3 - <<'EOF'\nprint('checking')\nEOF",
        "uv run python <<EOF\nprint(1)\nEOF",
        ".venv/bin/python -c 'print(1)'",
        "uv run python -c 'print(1)'",
        "uv run --with rich python -c 'print(1)'",
        "python -I -c 'print(1)'",
        "python /tmp/check_metrics.py",
        "uv run python scratch_verify.py",
        "python scripts/verify_quickly.py",
        "cd src && python ../../elsewhere/x.py",
    ],
)
def test_adhoc_python_is_blocked(command):
    result = run_hook("Bash", {"command": command})
    assert result.returncode == 2
    assert "Ad-hoc Python is blocked" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "uv run python -m attnlab.verify",
        "uv run python -m attnlab.evaluate --split dev",
        "python -m pytest -q tests/test_data.py",
        "uv run python scripts/check_rules.py",
        "uv run python tests/test_data.py",
        "make verify",
        "make eval",
        "uv run pytest -q",
        "uv run streamlit run app/main.py",
        "python3 --version",
    ],
)
def test_fixed_entry_points_are_allowed(command):
    assert bash(command) == 0, command


@pytest.mark.parametrize(
    ("path", "blocked"),
    [
        ("/tmp/verify_eval.py", True),
        ("scripts/quick_check.py", True),
        ("check.py", True),
        ("src/attnlab/integrated_gradients.py", False),
        ("tests/test_integrated_gradients.py", False),
        ("app/main.py", False),
        ("README.md", False),
        ("/tmp/notes.txt", False),
    ],
)
def test_new_python_files_only_in_code_locations(path, blocked):
    full = path if path.startswith("/") else str(ROOT / path)
    assert (run_hook("Write", {"file_path": full}).returncode == 2) is blocked


@pytest.mark.parametrize(
    "command",
    [
        "gh pr create --title t --body b --label metric-change",
        "gh pr create -t t -b b -l docs,metric-change",
        "gh pr edit 7 --add-label metric-change",
        "gh pr edit 7 --add-label=metric-change",
    ],
)
def test_metric_change_label_is_human_only(command):
    assert bash(command) == 2


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A git repo with one commit, standing in for the project directory."""
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@e.com", *args],
            cwd=tmp_path,
            check=True,
        )
    return tmp_path


def write_pr_check(project: Path, eligible: bool, head: str | None = None) -> None:
    current = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (project / "reports").mkdir(exist_ok=True)
    (project / "reports" / "pr-check.json").write_text(
        json.dumps(
            {
                "git": {"head": head or current},
                "low_risk_eligible": eligible,
                "risk_reasons": [] if eligible else ["metrics moved: accuracy"],
            }
        )
    )


LOW_RISK = "gh pr create --title t --body b --label low-risk"


def test_low_risk_needs_pr_check(project):
    assert run_hook("Bash", {"command": LOW_RISK}, project).returncode == 2


def test_low_risk_allowed_when_eligible_at_head(project):
    write_pr_check(project, eligible=True)
    assert run_hook("Bash", {"command": LOW_RISK}, project).returncode == 0
    edit = "gh pr edit 3 --add-label low-risk"
    assert run_hook("Bash", {"command": edit}, project).returncode == 0


def test_low_risk_blocked_when_not_eligible(project):
    write_pr_check(project, eligible=False)
    result = run_hook("Bash", {"command": LOW_RISK}, project)
    assert result.returncode == 2
    assert "metrics moved: accuracy" in result.stderr


def test_low_risk_blocked_when_pr_check_is_stale(project):
    write_pr_check(project, eligible=True, head="0" * 40)
    result = run_hook("Bash", {"command": LOW_RISK}, project)
    assert result.returncode == 2
    assert "another commit" in result.stderr


def test_unlabelled_pr_is_allowed(project):
    command = "gh pr create --title t --body b"
    assert run_hook("Bash", {"command": command}, project).returncode == 0


def test_garbage_input_does_not_block():
    result = subprocess.run(
        [sys.executable, str(HOOK)], input="not json", capture_output=True, text=True,
        check=False,
    )  # fmt: skip
    assert result.returncode == 0


def test_final_eval_is_human_only():
    assert bash("make final-eval") == 2
    assert bash("make eval && make final-eval") == 2
    assert bash("uv run python -m attnlab.final_eval --out-dir x") == 2
    assert bash("python -m attnlab.final_eval") == 2
    assert bash("cat src/attnlab/final_eval.py") == 0
    assert bash("make eval") == 0
