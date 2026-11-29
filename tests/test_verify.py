"""attnlab.verify: step bookkeeping and the PASS/FAIL contract.

The real steps (lint, tests, app) are exercised by running the CLI itself;
here fake commands check that failures are reported and stop the step.
"""

from __future__ import annotations

import json
import sys

import pytest

from attnlab import verify


def test_steps_cover_lint_tests_and_app():
    assert list(verify.STEPS) == ["lint", "tests", "app"]
    lint = [" ".join(cmd) for cmd in verify.STEPS["lint"]]
    for tool in ("ruff check", "ruff format --check", "pyright", "lint-imports"):
        assert any(tool in cmd for cmd in lint), tool
    assert any("check_rules.py" in cmd for cmd in lint)
    assert "not app" in verify.STEPS["tests"][0]
    assert "tests/test_app.py" in verify.STEPS["app"][0]


def test_failed_command_fails_the_step_and_stops_it():
    ok = [sys.executable, "-c", "print('fine')"]
    bad = [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]
    step = verify.run_step("demo", [ok, bad, ok])
    assert step.passed is False
    assert [c.returncode for c in step.commands] == [0, 3]
    assert "boom" in step.commands[1].output_tail
    assert "FAIL  demo" in verify.render([step])
    assert "NOT VERIFIED" in verify.render([step])


def test_main_writes_report_and_exit_code(tmp_path, monkeypatch):
    monkeypatch.setitem(verify.STEPS, "lint", [[sys.executable, "-c", "pass"]])
    report = tmp_path / "verify.json"
    assert verify.main(["lint", "--report", str(report)]) == 0
    steps = json.loads(report.read_text())["steps"]
    assert [(s["name"], s["passed"]) for s in steps] == [("lint", True)]

    monkeypatch.setitem(verify.STEPS, "lint", [[sys.executable, "-c", "exit(1)"]])
    assert verify.main(["lint", "--report", str(report)]) == 1


def test_unknown_step_is_rejected():
    with pytest.raises(SystemExit):
        verify.main(["deploy"])
