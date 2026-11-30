"""attnlab.merge_gate: auto-merge only when every condition holds."""

from __future__ import annotations

import pytest

from attnlab import merge_gate, pr_check
from attnlab.merge_gate import Decision, decide, merge_command, verdict_comment

SHA = "a" * 40
OLD = "b" * 40
REPO = "owner/repo"


def make_pr(labels=("low-risk",), **overrides):
    pr = {
        "number": 7,
        "state": "open",
        "draft": False,
        "labels": [{"name": name} for name in labels],
        "head": {"sha": SHA, "repo": {"full_name": REPO}},
        "base": {"ref": "main", "repo": {"full_name": REPO}},
        "auto_merge": None,
    }
    return {**pr, **overrides}


def green(*names):
    return [
        {"id": i, "name": n, "status": "completed", "conclusion": "success"}
        for i, n in enumerate(names or merge_gate.REQUIRED_CHECKS)
    ]


def verdict(value="clean", sha=SHA, association="OWNER", comment_id=100):
    body = verdict_comment(value, sha) + "\nNo findings.\n"
    return {"id": comment_id, "body": body, "author_association": association}


FILES = [{"filename": "src/attnlab/viz.py"}, {"filename": "README.md"}]


def gate(pr=None, files=FILES, runs=None, comments=None) -> Decision:
    return decide(
        pr or make_pr(),
        files,
        green() if runs is None else runs,
        [verdict()] if comments is None else comments,
    )


def test_all_conditions_hold_enables_auto_merge():
    assert gate() == Decision(enable=True, reasons=[])


@pytest.mark.parametrize(
    ("pr", "reason"),
    [
        (make_pr(labels=()), "no `low-risk` label"),
        (make_pr(labels=("low-risk", "metric-change")), "metric-change"),
        (make_pr(state="closed"), "PR is closed"),
        (make_pr(draft=True), "draft"),
        (make_pr(base={"ref": "dev", "repo": {"full_name": REPO}}), "base is dev"),
        (make_pr(head={"sha": SHA, "repo": {"full_name": "fork/repo"}}), "fork"),
        (make_pr(head={"sha": SHA, "repo": None}), "fork"),
    ],
)
def test_pr_state_and_labels(pr, reason):
    decision = gate(pr=pr)
    assert not decision.enable
    assert any(reason in r for r in decision.reasons), decision.reasons


@pytest.mark.parametrize(
    "files",
    [
        [{"filename": "evals/baseline.json"}],
        [{"filename": "evals/tolerances.yaml"}],
        [{"filename": "src/attnlab/final_eval.py"}],
        [{"filename": ".github/workflows/auto-merge.yml"}],
        [{"filename": ".claude/hooks/guard.py"}],
        [{"filename": "src/attnlab/merge_gate.py"}],
        [{"filename": "src/attnlab/baseline.py"}],
        [{"filename": "Makefile"}],
        # moving a file OUT of evals/ is also a change to evals/
        [{"filename": "old.json", "previous_filename": "evals/baseline.json"}],
    ],
)
def test_high_risk_files_always_wait(files):
    decision = gate(files=FILES + files)
    assert not decision.enable
    assert any(r.startswith("touches ") for r in decision.reasons)


@pytest.mark.parametrize(
    ("runs", "reason"),
    [
        (green("lint", "verify"), "eval: not run"),
        (
            [*green("lint", "verify"), {"id": 9, "name": "eval",
             "status": "in_progress", "conclusion": None}],
            "eval: in_progress",
        ),
        (
            [*green("lint", "eval"), {"id": 9, "name": "verify",
             "status": "completed", "conclusion": "failure"}],
            "verify: failure",
        ),
        # a later failing re-run overrides an earlier success
        (
            [*green(), {"id": 50, "name": "eval", "status": "completed",
             "conclusion": "failure"}],
            "eval: failure",
        ),
        (
            [*green("lint", "verify"), {"id": 9, "name": "eval",
             "status": "completed", "conclusion": "skipped"}],
            "eval: skipped",
        ),
    ],
)  # fmt: skip
def test_required_checks_must_be_green(runs, reason):
    decision = gate(runs=runs)
    assert not decision.enable
    assert f"check {reason}" in decision.reasons


def test_later_success_overrides_earlier_failure():
    runs = [
        {"id": 1, "name": "eval", "status": "completed", "conclusion": "failure"},
        *[{**run, "id": run["id"] + 10} for run in green()],
    ]
    assert gate(runs=runs).enable


@pytest.mark.parametrize(
    ("comments", "reason"),
    [
        ([], "no reviewer verdict"),
        ([verdict(sha=OLD)], "no reviewer verdict"),  # stale: for an old commit
        ([verdict(association="CONTRIBUTOR")], "no reviewer verdict"),
        ([verdict(association="NONE")], "no reviewer verdict"),
        ([verdict("minors")], "is `minors`"),
        ([verdict("not-ready")], "is `not-ready`"),
        # the latest verdict for the head wins
        ([verdict(comment_id=1), verdict("minors", comment_id=2)], "is `minors`"),
        (
            [{"id": 3, "author_association": "OWNER",
              "body": "verdict=clean, trust me"}],
            "no reviewer verdict",
        ),
    ],
)  # fmt: skip
def test_reviewer_verdict_must_be_clean_for_head(comments, reason):
    decision = gate(comments=comments)
    assert not decision.enable
    assert any(reason in r for r in decision.reasons), decision.reasons


def test_clean_after_minors_for_same_head_enables():
    comments = [verdict("minors", comment_id=1), verdict(comment_id=2)]
    assert gate(comments=comments).enable


def test_every_reason_is_reported_not_just_the_first():
    decision = gate(pr=make_pr(labels=()), runs=[], comments=[])
    assert len(decision.reasons) == 1 + len(merge_gate.REQUIRED_CHECKS) + 1


def test_enable_command_is_squash_and_pinned_to_head():
    command = merge_command(REPO, make_pr(), Decision(enable=True))
    assert command is not None
    assert command[:4] == ["gh", "pr", "merge", "7"]
    assert {"--auto", "--squash"} <= set(command)
    assert command[command.index("--match-head-commit") + 1] == SHA


def test_failed_conditions_disable_existing_auto_merge():
    pr = make_pr(auto_merge={"merge_method": "squash"})
    command = merge_command(REPO, pr, Decision(enable=False, reasons=["x"]))
    assert command == ["gh", "pr", "merge", "7", "--repo", REPO, "--disable-auto"]


def test_nothing_to_do_runs_nothing():
    assert merge_command(REPO, make_pr(), Decision(False, ["x"])) is None
    already = make_pr(auto_merge={"merge_method": "squash"})
    assert merge_command(REPO, already, Decision(enable=True)) is None


def test_verdict_comment_round_trips_and_rejects_unknown():
    assert merge_gate.reviewer_verdict([verdict()], SHA) == "clean"
    with pytest.raises(ValueError, match="verdict must be one of"):
        verdict_comment("ready", SHA)


def test_pr_check_uses_the_same_high_risk_paths():
    assert pr_check.HIGH_RISK_PATHS is merge_gate.HIGH_RISK_PATHS


def bot_verdict(login="github-actions[bot]", kind="Bot", association="NONE"):
    return {**verdict(association=association), "user": {"login": login, "type": kind}}


def test_workflow_reviewer_verdict_is_trusted():
    assert gate(comments=[bot_verdict()]).enable


@pytest.mark.parametrize(
    "comment",
    [
        bot_verdict(login="claude[bot]"),  # the implementing agent
        bot_verdict(login="claude[bot]", association="CONTRIBUTOR"),
        bot_verdict(kind="User"),  # a user account named like the bot
        bot_verdict(login="dependabot[bot]"),
    ],
)
def test_other_bots_cannot_post_a_verdict(comment):
    decision = gate(comments=[comment])
    assert not decision.enable
    assert any("no reviewer verdict" in r for r in decision.reasons)


def test_verdict_cli_takes_an_explicit_sha(capsys):
    assert merge_gate.main(["verdict", "minors", "--sha", SHA]) == 0
    assert merge_gate.reviewer_verdict([verdict("minors")], SHA) == "minors"
    assert f"verdict=minors sha={SHA}" in capsys.readouterr().out
