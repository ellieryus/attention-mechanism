"""attnlab.agent_queue: only maintainer issues, no duplicates, at most N."""

from __future__ import annotations

import pytest

from attnlab.agent_queue import pick, skip_reason


def issue(number, labels=("agent-ready",), association="OWNER", **extra):
    return {
        "number": number,
        "state": "open",
        "labels": [{"name": name} for name in labels],
        "author_association": association,
        **extra,
    }


def test_picks_oldest_first_up_to_the_limit():
    issues = [issue(n) for n in (9, 3, 7, 5)]
    assert pick(issues, set(), limit=3) == [3, 5, 7]


@pytest.mark.parametrize(
    ("candidate", "reason"),
    [
        (issue(1, labels=()), "no `agent-ready`"),
        (issue(1, labels=("agent-ready", "agent-blocked")), "agent-blocked"),
        (issue(1, association="CONTRIBUTOR"), "not a maintainer"),
        (issue(1, association="NONE"), "not a maintainer"),
        (issue(1, state="closed"), "is closed"),
        (issue(1, pull_request={"url": "x"}), "pull request"),
    ],
)
def test_ineligible_issues_are_skipped_with_a_reason(candidate, reason):
    assert reason in (skip_reason(candidate, set()) or "")
    assert pick([candidate], set()) == []


def test_issue_with_an_open_pr_is_not_picked_twice():
    assert pick([issue(4), issue(6)], {"agent/issue-4", "feature/x"}) == [6]


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_maintainers_issues_qualify(association):
    assert pick([issue(2, association=association)], set()) == [2]
