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


def test_issue_waits_until_its_dependencies_are_closed():
    later = issue(8, body="Do the thing.\n\nDepends on #3, #5\n")
    assert pick([later], set(), open_issues=frozenset({3, 8})) == []
    assert "waits for #3" in (skip_reason(later, set(), frozenset({3, 8})) or "")
    assert pick([later], set(), open_issues=frozenset({8})) == [8]  # 3, 5 closed


@pytest.mark.parametrize(
    ("body", "deps"),
    [
        ("Depends on #12", [12]),
        ("depends on: #4 and #2", [2, 4]),
        ("  Depends on #7 (IG)\nDepends on #9", [7, 9]),
        ("See #3 for context.", []),  # a mention is not a dependency
        ("This independently depends on nothing #3", []),  # not at line start
        (None, []),
    ],
)
def test_dependencies_are_read_from_depends_on_lines(body, deps):
    from attnlab.agent_queue import dependencies

    assert dependencies({"body": body}) == deps
