"""attnlab.final_eval: guarded, run-once, and scored exactly like dev.

No test here reads the test split: the guards fire before any data is loaded,
and the scoring path is exercised on hand-written rows.
"""

from __future__ import annotations

import json

import pytest

from attnlab import final_eval
from attnlab.config import EXPERIMENT_CONFIG
from attnlab.final_eval import (
    ProtocolNotFrozenError,
    build_report,
    run,
    score_rows,
)
from attnlab.gitstate import GitState
from attnlab.protocol import DECISIONS, VARIANTS

from .conftest import requires_cached_bert

ROWS = [
    {"idx": 0, "sentence": "a gorgeous , witty , seductive movie .", "label": 1},
    {"idx": 1, "sentence": "the film is not very good .", "label": 0},
    {"idx": 2, "sentence": "it 's a dull , lifeless mess .", "label": 0},
    {"idx": 3, "sentence": "an often funny and touching drama .", "label": 1},
]


def _never(*_args, **_kwargs):
    raise AssertionError("the test split must not be loaded")


def test_refuses_until_the_protocol_is_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "load_test_rows", _never)
    draft = tmp_path / "protocol.md"
    draft.write_text("**Status: DRAFT, awaiting owner approval.**\n")
    with pytest.raises(ProtocolNotFrozenError):
        run(out_dir=tmp_path, protocol_doc=draft)


def test_refuses_to_overwrite_a_result(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "load_test_rows", _never)
    frozen = tmp_path / "protocol.md"
    frozen.write_text("**Status: FROZEN (2026-12-01).**\n")
    (tmp_path / "final_eval.json").write_text("{}")
    with pytest.raises(FileExistsError, match="once"):
        run(out_dir=tmp_path, protocol_doc=frozen)


def test_cli_exits_2_while_the_committed_protocol_is_a_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "load_test_rows", _never)
    if final_eval.is_frozen():
        pytest.skip("docs/protocol.md is frozen")
    assert final_eval.main(["--out-dir", str(tmp_path)]) == 2


@requires_cached_bert
@pytest.mark.integration
def test_report_applies_the_protocol(real_bert):
    model, tokenizer = real_bert
    scores = score_rows(model, tokenizer, ROWS, 128, EXPERIMENT_CONFIG.seed)
    report = build_report(scores, EXPERIMENT_CONFIG)
    assert report["split"] == "test"
    assert report["n_sentences"] == len(ROWS)
    assert set(report["primary"]) == set(VARIANTS)
    for result in report["primary"].values():
        assert result["decision"] in DECISIONS.values()
        interval = result["aopc_minus_random"]
        assert interval["low"] <= interval["estimate"] <= interval["high"]
    assert json.loads(json.dumps(report)) == report  # plain JSON, no NaN objects
    again = build_report(
        score_rows(model, tokenizer, ROWS, 128, EXPERIMENT_CONFIG.seed),
        EXPERIMENT_CONFIG,
    )
    assert again == report


def test_git_state_is_recorded_before_the_result_is_written(tmp_path, monkeypatch):
    """Otherwise the fresh, uncommitted final_eval.json marks every run dirty."""
    frozen = tmp_path / "protocol.md"
    frozen.write_text("**Status: FROZEN (2026-12-01).**\n")
    result_existed: list[bool] = []

    def fake_git_state() -> GitState:
        result_existed.append((tmp_path / "final_eval.json").exists())
        return GitState(head="abc", dirty=False)

    monkeypatch.setattr(final_eval, "git_state", fake_git_state)
    monkeypatch.setattr(
        final_eval, "load_test_rows", lambda _config: {final_eval.TRACK: []}
    )
    monkeypatch.setattr(final_eval, "load_track", lambda *_a: (None, None))
    monkeypatch.setattr(final_eval, "score_rows", lambda *_a: [])
    monkeypatch.setattr(final_eval, "build_report", lambda *_a: {"n_sentences": 0})
    run(out_dir=tmp_path, protocol_doc=frozen)
    assert result_existed == [False]
    meta = json.loads((tmp_path / "final_eval.meta.json").read_text())
    assert meta == {"git": {"head": "abc", "dirty": False}}
