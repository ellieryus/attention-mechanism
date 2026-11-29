"""Baseline gate: tolerances, protocol checks and the metric-change label."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from attnlab.baseline import (
    MetricDiff,
    ProtocolMismatchError,
    Tolerances,
    compare,
    format_table,
    load_tolerances,
    metric_change_approved,
)
from attnlab.evaluate import METRIC_NAMES

ROOT = Path(__file__).resolve().parents[1]
TOL = Tolerances(default=0.001, per_metric={"accuracy": 0.0})


def run(**metrics: float | None) -> dict:
    return {
        "track": "bert_sst2",
        "split": "dev",
        "n_examples": 436,
        "protocol": {"seed": 42},
        "metrics": metrics,
    }


def changed(current: dict, baseline: dict) -> list[str]:
    return [d.name for d in compare(current, baseline, TOL) if d.changed]


def test_identical_runs_pass():
    assert changed(run(accuracy=0.9, shift=0.1), run(accuracy=0.9, shift=0.1)) == []


def test_drift_within_tolerance_passes_and_beyond_fails():
    assert changed(run(shift=0.1005), run(shift=0.1)) == []
    assert changed(run(shift=0.1020), run(shift=0.1)) == ["shift"]


def test_zero_tolerance_metric_fails_on_any_change():
    assert changed(run(accuracy=0.9174), run(accuracy=0.9151)) == ["accuracy"]


def test_metric_appearing_or_disappearing_is_a_change():
    """e.g. Integrated Gradients goes from null to a number."""
    assert changed(run(ig=0.3), run(ig=None)) == ["ig"]
    assert changed(run(), run(old=0.5)) == ["old"]
    assert changed(run(ig=None), run(ig=None)) == []


def test_nan_handling():
    nan = math.nan
    assert MetricDiff("m", nan, nan, 0.1).changed is False
    assert MetricDiff("m", nan, 0.2, 0.1).changed is True


@pytest.mark.parametrize("key", ["track", "split", "n_examples", "protocol"])
def test_protocol_mismatch_refuses_to_compare(key):
    other = run(accuracy=0.9)
    other[key] = "something else"
    with pytest.raises(ProtocolMismatchError, match=key):
        compare(run(accuracy=0.9), other, TOL)


def test_committed_tolerances_cover_every_reported_metric():
    tolerances = load_tolerances(ROOT / "evals" / "tolerances.yaml")
    assert set(tolerances.per_metric) == set(METRIC_NAMES)


def write_event(tmp_path: Path, labels: list[str]) -> dict[str, str]:
    event = {"pull_request": {"labels": [{"name": name} for name in labels]}}
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event))
    return {"GITHUB_EVENT_PATH": str(path)}


def test_label_approves_only_inside_a_labelled_pr(tmp_path):
    assert metric_change_approved({}) is False
    assert metric_change_approved(write_event(tmp_path, ["docs"])) is False
    assert metric_change_approved(write_event(tmp_path, ["metric-change"])) is True
    assert metric_change_approved({"GITHUB_EVENT_PATH": "/does/not/exist"}) is False


def test_table_marks_changes():
    table = format_table(compare(run(a=0.5, b=0.2), run(a=0.5, b=0.1), TOL))
    lines = {line.split()[0]: line for line in table.splitlines()[1:]}
    assert lines["a"].endswith("ok")
    assert lines["b"].endswith("CHANGED")
    assert "+0.100000" in lines["b"]
