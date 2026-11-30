"""attnlab.evaluate: report shape, determinism, and the exit-code contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from attnlab import evaluate as evaluate_module
from attnlab.evaluate import check_against_baseline, evaluate, main

from .conftest import requires_cached_bert

ROOT = Path(__file__).resolve().parents[1]
TOLERANCES = ROOT / "evals" / "tolerances.yaml"


def test_only_the_dev_split_is_accepted(capsys):
    with pytest.raises(SystemExit):
        main(["--split", "validation"])
    assert "invalid choice: 'validation'" in capsys.readouterr().err


@pytest.fixture(scope="module")
def small_report(tmp_path_factory, real_bert):  # noqa: ARG001 - needs cached BERT
    out = tmp_path_factory.mktemp("reports")
    return evaluate(sample_size=12, out_dir=out), out


@requires_cached_bert
@pytest.mark.integration
def test_report_contents(small_report):
    report, out = small_report
    assert report["split"] == "dev"
    assert report["n_examples"] == 12
    assert -1.0 <= report["metrics"]["attention_ig_spearman_mean"] <= 1.0
    per_head = json.loads((out / "agreement_layer_head.json").read_text())
    assert len(per_head["median_spearman"]) == 12
    assert {len(row) for row in per_head["median_spearman"]} == {12}
    for name, value in report["metrics"].items():
        if name.endswith("_incorrect") and value is None:
            continue  # a small sample can be all correct
        if name not in evaluate_module.NOT_IMPLEMENTED:
            assert isinstance(value, float), name
    for rate in ("accuracy", "ablation_flip_rate", "random_ablation_flip_rate"):
        assert 0.0 <= report["metrics"][rate] <= 1.0
    assert json.loads((out / "eval.json").read_text()) == report
    assert len(report["figures"]) == 9
    assert (out / "slices.csv").read_text().startswith("slicing,bucket,n,")
    assert report["metrics"]["ig_mean_abs_delta"] < 0.05
    assert report["metrics"]["ig_median_relative_delta"] < 0.05
    assert all(Path(path).stat().st_size > 0 for path in report["figures"])


@requires_cached_bert
@pytest.mark.integration
def test_same_seed_same_report(small_report, tmp_path):
    report, _ = small_report
    again = evaluate(sample_size=12, out_dir=tmp_path)
    assert again["metrics"] == report["metrics"]


@requires_cached_bert
@pytest.mark.integration
def test_exit_codes(small_report, tmp_path, monkeypatch):
    report, _ = small_report
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    baseline = tmp_path / "baseline.json"

    assert check_against_baseline(report, baseline, TOLERANCES) == 2  # missing

    baseline.write_text(json.dumps(report))
    assert check_against_baseline(report, baseline, TOLERANCES) == 0  # identical

    moved = json.loads(json.dumps(report))
    moved["metrics"]["accuracy"] += 0.01
    baseline.write_text(json.dumps(moved))
    assert check_against_baseline(report, baseline, TOLERANCES) == 1  # regression

    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"pull_request": {"labels": [{"name": "metric-change"}]}})
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    assert check_against_baseline(report, baseline, TOLERANCES) == 0  # approved

    moved["n_examples"] = 436
    baseline.write_text(json.dumps(moved))
    assert check_against_baseline(report, baseline, TOLERANCES) == 2  # protocol
