"""attnlab.report: drafts cite values; the renderer is the only source of numbers."""

from __future__ import annotations

import json

import pytest

from attnlab.report import (
    NOT_AVAILABLE,
    UnknownPlaceholderError,
    main,
    primary_figures,
    render,
    with_sources,
)

REPORT = {
    "split": "dev",
    "n_examples": 436,
    "protocol": {"ablation_layer": -1, "ablation_head": 0},
    "metrics": {"accuracy": 0.917431, "attention_ig_spearman_mean": None},
}


def test_metrics_and_dotted_paths_are_filled():
    text = "{{accuracy:.3f}} on {{ n_examples }} {{split}}, {{protocol.ablation_head}}"
    assert render(text, REPORT) == "0.917 on 436 dev, 0"


def test_unformatted_value_is_the_exact_stored_number():
    assert render("{{accuracy}}", REPORT) == "0.917431"


def test_percent_format():
    assert render("{{accuracy:.1%}}", REPORT) == "91.7%"


def test_not_implemented_metric_says_so():
    assert render("{{attention_ig_spearman_mean:.3f}}", REPORT) == NOT_AVAILABLE


def test_unknown_placeholders_are_errors_not_blanks():
    with pytest.raises(UnknownPlaceholderError, match=r"acuracy, protocol\.seed"):
        render("{{acuracy}} and {{protocol.seed}}", REPORT)


def test_cli_renders_drafts_and_fails_on_unknown(tmp_path):
    (tmp_path / "eval.json").write_text(json.dumps(REPORT))
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    (drafts / "results.md").write_text("Accuracy: {{accuracy:.3f}}\n")
    args = ["--eval", str(tmp_path / "eval.json"), "--drafts", str(drafts)]
    out = ["--out", str(tmp_path / "rendered")]

    assert main([*args, *out]) == 0
    assert (tmp_path / "rendered" / "results.md").read_text() == "Accuracy: 0.917\n"

    (drafts / "broken.md").write_text("{{made_up_metric}}\n")
    assert main([*args, *out]) == 1
    assert main(["--eval", str(tmp_path / "missing.json"), *out]) == 2


def test_other_result_files_fill_namespaced_placeholders(tmp_path):
    final = tmp_path / "final_eval.json"
    final.write_text(json.dumps({"primary": {"rollout": {"decision": "none"}}}))
    merged = with_sources(
        {"metrics": {"accuracy": 0.9}},
        {"final": final, "sweep": tmp_path / "missing.json"},
    )
    text = "{{accuracy}} {{final.primary.rollout.decision}}"
    assert render(text, merged) == "0.9 none"
    with pytest.raises(UnknownPlaceholderError, match="sweep"):
        render("{{sweep.top_heads}}", merged)  # a missing source is not blank


def test_namespace_may_not_shadow_an_eval_field(tmp_path):
    with pytest.raises(ValueError, match="already used"):
        with_sources({"final": 1}, {"final": tmp_path / "x.json"})


def test_list_elements_by_position():
    report = {"top": [{"head": 11}, {"head": 3}]}
    assert render("{{top.1.head}}", report) == "3"
    for bad in ("{{top.2.head}}", "{{top.x.head}}"):
        with pytest.raises(UnknownPlaceholderError):
            render(bad, report)


def _interval(estimate):
    return {"estimate": estimate, "low": estimate - 0.1, "high": estimate + 0.1}


def test_primary_figures_cover_every_variant():
    from attnlab.report import VARIANT_LABELS

    test = {
        "n_sentences": 10,
        "settings": {"level": 0.99, "spearman_threshold": 0.3},
        "primary": {
            v: {
                "aopc_minus_random": _interval(0.1),
                "spearman_with_abs_ig_median": _interval(0.2),
            }
            for v in VARIANT_LABELS
        },
    }
    figures = primary_figures(test)
    assert set(figures) == {"test_aopc_minus_random.png", "test_spearman_with_ig.png"}
    for figure in figures.values():
        labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
        assert sorted(labels) == sorted(VARIANT_LABELS.values())
