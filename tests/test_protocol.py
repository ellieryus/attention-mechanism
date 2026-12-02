"""attnlab.protocol: the decision rule, and that code and docs/protocol.md agree."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from attnlab import protocol
from attnlab.ablation import K_VALUES, k_label
from attnlab.protocol import (
    DECISIONS,
    PROTOCOL_DOC,
    SPEARMAN_THRESHOLD,
    VARIANTS,
    analyze,
    aopc,
    is_frozen,
)
from attnlab.stats import Interval

LABELS = [k_label(k) for k in K_VALUES]


@dataclass
class Fake:
    correct: bool
    ig_relative_delta: float
    comprehensiveness: dict[str, dict[str, float]] = field(default_factory=dict)
    agreement: dict[str, tuple[float, float]] = field(default_factory=dict)


def fake_scores(n: int = 120, seed: int = 0) -> list[Fake]:
    """last_mean: clearly above random and agrees with IG; rollout: = random."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = rng.uniform(0.0, 0.2)
        gain = {"last_mean": 0.2, "last_max": 0.2, "rollout": 0.0}
        rho = {"last_mean": 0.8, "last_max": 0.05, "rollout": 0.9}
        curves = {m: dict.fromkeys(LABELS, base + gain.get(m, 0.0)) for m in VARIANTS}
        curves["random"] = dict.fromkeys(LABELS, base)
        curves["ig"] = dict.fromkeys(LABELS, base + 0.3)
        out.append(
            Fake(
                correct=i % 10 != 0,
                ig_relative_delta=0.5 if i < 12 else 0.01,
                comprehensiveness=curves,
                agreement={
                    m: (rho.get(m, 0.0) + rng.normal(0, 0.05), 0.0) for m in VARIANTS
                },
            )
        )
    return out


def test_decision_rule_on_known_cases():
    result = analyze(fake_scores())
    decisions = {v: result["primary"][v]["decision"] for v in VARIANTS}
    assert decisions["last_mean"] == "tracks_model"
    assert decisions["last_max"] == "above_random_but_disagrees_with_ig"
    assert decisions["rollout"] == "agrees_with_ig_but_not_above_random"
    assert decisions["head_l12h1"] == "no_evidence_of_tracking"


@pytest.mark.parametrize(
    ("diff_low", "rho", "rho_low", "expected"),
    [
        (0.01, SPEARMAN_THRESHOLD, 0.01, "tracks_model"),
        (0.0, SPEARMAN_THRESHOLD, 0.01, "agrees_with_ig_but_not_above_random"),
        (0.01, SPEARMAN_THRESHOLD - 1e-9, 0.01, "above_random_but_disagrees_with_ig"),
        (0.01, 0.5, 0.0, "above_random_but_disagrees_with_ig"),
        (-0.1, 0.0, -0.1, "no_evidence_of_tracking"),
    ],
)
def test_thresholds_are_strict_on_the_interval_and_inclusive_on_rho(
    diff_low, rho, rho_low, expected
):
    diff = Interval(estimate=0.1, low=diff_low, high=0.2, level=0.99, n=10)
    median = Interval(estimate=rho, low=rho_low, high=0.9, level=0.99, n=10)
    assert protocol._decide(diff, median) == expected
    assert expected in DECISIONS.values()


def test_sensitivity_drops_unconverged_ig_sentences():
    result = analyze(fake_scores())
    sensitivity = result["validity"]["sensitivity_ig_converged_only"]
    assert sensitivity["n_sentences"] == 108
    assert result["validity"]["ig_relative_delta_over_threshold_fraction"] == 0.1
    assert sensitivity["decisions_that_change"] == []


def test_secondary_reports_every_method_and_correctness_split():
    result = analyze(fake_scores())
    secondary = result["secondary"]
    assert set(secondary["aopc"]) == {*VARIANTS, "random", "ig"}
    split = secondary["aopc_minus_random_by_correctness"]
    assert (split["correct"]["n"], split["incorrect"]["n"]) == (108, 12)
    assert split["correct"]["last_mean"] == pytest.approx(0.2)


def test_same_input_same_report():
    assert analyze(fake_scores()) == analyze(fake_scores())


def test_aopc_is_the_mean_over_all_protocol_k():
    curve = {label: float(i) for i, label in enumerate(LABELS)}
    assert aopc(curve) == pytest.approx(np.mean(range(len(LABELS))))
    with pytest.raises(KeyError):
        aopc({"k1": 1.0})


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="no sentences"):
        analyze([])


def test_frozen_only_by_the_status_line(tmp_path):
    doc = tmp_path / "protocol.md"
    assert not is_frozen(doc)
    doc.write_text("**Status: DRAFT.** It becomes `FROZEN` later.\n")
    assert not is_frozen(doc)
    doc.write_text("# P\n\n**Status: FROZEN (2026-12-01).**\n")
    assert is_frozen(doc)


def test_code_constants_match_the_protocol_document():
    text = " ".join(PROTOCOL_DOC.read_text().split())
    assert f"at least {SPEARMAN_THRESHOLD}" in text
    assert f"{round(protocol.LEVEL * 100)}% paired bootstrap" in text
    assert f"{protocol.N_RESAMPLES} resamples" in text
    assert f"seed {protocol.BOOTSTRAP_SEED}" in text
    for name, (layer, head) in protocol.HEADS.items():
        assert f"Layer {layer + 1}, head {head + 1}" in text, name
    for k in K_VALUES:
        shown = f"{round(k * 100)}%" if isinstance(k, float) else str(k)
        assert shown in text
