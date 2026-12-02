"""The evaluation protocol of docs/protocol.md, as code.

Every choice the protocol fixes (variants, k values, thresholds, bootstrap
settings) is a constant here, and ``analyze`` applies the decision rule. The
same function runs on dev (``reports/protocol_dev.json``, written by
``make eval``) and, once, on the test split (``attnlab.final_eval``), so what
was previewed on dev is exactly what is applied to test.

Variant scores come from ``attnlab.evaluate.score_example``; this module only
aggregates per-sentence numbers and never loads a model or data.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from attnlab.ablation import K_VALUES, k_label
from attnlab.attribution import RELATIVE_DELTA_THRESHOLD
from attnlab.stats import Interval, bootstrap_ci, resample_indices

PROTOCOL_DOC = Path("docs/protocol.md")
# (layer, head), 0-based, for the single-head variants V4 and V5.
HEADS: Mapping[str, tuple[int, int]] = {
    "head_l12h1": (11, 0),  # the M1 ablation head, fixed before any sweep
    "head_l11h11": (10, 10),  # best head of the dev sweep (reports/sweep.json)
}
VARIANTS = ("last_mean", "last_max", "rollout", *HEADS)
REFERENCES = ("random", "ig")
LEVEL = 0.99
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
SPEARMAN_THRESHOLD = 0.3

DECISIONS = {
    (True, True): "tracks_model",
    (True, False): "above_random_but_disagrees_with_ig",
    (False, True): "agrees_with_ig_but_not_above_random",
    (False, False): "no_evidence_of_tracking",
}


class SentenceScores(Protocol):
    """What ``analyze`` reads from each ``evaluate.ExampleScores``."""

    @property
    def correct(self) -> bool: ...
    @property
    def ig_relative_delta(self) -> float: ...
    @property
    def comprehensiveness(self) -> dict[str, dict[str, float]]: ...
    @property
    def agreement(self) -> dict[str, tuple[float, float]]: ...


def is_frozen(doc: Path = PROTOCOL_DOC) -> bool:
    """True once the owner has changed the status line to FROZEN."""
    if not doc.exists():
        return False
    return (
        re.search(r"^\*\*Status: FROZEN\b", doc.read_text(), re.MULTILINE) is not None
    )


def aopc(curve: Mapping[str, float]) -> float:
    """Mean comprehensiveness over the protocol's k values."""
    return float(np.mean([curve[k_label(k)] for k in K_VALUES]))


def _decide(diff: Interval, rho: Interval) -> str:
    beats_random = diff.low > 0
    agrees = rho.estimate >= SPEARMAN_THRESHOLD and rho.low > 0
    return DECISIONS[(beats_random, agrees)]


def _primary(scores: Sequence[SentenceScores]) -> dict[str, Any]:
    """Per-variant AOPC difference vs random, median Spearman, decision."""
    indices = resample_indices(len(scores), N_RESAMPLES, BOOTSTRAP_SEED)
    random_aopc = _aopcs(scores, "random")
    out: dict[str, Any] = {}
    for variant in VARIANTS:
        own = _aopcs(scores, variant)
        rho = np.array([s.agreement[variant][0] for s in scores])
        diff = bootstrap_ci(own - random_aopc, indices, np.nanmean, LEVEL)
        median = bootstrap_ci(rho, indices, np.nanmedian, LEVEL)
        out[variant] = {
            "aopc": _mean(own),
            "aopc_minus_random": diff.as_dict(),
            "spearman_with_abs_ig_median": median.as_dict(),
            "decision": _decide(diff, median),
        }
    return out


def _aopcs(scores: Sequence[SentenceScores], method: str) -> np.ndarray:
    return np.array([aopc(s.comprehensiveness[method]) for s in scores])


def _mean(values: Sequence[float] | np.ndarray) -> float:
    return round(float(np.mean(values)), 6)


def _secondary(scores: Sequence[SentenceScores]) -> dict[str, Any]:
    methods = (*VARIANTS, *REFERENCES)
    by_correctness: dict[str, dict[str, float | int | None]] = {}
    for label, wanted in (("correct", True), ("incorrect", False)):
        part = [s for s in scores if s.correct is wanted]
        row: dict[str, float | int | None] = {"n": len(part)}
        for v in VARIANTS:
            gain = _aopcs(part, v) - _aopcs(part, "random")
            row[v] = _mean(gain) if part else None
        by_correctness[label] = row
    return {
        "comprehensiveness_by_k": {
            m: {
                k_label(k): _mean([s.comprehensiveness[m][k_label(k)] for s in scores])
                for k in K_VALUES
            }
            for m in methods
        },
        "aopc": {m: _mean(_aopcs(scores, m)) for m in methods},
        "kendall_with_abs_ig_median": {
            v: round(float(np.nanmedian([s.agreement[v][1] for s in scores])), 6)
            for v in VARIANTS
        },
        "aopc_minus_random_by_correctness": by_correctness,
    }


def analyze(scores: Sequence[SentenceScores]) -> dict[str, Any]:
    """Apply docs/protocol.md to per-sentence scores of one split."""
    if not scores:
        raise ValueError("no sentences to analyze")
    converged = [s for s in scores if s.ig_relative_delta <= RELATIVE_DELTA_THRESHOLD]
    primary = _primary(scores)
    sensitivity = _primary(converged) if converged else {}
    changed = [
        v
        for v in VARIANTS
        if sensitivity and sensitivity[v]["decision"] != primary[v]["decision"]
    ]
    return {
        "settings": {
            "variants": list(VARIANTS),
            "heads_0_based": {name: list(lh) for name, lh in HEADS.items()},
            "k_values": [k_label(k) for k in K_VALUES],
            "level": LEVEL,
            "n_resamples": N_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "spearman_threshold": SPEARMAN_THRESHOLD,
            "ig_relative_delta_threshold": RELATIVE_DELTA_THRESHOLD,
        },
        "n_sentences": len(scores),
        "primary": primary,
        "secondary": _secondary(scores),
        "validity": {
            "ig_relative_delta_over_threshold_fraction": round(
                1 - len(converged) / len(scores), 6
            ),
            "sensitivity_ig_converged_only": {
                "n_sentences": len(converged),
                "primary": sensitivity,
                "decisions_that_change": changed,
            },
        },
    }
