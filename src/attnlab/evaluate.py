"""Evaluation CLI: ``python -m attnlab.evaluate --split dev``.

Writes ``reports/eval.json`` and ``reports/figures/*.png`` for the BERT/SST-2
track, then compares the metrics with ``evals/baseline.json``.

Exit codes: 0 = within tolerance (or approved via the ``metric-change``
label), 1 = a metric moved, 2 = no comparison possible (missing baseline or
different protocol).

Only the dev split is accepted. GLUE "validation" also contains the held-out
half, which only ``attnlab.final_eval`` may read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import scipy
import torch
import transformers

from attnlab import viz
from attnlab.ablation import (
    K_VALUES,
    comprehensiveness,
    k_label,
    masked_logits,
    random_positions,
    select_ablation_index,
    special_mask,
)
from attnlab.agreement import kendall, median_iqr, spearman
from attnlab.attention import aggregate_attention, attention_rollout
from attnlab.attribution import (
    DEFAULT_STEPS,
    RELATIVE_DELTA_THRESHOLD,
    integrated_gradients,
)
from attnlab.baseline import (
    METRIC_CHANGE_LABEL,
    ProtocolMismatchError,
    compare,
    format_table,
    load_json,
    load_tolerances,
    metric_change_approved,
)
from attnlab.config import EXPERIMENT_CONFIG, ExperimentConfig
from attnlab.data import sample_split
from attnlab.gitstate import git_state
from attnlab.inference import ForwardResult, forward_with_attention
from attnlab.models import load_track
from attnlab.protocol import HEADS as PROTOCOL_HEADS
from attnlab.protocol import analyze as analyze_protocol
from attnlab.slices import headline, summarize

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

SCHEMA_VERSION = 1
TRACK = "bert_sst2"
ABLATION_LAYER = -1
ABLATION_HEAD = 0
RANDOM_DRAWS = 5
# Importance scores for the comprehensiveness curve (all from the [CLS] row).
COMPREHENSIVENESS_METHODS = ("last_mean", "last_max", "rollout", "random", "ig")
IG_STEPS = DEFAULT_STEPS
NOT_IMPLEMENTED: tuple[str, ...] = ()
# Attention variants compared with |IG| on content tokens ([CLS] row).
AGREEMENT_METHODS = ("last_mean", "last_max", "rollout")
METRIC_NAMES = (
    "accuracy",
    "ablation_flip_rate",
    "ablation_mean_prob_shift",
    "ablation_mean_margin_shift",
    "random_ablation_flip_rate",
    "random_ablation_mean_prob_shift",
    "random_ablation_mean_margin_shift",
    "random_ablation_flip_rate_std",
    "random_ablation_mean_prob_shift_std",
    "rollout_last_layer_spearman_mean",
    "rollout_last_layer_top1_agreement",
    "ig_mean_abs_delta",
    "ig_median_relative_delta",
    "ig_relative_delta_over_threshold_fraction",
    "ablation_flip_rate_correct",
    "ablation_flip_rate_incorrect",
    "random_ablation_flip_rate_correct",
    "random_ablation_flip_rate_incorrect",
    "attention_ig_spearman_mean",
    *(
        f"agreement_{method}_{stat}"
        for method in AGREEMENT_METHODS
        for stat in ("spearman_median", "spearman_iqr", "kendall_median")
    ),
    *(
        f"comprehensiveness_{method}_{k_label(k)}"
        for method in COMPREHENSIVENESS_METHODS
        for k in K_VALUES
    ),
    *NOT_IMPLEMENTED,
)


@dataclass(frozen=True)
class ExampleScores:
    idx: int
    correct: bool
    confidence: float
    n_content: int
    attention_flip: bool
    attention_prob_shift: float
    attention_margin_shift: float
    random_flip_rate: float
    random_prob_shift: float
    random_margin_shift: float
    # one value per draw (NaN where the sentence had fewer content tokens)
    random_draw_flips: tuple[float, ...]
    random_draw_prob_shifts: tuple[float, ...]
    rollout_spearman: float
    rollout_top1_agrees: bool
    ig_delta: float
    ig_relative_delta: float
    # Rank agreement with |IG| on content tokens
    head0_ig_spearman: float  # ABLATION_LAYER, ABLATION_HEAD
    agreement: dict[str, tuple[float, float]]  # method -> (spearman, kendall)
    layer_head_spearman: np.ndarray  # (layers, heads)
    # {method: {k_label: drop in P(predicted class)}}
    comprehensiveness: dict[str, dict[str, float]]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def _margin(logits: np.ndarray, label: int) -> np.ndarray:
    """Logit of ``label`` minus the best other logit (per row)."""
    others = np.delete(logits, label, axis=-1)
    return logits[..., label] - others.max(axis=-1)


def score_example(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    row: dict[str, Any],
    result: ForwardResult,
    seed: int,
) -> ExampleScores:
    """All per-example measurements for one already-run sentence."""
    prediction = result.prediction
    special = special_mask(tokenizer, result.input_ids)
    content = np.flatnonzero(~np.asarray(special))

    attention_index = select_ablation_index(
        result.attention[ABLATION_LAYER, ABLATION_HEAD, 0], special
    )
    rng = np.random.default_rng([seed, int(row["idx"])])
    drawn = random_positions(special, RANDOM_DRAWS, rng)
    logits = masked_logits(
        model, tokenizer, result.input_ids, [attention_index, *drawn]
    )
    probabilities = _softmax(logits)[:, prediction]
    prob_shift = result.probabilities[prediction] - probabilities
    margin_shift = _margin(result.logits, prediction) - _margin(logits, prediction)
    flips = logits.argmax(axis=-1) != prediction

    last_layer = aggregate_attention(result.attention, layer=-1, method="mean")[0]
    rollout = attention_rollout(result.attention)[0]
    # [CLS]-row importance per attention variant (all positions, incl. special)
    variants = {
        "last_mean": last_layer,
        "last_max": aggregate_attention(result.attention, -1, "max")[0],
        "rollout": rollout,
        # Single heads of docs/protocol.md (V4, V5): scored, not in METRIC_NAMES.
        **{
            name: result.attention[layer, head, 0]
            for name, (layer, head) in PROTOCOL_HEADS.items()
        },
    }
    # Signed IG for the predicted class: top-k = tokens that support it most.
    # Large deltas are counted in ig_relative_delta_over_threshold_fraction, not
    # logged once per sentence.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ig = integrated_gradients(
            model, tokenizer, result.input_ids, prediction, IG_STEPS
        )
    # A separate RNG stream: the ablation draws above stay exactly as before.
    random_scores = np.random.default_rng([seed, int(row["idx"]), 2]).random(
        len(special)
    )
    curve = comprehensiveness(
        model,
        tokenizer,
        result.input_ids,
        {**variants, "random": random_scores, "ig": ig.scores},
        original_probability=float(result.probabilities[prediction]),
        prediction=prediction,
    )
    importance = np.abs(ig.scores[content])  # magnitude: attention is >= 0
    cls_rows = result.attention[:, :, 0, :][..., content]  # (layers, heads, content)
    layer_head = np.array(
        [[spearman(head, importance) for head in layer] for layer in cls_rows]
    )
    return ExampleScores(
        idx=int(row["idx"]),
        correct=prediction == int(row["label"]),
        confidence=float(result.probabilities[prediction]),
        n_content=len(content),
        attention_flip=bool(flips[0]),
        attention_prob_shift=float(prob_shift[0]),
        attention_margin_shift=float(margin_shift[0]),
        random_flip_rate=float(flips[1:].mean()),
        random_prob_shift=float(prob_shift[1:].mean()),
        random_margin_shift=float(margin_shift[1:].mean()),
        random_draw_flips=_per_draw(flips[1:].astype(float)),
        random_draw_prob_shifts=_per_draw(prob_shift[1:]),
        rollout_spearman=spearman(rollout[content], last_layer[content]),
        rollout_top1_agrees=bool(
            np.argmax(rollout[content]) == np.argmax(last_layer[content])
        ),
        ig_delta=ig.delta,
        ig_relative_delta=ig.relative_delta,
        head0_ig_spearman=float(layer_head[ABLATION_LAYER, ABLATION_HEAD]),
        agreement={
            name: (spearman(v[content], importance), kendall(v[content], importance))
            for name, v in variants.items()
        },
        layer_head_spearman=layer_head,
        comprehensiveness=curve,
    )


SLICE_MEANS = (
    "attention_flip",
    "random_flip_rate",
    "attention_prob_shift",
    "random_prob_shift",
    "comprehensiveness_last_mean_k3",
    "comprehensiveness_random_k3",
    "comprehensiveness_ig_k3",
)
SLICE_MEDIANS = ("agreement_last_mean_spearman",)


def slice_table(scores: Sequence[ExampleScores]) -> pd.DataFrame:
    """reports/slices.csv: M1 measures per correctness, length, confidence bucket."""
    records = pd.DataFrame(
        {
            "correct": [s.correct for s in scores],
            "n_content": [s.n_content for s in scores],
            "confidence": [s.confidence for s in scores],
            "attention_flip": [float(s.attention_flip) for s in scores],
            "random_flip_rate": [s.random_flip_rate for s in scores],
            "attention_prob_shift": [s.attention_prob_shift for s in scores],
            "random_prob_shift": [s.random_prob_shift for s in scores],
            **{
                f"comprehensiveness_{m}_k3": [
                    s.comprehensiveness[m]["k3"] for s in scores
                ]
                for m in ("last_mean", "random", "ig")
            },
            "agreement_last_mean_spearman": [
                s.agreement["last_mean"][0] for s in scores
            ],
        }
    )
    return summarize(records, SLICE_MEANS, SLICE_MEDIANS)


def _mean(values: Sequence[float]) -> float:
    return round(float(np.nanmean(values)), 6)


def _per_draw(values: np.ndarray) -> tuple[float, ...]:
    padded = np.full(RANDOM_DRAWS, np.nan)
    padded[: len(values)] = values
    return tuple(float(v) for v in padded)


def _draw_std(per_example: Sequence[tuple[float, ...]]) -> float:
    """Std (ddof=1) across draws of the dataset-level mean for each draw."""
    per_draw = np.nanmean(np.asarray(per_example, dtype=float), axis=0)
    return round(float(np.std(per_draw, ddof=1)), 6)


def aggregate(scores: Sequence[ExampleScores]) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "accuracy": _mean([s.correct for s in scores]),
        "ablation_flip_rate": _mean([s.attention_flip for s in scores]),
        "ablation_mean_prob_shift": _mean([s.attention_prob_shift for s in scores]),
        "ablation_mean_margin_shift": _mean([s.attention_margin_shift for s in scores]),
        "random_ablation_flip_rate": _mean([s.random_flip_rate for s in scores]),
        "random_ablation_mean_prob_shift": _mean([s.random_prob_shift for s in scores]),
        "random_ablation_mean_margin_shift": _mean(
            [s.random_margin_shift for s in scores]
        ),
        "random_ablation_flip_rate_std": _draw_std(
            [s.random_draw_flips for s in scores]
        ),
        "random_ablation_mean_prob_shift_std": _draw_std(
            [s.random_draw_prob_shifts for s in scores]
        ),
        "rollout_last_layer_spearman_mean": _mean([s.rollout_spearman for s in scores]),
        "rollout_last_layer_top1_agreement": _mean(
            [s.rollout_top1_agrees for s in scores]
        ),
    }
    metrics["ig_mean_abs_delta"] = _mean([s.ig_delta for s in scores])
    relative = [s.ig_relative_delta for s in scores]
    metrics["ig_median_relative_delta"] = round(float(np.median(relative)), 6)
    metrics["ig_relative_delta_over_threshold_fraction"] = _mean(
        [r > RELATIVE_DELTA_THRESHOLD for r in relative]
    )
    table = slice_table(scores)
    for column, prefix in (
        ("attention_flip", "ablation_flip_rate"),
        ("random_flip_rate", "random_ablation_flip_rate"),
    ):
        by_bucket = headline(table, column)
        for bucket in ("correct", "incorrect"):
            metrics[f"{prefix}_{bucket}"] = by_bucket.get(bucket)  # None if absent
    metrics["attention_ig_spearman_mean"] = _mean([s.head0_ig_spearman for s in scores])
    for method in AGREEMENT_METHODS:
        rho_median, rho_iqr = median_iqr([s.agreement[method][0] for s in scores])
        tau_median, _ = median_iqr([s.agreement[method][1] for s in scores])
        metrics[f"agreement_{method}_spearman_median"] = round(rho_median, 6)
        metrics[f"agreement_{method}_spearman_iqr"] = round(rho_iqr, 6)
        metrics[f"agreement_{method}_kendall_median"] = round(tau_median, 6)
    for method in COMPREHENSIVENESS_METHODS:
        for k in K_VALUES:
            label = k_label(k)
            metrics[f"comprehensiveness_{method}_{label}"] = _mean(
                [s.comprehensiveness[method][label] for s in scores]
            )
    metrics.update(dict.fromkeys(NOT_IMPLEMENTED))
    assert tuple(metrics) == METRIC_NAMES
    return metrics


def layer_head_median(scores: Sequence[ExampleScores]) -> np.ndarray:
    stack = np.stack([s.layer_head_spearman for s in scores])
    with warnings.catch_warnings():  # a head can be NaN for every sentence
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.round(np.nanmedian(stack, axis=0), 6)


def save_figures(
    scores: Sequence[ExampleScores], worked: ForwardResult, out_dir: Path
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    last_layer = aggregate_attention(worked.attention, layer=-1, method="mean")
    figures = {
        "ablation_prob_shift.png": viz.plot_distributions(
            {
                "attention-guided": [s.attention_prob_shift for s in scores],
                "random token": [s.random_prob_shift for s in scores],
            },
            title="Drop in predicted-class probability after masking one token",
            xlabel="Probability shift (positive = less confident)",
        ),
        "ablation_margin_shift.png": viz.plot_distributions(
            {
                "attention-guided": [s.attention_margin_shift for s in scores],
                "random token": [s.random_margin_shift for s in scores],
            },
            title="Drop in logit margin after masking one token",
            xlabel="Margin shift (positive = less confident)",
        ),
        "rollout_vs_last_layer_spearman.png": viz.plot_distributions(
            {"Spearman": [s.rollout_spearman for s in scores]},
            title="[CLS] attention: rollout vs last-layer mean (content tokens)",
            xlabel="Spearman rank correlation",
        ),
        "worked_example_last_layer.png": viz.plot_attention_heatmap(
            last_layer, worked.tokens, title="Worked example: last layer mean"
        ),
        "worked_example_rollout.png": viz.plot_attention_heatmap(
            attention_rollout(worked.attention),
            worked.tokens,
            title="Worked example: attention rollout",
        ),
    }
    figures["spearman_by_method.png"] = viz.plot_distributions(
        {m: [s.agreement[m][0] for s in scores] for m in AGREEMENT_METHODS},
        title="Spearman between |IG| and [CLS] attention (content tokens)",
        xlabel="Spearman rank correlation per sentence",
    )
    figures["spearman_layer_head.png"] = viz.plot_layer_head_heatmap(
        layer_head_median(scores),
        title=f"Median Spearman(|IG|, [CLS] attention) per head (n={len(scores)})",
        colorbar_label="Median Spearman",
        center=0.0,
    )
    table = slice_table(scores)
    groups = [
        f"{s}: {b} (n={n})" for s, b, n in table[["slicing", "bucket", "n"]].values
    ]
    figures["slices_flip_rate.png"] = viz.plot_grouped_bars(
        groups,
        {
            "attention-guided": table["attention_flip"].tolist(),
            "random token": table["random_flip_rate"].tolist(),
        },
        title="Flip rate after masking one token, by slice (dev)",
        ylabel="Flip rate",
    )
    labels = [k_label(k) for k in K_VALUES]
    curves = {
        m: [_mean([s.comprehensiveness[m][k] for s in scores]) for k in labels]
        for m in COMPREHENSIVENESS_METHODS
    }
    figures["comprehensiveness_curve.png"] = viz.plot_curves(
        curves,
        labels,
        title=f"Comprehensiveness: masking the top-k tokens (n={len(scores)})",
        xlabel="Tokens masked (k tokens, or % of content tokens)",
        ylabel="Mean drop in P(predicted class)",
    )
    for name, figure in figures.items():
        figure.savefig(out_dir / name, dpi=110)
    return sorted(str(out_dir / name) for name in figures)


def evaluate(
    config: ExperimentConfig = EXPERIMENT_CONFIG,
    sample_size: int | None = None,
    out_dir: Path = Path("reports"),
) -> dict[str, Any]:
    started = time.perf_counter()
    track = config.track(TRACK)
    rows = sample_split(track, "dev", sample_size, config.partition_seed)
    model, tokenizer = load_track(TRACK, config)

    scores: list[ExampleScores] = []
    worked: ForwardResult | None = None
    for row in rows:
        result = forward_with_attention(
            model, tokenizer, row["sentence"], track.max_length
        )
        example = score_example(model, tokenizer, row, result, config.seed)
        if worked is None and example.correct:
            worked = result
        scores.append(example)
    if worked is None:
        raise RuntimeError("No correctly classified example to plot.")

    report = {
        "schema_version": SCHEMA_VERSION,
        "track": TRACK,
        "split": "dev",
        "n_examples": len(scores),
        "protocol": {
            "ablation_layer": ABLATION_LAYER,
            "ablation_head": ABLATION_HEAD,
            "random_draws": RANDOM_DRAWS,
            "ig_steps": IG_STEPS,
            "ig_baseline": "pad_non_special",
            "ig_relative_delta_threshold": RELATIVE_DELTA_THRESHOLD,
            "comprehensiveness_k": [k_label(k) for k in K_VALUES],
            "seed": config.seed,
            "partition_seed": config.partition_seed,
        },
        "provenance": {
            "model": track.model,
            "model_revision": track.model_revision,
            "dataset_revision": track.dataset_revision,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scipy": scipy.__version__,
        },
        "metrics": aggregate(scores),
        "not_implemented": list(NOT_IMPLEMENTED),
        "figures": save_figures(scores, worked, out_dir / "figures"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    per_head = {
        "statistic": "median over sentences of Spearman(|IG|, [CLS]-row attention)",
        "split": "dev",
        "n_examples": len(scores),
        "rows": "layer 1..L", "columns": "head 1..H",
        "median_spearman": layer_head_median(scores).tolist(),
    }  # fmt: skip
    slice_table(scores).to_csv(out_dir / "slices.csv", index=False)
    # The docs/protocol.md decision rule applied to dev: a preview, not a result.
    protocol_dev = {"split": "dev", **analyze_protocol(scores)}
    (out_dir / "protocol_dev.json").write_text(
        json.dumps(protocol_dev, indent=2) + "\n"
    )
    (out_dir / "agreement_layer_head.json").write_text(
        json.dumps(per_head, indent=2) + "\n"
    )
    (out_dir / "eval.json").write_text(json.dumps(report, indent=2) + "\n")
    # Provenance lives beside eval.json so eval.json stays byte-deterministic.
    meta = {
        "git": git_state().as_dict(),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (out_dir / "eval.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return report


def check_against_baseline(
    report: dict[str, Any], baseline_path: Path, tolerances_path: Path
) -> int:
    if not baseline_path.exists():
        print(
            f"\nNo baseline at {baseline_path}. A human creates it with "
            "`make baseline` after reviewing reports/eval.json."
        )
        return 2
    try:
        diffs = compare(
            report, load_json(baseline_path), load_tolerances(tolerances_path)
        )
    except ProtocolMismatchError as error:
        print(f"\nCannot compare with the baseline: {error}")
        return 2
    print("\n" + format_table(diffs))
    changed = [diff.name for diff in diffs if diff.changed]
    if not changed:
        print("\nAll metrics within tolerance of the baseline.")
        return 0
    if metric_change_approved():
        print(
            f"\n{len(changed)} metric(s) moved; PR is labelled "
            f"'{METRIC_CHANGE_LABEL}', so this is reported for human review, "
            "not failed."
        )
        return 0
    print(
        f"\nFAIL: {', '.join(changed)} moved beyond tolerance. If intended, "
        f"label the PR '{METRIC_CHANGE_LABEL}' and a human updates the baseline."
    )
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.evaluate")
    parser.add_argument(
        "--split",
        choices=["dev"],
        default="dev",
        help="only 'dev'; the held-out split is read by attnlab.final_eval only",
    )
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--baseline", type=Path, default=Path("evals/baseline.json"))
    parser.add_argument(
        "--tolerances", type=Path, default=Path("evals/tolerances.yaml")
    )
    args = parser.parse_args(argv)

    report = evaluate(sample_size=args.sample_size, out_dir=args.out_dir)
    print(f"wrote {args.out_dir / 'eval.json'} ({report['n_examples']} examples)")
    for name, value in report["metrics"].items():
        print(f"  {name:36s} {'not implemented' if value is None else value}")
    return check_against_baseline(report, args.baseline, args.tolerances)


if __name__ == "__main__":
    sys.exit(main())
