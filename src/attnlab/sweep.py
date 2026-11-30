"""Layer x head ablation sweep: ``python -m attnlab.sweep`` (``make sweep``).

For every (layer, head), mask the token that head's [CLS] row attends to most
and record whether the prediction flips: the same rule as
``attention_guided_ablation``, run for all heads on the same dev rows, next to
the random-token baseline on those rows. Writes ``reports/sweep.json`` and
``reports/figures/ablation_layer_head.png``.

Not part of ``make eval``: it is slower and only informs the protocol. Picking
"the best head" from these rows is selection on dev data; the frozen protocol
(docs/protocol.md) decides how that choice is tested on held-out data.

Cost: one forward pass with attention per sentence, plus one masked pass per
*distinct* selected position (many heads pick the same token), batched.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")

import numpy as np

from attnlab import viz
from attnlab.ablation import (
    masked_logits,
    random_positions,
    select_ablation_index,
    special_mask,
)
from attnlab.config import EXPERIMENT_CONFIG, ExperimentConfig
from attnlab.data import sample_split
from attnlab.inference import ForwardResult, forward_with_attention
from attnlab.models import load_track

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

TRACK = "bert_sst2"
DEFAULT_SAMPLE = 100
RANDOM_DRAWS = 5
TOP = 5


@dataclass(frozen=True)
class HeadSweep:
    flips: np.ndarray  # (layers, heads) bool
    prob_shift: np.ndarray  # (layers, heads) drop in P(predicted class)
    random_flip_rate: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def sweep_example(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    result: ForwardResult,
    seed: int,
    idx: int,
) -> HeadSweep:
    """Flip and probability shift for every (layer, head) on one sentence."""
    special = special_mask(tokenizer, result.input_ids)
    layers, heads = result.attention.shape[:2]
    chosen = np.array(
        [
            [select_ablation_index(result.attention[layer, head, 0], special)
             for head in range(heads)]
            for layer in range(layers)
        ]
    )  # fmt: skip
    distinct = sorted(set(chosen.flatten().tolist()))
    drawn = random_positions(special, RANDOM_DRAWS, np.random.default_rng([seed, idx]))
    logits = masked_logits(model, tokenizer, result.input_ids, [*distinct, *drawn])
    prediction = result.prediction
    flipped = logits.argmax(axis=-1) != prediction
    shift = result.probabilities[prediction] - _softmax(logits)[:, prediction]
    row = {position: i for i, position in enumerate(distinct)}
    lookup = np.vectorize(row.__getitem__)(chosen)
    return HeadSweep(
        flips=flipped[lookup],
        prob_shift=shift[lookup],
        random_flip_rate=float(flipped[len(distinct) :].mean()),
    )


def top_heads(flip_rate: np.ndarray, n: int = TOP) -> list[dict[str, float | int]]:
    """Highest flip rates, 1-based layer/head (ties: lower layer, then head)."""
    order = sorted(np.ndindex(flip_rate.shape), key=lambda lh: (-flip_rate[lh], lh))
    return [
        {"layer": layer + 1, "head": head + 1,
         "flip_rate": round(float(flip_rate[layer, head]), 6)}
        for layer, head in order[:n]
    ]  # fmt: skip


def run(
    config: ExperimentConfig = EXPERIMENT_CONFIG,
    sample_size: int = DEFAULT_SAMPLE,
    out_dir: Path = Path("reports"),
) -> dict[str, object]:
    track = config.track(TRACK)
    rows = sample_split(track, "dev", sample_size, config.partition_seed)
    model, tokenizer = load_track(TRACK, config)
    results = []
    for row in rows:
        forward = forward_with_attention(
            model, tokenizer, row["sentence"], track.max_length
        )
        results.append(
            sweep_example(model, tokenizer, forward, config.seed, int(row["idx"]))
        )
    flip_rate = np.mean([r.flips for r in results], axis=0)
    prob_shift = np.mean([r.prob_shift for r in results], axis=0)
    random_rate = float(np.mean([r.random_flip_rate for r in results]))
    report: dict[str, object] = {
        "track": TRACK,
        "split": "dev",
        "n_examples": len(results),
        "protocol": {
            "rule": "mask top [CLS]-attended non-special token per head",
            "random_draws": RANDOM_DRAWS,
            "seed": config.seed,
            "partition_seed": config.partition_seed,
        },
        "random_flip_rate": round(random_rate, 6),
        "flip_rate": np.round(flip_rate, 6).tolist(),
        "mean_prob_shift": np.round(prob_shift, 6).tolist(),
        "top_heads": top_heads(flip_rate),
        "heads_above_random": int((flip_rate > random_rate).sum()),
    }
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    viz.plot_layer_head_heatmap(
        flip_rate,
        title=f"Flip rate when masking each head's top token (n={len(results)}, dev)",
        colorbar_label="Flip rate",
    ).savefig(out_dir / "figures" / "ablation_layer_head.png", dpi=110)
    (out_dir / "sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.sweep")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    report = run(sample_size=args.sample_size, out_dir=args.out_dir)
    print(f"wrote {args.out_dir / 'sweep.json'} ({report['n_examples']} dev examples)")
    print(f"random-token flip rate: {report['random_flip_rate']}")
    print(f"heads above random: {report['heads_above_random']}/144")
    for top in report["top_heads"]:  # type: ignore[union-attr]
        print(
            f"  layer {top['layer']:2d} head {top['head']:2d}  flip {top['flip_rate']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
