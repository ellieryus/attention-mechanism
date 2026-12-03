"""The single entry point allowed to read the held-out test split.

``python -m attnlab.final_eval`` (``make final-eval``) applies the frozen
protocol of docs/protocol.md to the BERT SST-2 test pool, once:

- it refuses to run until docs/protocol.md says ``Status: FROZEN``;
- it refuses to overwrite an existing ``final_eval.json``; the determinism
  re-run goes to a different ``--out-dir`` and is compared with ``cmp``.

Scoring is ``attnlab.evaluate.score_example`` and the analysis is
``attnlab.protocol.analyze``: the same code that produced the dev preview
(``reports/protocol_dev.json``). Every read of the test split anywhere else in
the code base raises ``TestSplitAccessError``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from attnlab.config import EXPERIMENT_CONFIG, ExperimentConfig
from attnlab.data import prepare_datasets
from attnlab.evaluate import TRACK, ExampleScores, score_example
from attnlab.gitstate import git_state
from attnlab.inference import forward_with_attention
from attnlab.models import load_track
from attnlab.protocol import PROTOCOL_DOC, analyze, is_frozen

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

RESULT_FILE = "final_eval.json"


class ProtocolNotFrozenError(RuntimeError):
    pass


def load_test_rows(
    config: ExperimentConfig = EXPERIMENT_CONFIG,
) -> dict[str, list[dict[str, Any]]]:
    """Return the full held-out pool for every track."""
    return prepare_datasets(config, split="test", allow_test=True)


def score_rows(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[dict[str, Any]],
    max_length: int,
    seed: int,
) -> list[ExampleScores]:
    """Per-sentence scores, exactly as ``make eval`` computes them on dev."""
    scores = []
    for row in rows:
        result = forward_with_attention(model, tokenizer, row["sentence"], max_length)
        scores.append(score_example(model, tokenizer, row, result, seed))
    return scores


def build_report(
    scores: Sequence[ExampleScores], config: ExperimentConfig
) -> dict[str, Any]:
    track = config.track(TRACK)
    return {
        "track": TRACK,
        "split": "test",
        "accuracy": round(sum(s.correct for s in scores) / len(scores), 6),
        "provenance": {
            "model": track.model,
            "model_revision": track.model_revision,
            "seed": config.seed,
            "partition_seed": config.partition_seed,
        },
        **analyze(scores),
    }


def run(
    config: ExperimentConfig = EXPERIMENT_CONFIG,
    out_dir: Path = Path("reports"),
    protocol_doc: Path = PROTOCOL_DOC,
) -> dict[str, Any]:
    if not is_frozen(protocol_doc):
        raise ProtocolNotFrozenError(
            f"{protocol_doc} is not FROZEN: the owner freezes the protocol first"
        )
    out_path = out_dir / RESULT_FILE
    if out_path.exists():
        raise FileExistsError(
            f"{out_path} exists: the test split is evaluated once. "
            "For the determinism re-run, pass a different --out-dir."
        )
    # Record the tree before writing: the new result file itself is uncommitted.
    state = git_state()
    track = config.track(TRACK)
    rows = load_test_rows(config)[TRACK]
    model, tokenizer = load_track(TRACK, config)
    scores = score_rows(model, tokenizer, rows, track.max_length, config.seed)
    report = build_report(scores, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    meta = {"git": state.as_dict()}
    (out_dir / "final_eval.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.final_eval")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    try:
        report = run(out_dir=args.out_dir)
    except (ProtocolNotFrozenError, FileExistsError) as error:
        print(f"final_eval: {error}", file=sys.stderr)
        return 2
    print(f"wrote {args.out_dir / RESULT_FILE} ({report['n_sentences']} test rows)")
    for variant, result in report["primary"].items():
        print(f"  {variant:12s} {result['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
