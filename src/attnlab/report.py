"""Render report drafts: ``python -m attnlab.report`` (``make report``).

Drafts in ``reports/drafts/*.md`` never contain hand-written numbers (rule R6
in scripts/check_rules.py). They contain placeholders, filled here from
``reports/eval.json``:

* ``{{accuracy}}`` or ``{{accuracy:.3f}}`` - a metric, with an optional
  Python format spec;
* ``{{n_examples}}``, ``{{protocol.ablation_head}}``,
  ``{{provenance.model_revision}}`` - any other field, by dotted path.
* ``{{sweep.top_heads.0.layer}}`` - list elements by 0-based position;
* ``{{final.primary.rollout.decision}}`` - a field of another result file,
  under its namespace: ``final`` (reports/final_eval.json), ``dev_protocol``
  (reports/protocol_dev.json), ``sweep`` (reports/sweep.json).

An unknown placeholder is an error, and a metric that is not implemented
renders as "n/a (not implemented)", so a draft can neither invent a value
nor silently drop one. Output goes to ``reports/rendered/``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from attnlab import viz

PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?::\s*([^}]*?))?\s*\}\}")
NOT_AVAILABLE = "n/a (not implemented)"
# Other result files, each under a namespace of its own.
SOURCES = {
    "final": Path("reports/final_eval.json"),
    "dev_protocol": Path("reports/protocol_dev.json"),
    "sweep": Path("reports/sweep.json"),
}


class UnknownPlaceholderError(KeyError):
    """A draft refers to a value that reports/eval.json does not contain."""


def lookup(report: Mapping[str, Any], key: str) -> Any:  # noqa: ANN401 - JSON value
    """A metric name, or a dotted path into the report."""
    metrics = report.get("metrics", {})
    if key in metrics:
        return metrics[key]
    value: Any = report
    for part in key.split("."):
        if isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]  # list element by 0-based position
        elif isinstance(value, Mapping) and part in value:
            value = value[part]
        else:
            raise UnknownPlaceholderError(key)
    return value


def _format(value: Any, spec: str | None) -> str:  # noqa: ANN401 - JSON value
    if value is None:
        return NOT_AVAILABLE
    if spec and isinstance(value, int | float):
        return format(value, spec)
    return str(value)


def render(text: str, report: Mapping[str, Any]) -> str:
    unknown = sorted(
        {
            match.group(1)
            for match in PLACEHOLDER.finditer(text)
            if not _known(report, match.group(1))
        }
    )
    if unknown:
        raise UnknownPlaceholderError(", ".join(unknown))
    return PLACEHOLDER.sub(
        lambda match: _format(lookup(report, match.group(1)), match.group(2)), text
    )


def _known(report: Mapping[str, Any], key: str) -> bool:
    try:
        lookup(report, key)
    except UnknownPlaceholderError:
        return False
    return True


def with_sources(
    report: Mapping[str, Any], sources: Mapping[str, Path]
) -> dict[str, Any]:
    """``report`` plus each existing source file under its namespace."""
    clash = sorted(set(sources) & set(report))
    if clash:
        raise ValueError(f"namespace(s) {clash} already used in eval.json")
    merged = dict(report)
    for name, path in sources.items():
        if path.exists():  # a missing source makes its placeholders unknown
            merged[name] = json.loads(path.read_text())
    return merged


VARIANT_LABELS = {
    "last_mean": "V1 last layer, mean",
    "last_max": "V2 last layer, max",
    "rollout": "V3 rollout",
    "head_l12h1": "V4 layer 12, head 1",
    "head_l11h11": "V5 layer 11, head 11",
}


def primary_figures(test: Mapping[str, Any]) -> dict[str, Figure]:
    """Interval charts of the primary test results (reports/final_eval.json)."""
    primary = test["primary"]
    level = f"{test['settings']['level']:.0%}"
    n = test["n_sentences"]
    figures = {}
    for name, key, title, xlabel, threshold in (
        (
            "test_aopc_minus_random.png",
            "aopc_minus_random",
            f"Masking test: gain over random ({level} intervals, test n={n})",
            "AOPC of the variant minus AOPC of random ranking",
            None,
        ),
        (
            "test_spearman_with_ig.png",
            "spearman_with_abs_ig_median",
            f"Agreement with Integrated Gradients ({level} intervals, test n={n})",
            "Median Spearman correlation with |IG| (dashed: threshold)",
            test["settings"]["spearman_threshold"],
        ),
    ):
        rows = [primary[variant][key] for variant in VARIANT_LABELS]
        figures[name] = viz.plot_intervals(
            list(VARIANT_LABELS.values()),
            [r["estimate"] for r in rows],
            [r["low"] for r in rows],
            [r["high"] for r in rows],
            title=title,
            xlabel=xlabel,
            threshold=threshold,
        )
    return figures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.report")
    parser.add_argument("--eval", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--drafts", type=Path, default=Path("reports/drafts"))
    parser.add_argument("--out", type=Path, default=Path("reports/rendered"))
    args = parser.parse_args(argv)

    if not args.eval.exists():
        print(f"{args.eval} not found: run `make eval` first.")
        return 2
    report = with_sources(json.loads(args.eval.read_text()), SOURCES)
    drafts = sorted(args.drafts.glob("*.md"))
    failed = False
    args.out.mkdir(parents=True, exist_ok=True)
    for draft in drafts:
        try:
            rendered = render(draft.read_text(), report)
        except UnknownPlaceholderError as error:
            print(f"FAIL {draft}: unknown placeholder(s) {error}")
            failed = True
            continue
        (args.out / draft.name).write_text(rendered)
        print(f"ok   {draft} -> {args.out / draft.name}")
    if "final" in report:
        (args.out / "figures").mkdir(parents=True, exist_ok=True)
        for name, figure in primary_figures(report["final"]).items():
            figure.savefig(args.out / "figures" / name, dpi=150)
            print(f"ok   figure -> {args.out / 'figures' / name}")
    print(f"rendered {len(drafts) - failed} of {len(drafts)} draft(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
