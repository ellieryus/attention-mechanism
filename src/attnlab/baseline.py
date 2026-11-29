"""Compare an evaluation against the committed baseline.

The baseline (``evals/baseline.json``) is written by a human with
``make baseline``; agents are blocked from changing it. A metric that moves by
more than its tolerance (``evals/tolerances.yaml``) fails ``make eval``,
unless the pull request carries the ``metric-change`` label, in which case the
diff is printed for a human to judge.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

METRIC_CHANGE_LABEL = "metric-change"


class ProtocolMismatchError(ValueError):
    """The run and the baseline measured different things; no comparison."""


@dataclass(frozen=True)
class Tolerances:
    default: float
    per_metric: Mapping[str, float]

    def for_metric(self, name: str) -> float:
        return self.per_metric.get(name, self.default)


@dataclass(frozen=True)
class MetricDiff:
    name: str
    baseline: float | None
    current: float | None
    tolerance: float

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.current is None:
            return None
        return self.current - self.baseline

    @property
    def changed(self) -> bool:
        if self.baseline is None or self.current is None:
            return self.baseline is not self.current  # appeared or disappeared
        if math.isnan(self.baseline) or math.isnan(self.current):
            return math.isnan(self.baseline) != math.isnan(self.current)
        return abs(self.current - self.baseline) > self.tolerance


def load_tolerances(path: Path) -> Tolerances:
    raw = yaml.safe_load(path.read_text())
    return Tolerances(
        default=float(raw["default"]),
        per_metric={k: float(v) for k, v in (raw.get("metrics") or {}).items()},
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def compare(
    current: Mapping[str, Any], baseline: Mapping[str, Any], tolerances: Tolerances
) -> list[MetricDiff]:
    """One diff per metric present in either run."""
    for key in ("track", "split", "n_examples", "protocol"):
        if current.get(key) != baseline.get(key):
            raise ProtocolMismatchError(
                f"{key!r} differs: run={current.get(key)!r}, "
                f"baseline={baseline.get(key)!r}. Re-run with the baseline's "
                "settings, or have a human regenerate the baseline."
            )
    now, then = current["metrics"], baseline["metrics"]
    return [
        MetricDiff(name, then.get(name), now.get(name), tolerances.for_metric(name))
        for name in sorted({*now, *then})
    ]


def metric_change_approved(env: Mapping[str, str] = os.environ) -> bool:
    """True only inside GitHub Actions for a PR labelled ``metric-change``."""
    event_path = env.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).exists():
        return False
    event = json.loads(Path(event_path).read_text())
    labels = (event.get("pull_request") or {}).get("labels") or []
    return any(label.get("name") == METRIC_CHANGE_LABEL for label in labels)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.6f}"


def format_table(diffs: list[MetricDiff]) -> str:
    rows = [("metric", "baseline", "current", "delta", "tolerance", "status")]
    for diff in diffs:
        delta = diff.delta
        rows.append(
            (
                diff.name,
                _fmt(diff.baseline),
                _fmt(diff.current),
                "—" if delta is None else f"{delta:+.6f}",
                f"{diff.tolerance:g}",
                "CHANGED" if diff.changed else "ok",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    )
