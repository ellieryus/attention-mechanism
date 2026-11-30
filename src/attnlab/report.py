"""Render report drafts: ``python -m attnlab.report`` (``make report``).

Drafts in ``reports/drafts/*.md`` never contain hand-written numbers (rule R6
in scripts/check_rules.py). They contain placeholders, filled here from
``reports/eval.json``:

* ``{{accuracy}}`` or ``{{accuracy:.3f}}`` - a metric, with an optional
  Python format spec;
* ``{{n_examples}}``, ``{{protocol.ablation_head}}``,
  ``{{provenance.model_revision}}`` - any other field, by dotted path.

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

PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?::\s*([^}]*?))?\s*\}\}")
NOT_AVAILABLE = "n/a (not implemented)"


class UnknownPlaceholderError(KeyError):
    """A draft refers to a value that reports/eval.json does not contain."""


def lookup(report: Mapping[str, Any], key: str) -> Any:  # noqa: ANN401 - JSON value
    """A metric name, or a dotted path into the report."""
    metrics = report.get("metrics", {})
    if key in metrics:
        return metrics[key]
    value: Any = report
    for part in key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise UnknownPlaceholderError(key)
        value = value[part]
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m attnlab.report")
    parser.add_argument("--eval", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--drafts", type=Path, default=Path("reports/drafts"))
    parser.add_argument("--out", type=Path, default=Path("reports/rendered"))
    args = parser.parse_args(argv)

    if not args.eval.exists():
        print(f"{args.eval} not found: run `make eval` first.")
        return 2
    report = json.loads(args.eval.read_text())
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
    print(f"rendered {len(drafts) - failed} of {len(drafts)} draft(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
