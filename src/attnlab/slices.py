"""Slice per-example results by correctness, length and confidence.

Pure pandas: takes one record per example, returns one row per (slicing,
bucket). Every slicing partitions the examples: each example lands in
exactly one bucket of each slicing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

CONFIDENCE_EDGES = (0.5, 0.9, 0.99, 1.0)
CONFIDENCE_LABELS = ("0.50-0.90", "0.90-0.99", "0.99-1.00")
LENGTH_LABELS = ("short", "medium", "long")


def buckets(records: pd.DataFrame) -> pd.DataFrame:
    """Bucket labels per example: columns correctness, length, confidence."""
    if (records["confidence"] < CONFIDENCE_EDGES[0]).any():
        raise ValueError("binary confidence is the max probability, so >= 0.5")
    # Rank first so ties cannot leave a tercile empty or uneven.
    ranks = records["n_content"].rank(method="first")
    return pd.DataFrame(
        {
            "correctness": np.where(records["correct"], "correct", "incorrect"),
            "length": pd.Series(
                pd.qcut(ranks, 3, labels=list(LENGTH_LABELS)), index=records.index
            ).astype(str),
            "confidence": pd.Series(
                pd.cut(
                    records["confidence"],
                    bins=list(CONFIDENCE_EDGES),
                    labels=list(CONFIDENCE_LABELS),
                    include_lowest=True,
                ),
                index=records.index,
            ).astype(str),
        },
        index=records.index,
    )


def summarize(
    records: pd.DataFrame, columns: Sequence[str], medians: Sequence[str] = ()
) -> pd.DataFrame:
    """Mean of ``columns`` (median of ``medians``) per bucket of each slicing."""
    labels = buckets(records)
    rows = []
    for slicing in labels.columns:
        for bucket, members in records.groupby(labels[slicing], sort=True):
            row: dict[str, object] = {
                "slicing": slicing,
                "bucket": bucket,
                "n": len(members),
            }
            row.update({c: round(float(members[c].mean()), 6) for c in columns})
            row.update({c: round(float(members[c].median()), 6) for c in medians})
            rows.append(row)
    return pd.DataFrame(rows)


def headline(table: pd.DataFrame, column: str) -> Mapping[str, float]:
    """``{bucket: value}`` of ``column`` for the correctness slicing."""
    part = table[table["slicing"] == "correctness"]
    return dict(zip(part["bucket"], part[column], strict=True))
