"""Rank agreement between two per-token importance vectors (pure NumPy/SciPy).

Used to ask whether attention ranks tokens the way Integrated Gradients does.
Both vectors must already be aligned (same tokens, same order, special
tokens removed); a length mismatch is an error, never silently truncated.
Undefined correlations (fewer than 3 tokens, or a constant vector) are NaN
and are skipped by the summaries.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import kendalltau, rankdata

MIN_TOKENS = 3


def _check(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"vectors must be 1-D and aligned: {a.shape} vs {b.shape}")
    return len(a) >= MIN_TOKENS and np.ptp(a) > 0 and np.ptp(b) > 0


def spearman(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Spearman's rho: Pearson correlation of average ranks (ties averaged)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not _check(a, b):
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def kendall(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Kendall's tau-b (accounts for ties)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not _check(a, b):
        return float("nan")
    return float(kendalltau(a, b).statistic)  # type: ignore[attr-defined]


def median_iqr(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Median and interquartile range of the finite values (NaN if none)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return float("nan"), float("nan")
    q1, median, q3 = np.percentile(finite, [25, 50, 75])
    return float(median), float(q3 - q1)
