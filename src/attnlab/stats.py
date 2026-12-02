"""Paired percentile bootstrap over sentences (pure NumPy).

One resampling matrix is drawn once and reused for every statistic, so all
intervals in a report resample the *same* sentences: differences between a
variant and the random reference are paired by construction.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Statistic = Callable[..., np.ndarray]  # f(array, axis=...) -> reduced array


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float
    n: int  # non-NaN values behind the estimate

    def as_dict(self) -> dict[str, float | int]:
        return {
            "estimate": round(self.estimate, 6),
            "low": round(self.low, 6),
            "high": round(self.high, 6),
            "level": self.level,
            "n": self.n,
        }


def resample_indices(n: int, n_resamples: int, seed: int) -> np.ndarray:
    """``(n_resamples, n)`` row indices drawn with replacement."""
    if n < 1 or n_resamples < 1:
        raise ValueError("need at least one value and one resample")
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def bootstrap_ci(
    values: np.ndarray, indices: np.ndarray, statistic: Statistic, level: float
) -> Interval:
    """Point estimate and percentile interval of ``statistic`` (NaN-aware).

    ``statistic`` must ignore NaN (``np.nanmean``, ``np.nanmedian``): a value
    that is undefined for a sentence (e.g. a correlation over fewer than three
    tokens) is skipped, in the estimate and in every resample alike.
    """
    values = np.asarray(values, dtype=float)
    if indices.shape[1] != len(values):
        raise ValueError("indices were drawn for a different number of values")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    tail = (1 - level) / 2 * 100
    with warnings.catch_warnings():  # an all-NaN resample gives NaN, kept as is
        warnings.simplefilter("ignore", RuntimeWarning)
        estimate = float(statistic(values))
        replicates = statistic(values[indices], axis=1)
        low, high = np.nanpercentile(replicates, [tail, 100 - tail])
    return Interval(
        estimate=estimate,
        low=float(low),
        high=float(high),
        level=level,
        n=int(np.isfinite(values).sum()),
    )
