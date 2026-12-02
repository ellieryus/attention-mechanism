"""attnlab.stats: paired percentile bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from attnlab.stats import bootstrap_ci, resample_indices


def test_constant_values_give_a_degenerate_interval():
    values = np.full(50, 0.25)
    interval = bootstrap_ci(values, resample_indices(50, 200, 0), np.nanmean, 0.99)
    assert (interval.estimate, interval.low, interval.high) == (0.25, 0.25, 0.25)


def test_interval_brackets_the_estimate_and_widens_with_level():
    values = np.random.default_rng(1).normal(0.1, 1.0, 300)
    indices = resample_indices(300, 2000, 42)
    narrow = bootstrap_ci(values, indices, np.nanmean, 0.90)
    wide = bootstrap_ci(values, indices, np.nanmean, 0.99)
    assert narrow.estimate == pytest.approx(values.mean())
    assert wide.low < narrow.low < narrow.estimate < narrow.high < wide.high
    # Normal theory: 99% half-width is about 2.58 standard errors.
    half_width = (wide.high - wide.low) / 2
    assert half_width == pytest.approx(2.576 * values.std() / np.sqrt(300), rel=0.15)


def test_same_seed_same_interval():
    values = np.random.default_rng(2).random(40)
    a = bootstrap_ci(values, resample_indices(40, 500, 7), np.nanmedian, 0.99)
    b = bootstrap_ci(values, resample_indices(40, 500, 7), np.nanmedian, 0.99)
    assert a == b


def test_nan_values_are_skipped_and_not_counted():
    values = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    interval = bootstrap_ci(values, resample_indices(5, 300, 0), np.nanmean, 0.9)
    assert interval.estimate == 3.0
    assert interval.n == 3
    assert 1.0 <= interval.low <= interval.high <= 5.0


def test_misuse_is_rejected():
    with pytest.raises(ValueError, match="different number"):
        bootstrap_ci(np.ones(4), resample_indices(5, 10, 0), np.nanmean, 0.9)
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci(np.ones(4), resample_indices(4, 10, 0), np.nanmean, 99)
    with pytest.raises(ValueError, match="at least one"):
        resample_indices(0, 10, 0)
