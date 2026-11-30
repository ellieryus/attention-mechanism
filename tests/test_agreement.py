"""attnlab.agreement: rank correlations on aligned importance vectors."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from attnlab.agreement import kendall, median_iqr, spearman


@pytest.mark.parametrize("corr", [spearman, kendall])
def test_identical_gives_one_and_reversed_gives_minus_one(corr):
    x = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    assert corr(x, x) == pytest.approx(1.0)
    assert corr(x, -x) == pytest.approx(-1.0)
    assert corr(x, 10 * x + 3) == pytest.approx(1.0)  # ranks only


@pytest.mark.parametrize("corr", [spearman, kendall])
def test_misaligned_vectors_raise(corr):
    with pytest.raises(ValueError, match="aligned"):
        corr([0.1, 0.2, 0.3], [0.1, 0.2])


@pytest.mark.parametrize("corr", [spearman, kendall])
@pytest.mark.parametrize(
    ("a", "b"), [([1, 2], [2, 1]), ([1, 1, 1], [1, 2, 3]), ([1, 2, 3], [4, 4, 4])]
)
def test_undefined_cases_are_nan(corr, a, b):
    assert math.isnan(corr(a, b))


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 30).astype(float)  # many ties
    b = rng.random(30)
    assert spearman(a, b) == pytest.approx(spearmanr(a, b).statistic)  # type: ignore[attr-defined]


def test_median_iqr_skips_nan():
    assert median_iqr([1.0, 2.0, 3.0, 4.0, 5.0, float("nan")]) == (3.0, 2.0)
    assert all(math.isnan(v) for v in median_iqr([float("nan")]))
