"""attnlab.slices: each slicing partitions the examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from attnlab.slices import buckets, headline, summarize


def records(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "correct": rng.random(n) < 0.8,
            "n_content": rng.integers(2, 6, n),  # many ties
            "confidence": rng.uniform(0.5, 1.0, n),
            "flip": rng.random(n) < 0.1,
            "rho": rng.uniform(-1, 1, n),
        }
    )


@pytest.mark.parametrize("seed", range(5))
def test_every_slicing_partitions_the_examples(seed):
    data = records(seed=seed)
    labels = buckets(data)
    assert labels.notna().to_numpy().all()
    table = summarize(data, ["flip"], medians=["rho"])
    for slicing in labels.columns:
        assert table[table["slicing"] == slicing]["n"].sum() == len(data)
    sizes = table[table["slicing"] == "length"]["n"].tolist()
    assert max(sizes) - min(sizes) <= 1  # rank-based terciles stay balanced


def test_boundaries_and_values():
    data = pd.DataFrame(
        {"correct": [True, False, True, True], "n_content": [1, 2, 3, 4],
         "confidence": [0.5, 0.9, 0.99, 1.0], "flip": [1.0, 0.0, 0.0, 1.0]}
    )  # fmt: skip
    labels = buckets(data)
    assert labels["confidence"].tolist() == [
        "0.50-0.90", "0.50-0.90", "0.90-0.99", "0.99-1.00",
    ]  # fmt: skip
    table = summarize(data, ["flip"])
    assert headline(table, "flip") == {
        "correct": pytest.approx(2 / 3),
        "incorrect": 0.0,
    }


def test_confidence_below_half_is_rejected():
    data = records()
    data.loc[0, "confidence"] = 0.4
    with pytest.raises(ValueError, match=r">= 0\.5"):
        buckets(data)
