"""Every plot takes plain arrays/tables and returns a Figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from attnlab import viz  # noqa: E402

TOKENS = ["[CLS]", "good", "film", "[SEP]"]
MATRIX = np.full((4, 4), 0.25)


@pytest.mark.parametrize(
    "build",
    [
        lambda: viz.plot_dataset_summary(
            [{"sentence": "a b", "label": 0}, {"sentence": "c", "label": 1}],
            text_key="sentence",
            label_key="label",
            label_names=("negative", "positive"),
        ),
        lambda: viz.plot_dataset_summary([{"text": "a b c"}], text_key="text"),
        lambda: viz.plot_prediction_confidence(
            pd.DataFrame({"confidence": [0.9, 0.6], "correct": [True, False]})
        ),
        lambda: viz.plot_attention_heatmap(MATRIX, TOKENS, title="t"),
        lambda: viz.plot_attention_heatmap(
            np.ones((3, 5)) / 5, ["q1", "q2", "q3"], [f"k{i}" for i in range(5)]
        ),
        lambda: viz.plot_head_grid(np.stack([MATRIX] * 3), TOKENS, layer=0),
        lambda: viz.plot_probability_shift(
            [0.1, 0.9], [0.4, 0.6], ["negative", "positive"], "good"
        ),
    ],
)
def test_plots_return_figures_without_touching_pyplot(build):
    before = plt.get_fignums()
    figure = build()
    assert isinstance(figure, Figure)
    assert plt.get_fignums() == before
