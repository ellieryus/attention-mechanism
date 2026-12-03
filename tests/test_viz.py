"""Every plot takes plain arrays/tables and returns a Figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from attnlab import viz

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
        lambda: viz.plot_curves(
            {"a": [0.1, 0.2], "b": [0.0, 0.1]}, ["k1", "k3"], "t", "x", "y"
        ),
        lambda: viz.plot_layer_head_heatmap(
            np.random.default_rng(0).random((12, 12)), "t", "c"
        ),
        lambda: viz.plot_layer_head_heatmap(
            np.full((2, 3), np.nan), "t", "c", center=0.0
        ),
    ],
)
def test_plots_return_figures_without_touching_pyplot(build):
    before = plt.get_fignums()
    figure = build()
    assert isinstance(figure, Figure)
    assert plt.get_fignums() == before


def test_curves_plot_one_line_per_series_with_the_given_values():
    figure = viz.plot_curves(
        {"mean": [0.1, 0.3, 0.2], "random": [0.0, 0.1, 0.1]},
        ["k1", "k3", "k5"], "t", "x", "y",
    )  # fmt: skip
    lines = [
        line for line in figure.axes[0].lines if line.get_label() in {"mean", "random"}
    ]
    assert [np.asarray(line.get_ydata()).tolist() for line in lines] == [
        [0.1, 0.3, 0.2],
        [0.0, 0.1, 0.1],
    ]
    with pytest.raises(ValueError, match="2 values for 3"):
        viz.plot_curves({"bad": [0.1, 0.2]}, ["a", "b", "c"], "t", "x", "y")


def test_layer_head_heatmap_shows_the_matrix_with_one_based_labels():
    matrix = np.arange(6.0).reshape(2, 3)
    figure = viz.plot_layer_head_heatmap(matrix, "t", "c")
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), matrix)
    assert [t.get_text() for t in figure.axes[0].get_xticklabels()] == ["1", "2", "3"]
    with pytest.raises(ValueError, match="layers, heads"):
        viz.plot_layer_head_heatmap(np.zeros(3), "t", "c")


def test_grouped_bars_one_bar_per_group_and_series():
    figure = viz.plot_grouped_bars(
        ["a", "b", "c"], {"x": [0.1, 0.2, 0.3], "y": [0.0, 0.1, 0.2]}, "t", "y"
    )
    bars = [p for p in figure.axes[0].patches if isinstance(p, Rectangle)]
    heights = sorted(round(bar.get_height(), 6) for bar in bars)
    assert heights == [0.0, 0.1, 0.1, 0.2, 0.2, 0.3]
    with pytest.raises(ValueError, match="2 values for 3 groups"):
        viz.plot_grouped_bars(["a", "b", "c"], {"x": [1.0, 2.0]}, "t", "y")


def test_plot_intervals_checks_alignment_and_order():
    figure = viz.plot_intervals(["a", "b"], [0.1, -0.2], [0.0, -0.3], [0.2, -0.1],
                                title="t", xlabel="x", threshold=0.3)  # fmt: skip
    assert isinstance(figure, Figure)
    lines = [
        np.asarray(line.get_xdata())[0] for line in figure.axes[0].get_lines()[-2:]
    ]
    assert lines == [0.0, 0.3]  # zero line and threshold line
    with pytest.raises(ValueError, match="align"):
        viz.plot_intervals(["a"], [0.1, 0.2], [0.0], [0.2], title="t", xlabel="x")
    with pytest.raises(ValueError, match="inside"):
        viz.plot_intervals(["a"], [0.5], [0.0], [0.2], title="t", xlabel="x")
