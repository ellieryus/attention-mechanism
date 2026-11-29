"""Plots built from plain arrays and tables.

Rules (enforced by tests/test_architecture.py):

* imports only NumPy, pandas and matplotlib - never torch, transformers,
  datasets, or the attnlab modules that load models or data;
* every function returns a ``matplotlib.figure.Figure`` and never calls
  ``plt.show()``, so the notebook displays it and Streamlit passes it to
  ``st.pyplot``.

Figures are created with ``Figure()`` rather than ``pyplot`` so they are not
registered in pyplot's global state (no double display, no memory build-up).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

CMAP = "magma"


def plot_dataset_summary(
    rows: Sequence[dict[str, Any]],
    text_key: str,
    label_key: str | None = None,
    label_names: Sequence[str] = (),
) -> Figure:
    """Histogram of text length and, optionally, label balance."""
    lengths = [len(row[text_key].split()) for row in rows if row[text_key].strip()]
    figure = Figure(figsize=(12, 4), layout="tight")
    axes = np.atleast_1d(figure.subplots(1, 2 if label_key else 1))
    axes[0].hist(lengths, bins=20, color="steelblue", edgecolor="white")
    axes[0].set_title("Text length distribution")
    axes[0].set_xlabel("Whitespace separated words")
    axes[0].set_ylabel("Examples")

    if label_key:
        counts = pd.Series([row[label_key] for row in rows]).value_counts()
        counts = counts.sort_index()
        names = [
            label_names[i] if i < len(label_names) else str(i) for i in counts.index
        ]
        axes[1].bar(names, counts.to_numpy(), color="darkorange")
        axes[1].set_title("Label distribution")
        axes[1].set_xlabel("Label")
        axes[1].set_ylabel("Examples")
    return figure


def plot_prediction_confidence(results: pd.DataFrame) -> Figure:
    """One bar per example; green if correct, red if wrong."""
    colors = ["seagreen" if correct else "firebrick" for correct in results["correct"]]
    figure = Figure(figsize=(8, 4), layout="tight")
    axis = figure.subplots()
    axis.bar(results.index, results["confidence"], color=colors)
    axis.set_title("Baseline confidence by example")
    axis.set_xlabel("Example index")
    axis.set_ylabel("Predicted probability")
    axis.set_ylim(0, 1)
    return figure


def plot_attention_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str] | None = None,
    title: str = "Attention",
    colorbar_label: str = "Attention weight",
    xlabel: str = "Key token",
    ylabel: str = "Query token",
) -> Figure:
    """Query-to-key heatmap. ``col_labels`` defaults to ``row_labels``."""
    col_labels = row_labels if col_labels is None else col_labels
    width = max(7, len(col_labels) * 0.45)
    height = max(3, min(7, len(row_labels) * 0.45))
    figure = Figure(figsize=(width, height), layout="tight")
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap=CMAP, aspect="auto")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_xticks(range(len(col_labels)), col_labels, rotation=90)
    axis.set_yticks(range(len(row_labels)), row_labels)
    figure.colorbar(image, ax=axis, label=colorbar_label)
    return figure


def plot_head_grid(
    layer_attention: np.ndarray,
    tokens: Sequence[str],
    layer: int,
    max_heads: int = 8,
) -> Figure:
    """Compare heads of one layer; ``layer_attention`` is ``(heads, q, k)``."""
    head_count = min(layer_attention.shape[0], max_heads)
    columns = min(4, head_count)
    rows = int(np.ceil(head_count / columns))
    figure = Figure(figsize=(4 * columns, 4 * rows), layout="tight")
    axes = np.atleast_1d(figure.subplots(rows, columns)).reshape(rows, columns)
    for head, axis in enumerate(axes.flat):
        if head >= head_count:
            axis.axis("off")
            continue
        axis.imshow(layer_attention[head], cmap=CMAP)
        axis.set_title(f"Layer {layer + 1}, head {head + 1}")
        axis.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=7)
        axis.set_yticks(range(len(tokens)), tokens, fontsize=7)
    return figure


def plot_probability_shift(
    original: Sequence[float] | np.ndarray,
    masked: Sequence[float] | np.ndarray,
    class_names: Sequence[str],
    masked_token: str,
) -> Figure:
    """Class probabilities before and after masking one token."""
    positions = np.arange(len(class_names))
    width = 0.38
    figure = Figure(figsize=(6, 4), layout="tight")
    axis = figure.subplots()
    axis.bar(
        positions - width / 2, original, width, label="original", color="slateblue"
    )
    axis.bar(positions + width / 2, masked, width, label="masked", color="darkorange")
    axis.set_xticks(positions, class_names)
    axis.set_title(f"Prediction before and after masking {masked_token!r}")
    axis.set_ylabel("Probability")
    axis.set_ylim(0, 1)
    axis.legend()
    return figure


def plot_distributions(
    series: Mapping[str, Sequence[float]],
    title: str,
    xlabel: str,
    bins: int = 30,
) -> Figure:
    """Overlaid histograms, one per named series (NaNs are dropped)."""
    figure = Figure(figsize=(7, 4), layout="tight")
    axis = figure.subplots()
    finite = {
        name: np.asarray(values, dtype=float)[np.isfinite(values)]
        for name, values in series.items()
    }
    non_empty = [values for values in finite.values() if len(values)]
    pooled = np.concatenate(non_empty) if non_empty else np.zeros(1)
    edges = np.histogram_bin_edges(pooled, bins).tolist()  # shared bins
    for name, values in finite.items():
        axis.hist(values, bins=edges, alpha=0.6, label=f"{name} (n={len(values)})")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Examples")
    axis.legend()
    return figure
