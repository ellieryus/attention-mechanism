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


def plot_curves(
    curves: Mapping[str, Sequence[float]],
    x_labels: Sequence[str],
    title: str,
    xlabel: str,
    ylabel: str,
) -> Figure:
    """One line per named series over shared categorical x positions."""
    figure = Figure(figsize=(7, 4), layout="tight")
    axis = figure.subplots()
    positions = np.arange(len(x_labels))
    for name, values in curves.items():
        if len(values) != len(x_labels):
            raise ValueError(f"{name}: {len(values)} values for {len(x_labels)} x")
        axis.plot(positions, values, marker="o", label=name)
    axis.set_xticks(positions, list(x_labels))
    axis.axhline(0, color="grey", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.legend()
    return figure


def plot_layer_head_heatmap(
    matrix: np.ndarray, title: str, colorbar_label: str, center: float | None = None
) -> Figure:
    """A ``(layers, heads)`` grid of values, layer 1 at the top."""
    if matrix.ndim != 2:
        raise ValueError("matrix must be (layers, heads)")
    figure = Figure(figsize=(7, 5.5), layout="tight")
    axis = figure.subplots()
    finite = matrix[np.isfinite(matrix)]
    kwargs: dict[str, float | str] = {"cmap": "viridis"}
    if center is not None and finite.size:
        spread = float(np.max(np.abs(finite - center))) or 1.0
        kwargs = {"cmap": "coolwarm", "vmin": center - spread, "vmax": center + spread}
    image = axis.imshow(matrix, aspect="auto", **kwargs)  # type: ignore[arg-type]
    layers, heads = matrix.shape
    axis.set_xticks(range(heads), [str(h + 1) for h in range(heads)])
    axis.set_yticks(range(layers), [str(layer + 1) for layer in range(layers)])
    axis.set_xlabel("Head")
    axis.set_ylabel("Layer")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label=colorbar_label)
    return figure


def plot_grouped_bars(
    groups: Sequence[str],
    series: Mapping[str, Sequence[float]],
    title: str,
    ylabel: str,
) -> Figure:
    """Side-by-side bars: one group per x position, one bar per series."""
    figure = Figure(figsize=(9, 4), layout="tight")
    axis = figure.subplots()
    positions = np.arange(len(groups))
    width = 0.8 / max(len(series), 1)
    for i, (name, values) in enumerate(series.items()):
        if len(values) != len(groups):
            raise ValueError(f"{name}: {len(values)} values for {len(groups)} groups")
        offset = (i - (len(series) - 1) / 2) * width
        axis.bar(positions + offset, values, width, label=name)
    axis.set_xticks(positions, list(groups), rotation=30, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.legend()
    return figure


def plot_intervals(
    labels: Sequence[str],
    estimates: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    title: str,
    xlabel: str,
    threshold: float | None = None,
) -> Figure:
    """Point estimates with interval bars, one row per label, top to bottom.

    A vertical line marks zero; ``threshold`` adds a dashed line (e.g. a
    pre-registered cut-off).
    """
    if not len(labels) == len(estimates) == len(lows) == len(highs):
        raise ValueError("labels, estimates, lows and highs must align")
    if any(
        lo > est or est > hi for lo, est, hi in zip(lows, estimates, highs, strict=True)
    ):
        raise ValueError("every estimate must lie inside its interval")
    figure = Figure(figsize=(7, 0.6 * len(labels) + 1.4), layout="tight")
    axis = figure.subplots()
    rows = np.arange(len(labels))[::-1]
    estimate = np.asarray(estimates, dtype=float)
    errors = np.vstack([estimate - np.asarray(lows), np.asarray(highs) - estimate])
    axis.errorbar(estimate, rows, xerr=errors, fmt="o", capsize=4, color="black")
    axis.axvline(0.0, color="grey", linewidth=1)
    if threshold is not None:
        axis.axvline(threshold, color="grey", linestyle="--", linewidth=1)
    axis.set_yticks(rows, list(labels))
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    return figure
