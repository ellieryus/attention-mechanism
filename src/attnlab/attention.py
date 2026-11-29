"""Pure attention math on NumPy arrays. No models, no data, no PyTorch.

A *stack* is one example's attention, shaped ``(layers, heads, query, key)``.
Each ``stack[l, h]`` is row-stochastic: row ``i`` is how query token ``i``
distributes its attention over key tokens, so it sums to 1.
"""

from __future__ import annotations

import numpy as np

AGGREGATION_METHODS = ("mean", "max")


def scaled_dot_product_attention(
    query: np.ndarray, key: np.ndarray, value: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``softmax(Q K^T / sqrt(d_k)) V``; returns ``(attended_values, weights)``."""
    scores = query @ key.swapaxes(-2, -1) / np.sqrt(query.shape[-1])
    scores = scores - scores.max(axis=-1, keepdims=True)  # numerical stability
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ value, weights


def attention_matrix(stack: np.ndarray, layer: int, head: int) -> np.ndarray:
    """One ``(query, key)`` matrix for a single layer and head."""
    return stack[layer, head]


def aggregate_attention(stack: np.ndarray, layer: int, method: str) -> np.ndarray:
    """Combine the heads of one layer.

    ``"mean"`` keeps rows summing to 1. ``"max"`` takes the strongest head per
    cell, so its rows do NOT sum to 1: it is a visual aid, not a distribution.
    """
    heads = stack[layer]
    if method == "mean":
        return heads.mean(axis=0)
    if method == "max":
        return heads.max(axis=0)
    raise ValueError(f"method must be one of {AGGREGATION_METHODS}, got {method!r}")


def attention_rollout(stack: np.ndarray) -> np.ndarray:
    """Attention rollout (Abnar & Zuidema, 2020).

    For each layer: average the heads, add the identity for the residual
    connection, renormalise rows, then compose with the layers below
    (``R = A_L ... A_2 A_1``). Rows of the result sum to 1.
    """
    sequence_length = stack.shape[-1]
    identity = np.eye(sequence_length)
    rollout = identity
    for layer_attention in stack:
        with_residual = layer_attention.mean(axis=0) + identity
        with_residual = with_residual / with_residual.sum(axis=-1, keepdims=True)
        rollout = with_residual @ rollout
    return rollout
