"""Invariants: attention rows sum to 1; rollout rows sum to 1."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from attnlab.attention import (
    aggregate_attention,
    attention_matrix,
    attention_rollout,
    scaled_dot_product_attention,
)
from attnlab.inference import to_attention_stack

ATOL = 1e-5


def random_stack(layers=3, heads=4, tokens=6, seed=0) -> np.ndarray:
    """A synthetic, row-stochastic attention stack."""
    logits = np.random.default_rng(seed).normal(size=(layers, heads, tokens, tokens))
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def assert_row_stochastic(matrix: np.ndarray) -> None:
    assert np.all(matrix >= 0)
    np.testing.assert_allclose(matrix.sum(axis=-1), 1.0, atol=ATOL)


# --- head aggregation ------------------------------------------------------


def test_single_head_and_mean_are_row_stochastic():
    stack = random_stack()
    assert_row_stochastic(attention_matrix(stack, layer=1, head=2))
    assert_row_stochastic(aggregate_attention(stack, layer=1, method="mean"))


def test_max_is_not_a_distribution():
    """Documented exception: max over heads keeps the strongest link per
    cell, so rows sum to >= 1. It is for display only."""
    stack = random_stack()
    maximum = aggregate_attention(stack, layer=0, method="max")
    assert np.all(maximum >= aggregate_attention(stack, layer=0, method="mean"))
    assert np.all(maximum.sum(axis=-1) >= 1.0 - ATOL)


def test_unknown_aggregation():
    with pytest.raises(ValueError, match="mean"):
        aggregate_attention(random_stack(), layer=0, method="median")


# --- rollout ----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_rollout_is_row_stochastic(seed):
    assert_row_stochastic(attention_rollout(random_stack(layers=12, seed=seed)))


def test_rollout_of_identity_attention_is_identity():
    stack = np.broadcast_to(np.eye(5), (4, 3, 5, 5))
    np.testing.assert_allclose(attention_rollout(stack), np.eye(5), atol=ATOL)


def test_rollout_of_one_layer_is_half_attention_half_residual():
    stack = random_stack(layers=1)
    expected = (stack[0].mean(axis=0) + np.eye(6)) / 2
    np.testing.assert_allclose(attention_rollout(stack), expected, atol=ATOL)


def test_rollout_matches_the_original_torch_implementation():
    """The NumPy port must equal the notebook's torch version (cell 26)."""
    stack = random_stack(layers=12, heads=12, tokens=9).astype(np.float32)
    attention = tuple(torch.from_numpy(layer[None]) for layer in stack)
    rollout = torch.eye(9)
    for layer_attention in attention:
        layer = layer_attention[0].mean(dim=0) + torch.eye(9)
        layer = layer / layer.sum(dim=-1, keepdim=True)
        rollout = layer @ rollout
    np.testing.assert_allclose(attention_rollout(stack), rollout.numpy(), atol=ATOL)


# --- toy scaled dot-product attention ---------------------------------------


def test_scaled_dot_product_attention_matches_torch():
    rng = np.random.default_rng(1)
    query, key, value = (rng.normal(size=s) for s in [(3, 4), (5, 4), (5, 6)])
    attended, weights = scaled_dot_product_attention(query, key, value)
    reference = torch.nn.functional.scaled_dot_product_attention(
        torch.from_numpy(query), torch.from_numpy(key), torch.from_numpy(value)
    )
    np.testing.assert_allclose(attended, reference.numpy(), atol=ATOL)
    assert weights.shape == (3, 5)
    assert_row_stochastic(weights)


# --- real model outputs ------------------------------------------------------


def test_bert_attention_rows_sum_to_one_and_ignore_padding(tiny_bert, tiny_tokenizer):
    batch = tiny_tokenizer(
        ["the film is very good .", "bad"], return_tensors="pt", padding=True
    )
    with torch.inference_mode():
        output = tiny_bert(**batch, output_attentions=True)
    mask = batch["attention_mask"].numpy().astype(bool)
    for row, real in enumerate(mask):
        stack = np.stack([layer[row].numpy() for layer in output.attentions])
        assert_row_stochastic(stack[..., real, :])  # real query rows only
        np.testing.assert_allclose(stack[..., real, :][..., ~real], 0.0, atol=ATOL)


def test_gpt2_attention_is_causal_and_row_stochastic(tiny_gpt2):
    input_ids = torch.tensor([[1, 5, 9, 3, 7, 2]])
    with torch.inference_mode():
        output = tiny_gpt2(input_ids, output_attentions=True)
    stack = to_attention_stack(output.attentions)
    assert stack.shape == (2, 2, 6, 6)
    assert_row_stochastic(stack)
    upper = np.triu(np.ones((6, 6), dtype=bool), k=1)
    np.testing.assert_allclose(stack[..., upper], 0.0, atol=ATOL)


def test_rollout_composes_upper_layers_on_the_left_hand_computed():
    """R = W2 @ W1 with W = (A + I) / 2; W1 @ W2 would give row 0 = [.5, .25, .25].

    W1 = [[.5,.5,0],[0,1,0],[0,0,1]],  W2 = [[.5,0,.5],[.5,.5,0],[0,.5,.5]]
    row 0 of W2 @ W1 = .5*W1[0] + .5*W1[2] = [.25, .25, .5], and so on.
    """
    a1 = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    a2 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    stack = np.stack([a1[None], a2[None]])  # (layers, heads, q, k)
    expected = np.array([[0.25, 0.25, 0.5], [0.25, 0.75, 0.0], [0.0, 0.5, 0.5]])
    np.testing.assert_allclose(attention_rollout(stack), expected, atol=ATOL)


def test_rollout_averages_heads_before_composing():
    a = np.array([[1, 0], [1, 0]], dtype=float)
    b = np.array([[0, 1], [0, 1]], dtype=float)
    two_heads = np.stack([np.stack([a, b])])  # one layer, heads average to 0.5
    expected = (np.full((2, 2), 0.5) + np.eye(2)) / 2
    np.testing.assert_allclose(attention_rollout(two_heads), expected, atol=ATOL)
