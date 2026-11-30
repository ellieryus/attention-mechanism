"""attnlab.sweep: every head follows the attention_guided_ablation rule."""

from __future__ import annotations

import numpy as np
import pytest

from attnlab.ablation import attention_guided_ablation
from attnlab.inference import forward_with_attention
from attnlab.sweep import sweep_example, top_heads

TEXT = "the film is not very good ."


def test_each_head_matches_attention_guided_ablation(tiny_bert, tiny_tokenizer):
    result = forward_with_attention(tiny_bert, tiny_tokenizer, TEXT, 64)
    swept = sweep_example(tiny_bert, tiny_tokenizer, result, seed=42, idx=0)
    layers, heads = result.attention.shape[:2]
    assert swept.flips.shape == (layers, heads)
    for layer in range(layers):
        for head in range(heads):
            single = attention_guided_ablation(
                tiny_bert, tiny_tokenizer, TEXT, layer=layer, head=head, max_length=64
            )
            prediction = int(np.argmax(single.original_probabilities))
            flipped = int(np.argmax(single.masked_probabilities)) != prediction
            assert swept.flips[layer, head] == flipped
            drop = (
                single.original_probabilities[prediction]
                - single.masked_probabilities[prediction]
            )
            assert swept.prob_shift[layer, head] == pytest.approx(drop, abs=1e-5)


def test_random_baseline_is_seeded(tiny_bert, tiny_tokenizer):
    result = forward_with_attention(tiny_bert, tiny_tokenizer, TEXT, 64)
    a = sweep_example(tiny_bert, tiny_tokenizer, result, seed=42, idx=3)
    b = sweep_example(tiny_bert, tiny_tokenizer, result, seed=42, idx=3)
    assert a.random_flip_rate == b.random_flip_rate
    assert 0.0 <= a.random_flip_rate <= 1.0


def test_top_heads_are_one_based_and_ordered():
    rates = np.array([[0.1, 0.4], [0.4, 0.2]])
    assert top_heads(rates, n=3) == [
        {"layer": 1, "head": 2, "flip_rate": 0.4},
        {"layer": 2, "head": 1, "flip_rate": 0.4},
        {"layer": 2, "head": 2, "flip_rate": 0.2},
    ]
