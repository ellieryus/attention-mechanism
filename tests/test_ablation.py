"""Invariant: ablation never masks a special token."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from attnlab.ablation import (
    attention_guided_ablation,
    comprehensiveness,
    k_label,
    masked_logits,
    masked_logits_sets,
    random_positions,
    random_token_ablation,
    resolve_k,
    select_ablation_index,
    top_k_positions,
)
from attnlab.inference import forward_with_attention

from .conftest import make_tiny_tokenizer


def test_special_tokens_are_skipped_even_with_the_highest_score():
    # [CLS] and [SEP] get the most attention, as they often do in BERT.
    scores = [0.50, 0.05, 0.10, 0.05, 0.30]
    special = [True, False, False, False, True]
    assert select_ablation_index(scores, special) == 2


@pytest.mark.parametrize("seed", range(20))
def test_selection_is_never_special_on_random_inputs(seed):
    rng = np.random.default_rng(seed)
    length = int(rng.integers(3, 30))
    special = rng.random(length) < 0.3
    special[0] = special[-1] = True  # [CLS] ... [SEP]
    special[int(rng.integers(1, length - 1))] = False  # at least one content token
    scores = rng.random(length)
    index = select_ablation_index(scores, special)
    assert not special[index]
    assert scores[index] == max(
        s for s, sp in zip(scores, special, strict=True) if not sp
    )


def test_only_special_tokens_raises_a_clear_error():
    with pytest.raises(ValueError, match="No non-special token"):
        select_ablation_index([0.5, 0.5], [True, True])


def test_ablation_masks_exactly_one_content_token(tiny_bert, tiny_tokenizer):
    seen = []

    def recording_model(**inputs):
        seen.append(inputs["input_ids"][0].clone())
        return tiny_bert(**inputs)

    result = attention_guided_ablation(
        recording_model, tiny_tokenizer, "the film is not very good ."
    )
    original, masked = seen
    changed = (original != masked).nonzero().flatten().tolist()
    assert changed == [result.selected_index]
    assert masked[result.selected_index] == tiny_tokenizer.mask_token_id
    assert original[result.selected_index] not in tiny_tokenizer.all_special_ids
    assert result.selected_token not in tiny_tokenizer.all_special_tokens
    np.testing.assert_allclose(result.original_probabilities.sum(), 1.0, atol=1e-6)


def test_empty_text_raises_instead_of_crashing(tiny_bert, tiny_tokenizer):
    with pytest.raises(ValueError, match="No non-special token"):
        attention_guided_ablation(tiny_bert, tiny_tokenizer, "")


def test_tokenizer_without_mask_token_is_rejected(tiny_bert):
    no_mask = make_tiny_tokenizer()
    no_mask.mask_token = None  # like GPT-2
    with pytest.raises(ValueError, match="BERT-only"):
        attention_guided_ablation(tiny_bert, no_mask, "the film")


@pytest.mark.parametrize("seed", range(50))
def test_random_positions_are_never_special_and_distinct(seed):
    rng = np.random.default_rng(seed)
    length = int(rng.integers(3, 30))
    special = rng.random(length) < 0.4
    special[0] = special[-1] = True
    special[int(rng.integers(1, length - 1))] = False
    drawn = random_positions(special, 5, np.random.default_rng([seed, 1]))
    assert len(drawn) == min(5, int((~special).sum()))
    assert len(set(drawn)) == len(drawn)
    assert not special[drawn].any()


def test_random_positions_same_seed_same_tokens_and_seeds_differ():
    special = [True, *[False] * 12, True]
    draw = lambda seed: random_positions(special, 3, np.random.default_rng(seed))  # noqa: E731
    assert draw(7) == draw(7)
    assert len({tuple(draw(seed)) for seed in range(10)}) > 1


def test_random_positions_without_content_raises():
    with pytest.raises(ValueError, match="No non-special token"):
        random_positions([True, True], 1, np.random.default_rng(0))


def test_random_token_ablation_masks_one_content_token(tiny_bert, tiny_tokenizer):
    text = "the film is not very good ."
    first = random_token_ablation(tiny_bert, tiny_tokenizer, text, seed=3)
    again = random_token_ablation(tiny_bert, tiny_tokenizer, text, seed=3)
    assert first.selected_index == again.selected_index
    assert first.selected_token not in tiny_tokenizer.all_special_tokens
    np.testing.assert_array_equal(first.masked_logits, again.masked_logits)
    chosen = {
        random_token_ablation(tiny_bert, tiny_tokenizer, text, seed=s).selected_index
        for s in range(15)
    }
    assert len(chosen) > 1


@pytest.mark.parametrize(
    ("k", "n", "expected"),
    [(0, 9, 0), (1, 9, 1), (5, 3, 3), (0.1, 9, 1), (0.2, 9, 2), (0.2, 20, 4),
     (0.1, 0, 0), (1.0, 7, 7)],
)  # fmt: skip
def test_resolve_k(k, n, expected):
    assert resolve_k(k, n) == expected


def test_k_labels_and_invalid_k():
    assert [k_label(k) for k in (1, 5, 0.1, 0.2)] == ["k1", "k5", "k10pct", "k20pct"]
    with pytest.raises(ValueError, match="k must be"):
        resolve_k(-1, 5)
    with pytest.raises(ValueError, match="fractional"):
        resolve_k(1.5, 5)


def test_top_k_skips_special_and_breaks_ties_by_position():
    scores = [9.0, 0.2, 0.5, 0.5, 0.1, 9.0]
    special = [True, False, False, False, False, True]
    assert top_k_positions(scores, special, 2) == [2, 3]
    assert top_k_positions(scores, special, 10) == [2, 3, 1, 4]
    with pytest.raises(ValueError, match="same length"):
        top_k_positions(scores[:-1], special, 1)


TEXT = "the film is not very good ."


def _setup(tiny_bert, tiny_tokenizer):
    result = forward_with_attention(tiny_bert, tiny_tokenizer, TEXT, 64)
    return result, result.prediction, float(result.probabilities[result.prediction])


def test_comprehensiveness_k0_is_zero_and_special_tokens_are_never_masked(
    tiny_bert, tiny_tokenizer
):
    result, prediction, probability = _setup(tiny_bert, tiny_tokenizer)
    seen = []

    def recording_model(**inputs):
        seen.append(inputs["input_ids"].clone())
        return tiny_bert(**inputs)

    scores = np.arange(len(result.input_ids), dtype=float)[::-1]  # [CLS] highest
    drops = comprehensiveness(
        recording_model, tiny_tokenizer, result.input_ids, {"s": scores},
        probability, prediction, k_values=(0, 1, 3, 0.5, 1.0),
    )  # fmt: skip
    assert drops["s"]["k0"] == 0.0
    assert list(drops["s"]) == ["k0", "k1", "k3", "k50pct", "k100pct"]
    (batch,) = seen  # k=0 adds no forward pass; the rest is one batch
    assert len(batch) == 4
    original = torch.tensor(result.input_ids)
    for row in batch:
        changed = (row != original).nonzero().flatten()
        assert all(
            result.input_ids[i] not in tiny_tokenizer.all_special_ids for i in changed
        )
        assert (row[changed] == tiny_tokenizer.mask_token_id).all()
    assert (batch[-1] != original).sum() == len(
        result.tokens
    ) - 2  # k=100%: all content


def test_comprehensiveness_batch_equals_one_by_one(tiny_bert, tiny_tokenizer):
    result, prediction, probability = _setup(tiny_bert, tiny_tokenizer)
    rng = np.random.default_rng(0)
    methods = {name: rng.random(len(result.input_ids)) for name in ("a", "b")}
    drops = comprehensiveness(
        tiny_bert, tiny_tokenizer, result.input_ids, methods, probability, prediction
    )
    special = [i in tiny_tokenizer.all_special_ids for i in result.input_ids]
    positions = top_k_positions(methods["b"], special, 3)
    alone = masked_logits_sets(tiny_bert, tiny_tokenizer, result.input_ids, [positions])
    p = np.exp(alone[0]) / np.exp(alone[0]).sum()
    assert drops["b"]["k3"] == pytest.approx(probability - p[prediction], abs=1e-5)


def test_masked_logits_single_positions_unchanged(tiny_bert, tiny_tokenizer):
    result, _, _ = _setup(tiny_bert, tiny_tokenizer)
    np.testing.assert_array_equal(
        masked_logits(tiny_bert, tiny_tokenizer, result.input_ids, [1, 2]),
        masked_logits_sets(tiny_bert, tiny_tokenizer, result.input_ids, [[1], [2]]),
    )
