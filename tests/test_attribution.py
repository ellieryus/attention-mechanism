"""Integrated Gradients: completeness, alignment with attention, baseline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from attnlab.attribution import Attribution, baseline_ids, integrated_gradients
from attnlab.inference import forward_with_attention

SENTENCES = ["the film is not very good .", "a bad movie", "very good , very good"]


def logit(model, ids, target):
    batch = torch.tensor([ids])
    with torch.inference_mode():
        out = model(input_ids=batch, attention_mask=torch.ones_like(batch))
    return float(out.logits[0, target])


@pytest.mark.parametrize("text", SENTENCES)
def test_completeness_scores_sum_to_the_logit_difference(
    tiny_bert, tiny_tokenizer, text
):
    result = forward_with_attention(tiny_bert, tiny_tokenizer, text, 64)
    target = result.prediction
    attribution = integrated_gradients(
        tiny_bert, tiny_tokenizer, result.input_ids, target, n_steps=64
    )
    expected = logit(tiny_bert, result.input_ids, target) - logit(
        tiny_bert, baseline_ids(tiny_tokenizer, result.input_ids), target
    )
    assert attribution.scores.sum() == pytest.approx(
        expected, abs=1e-3 + 0.01 * abs(expected)
    )
    assert attribution.logit_gap == pytest.approx(expected, abs=1e-4)
    assert attribution.relative_delta == pytest.approx(
        abs(attribution.scores.sum() - expected) / abs(expected), abs=1e-3
    )
    assert attribution.relative_delta < 0.05


@pytest.mark.parametrize("max_length", [64, 5])  # 5 truncates the sentence
def test_one_score_per_attention_position(tiny_bert, tiny_tokenizer, max_length):
    result = forward_with_attention(tiny_bert, tiny_tokenizer, SENTENCES[0], max_length)
    attribution = integrated_gradients(
        tiny_bert, tiny_tokenizer, result.input_ids, result.prediction, n_steps=8
    )
    assert attribution.scores.shape == (len(result.tokens),)
    assert attribution.scores.shape[0] == result.attention.shape[-1]
    assert np.isfinite(attribution.scores).all()


def test_baseline_pads_content_and_keeps_special_tokens(tiny_tokenizer):
    ids = tiny_tokenizer("the film is good")["input_ids"]
    base = baseline_ids(tiny_tokenizer, ids)
    assert base[0] == tiny_tokenizer.cls_token_id
    assert base[-1] == tiny_tokenizer.sep_token_id
    assert set(base[1:-1]) == {tiny_tokenizer.pad_token_id}
    assert len(base) == len(ids)


def test_special_tokens_get_zero_attribution(tiny_bert, tiny_tokenizer):
    """Input and baseline agree on [CLS]/[SEP], so IG gives them exactly 0."""
    result = forward_with_attention(tiny_bert, tiny_tokenizer, SENTENCES[1], 64)
    scores = integrated_gradients(
        tiny_bert, tiny_tokenizer, result.input_ids, result.prediction, n_steps=8
    ).scores
    assert scores[0] == 0.0
    assert scores[-1] == 0.0


def test_large_delta_warns(tiny_bert, tiny_tokenizer, monkeypatch):
    from attnlab import attribution

    monkeypatch.setattr(attribution, "RELATIVE_DELTA_THRESHOLD", 0.0)
    result = forward_with_attention(tiny_bert, tiny_tokenizer, SENTENCES[0], 64)
    with pytest.warns(RuntimeWarning, match="relative convergence delta"):
        integrated_gradients(
            tiny_bert, tiny_tokenizer, result.input_ids, result.prediction, n_steps=2
        )


def test_relative_delta_scales_with_the_logit_gap():
    scores = np.zeros(3)
    assert Attribution(scores, delta=0.1, logit_gap=-8.0).relative_delta == 0.0125
    assert Attribution(scores, delta=0.1, logit_gap=0.2).relative_delta == 0.5
    assert Attribution(scores, delta=0.0, logit_gap=0.0).relative_delta == float("inf")
