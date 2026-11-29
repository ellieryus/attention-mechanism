"""Invariant: same seed -> same samples and same predictions, on the real model.

Compares the package against tests/fixtures/sst2_val_seed42.json, which was
captured from the ORIGINAL notebook code at commit ddb5553 (step 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from attnlab.ablation import attention_guided_ablation
from attnlab.attention import aggregate_attention, attention_rollout
from attnlab.config import EXPERIMENT_CONFIG
from attnlab.data import sample_split
from attnlab.inference import run_bert_baseline

from .conftest import requires_cached_bert

pytestmark = [pytest.mark.integration, requires_cached_bert]

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "sst2_val_seed42.json").read_text()
)
TRACK = EXPERIMENT_CONFIG.track("bert_sst2")
RTOL, ATOL = 1e-4, 1e-5


@pytest.fixture(scope="module")
def baseline(real_bert):
    model, tokenizer = real_bert
    rows = sample_split(
        TRACK,
        "dev",
        EXPERIMENT_CONFIG.dev_sample_size,
        EXPERIMENT_CONFIG.partition_seed,
    )
    table, attentions = run_bert_baseline(model, tokenizer, rows, TRACK.max_length)
    return rows, table, attentions


def test_pinned_revisions_match_the_fixture():
    assert FIXTURE["model"]["name"] == TRACK.model
    assert FIXTURE["model"]["revision"] == TRACK.model_revision
    assert TRACK.dataset_revision in FIXTURE["dataset"]["cache_file"]


def test_same_sample(baseline):
    rows, _, _ = baseline
    assert [r["idx"] for r in rows] == [e["idx"] for e in FIXTURE["examples"]]


def test_same_predictions_and_accuracy(baseline):
    _, table, _ = baseline
    expected = FIXTURE["examples"]
    assert table["predicted_label"].tolist() == [e["predicted_label"] for e in expected]
    confidence = [max(e["probabilities"]) for e in expected]
    np.testing.assert_allclose(table["confidence"], confidence, rtol=RTOL)
    assert int(table["correct"].sum()) == FIXTURE["accuracy"]["correct"] == 93
    assert table["correct"].mean() == pytest.approx(0.93)


def test_real_attention_rows_sum_to_one(baseline):
    _, _, attentions = baseline
    for stack in attentions:
        np.testing.assert_allclose(stack.sum(axis=-1), 1.0, atol=ATOL)
        np.testing.assert_allclose(
            attention_rollout(stack).sum(axis=-1), 1.0, atol=ATOL
        )


def test_worked_example_attention_and_rollout(baseline):
    _, table, attentions = baseline
    worked = FIXTURE["worked_example"]
    index = int(table["correct"].idxmax())
    assert index == worked["example_index"]
    assert table.loc[index, "tokens"] == worked["tokens"]
    stack = attentions[index]
    last = aggregate_attention(stack, layer=len(stack) - 1, method="mean")
    np.testing.assert_allclose(last[0], worked["last_layer_mean_cls_row"], atol=ATOL)
    np.testing.assert_allclose(
        attention_rollout(stack)[0], worked["rollout_cls_row"], atol=ATOL
    )


def test_worked_example_ablation(real_bert, baseline):
    model, tokenizer = real_bert
    _, table, _ = baseline
    worked = FIXTURE["worked_example"]
    result = attention_guided_ablation(
        model, tokenizer, table.loc[worked["example_index"], "text"]
    )
    expected = worked["ablation"]
    assert result.selected_index == expected["selected_index"]
    assert result.selected_token == expected["selected_token"]
    np.testing.assert_allclose(
        result.original_probabilities, expected["original_probabilities"], rtol=RTOL
    )
    np.testing.assert_allclose(
        result.masked_probabilities, expected["masked_probabilities"], rtol=RTOL
    )
