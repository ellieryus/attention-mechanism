"""Shared fixtures: tiny offline models for unit tests, the cached real model
for integration tests. Tests never touch the network."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402
from transformers import (  # noqa: E402
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    GPT2Config,
    GPT2LMHeadModel,
)

from attnlab.config import EXPERIMENT_CONFIG  # noqa: E402

TINY_VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "the", "film", "is", "good", "bad", "not", "very", "a", "movie", ".", ",",
]  # fmt: skip


def make_tiny_tokenizer() -> BertTokenizerFast:
    tokenizer = BertTokenizerFast(
        vocab={word: i for i, word in enumerate(TINY_VOCAB)}, do_lower_case=True
    )
    assert tokenizer.vocab_size == len(TINY_VOCAB)
    return tokenizer


@pytest.fixture(scope="session")
def tiny_tokenizer() -> BertTokenizerFast:
    return make_tiny_tokenizer()


@pytest.fixture(scope="session")
def tiny_bert() -> BertForSequenceClassification:
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(TINY_VOCAB),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=2,
    )
    config._attn_implementation = "eager"
    return BertForSequenceClassification(config).eval()


@pytest.fixture(scope="session")
def tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=32, n_positions=64, n_embd=16, n_layer=2, n_head=2)
    config._attn_implementation = "eager"
    return GPT2LMHeadModel(config).eval()


def _bert_is_cached() -> bool:
    track = EXPERIMENT_CONFIG.track("bert_sst2")
    path = try_to_load_from_cache(
        track.model, "config.json", revision=track.model_revision
    )
    return isinstance(path, str)


requires_cached_bert = pytest.mark.skipif(
    not _bert_is_cached(),
    reason="textattack BERT checkpoint not in the local HuggingFace cache",
)


@pytest.fixture(scope="session")
def real_bert():
    if not _bert_is_cached():
        pytest.skip("textattack BERT checkpoint not cached")
    from attnlab.models import load_track

    return load_track("bert_sst2")
