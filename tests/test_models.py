"""Invariant: every model is loaded through load_track with eager attention."""

from __future__ import annotations

import pytest

from attnlab import models
from attnlab.config import EXPERIMENT_CONFIG

from .conftest import make_tiny_tokenizer, requires_cached_bert


@pytest.fixture
def fake_hub(monkeypatch, tiny_bert, tiny_gpt2):
    """Swap HF loading for recorders that hand back tiny models."""
    calls: list[tuple[str, dict]] = []
    tiny = {"sequence-classification": tiny_bert, "causal-lm": tiny_gpt2}

    def model_loader(kind):
        class FakeAuto:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                calls.append((name, kwargs))
                model = tiny[kind]
                model.train()  # prove that load_track switches to eval
                return model

        return FakeAuto

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            calls.append((name, kwargs))
            tokenizer = make_tiny_tokenizer()
            if "gpt2" in name:
                tokenizer.pad_token = None
                tokenizer.eos_token = "[SEP]"
            return tokenizer

    for kind in tiny:
        monkeypatch.setitem(models._MODEL_CLASSES, kind, model_loader(kind))
    monkeypatch.setattr(models, "AutoTokenizer", FakeTokenizer)
    models.clear_model_cache()
    yield calls
    models.clear_model_cache()


@pytest.mark.parametrize("track", [t.name for t in EXPERIMENT_CONFIG.tracks])
def test_load_track_is_eager_pinned_and_in_eval_mode(fake_hub, track):
    model, _ = models.load_track(track)
    config = EXPERIMENT_CONFIG.track(track)
    model_calls = [kw for name, kw in fake_hub if "attn_implementation" in kw]
    assert model_calls == [
        {"revision": config.model_revision, "attn_implementation": "eager"}
    ]
    assert all(kw["revision"] == config.model_revision for _, kw in fake_hub)
    assert model.training is False


def test_load_track_caches_one_model_per_track(fake_hub):
    assert models.load_track("bert_sst2")[0] is models.load_track("bert_sst2")[0]
    assert len([c for c in fake_hub if "attn_implementation" in c[1]]) == 1


@pytest.mark.usefixtures("fake_hub")
def test_gpt2_gets_a_pad_token():
    _, tokenizer = models.load_track("gpt2_wikitext")
    assert tokenizer.pad_token == tokenizer.eos_token


@pytest.mark.usefixtures("fake_hub")
def test_non_eager_model_is_rejected(tiny_bert, monkeypatch):
    monkeypatch.setattr(tiny_bert.config, "_attn_implementation", "sdpa")
    with pytest.raises(RuntimeError, match="eager"):
        models.load_track("bert_sst2")


def test_unknown_track():
    with pytest.raises(KeyError, match="Unknown track"):
        models.load_track("roberta_imdb")


@requires_cached_bert
@pytest.mark.integration
def test_real_bert_is_eager(real_bert):
    model, _ = real_bert
    assert model.config._attn_implementation == "eager"
    assert model.training is False
