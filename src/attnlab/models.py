"""The single place where models and tokenizers are loaded.

``load_track`` always requests eager attention (the only implementation that
returns attention weights), pins the revision from the config, puts the model
in eval mode and caches the pair, so the notebook, the app and the ablation
code all share one model object per track.
"""

from __future__ import annotations

from functools import cache

from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from attnlab.config import EXPERIMENT_CONFIG, ExperimentConfig, TrackConfig

ATTN_IMPLEMENTATION = "eager"

_MODEL_CLASSES = {
    "sequence-classification": AutoModelForSequenceClassification,
    "causal-lm": AutoModelForCausalLM,
}


def load_track(
    track: str, config: ExperimentConfig = EXPERIMENT_CONFIG
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Return ``(model, tokenizer)`` for a track name such as ``"bert_sst2"``."""
    return _load(config.track(track))


@cache
def _load(track: TrackConfig) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    model_class = _MODEL_CLASSES[track.kind]
    tokenizer = AutoTokenizer.from_pretrained(
        track.model, revision=track.model_revision
    )
    model = model_class.from_pretrained(
        track.model,
        revision=track.model_revision,
        attn_implementation=ATTN_IMPLEMENTATION,
    )
    model.eval()

    implementation = getattr(model.config, "_attn_implementation", None)
    if implementation != ATTN_IMPLEMENTATION:
        raise RuntimeError(
            f"{track.model} loaded with attention implementation "
            f"{implementation!r}; attention weights require 'eager'."
        )
    if track.kind == "causal-lm" and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def clear_model_cache() -> None:
    """Forget cached models (used by tests)."""
    _load.cache_clear()
