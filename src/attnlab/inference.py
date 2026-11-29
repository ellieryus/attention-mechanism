"""Forward passes that record predictions and attention.

Models come in as arguments (from ``attnlab.models.load_track``); this module
never loads anything. Attention leaves this module as NumPy arrays shaped
``(layers, heads, query, key)`` so that ``attention`` and ``viz`` never need
PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def to_attention_stack(attentions: Sequence[torch.Tensor]) -> np.ndarray:
    """Turn HF's per-layer ``(1, heads, q, k)`` tuple into one NumPy array."""
    return np.stack([layer[0].detach().cpu().numpy() for layer in attentions])


@dataclass(frozen=True)
class ForwardResult:
    """One text through one model.

    ``probabilities`` are over classes (classifier) or over the vocabulary for
    the next token after the last position (causal LM).
    """

    tokens: list[str]
    input_ids: list[int]
    attention: np.ndarray  # (layers, heads, query, key)
    logits: np.ndarray
    probabilities: np.ndarray

    @property
    def prediction(self) -> int:
        return int(np.argmax(self.probabilities))


def forward_with_attention(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_length: int,
) -> ForwardResult:
    """Run one text with ``output_attentions=True``; the only forward helper."""
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_length
    )
    with torch.inference_mode():
        output = model(**inputs, output_attentions=True)
    logits = output.logits[0]
    if logits.ndim == 2:  # causal LM: (positions, vocab) -> next-token logits
        logits = logits[-1]
    input_ids = inputs["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    assert isinstance(tokens, list)  # a list of ids always gives a list of tokens
    return ForwardResult(
        tokens=tokens,
        input_ids=input_ids,
        attention=to_attention_stack(output.attentions),
        logits=logits.numpy(),
        probabilities=torch.softmax(logits, dim=-1).numpy(),
    )


def run_bert_baseline(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    rows: Iterable[dict[str, Any]],
    max_length: int = 128,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Classify SST-2 rows; return a results table and one stack per row."""
    records: list[dict[str, Any]] = []
    attentions: list[np.ndarray] = []
    for row in rows:
        result = forward_with_attention(model, tokenizer, row["sentence"], max_length)
        records.append(
            {
                "idx": int(row["idx"]),
                "text": row["sentence"],
                "tokens": result.tokens,
                "label": int(row["label"]),
                "predicted_label": result.prediction,
                "confidence": float(result.probabilities[result.prediction]),
                "correct": result.prediction == int(row["label"]),
            }
        )
        attentions.append(result.attention)
    return pd.DataFrame(records), attentions


def run_gpt2_baseline(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    rows: Iterable[dict[str, Any]],
    max_length: int = 256,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Predict the next token after each non-empty WikiText row."""
    records: list[dict[str, Any]] = []
    attentions: list[np.ndarray] = []
    for row in rows:
        text = row["text"].strip()
        if not text:
            continue
        result = forward_with_attention(model, tokenizer, text, max_length)
        records.append(
            {
                "text": text,
                "tokens": result.tokens,
                "predicted_next_token": tokenizer.decode([result.prediction]),
                "confidence": float(result.probabilities[result.prediction]),
            }
        )
        attentions.append(result.attention)
    return pd.DataFrame(records), attentions
