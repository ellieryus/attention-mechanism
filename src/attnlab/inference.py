"""Forward passes that record predictions and attention.

Models come in as arguments (from ``attnlab.models.load_track``); this module
never loads anything. Attention leaves this module as NumPy arrays shaped
``(layers, heads, query, key)`` so that ``attention`` and ``viz`` never need
PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def to_attention_stack(attentions: Sequence[torch.Tensor]) -> np.ndarray:
    """Turn HF's per-layer ``(1, heads, q, k)`` tuple into one NumPy array."""
    return np.stack([layer[0].detach().cpu().numpy() for layer in attentions])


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
        inputs = tokenizer(
            row["sentence"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        with torch.inference_mode():
            output = model(**inputs, output_attentions=True)
        probabilities = torch.softmax(output.logits[0], dim=-1)
        predicted_label = int(torch.argmax(probabilities))
        records.append(
            {
                "idx": int(row["idx"]),
                "text": row["sentence"],
                "tokens": tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]),
                "label": int(row["label"]),
                "predicted_label": predicted_label,
                "confidence": float(probabilities[predicted_label]),
                "correct": predicted_label == int(row["label"]),
            }
        )
        attentions.append(to_attention_stack(output.attentions))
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
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        with torch.inference_mode():
            output = model(**inputs, output_attentions=True)
        probabilities = torch.softmax(output.logits[0, -1], dim=-1)
        predicted_token_id = int(torch.argmax(probabilities))
        records.append(
            {
                "text": text,
                "tokens": tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]),
                "predicted_next_token": tokenizer.decode([predicted_token_id]),
                "confidence": float(probabilities[predicted_token_id]),
            }
        )
        attentions.append(to_attention_stack(output.attentions))
    return pd.DataFrame(records), attentions
