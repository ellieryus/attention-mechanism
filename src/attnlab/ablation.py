"""Attention-guided ablation: mask the most-attended token, measure the shift.

Selection (pure, testable without a model) is separated from the forward
passes. Special tokens such as [CLS] and [SEP] are never candidates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class AblationResult:
    tokens: list[str]
    selected_index: int
    original_logits: np.ndarray
    masked_logits: np.ndarray

    @property
    def selected_token(self) -> str:
        return self.tokens[self.selected_index]

    @property
    def original_probabilities(self) -> np.ndarray:
        return _softmax(self.original_logits)

    @property
    def masked_probabilities(self) -> np.ndarray:
        return _softmax(self.masked_logits)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def select_ablation_index(
    scores: Sequence[float] | np.ndarray, special_mask: Sequence[bool] | np.ndarray
) -> int:
    """Index of the highest-scoring non-special token (first one on ties)."""
    if len(scores) != len(special_mask):
        raise ValueError("scores and special_mask must have the same length")
    candidates = [i for i, special in enumerate(special_mask) if not special]
    if not candidates:
        raise ValueError("No non-special token to ablate (empty input?)")
    return max(candidates, key=lambda i: float(scores[i]))


def attention_guided_ablation(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    layer: int = -1,
    head: int = 0,
    max_length: int = 128,
) -> AblationResult:
    """Mask the token that [CLS] attends to most in ``(layer, head)``."""
    if tokenizer.mask_token_id is None:
        raise ValueError(
            "Attention-guided ablation needs a mask token; this tokenizer has "
            "none (e.g. GPT-2). Ablation is BERT-only in this study."
        )
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_length
    )
    with torch.inference_mode():
        original = model(**inputs, output_attentions=True)

    input_ids = inputs["input_ids"][0].tolist()
    special_ids = set(tokenizer.all_special_ids)
    cls_scores = original.attentions[layer][0, head, 0].tolist()
    selected_index = select_ablation_index(
        cls_scores, [token_id in special_ids for token_id in input_ids]
    )

    masked_inputs = {name: value.clone() for name, value in inputs.items()}
    masked_inputs["input_ids"][0, selected_index] = tokenizer.mask_token_id
    with torch.inference_mode():
        masked = model(**masked_inputs)

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    assert isinstance(tokens, list)  # a list of ids always gives a list of tokens
    return AblationResult(
        tokens=tokens,
        selected_index=selected_index,
        original_logits=original.logits[0].numpy(),
        masked_logits=masked.logits[0].numpy(),
    )
