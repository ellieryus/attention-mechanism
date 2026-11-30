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

from attnlab.inference import forward_with_attention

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


def random_positions(
    special_mask: Sequence[bool] | np.ndarray, n: int, rng: np.random.Generator
) -> list[int]:
    """Up to ``n`` distinct non-special positions drawn uniformly by ``rng``.

    The control for attention-guided ablation: masking *any* token shifts the
    input distribution, so the attention-chosen token is compared with these.
    """
    content = np.flatnonzero(~np.asarray(special_mask, dtype=bool))
    if not len(content):
        raise ValueError("No non-special token to ablate (empty input?)")
    return rng.choice(content, size=min(n, len(content)), replace=False).tolist()


def special_mask(
    tokenizer: PreTrainedTokenizerBase, input_ids: Sequence[int]
) -> list[bool]:
    """True where the token is special ([CLS], [SEP], [PAD], [UNK], ...)."""
    special_ids = set(tokenizer.all_special_ids)
    return [token_id in special_ids for token_id in input_ids]


def masked_logits(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    input_ids: Sequence[int],
    positions: Sequence[int],
) -> np.ndarray:
    """Logits after masking each position separately: ``(len(positions), classes)``.

    All variants have the same length, so they run as one batch.
    """
    mask_id = tokenizer.mask_token_id
    if not isinstance(mask_id, int):
        raise ValueError(
            "Attention-guided ablation needs a mask token; this tokenizer has "
            "none (e.g. GPT-2). Ablation is BERT-only in this study."
        )
    batch = torch.tensor([list(input_ids)] * len(positions))
    for row, position in enumerate(positions):
        batch[row, position] = mask_id
    with torch.inference_mode():
        output = model(input_ids=batch, attention_mask=torch.ones_like(batch))
    return output.logits.numpy()


def attention_guided_ablation(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    layer: int = -1,
    head: int = 0,
    max_length: int = 128,
) -> AblationResult:
    """Mask the token that [CLS] attends to most in ``(layer, head)``."""
    original = forward_with_attention(model, tokenizer, text, max_length)
    selected_index = select_ablation_index(
        original.attention[layer, head, 0],
        special_mask(tokenizer, original.input_ids),
    )
    masked = masked_logits(model, tokenizer, original.input_ids, [selected_index])
    return AblationResult(
        tokens=original.tokens,
        selected_index=selected_index,
        original_logits=original.logits,
        masked_logits=masked[0],
    )


def random_token_ablation(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    seed: int,
    max_length: int = 128,
) -> AblationResult:
    """Mask one uniformly random non-special token (seeded)."""
    original = forward_with_attention(model, tokenizer, text, max_length)
    special = special_mask(tokenizer, original.input_ids)
    (selected_index,) = random_positions(special, 1, np.random.default_rng(seed))
    masked = masked_logits(model, tokenizer, original.input_ids, [selected_index])
    return AblationResult(
        tokens=original.tokens,
        selected_index=selected_index,
        original_logits=original.logits,
        masked_logits=masked[0],
    )
