"""Attention-guided ablation: mask the most-attended token, measure the shift.

Selection (pure, testable without a model) is separated from the forward
passes. Special tokens such as [CLS] and [SEP] are never candidates.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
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
    return masked_logits_sets(model, tokenizer, input_ids, [[p] for p in positions])


def masked_logits_sets(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    input_ids: Sequence[int],
    position_sets: Sequence[Sequence[int]],
) -> np.ndarray:
    """Logits after masking every position of each set: ``(len(sets), classes)``."""
    mask_id = tokenizer.mask_token_id
    if not isinstance(mask_id, int):
        raise ValueError(
            "Attention-guided ablation needs a mask token; this tokenizer has "
            "none (e.g. GPT-2). Ablation is BERT-only in this study."
        )
    batch = torch.tensor([list(input_ids)] * len(position_sets))
    for row, positions in enumerate(position_sets):
        batch[row, list(positions)] = mask_id
    with torch.inference_mode():
        output = model(input_ids=batch, attention_mask=torch.ones_like(batch))
    return output.logits.numpy()


# Comprehensiveness (DeYoung et al. 2020, ERASER): how much does the predicted
# class probability drop when the k most important tokens are removed?
# int k = number of tokens; float k = fraction of content tokens (ceil, >= 1).
K_VALUES: tuple[int | float, ...] = (1, 3, 5, 0.1, 0.2)


def k_label(k: int | float) -> str:
    return f"k{k}" if isinstance(k, int) else f"k{round(k * 100)}pct"


def resolve_k(k: int | float, n_content: int) -> int:
    if isinstance(k, int):
        if k < 0:
            raise ValueError("k must be >= 0")
        return min(k, n_content)
    if not 0 < k <= 1:
        raise ValueError("a fractional k must be in (0, 1]")
    return min(n_content, max(1, math.ceil(k * n_content)))


def top_k_positions(
    scores: Sequence[float] | np.ndarray,
    special_mask: Sequence[bool] | np.ndarray,
    k: int,
) -> list[int]:
    """The ``k`` highest-scoring non-special positions (ties: lower index first)."""
    if len(scores) != len(special_mask):
        raise ValueError("scores and special_mask must have the same length")
    candidates = [i for i, special in enumerate(special_mask) if not special]
    ranked = sorted(candidates, key=lambda i: (-float(scores[i]), i))
    return ranked[:k]


def comprehensiveness(
    model: Callable[..., Any],
    tokenizer: PreTrainedTokenizerBase,
    input_ids: Sequence[int],
    scores_by_method: Mapping[str, Sequence[float] | np.ndarray],
    original_probability: float,
    prediction: int,
    k_values: Sequence[int | float] = K_VALUES,
) -> dict[str, dict[str, float]]:
    """Drop in P(predicted class) after masking each method's top-k tokens.

    ``{method: {k_label: drop}}``. Every method and k runs in one batch; k
    resolving to 0 tokens (no content) is a drop of exactly 0.
    """
    special = special_mask(tokenizer, input_ids)
    n_content = len(special) - sum(special)
    requests: list[tuple[str, str]] = []
    sets: list[list[int]] = []
    drops: dict[str, dict[str, float]] = {m: {} for m in scores_by_method}
    for method, scores in scores_by_method.items():
        for k in k_values:
            positions = top_k_positions(scores, special, resolve_k(k, n_content))
            if positions:
                requests.append((method, k_label(k)))
                sets.append(positions)
            else:
                drops[method][k_label(k)] = 0.0
    if sets:
        logits = masked_logits_sets(model, tokenizer, input_ids, sets)
        masked = _softmax_rows(logits)[:, prediction]
        for (method, label), probability in zip(requests, masked, strict=True):
            drops[method][label] = float(original_probability - probability)
    return {m: {k_label(k): drops[m][k_label(k)] for k in k_values} for m in drops}


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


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
