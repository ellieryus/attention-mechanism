"""Integrated Gradients (Sundararajan et al. 2017) for the BERT classifier.

Attributions are computed on the word-embedding layer with Captum's
``LayerIntegratedGradients``. The baseline replaces every non-special token
with ``[PAD]`` and keeps ``[CLS]``/``[SEP]``, so only content tokens differ
between input and baseline. The input is the exact ``input_ids`` of the
forward pass that produced the attention, so attribution vectors and
attention rows have the same length and token order by construction.

Scores are signed (positive = supports the target class) and summed over the
embedding dimension. Completeness: ``scores.sum()`` should equal
``f(input)[target] - f(baseline)[target]``; the gap is the convergence delta.

Convergence is judged *relative* to the logit gap being explained: a delta of
0.1 is negligible when the gap is 8 logits and serious when it is 0.3. The
threshold is ``|delta| / |f(x) - f(baseline)| > RELATIVE_DELTA_THRESHOLD``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

DEFAULT_STEPS = 50
RELATIVE_DELTA_THRESHOLD = 0.05


@dataclass(frozen=True)
class Attribution:
    scores: np.ndarray  # (tokens,), signed
    delta: float  # |completeness gap|: |scores.sum() - (f(x) - f(baseline))|
    logit_gap: float  # f(x)[target] - f(baseline)[target]

    @property
    def relative_delta(self) -> float:
        """``delta / |logit_gap|``; ``inf`` when there is no gap to explain."""
        gap = abs(self.logit_gap)
        return self.delta / gap if gap > 0 else float("inf")


def baseline_ids(
    tokenizer: PreTrainedTokenizerBase, input_ids: Sequence[int]
) -> list[int]:
    """``input_ids`` with every non-special token replaced by ``[PAD]``."""
    pad = tokenizer.pad_token_id
    if not isinstance(pad, int):
        raise ValueError("Integrated Gradients baseline needs a [PAD] token")
    special = set(tokenizer.all_special_ids)
    return [token if token in special else pad for token in input_ids]


def integrated_gradients(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    input_ids: Sequence[int],
    target: int,
    n_steps: int = DEFAULT_STEPS,
) -> Attribution:
    """Per-token IG attributions for the logit of ``target``."""
    inputs = torch.tensor([list(input_ids)])
    baselines = torch.tensor([baseline_ids(tokenizer, input_ids)])
    mask = torch.ones_like(inputs)

    def forward(ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, attention_mask=attention_mask).logits

    explainer = LayerIntegratedGradients(forward, model.get_input_embeddings())
    with torch.enable_grad():
        attributions, delta = explainer.attribute(
            inputs=inputs,
            baselines=baselines,
            target=target,
            additional_forward_args=(mask,),
            n_steps=n_steps,
            internal_batch_size=n_steps,
            return_convergence_delta=True,
        )
    # One input tensor and one layer: Captum returns plain tensors here.
    assert isinstance(attributions, torch.Tensor)
    assert isinstance(delta, torch.Tensor)
    scores = attributions.sum(dim=-1)[0].detach().numpy().astype(np.float64)
    signed = float(delta.reshape(-1)[0])
    # Captum: delta = sum(attributions) - (f(x) - f(baseline)).
    result = Attribution(
        scores=scores, delta=abs(signed), logit_gap=float(scores.sum()) - signed
    )
    if result.relative_delta > RELATIVE_DELTA_THRESHOLD:
        warnings.warn(
            f"IG relative convergence delta {result.relative_delta:.3f} > "
            f"{RELATIVE_DELTA_THRESHOLD}: increase n_steps",
            RuntimeWarning,
            stacklevel=2,
        )
    return result
