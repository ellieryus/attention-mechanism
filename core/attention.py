"""Attention extraction implementations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.interfaces import AttentionExtractor


class HuggingFaceAttentionExtractor(AttentionExtractor):
    """Extract model-provided attention tensors from a HuggingFace model."""

    def extract(
        self, model: Any, tokenizer: Any, text: str
    ) -> Mapping[str, Any]:
        """Run a forward pass with attentions enabled.

        The model-specific tensor normalization is intentionally left for the
        project implementation phase.
        """
        raise NotImplementedError
