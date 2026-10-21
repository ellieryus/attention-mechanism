"""Interfaces shared by attention extraction and downstream analysis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class AttentionExtractor(ABC):
    """Extract attention tensors without committing to one model strategy."""

    @abstractmethod
    def extract(
        self, model: Any, tokenizer: Any, text: str
    ) -> Mapping[str, Any]:
        """Return plain attention data for one input text."""
        raise NotImplementedError


class AttentionAggregator(Protocol):
    """Aggregate attention across heads or layers."""

    def aggregate(
        self, attention: Sequence[Any], strategy: str = "mean"
    ) -> Any:
        """Return an aggregated attention representation."""
        ...
