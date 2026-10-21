"""Attention visualization builders, independent from Streamlit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def build_attention_heatmap(
    tokens: Sequence[str], attention: Any, title: str = "Attention heatmap"
) -> Any:
    """Build a heatmap chart from tokens and attention values."""
    raise NotImplementedError


def build_head_view(attention_by_head: Mapping[str, Any]) -> Any:
    """Build a chart comparing attention distributions across heads."""
    raise NotImplementedError


def build_layer_view(attention_by_layer: Mapping[str, Any]) -> Any:
    """Build a chart comparing attention distributions across layers."""
    raise NotImplementedError
