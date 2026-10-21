"""Tokenization helpers kept independent of the user interface."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def tokenize_text(tokenizer: Any, text: str) -> Sequence[str]:
    """Return human-readable tokens for a tokenizer and input text."""
    raise NotImplementedError
