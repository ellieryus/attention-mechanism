"""Attention aggregation strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class DefaultAttentionAggregator:
    """Placeholder for head and layer aggregation choices."""

    def aggregate(self, attention: Sequence[Any], strategy: str = "mean") -> Any:
        """Aggregate attention using a future selectable strategy."""
        # TODO: decide whether to aggregate attention by mean or max across heads.
        raise NotImplementedError
