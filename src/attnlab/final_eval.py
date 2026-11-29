"""The single entry point allowed to read the held-out test split.

Run this only once, after the protocol (layer/head choice, ablation rule,
correlation threshold) has been frozen on dev data. Every read of the test
split anywhere else in the code base raises ``TestSplitAccessError``.
"""

from __future__ import annotations

from typing import Any

from attnlab.config import EXPERIMENT_CONFIG, ExperimentConfig
from attnlab.data import prepare_datasets


def load_test_rows(
    config: ExperimentConfig = EXPERIMENT_CONFIG,
) -> dict[str, list[dict[str, Any]]]:
    """Return the full held-out pool for every track."""
    return prepare_datasets(config, split="test", allow_test=True)
