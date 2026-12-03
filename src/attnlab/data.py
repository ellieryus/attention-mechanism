"""Data loading with a guarded held-out split.

Only two logical splits exist (see ``attnlab.config``): ``"dev"`` and
``"test"``. Reading ``"test"`` requires BOTH ``allow_test=True`` AND a call
that originates from ``attnlab.final_eval``. Anything else raises
``TestSplitAccessError`` before a single row is loaded.
"""

from __future__ import annotations

import inspect
import random
from typing import Any

import numpy as np
import torch
from datasets import Dataset, load_dataset

from attnlab.config import ExperimentConfig, TrackConfig

FINAL_EVAL_MODULE = "attnlab.final_eval"


class TestSplitAccessError(PermissionError):
    """Raised when code outside ``attnlab.final_eval`` asks for the test split."""

    __test__ = False  # not a pytest test class


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible inference."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _is_final_eval_module(module_globals: dict[str, Any]) -> bool:
    """True for attnlab.final_eval, imported or run with ``python -m``.

    Under ``python -m attnlab.final_eval`` the module's ``__name__`` is
    ``"__main__"``; its ``__spec__.name`` still names the real module.
    """
    if module_globals.get("__name__") == FINAL_EVAL_MODULE:
        return True
    spec = module_globals.get("__spec__")
    return getattr(spec, "name", None) == FINAL_EVAL_MODULE


def _called_from_final_eval() -> bool:
    frame = inspect.currentframe()
    while frame is not None:
        if _is_final_eval_module(frame.f_globals):
            return True
        frame = frame.f_back
    return False


def _check_split_access(split: str, allow_test: bool) -> None:
    if split != "test":
        return
    if not allow_test:
        raise TestSplitAccessError(
            "The test split is held out. Use split='dev' for exploration; "
            "only attnlab.final_eval may read 'test' (with allow_test=True)."
        )
    if not _called_from_final_eval():
        raise TestSplitAccessError(
            "allow_test=True is only honoured when the call comes from "
            "attnlab.final_eval. Freeze the protocol and run the final "
            "evaluation from there."
        )


def _load_raw(track: TrackConfig, source: str) -> Dataset:
    """Load exactly one HuggingFace split, at the pinned revision."""
    return load_dataset(
        track.dataset,
        track.dataset_config,
        split=source,
        revision=track.dataset_revision,
    )


def sample_split(
    track: TrackConfig,
    split: str,
    sample_size: int | None,
    seed: int,
    *,
    allow_test: bool = False,
) -> list[dict[str, Any]]:
    """Return the first ``sample_size`` rows of a logical split.

    The source split is shuffled with ``seed`` and sliced by the track's
    ``SplitSpec``; the sample is the head of that slice. Because the
    shuffle is the partition, the same seed always yields the same rows,
    and a dev sample can never contain a test row.
    """
    _check_split_access(split, allow_test)
    spec = track.split_spec(split)
    raw = _load_raw(track, spec.source)
    stop = len(raw) if spec.stop is None else min(spec.stop, len(raw))
    pool = raw.shuffle(seed=seed).select(range(spec.start, stop))
    size = len(pool) if sample_size is None else min(sample_size, len(pool))
    return [dict(row) for row in pool.select(range(size))]


def prepare_datasets(
    config: ExperimentConfig,
    split: str = "dev",
    sample_size: int | None = None,
    *,
    allow_test: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Sample one logical split for every track: ``{track_name: rows}``.

    ``sample_size`` defaults to ``config.dev_sample_size`` for dev and to the
    whole held-out pool for test.
    """
    _check_split_access(split, allow_test)
    set_seed(config.seed)
    if sample_size is None and split == "dev":
        sample_size = config.dev_sample_size
    return {
        track.name: sample_split(
            track, split, sample_size, config.partition_seed, allow_test=allow_test
        )
        for track in config.tracks
    }
