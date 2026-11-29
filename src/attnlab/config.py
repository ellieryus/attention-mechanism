"""Experiment configuration: one frozen object describes the whole study.

Every model id, dataset id and revision lives here, so a result can always be
traced back to exact inputs. The dataclasses are frozen: code that tries to
change the configuration at runtime fails instead of silently drifting.

Logical splits
--------------
The code never asks for a raw HuggingFace split. It asks for a *logical* split:

* ``"dev"``  - free to explore, tune and plot.
* ``"test"`` - held out; only ``attnlab.final_eval`` may read it.

``SplitSpec`` maps a logical split onto a HuggingFace split. The raw split is
shuffled once with ``partition_seed`` and then sliced, so dev and test are
disjoint by construction. For SST-2 the GLUE test labels are hidden (-1), so
both logical splits are carved out of the labelled GLUE validation split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelKind = Literal["sequence-classification", "causal-lm"]
LOGICAL_SPLITS = ("dev", "test")


@dataclass(frozen=True)
class SplitSpec:
    """A logical split = rows ``[start:stop)`` of a shuffled HuggingFace split."""

    source: str
    start: int = 0
    stop: int | None = None


@dataclass(frozen=True)
class TrackConfig:
    """One model + one dataset, studied together."""

    name: str
    model: str
    model_revision: str
    kind: ModelKind
    dataset: str
    dataset_config: str
    dataset_revision: str
    text_field: str
    dev: SplitSpec
    test: SplitSpec
    label_field: str | None = None
    label_names: tuple[str, ...] = ()
    max_length: int = 128

    def split_spec(self, split: str) -> SplitSpec:
        if split not in LOGICAL_SPLITS:
            raise ValueError(
                f"Unknown split {split!r} for track {self.name!r}; "
                f"use one of {LOGICAL_SPLITS}."
            )
        return self.dev if split == "dev" else self.test


@dataclass(frozen=True)
class ExperimentConfig:
    """Seeds, sample sizes and tracks for the whole study."""

    seed: int
    partition_seed: int
    dev_sample_size: int
    tracks: tuple[TrackConfig, ...]

    def track(self, name: str) -> TrackConfig:
        for track in self.tracks:
            if track.name == name:
                return track
        known = [track.name for track in self.tracks]
        raise KeyError(f"Unknown track {name!r}; known tracks: {known}")


EXPERIMENT_CONFIG = ExperimentConfig(
    seed=42,
    # The partition seed fixes which rows are dev and which are held out.
    # Never change it after looking at dev results: that would leak test rows.
    partition_seed=42,
    dev_sample_size=100,
    tracks=(
        TrackConfig(
            name="bert_sst2",
            model="textattack/bert-base-uncased-SST-2",
            model_revision="95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2",
            kind="sequence-classification",
            dataset="nyu-mll/glue",
            dataset_config="sst2",
            dataset_revision="bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
            text_field="sentence",
            label_field="label",
            label_names=("negative", "positive"),
            # GLUE validation has 872 labelled rows: 436 dev, 436 held out.
            dev=SplitSpec(source="validation", start=0, stop=436),
            test=SplitSpec(source="validation", start=436, stop=None),
            max_length=128,
        ),
        TrackConfig(
            name="gpt2_wikitext",
            model="openai-community/gpt2",
            model_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
            kind="causal-lm",
            dataset="Salesforce/wikitext",
            dataset_config="wikitext-2-raw-v1",
            dataset_revision="b08601e04326c79dfdd32d625aee71d232d685c3",
            text_field="text",
            dev=SplitSpec(source="validation"),
            test=SplitSpec(source="test"),
            max_length=256,
        ),
    ),
)
