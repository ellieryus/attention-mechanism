"""Invariants: the test split is guarded; same seed -> same samples.

HuggingFace is replaced by a spy that builds small in-memory datasets and
records every split that was requested, so these tests are fast and offline.
"""

from __future__ import annotations

import pytest
from datasets import Dataset

from attnlab import data, final_eval
from attnlab.config import EXPERIMENT_CONFIG
from attnlab.data import TestSplitAccessError, prepare_datasets, sample_split

SST2 = EXPERIMENT_CONFIG.track("bert_sst2")
SEED = EXPERIMENT_CONFIG.partition_seed
SIZES = {"validation": 872, "test": 300}


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    """Replace load_dataset; return the list of (dataset, split, revision)."""
    calls: list[tuple[str, str, str]] = []

    def fake_load_dataset(name, _config_name, *, split, revision):
        calls.append((name, split, revision))
        n = SIZES[split]
        return Dataset.from_dict(
            {
                "idx": list(range(n)),
                "sentence": [f"sentence {i}" for i in range(n)],
                "label": [i % 2 for i in range(n)],
                "text": [f"line {i}" for i in range(n)],
            }
        )

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    return calls


def idx_of(rows):
    return [row["idx"] for row in rows]


# --- the test split is guarded -------------------------------------------


def test_test_split_refused_by_default(requested):
    with pytest.raises(TestSplitAccessError, match="held out"):
        sample_split(SST2, "test", 10, SEED)
    with pytest.raises(TestSplitAccessError):
        prepare_datasets(EXPERIMENT_CONFIG, split="test")
    assert requested == [], "the guard must fire before any data is loaded"


def test_allow_test_outside_final_eval_is_refused(requested):
    with pytest.raises(TestSplitAccessError, match="final_eval"):
        sample_split(SST2, "test", 10, SEED, allow_test=True)
    with pytest.raises(TestSplitAccessError, match="final_eval"):
        prepare_datasets(EXPERIMENT_CONFIG, split="test", allow_test=True)
    assert requested == []


@pytest.mark.usefixtures("requested")
def test_final_eval_can_read_test():
    rows = final_eval.load_test_rows()
    assert len(rows["bert_sst2"]) == 872 - 436
    assert len(rows["gpt2_wikitext"]) == SIZES["test"]


@pytest.mark.usefixtures("requested")
def test_raw_split_names_are_rejected():
    with pytest.raises(ValueError, match="Unknown split"):
        sample_split(SST2, "validation", 10, SEED)


def test_dev_never_requests_the_raw_test_split(requested):
    prepare_datasets(EXPERIMENT_CONFIG, split="dev")
    assert {split for _, split, _ in requested} == {"validation"}
    pinned = {
        track.dataset: track.dataset_revision for track in EXPERIMENT_CONFIG.tracks
    }
    assert all(revision == pinned[name] for name, _, revision in requested)


@pytest.mark.usefixtures("requested")
def test_sst2_dev_and_test_partition_validation():
    dev = set(idx_of(sample_split(SST2, "dev", None, SEED)))
    test = set(idx_of(final_eval.load_test_rows()["bert_sst2"]))
    assert len(dev) == 436
    assert len(test) == 436
    assert dev.isdisjoint(test)
    assert dev | test == set(range(872))


# --- same seed -> same samples -------------------------------------------


@pytest.mark.usefixtures("requested")
def test_same_seed_same_sample():
    first = idx_of(sample_split(SST2, "dev", 100, SEED))
    second = idx_of(sample_split(SST2, "dev", 100, SEED))
    assert first == second
    assert first != idx_of(sample_split(SST2, "dev", 100, SEED + 1))


@pytest.mark.usefixtures("requested")
def test_dev_sample_is_head_of_the_seeded_shuffle():
    """The 100-row sample equals validation.shuffle(42)[:100], i.e. the
    notebook's original sampling rule, so the golden fixture still applies."""
    rows = sample_split(SST2, "dev", 100, SEED)
    raw = data._load_raw(SST2, "validation")
    assert idx_of(rows) == raw.shuffle(seed=SEED)["idx"][:100]


@pytest.mark.usefixtures("requested")
def test_prepare_datasets_uses_config_sample_size():
    rows = prepare_datasets(EXPERIMENT_CONFIG)
    assert {name: len(r) for name, r in rows.items()} == {
        "bert_sst2": EXPERIMENT_CONFIG.dev_sample_size,
        "gpt2_wikitext": EXPERIMENT_CONFIG.dev_sample_size,
    }


def test_config_is_frozen():
    with pytest.raises(AttributeError):
        EXPERIMENT_CONFIG.seed = 0  # type: ignore[misc]
