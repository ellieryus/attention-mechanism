"""Streamlit smoke test (``python -m attnlab.verify app``).

Runs app/main.py headlessly with streamlit.testing.v1.AppTest: the app loads,
each model can be selected, and a custom sentence renders heatmaps without
raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache
from streamlit.testing.v1 import AppTest

from attnlab.config import EXPERIMENT_CONFIG

pytestmark = pytest.mark.app

APP = Path(__file__).resolve().parents[1] / "app" / "main.py"
SENTENCE = "A painfully slow film, rescued by one wonderful performance."


def cached(track_name: str) -> bool:
    track = EXPERIMENT_CONFIG.track(track_name)
    path = try_to_load_from_cache(
        track.model, "config.json", revision=track.model_revision
    )
    return isinstance(path, str)


def start() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    return app


def test_app_loads_with_every_track_selectable():
    app = start()
    assert not app.exception
    assert app.selectbox(key="track").options == [
        f"{t.name} ({t.model})" for t in EXPERIMENT_CONFIG.tracks
    ]


@pytest.mark.parametrize("track", [t.name for t in EXPERIMENT_CONFIG.tracks])
def test_custom_sentence_renders_heatmaps(track):
    if not cached(track):
        pytest.skip(f"{track} not in the HuggingFace cache (run `make fetch`)")
    app = start()
    app.selectbox(key="track").select(track).run()
    app.text_area(key="text").input(SENTENCE).run()
    assert not app.exception
    assert app.selectbox(key="track").value == track
    # attention + rollout heatmaps, plus the probability-shift chart for BERT
    expected = (
        3 if EXPERIMENT_CONFIG.track(track).kind == "sequence-classification" else 2
    )
    assert len(app.get("image")) == expected


def test_head_view_and_empty_input():
    if not cached("bert_sst2"):
        pytest.skip("bert_sst2 not cached")
    app = start()
    app.selectbox(key="view").select("head 3").run()
    app.slider(key="layer").set_value(1).run()
    assert not app.exception
    app.text_area(key="text").input("   ").run()
    assert not app.exception
    assert any("Type a sentence" in info.value for info in app.info)
