"""Streamlit app: explore attention for a custom sentence.

A thin consumer of attnlab: it never imports transformers or datasets
(enforced by import-linter) and every chart comes from attnlab.viz.
Run with ``make app``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import streamlit as st

from attnlab import viz
from attnlab.ablation import attention_guided_ablation
from attnlab.attention import aggregate_attention, attention_matrix, attention_rollout
from attnlab.config import EXPERIMENT_CONFIG
from attnlab.inference import forward_with_attention
from attnlab.models import load_track

if TYPE_CHECKING:
    from attnlab.models import LoadedTrack

DEFAULT_TEXT = "The film is not as good as the trailer promised."
TRACK_NAMES = [track.name for track in EXPERIMENT_CONFIG.tracks]


@st.cache_resource(show_spinner="Loading model...")
def cached_track(name: str) -> LoadedTrack:
    return load_track(name)


def head_view(attention: np.ndarray, layer: int, view: str) -> tuple[np.ndarray, str]:
    """The matrix to plot for a head selector value, and its colorbar label."""
    if view == "mean":
        return aggregate_attention(attention, layer, "mean"), "Attention weight"
    if view == "max":
        matrix = aggregate_attention(attention, layer, "max")
        return matrix, "Max over heads (rows do not sum to 1)"
    head = int(view.removeprefix("head ")) - 1
    return attention_matrix(attention, layer, head), "Attention weight"


def main() -> None:
    st.set_page_config(page_title="Transformer Attention Explorer", layout="wide")
    st.title("Do attention weights explain predictions?")

    track_name = st.selectbox(
        "Model",
        TRACK_NAMES,
        key="track",
        format_func=lambda name: f"{name} ({EXPERIMENT_CONFIG.track(name).model})",
    )
    track = EXPERIMENT_CONFIG.track(track_name)
    text = st.text_area("Input text", DEFAULT_TEXT, key="text")
    if not text.strip():
        st.info("Type a sentence to see its attention.")
        return

    model, tokenizer = cached_track(track_name)
    result = forward_with_attention(model, tokenizer, text, track.max_length)
    layers, heads = result.attention.shape[:2]

    left, right = st.columns(2)
    layer = left.slider("Layer", 1, layers, layers, key="layer") - 1
    view = right.selectbox(
        "Heads", ["mean", "max", *[f"head {h + 1}" for h in range(heads)]], key="view"
    )

    attention_tab, rollout_tab, reliability_tab = st.tabs(
        ["Attention", "Rollout", "Reliability check"]
    )
    with attention_tab:
        matrix, label = head_view(result.attention, layer, view)
        st.pyplot(
            viz.plot_attention_heatmap(
                matrix,
                result.tokens,
                title=f"Layer {layer + 1}, {view}",
                colorbar_label=label,
            )
        )
    with rollout_tab:
        st.caption("Rollout composes mean attention plus the residual over layers.")
        st.pyplot(
            viz.plot_attention_heatmap(
                attention_rollout(result.attention),
                result.tokens,
                title="Attention rollout",
            )
        )
    with reliability_tab:
        if track.kind == "sequence-classification":
            names = track.label_names
            confidence = result.probabilities[result.prediction]
            st.metric("Prediction", names[result.prediction], f"{confidence:.3f}")
            ablation = attention_guided_ablation(
                model, tokenizer, text, max_length=track.max_length
            )
            st.pyplot(
                viz.plot_probability_shift(
                    ablation.original_probabilities,
                    ablation.masked_probabilities,
                    names,
                    ablation.selected_token,
                )
            )
        else:
            next_token = tokenizer.decode([result.prediction])
            st.metric("Predicted next token", repr(next_token))
            st.info("Attention-guided ablation needs a [MASK] token: BERT only.")


if __name__ == "__main__":
    main()
