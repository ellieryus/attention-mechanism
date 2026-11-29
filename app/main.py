"""Streamlit entry point for the attention exploration app."""

from __future__ import annotations

import streamlit as st

from attnlab.config import EXPERIMENT_CONFIG

st.set_page_config(page_title="Transformer Attention Explorer", layout="wide")


def render_attention_tab(text: str, model_name: str) -> None:
    """Render the main attention visualization placeholder."""
    st.subheader("Attention visualization")
    st.caption(f"Model: {model_name}")
    st.info("Attention extraction and chart rendering will be implemented here.")
    st.write({"text": text, "status": "UI stub"})


def render_reliability_tab(text: str, model_name: str) -> None:
    """Render the reliability research placeholder."""
    st.subheader("Reliability Check")
    st.caption(f"Model: {model_name}")
    st.info("Ablation, gradient correlation, and attention rollout will appear here.")
    st.write({"text": text, "status": "UI stub"})


def main() -> None:
    """Render the application shell without wiring business logic yet."""
    st.title("Understanding NLP through Transformer Attention")
    model_name = st.selectbox(
        "Track", [track.name for track in EXPERIMENT_CONFIG.tracks]
    )
    text = st.text_area(
        "Input text", "The model's attention is not automatically an explanation."
    )
    attention_tab, reliability_tab = st.tabs(["Attention", "Reliability Check"])
    with attention_tab:
        render_attention_tab(text, model_name)
    with reliability_tab:
        render_reliability_tab(text, model_name)


if __name__ == "__main__":
    main()
