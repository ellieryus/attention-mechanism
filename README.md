# Understanding NLP by Exploring Attention Mechanisms in Transformer Models

McGill independent study project, 1.5 credits, planned for approximately six weeks.

This project will become an interactive Streamlit app for exploring attention weights in BERT, GPT-2, and potentially other HuggingFace Transformer models. The research question is:

> Do attention weights reliably explain model predictions?

The initial repository is intentionally scaffold-only. Core mathematics and model wiring are left as explicit stubs so the implementation can develop alongside the study of the methods.

## Architecture

```text
app/       Streamlit presentation only. It owns controls, tabs, and display states.
core/      Domain contracts and future attention extraction, aggregation, tokenization,
           and reliability evaluation logic.
models/    HuggingFace loading and caching adapters behind a ModelProvider interface.
viz/       Chart builders that accept plain data and return chart objects.
tests/     Unit tests mirroring core/ and models/.
notebooks/ Scratch experiments. Nothing here is imported by the app.
reports/   Methodology, findings, figures, and evaluation notes.
config/    Model registry and project configuration.
```

The dependency direction is deliberately one-way: `app` will call `core`, `models`, and `viz`; visualization builders will not import Streamlit; and the research protocols in `core/evaluation.py` will not depend on a particular visualization library.

## Complexity expectations

Constant time is appropriate for small registry lookups and average case cache access. It is not possible for the main workload: tokenization, Transformer inference, attention matrices, correlation, ablation, and chart rendering all depend on the input size or model dimensions. The implementation should avoid unnecessary passes and copies, but it should report honest complexity rather than forcing every operation into O(1).

The intended structure keeps repeated work visible. Model objects are cached by name, attention extraction happens once per requested input, and visualization receives already prepared data. Future experiments should measure memory use as well as runtime because attention storage grows with sequence length and the number of layers and heads.

## Research protocol scaffold

`core/evaluation.py` defines a shared `ReliabilityTest` interface and three planned protocols:

1. `AblationTest` masks high-attention tokens and measures prediction or logit shift.
2. `GradientCorrelationTest` compares attention with Integrated Gradients or a similar saliency method.
3. `AttentionRolloutTest` compares last-layer attention with cross-layer rollout.

`ReliabilityResult` gives the tests a comparable result shape while leaving the score, threshold, and supporting data decisions open.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
```

Run the scaffold tests:

```bash
pytest
```

Launch the UI stub:

```bash
streamlit run app/main.py
```

## Six-week direction

Use the notebooks for controlled experiments, move stable domain behavior into `core/`, keep model-specific loading in `models/`, and record methodological decisions in `reports/`. The final deliverables are the deployed web app, source code, and a report covering methodology, findings, and implications for machine-learning explainability.
