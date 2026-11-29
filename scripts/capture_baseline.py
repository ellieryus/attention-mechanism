"""Step 0: freeze the notebook's current results as a golden fixture.

This script deliberately copies the ORIGINAL notebook logic (cells 7, 16, 19,
21, 23, 26) instead of importing the future package. The fixture it writes is
the reference that every later migration step must reproduce.

Run once, from the repository root, with the notebook's environment:

    HF_HUB_OFFLINE=1 python scripts/capture_baseline.py

HF_HUB_OFFLINE=1 forces the exact model/dataset revisions already in the local
cache, which are the ones that produced validation accuracy 0.93.
"""

from __future__ import annotations

import json
import platform
import random
from pathlib import Path

# numpy must be imported before torch in this conda env (libomp conflict).
import numpy as np
import torch
import datasets
import transformers
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SEED = 42
SAMPLE_SIZE = 100
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
OUTPUT = Path("tests/fixtures/sst2_val_seed42.json")


def set_seed(seed: int) -> None:  # notebook cell 7
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def attention_rollout(attention: tuple[torch.Tensor, ...]) -> np.ndarray:  # cell 26
    sequence_length = attention[0].shape[-1]
    rollout = torch.eye(sequence_length)
    for layer_attention in attention:
        layer_average = layer_attention[0].mean(dim=0)
        layer_with_residual = layer_average + torch.eye(sequence_length)
        layer_with_residual = layer_with_residual / layer_with_residual.sum(
            dim=-1, keepdim=True
        )
        rollout = layer_with_residual @ rollout
    return rollout.numpy()


def main() -> None:
    set_seed(SEED)
    sst2 = load_dataset("nyu-mll/glue", "sst2")
    validation = sst2["validation"]
    rows = [
        dict(row)
        for row in validation.shuffle(seed=SEED).select(
            range(min(SAMPLE_SIZE, len(validation)))
        )
    ]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, attn_implementation="eager"
    )
    model.eval()

    examples = []
    attentions = []
    for row in rows:  # cell 7, run_bert_baseline
        inputs = tokenizer(
            row["sentence"], return_tensors="pt", truncation=True, max_length=128
        )
        with torch.inference_mode():
            output = model(**inputs, output_attentions=True)
        probabilities = torch.softmax(output.logits[0], dim=-1)
        predicted = int(torch.argmax(probabilities))
        examples.append(
            {
                "idx": int(row["idx"]),
                "sentence": row["sentence"],
                "label": int(row["label"]),
                "predicted_label": predicted,
                "probabilities": [float(p) for p in probabilities],
                "num_tokens": int(inputs["input_ids"].shape[1]),
            }
        )
        attentions.append(output.attentions)

    correct = sum(e["label"] == e["predicted_label"] for e in examples)

    # Cell 19 picks the first correct example; cells 21/26 compare views of it.
    example_index = next(
        i for i, e in enumerate(examples) if e["label"] == e["predicted_label"]
    )
    example_attention = attentions[example_index]
    last_layer_mean = example_attention[-1][0].mean(dim=0).numpy()
    rollout = attention_rollout(example_attention)

    # Cell 23, attention_guided_ablation with defaults layer=-1, head=0.
    text = examples[example_index]["sentence"]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    cls_attention = example_attention[-1][0, 0, 0]
    special_ids = set(tokenizer.all_special_ids)
    candidates = [
        i
        for i, tid in enumerate(inputs["input_ids"][0].tolist())
        if tid not in special_ids
    ]
    selected = max(candidates, key=lambda i: float(cls_attention[i]))
    masked_inputs = {k: v.clone() for k, v in inputs.items()}
    masked_inputs["input_ids"][0, selected] = tokenizer.mask_token_id
    with torch.inference_mode():
        masked = model(**masked_inputs)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    fixture = {
        "description": "Golden results from notebooks/exploration.ipynb (step 0).",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "numpy": np.__version__,
            "device": "cpu",
        },
        "model": {
            "name": MODEL_NAME,
            "revision": getattr(model.config, "_commit_hash", None),
            "id2label": {str(k): v for k, v in model.config.id2label.items()},
        },
        "dataset": {
            "name": "nyu-mll/glue",
            "config": "sst2",
            "split": "validation",
            "split_size": len(validation),
            "cache_file": validation.cache_files[0]["filename"].split(
                "huggingface/datasets/"
            )[-1],
        },
        "sample": {"seed": SEED, "size": len(examples)},
        "accuracy": {"correct": correct, "total": len(examples)},
        "examples": examples,
        "worked_example": {
            "example_index": example_index,
            "tokens": tokens,
            "last_layer_mean_cls_row": [float(x) for x in last_layer_mean[0]],
            "rollout_cls_row": [float(x) for x in rollout[0]],
            "ablation": {
                "layer": -1,
                "head": 0,
                "selected_index": selected,
                "selected_token": tokens[selected],
                "original_probabilities": examples[example_index]["probabilities"],
                "masked_probabilities": [
                    float(p) for p in torch.softmax(masked.logits[0], dim=-1)
                ],
            },
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
    print(f"accuracy = {correct}/{len(examples)} = {correct / len(examples):.2f}")
    print(f"model revision = {fixture['model']['revision']}")
    print(f"worked example {example_index}: masked '{tokens[selected]}'")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
