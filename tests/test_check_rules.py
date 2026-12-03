"""scripts/check_rules.py: the repo is clean, and every rule really fires."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_rules", ROOT / "scripts" / "check_rules.py"
)
assert _spec is not None
assert _spec.loader is not None
check_rules = importlib.util.module_from_spec(_spec)
sys.modules["check_rules"] = check_rules
_spec.loader.exec_module(check_rules)


def test_repository_has_no_violations():
    violations = check_rules.check(ROOT)
    assert violations == [], "\n".join(map(str, violations))


def make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    """A fake repo with a minimal attnlab package plus ``files``."""
    base = {"src/attnlab/attention.py": "def attention_rollout(stack):\n    ...\n"}
    for relative, text in {**base, **files}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def notebook(*cells: tuple[str, str]) -> str:
    return json.dumps(
        {
            "cells": [
                {"cell_type": kind, "metadata": {}, "source": text}
                for kind, text in cells
            ]
        }
    )


def rules(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, str]]:
    return [(v.path, v.rule) for v in check_rules.check(make_repo(tmp_path, files))]


@pytest.mark.parametrize(
    "code",
    [
        'prepare_datasets(config, split="test")',
        "prepare_datasets(config, split='test')",
        'rows = datasets["test"]',
        'split = "test"',
        'prepare_datasets(config, split="dev", allow_test=True)',
    ],
)
def test_r1_test_split_outside_final_eval(tmp_path, code):
    assert rules(tmp_path, {"app/main.py": code + "\n"}) == [("app/main.py", "R1")]


def test_r1_allows_final_eval_and_ignores_strings(tmp_path):
    final_eval = 'prepare_datasets(c, split="test", allow_test=True)\n'
    data = '"""Never pass split="test" here."""\nif split != "test":\n    pass\n'
    files = {"src/attnlab/final_eval.py": final_eval, "src/attnlab/data.py": data}
    assert rules(tmp_path, files) == []


def test_r2_from_pretrained_outside_models(tmp_path):
    files = {
        "src/attnlab/models.py": "AutoModel.from_pretrained('x')\n",
        "src/attnlab/ablation.py": "AutoTokenizer.from_pretrained('x')\n",
    }
    assert rules(tmp_path, files) == [("src/attnlab/ablation.py", "R2")]


def test_r2_catches_notebook_cells(tmp_path):
    files = {
        "notebooks/n.ipynb": notebook(
            ("markdown", "We never call from_pretrained() here."),
            ("code", "%matplotlib inline\nmodel = AutoModel.from_pretrained('bert')"),
        )
    }
    assert rules(tmp_path, files) == [("notebooks/n.ipynb [cell 2]", "R2")]


def test_r3_notebook_redefines_package_function(tmp_path):
    files = {
        "notebooks/n.ipynb": notebook(
            ("code", "def helper_for_this_plot(x):\n    return x"),
            ("code", "def attention_rollout(stack):\n    return stack"),
        )
    }
    assert rules(tmp_path, files) == [("notebooks/n.ipynb [cell 2]", "R3")]


def test_r4_show(tmp_path):
    files = {"src/attnlab/viz.py": "import matplotlib.pyplot as plt\nplt.show()\n"}
    assert rules(tmp_path, files) == [("src/attnlab/viz.py", "R4")]


@pytest.mark.parametrize(
    "sentence",
    [
        "Attention is an explanation of the prediction.",
        "These results show that attention weights are a faithful explanation.",
        "The attention map explains why the model predicted positive.",
        "Layer 12 attention explained the sentiment.",
        "Our ablation proves that attention identifies the key token.",
        "Rollout is fine. Attention heads are the explanation here.",
    ],
)
def test_r5_overclaims_are_flagged(tmp_path, sentence):
    assert rules(tmp_path, {"reports/findings.md": sentence + "\n"}) == [
        ("reports/findings.md", "R5")
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "Attention is not an explanation by itself.",
        "We never claim attention is an explanation.",
        "Do attention weights reliably explain model predictions?",
        "We test whether attention explains the prediction.",
        "Attention can explain some predictions, within limits.",
        "Attention-guided ablation flipped more predictions than random masking.",
        "Jain and Wallace argue attention is not explanation; Wiegreffe reply.",
        'Quoting: "attention is an explanation" <!-- claim-ok -->',
    ],
)
def test_r5_hedged_or_evidential_text_passes(tmp_path, sentence):
    assert rules(tmp_path, {"reports/findings.md": sentence + "\n"}) == []


def test_r5_reads_sentences_across_wrapped_lines(tmp_path):
    hedged = '"attention explains the prediction" is a claim we do\nnot make.\n'
    assert rules(tmp_path, {"reports/a.md": hedged}) == []
    claim = "Our figures clearly show that\nattention explains the label.\n"
    assert rules(tmp_path, {"reports/b.md": claim}) == [("reports/b.md", "R5")]


def test_r5_checks_notebook_markdown_not_code(tmp_path):
    files = {
        "notebooks/n.ipynb": notebook(
            ("code", "x = 'attention explains everything'"),
            ("markdown", "Clearly, attention explains the label."),
        )
    }
    assert rules(tmp_path, files) == [("notebooks/n.ipynb", "R5")]


def test_r6_drafts_must_use_placeholders(tmp_path):
    draft = (
        "Accuracy was {{accuracy:.3f}} on {{n_examples}} sentences.\n"
        "Masking flipped 5.7% of predictions across 12 layers.\n"
        "Margin dropped by 0.91 on average.\n"
    )
    found = rules(tmp_path, {"reports/drafts/results.md": draft})
    assert found == [("reports/drafts/results.md", "R6")] * 2


def test_r6_applies_only_to_drafts(tmp_path):
    assert rules(tmp_path, {"reports/README.md": "Accuracy 0.917.\n"}) == []


def test_main_exit_code(tmp_path):
    clean = make_repo(tmp_path / "clean", {})
    dirty = make_repo(tmp_path / "dirty", {"app/main.py": 'x = d["test"]\n'})
    assert check_rules.main(["check_rules", str(clean)]) == 0
    assert check_rules.main(["check_rules", str(dirty)]) == 1


def test_r6_number_ok_exempts_only_its_own_line(tmp_path):
    draft = "BUSA 611 (1.5 credits) <!-- number-ok -->\nAccuracy was 0.917 on dev.\n"
    found = rules(tmp_path, {"reports/drafts/results.md": draft})
    assert found == [("reports/drafts/results.md", "R6")]
