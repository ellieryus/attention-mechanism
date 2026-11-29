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


def test_main_exit_code(tmp_path):
    clean = make_repo(tmp_path / "clean", {})
    dirty = make_repo(tmp_path / "dirty", {"app/main.py": 'x = d["test"]\n'})
    assert check_rules.main(["check_rules", str(clean)]) == 0
    assert check_rules.main(["check_rules", str(dirty)]) == 1
