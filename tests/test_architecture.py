"""Static checks on the source code itself (src/, app/ and the notebook).

These read code with ``ast`` instead of running it, so they catch a rule
being broken anywhere - including a notebook cell that never gets executed.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "attnlab"


def notebook_source(path: Path) -> str:
    cells = json.loads(path.read_text())["cells"]
    lines = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).splitlines():
            stripped = line.lstrip()
            # IPython magics and shell escapes are not Python syntax.
            lines.append("" if stripped.startswith(("%", "!")) else line)
        lines.append("")
    return "\n".join(lines)


def sources() -> dict[str, ast.Module]:
    files = {p: p.read_text() for p in [*PACKAGE.glob("*.py"), *ROOT.glob("app/*.py")]}
    files.update({p: notebook_source(p) for p in ROOT.glob("notebooks/*.ipynb")})
    return {str(p.relative_to(ROOT)): ast.parse(text) for p, text in files.items()}


SOURCES = sources()


def calls(tree: ast.Module):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            yield name, node


def where(predicate) -> set[str]:
    return {
        path
        for path, tree in SOURCES.items()
        if any(predicate(n, c) for n, c in calls(tree))
    }


def imported_modules(tree: ast.Module) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_scan_covers_the_notebook_and_the_package():
    assert "notebooks/exploration.ipynb" in SOURCES
    assert "src/attnlab/models.py" in SOURCES


def test_models_are_loaded_only_in_models_py():
    assert where(lambda name, _: name == "from_pretrained") == {"src/attnlab/models.py"}


def test_datasets_are_loaded_only_in_data_py():
    assert where(lambda name, _: name == "load_dataset") == {"src/attnlab/data.py"}


def test_allow_test_true_only_in_final_eval():
    def passes_allow_test_true(_, call):
        return any(
            kw.arg == "allow_test"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in call.keywords
        )

    assert where(passes_allow_test_true) == {"src/attnlab/final_eval.py"}


def test_no_one_asks_for_the_test_split_by_name():
    def asks_for_test(_, call):
        args = [*call.args, *(kw.value for kw in call.keywords if kw.arg == "split")]
        return any(isinstance(a, ast.Constant) and a.value == "test" for a in args)

    assert where(asks_for_test) <= {"src/attnlab/final_eval.py"}


ALLOWED_VIZ_IMPORTS = {"__future__", "collections.abc", "typing", "numpy", "pandas"}
FORBIDDEN_IN_PURE_MODULES = {"torch", "transformers", "datasets", "captum"}


def test_viz_imports_only_plotting_libraries():
    modules = imported_modules(SOURCES["src/attnlab/viz.py"])
    unexpected = {
        m
        for m in modules
        if m not in ALLOWED_VIZ_IMPORTS and m.split(".")[0] != "matplotlib"
    }
    assert unexpected == set()


@pytest.mark.parametrize("module", ["viz", "attention"])
def test_pure_modules_do_not_import_ml_frameworks(module):
    modules = imported_modules(SOURCES[f"src/attnlab/{module}.py"])
    assert {m.split(".")[0] for m in modules} & FORBIDDEN_IN_PURE_MODULES == set()


def test_importing_viz_does_not_pull_in_torch_or_data_libraries():
    """Catches indirect imports too (e.g. via attnlab/__init__.py)."""
    code = (
        "import sys, attnlab.viz, attnlab.attention;"
        "bad = {'torch', 'transformers', 'datasets'} & set(sys.modules);"
        "print(sorted(bad)); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_nothing_calls_plt_show():
    assert where(lambda name, _: name == "show") == set()


def test_notebook_defines_no_functions():
    """Stable logic lives in attnlab; the notebook only calls it."""
    tree = SOURCES["notebooks/exploration.ipynb"]
    defined = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert defined == []
