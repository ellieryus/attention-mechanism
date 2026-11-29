"""Project rules that ruff, pyright and import-linter cannot express.

Run:  python scripts/check_rules.py [ROOT]      (exit 1 on any violation)

Rules, checked on the AST of real code (comments, docstrings and Markdown
cells are ignored, and quoting style does not matter):

R1  The test split is requested only by src/attnlab/final_eval.py:
    no ``split="test"`` keyword, no ``split = "test"`` assignment, no
    ``[...]["test"]`` subscript, no ``allow_test=True`` anywhere else.
    tests/test_data.py is exempt: it asks for "test" to prove the guard
    refuses it.
R2  ``from_pretrained`` is called only in src/attnlab/models.py.
R3  A notebook code cell never defines a function or class whose name
    already exists in attnlab (one implementation of each thing).
R4  Nothing calls ``.show()``: plots return Figures (``plt.show`` would
    print nothing in Streamlit and leak figures in tests).
"""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FINAL_EVAL = "src/attnlab/final_eval.py"
MODELS = "src/attnlab/models.py"
TEST_SPLIT_EXEMPT = {FINAL_EVAL, "tests/test_data.py"}
SCANNED_DIRS = ("src", "app", "scripts", "tests", "notebooks", ".claude/hooks")


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} {self.message}"


@dataclass(frozen=True)
class Source:
    path: str  # relative to the root, with forward slashes
    tree: ast.Module
    is_notebook: bool
    cell_of_line: dict[int, int]  # notebook line -> cell number (1-based)

    def where(self, node: ast.AST) -> int:
        return getattr(node, "lineno", 0)

    def label(self, node: ast.AST) -> str:
        if not self.is_notebook:
            return self.path
        return f"{self.path} [cell {self.cell_of_line.get(self.where(node), '?')}]"


def _notebook_code(path: Path) -> tuple[str, dict[int, int]]:
    lines: list[str] = []
    cell_of_line: dict[int, int] = {}
    for number, cell in enumerate(json.loads(path.read_text())["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else source
        for line in text.splitlines():
            # IPython magics (%...) and shell escapes (!...) are not Python.
            lines.append("" if line.lstrip().startswith(("%", "!")) else line)
            cell_of_line[len(lines)] = number
        lines.append("")
    return "\n".join(lines), cell_of_line


def load_sources(root: Path) -> list[Source]:
    sources = []
    for directory in SCANNED_DIRS:
        base = root / directory
        if not base.exists():
            continue
        for path in sorted([*base.rglob("*.py"), *base.rglob("*.ipynb")]):
            if ".ipynb_checkpoints" in path.parts or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(root).as_posix()
            if path.suffix == ".ipynb":
                text, cells = _notebook_code(path)
                tree = ast.parse(text, filename=relative)
                sources.append(Source(relative, tree, True, cells))
            else:
                tree = ast.parse(path.read_text(), filename=relative)
                sources.append(Source(relative, tree, False, {}))
    return sources


def _is_test(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == "test"


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def check_test_split(source: Source) -> Iterator[Violation]:
    if source.path in TEST_SPLIT_EXEMPT:
        return
    for node in ast.walk(source.tree):
        found = None
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "split" and _is_test(keyword.value):
                    found = 'split="test"'
                if (
                    keyword.arg == "allow_test"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                ):
                    found = "allow_test=True"
        elif isinstance(node, ast.Subscript) and _is_test(node.slice):
            found = '["test"]'
        elif isinstance(node, ast.Assign) and _is_test(node.value):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "split" in names:
                found = 'split = "test"'
        if found:
            yield Violation(
                source.label(node),
                source.where(node),
                "R1",
                f"{found}: only {FINAL_EVAL} may request the held-out test split",
            )


def check_from_pretrained(source: Source) -> Iterator[Violation]:
    if source.path == MODELS:
        return
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Call) and _call_name(node) == "from_pretrained":
            yield Violation(
                source.label(node),
                source.where(node),
                "R2",
                f"from_pretrained called outside {MODELS}; "
                "use attnlab.models.load_track",
            )


def package_names(sources: list[Source]) -> set[str]:
    names: set[str] = set()
    for source in sources:
        if source.path.startswith("src/attnlab/"):
            names.update(
                node.name
                for node in source.tree.body
                if isinstance(node, ast.FunctionDef | ast.ClassDef)
            )
    return names


def check_notebook_duplicates(source: Source, names: set[str]) -> Iterator[Violation]:
    if not source.is_notebook:
        return
    for node in ast.walk(source.tree):
        is_definition = isinstance(node, ast.FunctionDef | ast.ClassDef)
        if is_definition and node.name in names:
            yield Violation(
                source.label(node),
                source.where(node),
                "R3",
                f"notebook redefines {node.name!r}, which exists in attnlab; import it",
            )


def check_show(source: Source) -> Iterator[Violation]:
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Call) and _call_name(node) == "show":
            yield Violation(
                source.label(node),
                source.where(node),
                "R4",
                "show() called; return the Figure and let the caller display it",
            )


def check(root: Path) -> list[Violation]:
    sources = load_sources(root)
    names = package_names(sources)
    violations: list[Violation] = []
    for source in sources:
        violations += check_test_split(source)
        violations += check_from_pretrained(source)
        violations += check_notebook_duplicates(source, names)
        violations += check_show(source)
    return violations


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1]
    violations = check(root)
    for violation in violations:
        print(violation)
    print(f"check_rules: {len(violations)} violation(s)")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
