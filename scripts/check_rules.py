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

Rules on prose (Markdown files and notebook Markdown cells):

R5  No overclaiming: a sentence may not assert that attention *is* an
    explanation, that attention *explains* a prediction, or that a result
    *proves* something about attention. Sentences (joined across wrapped
    lines) that negate or question the claim (not, never, whether, does,
    can, ...) are fine. A sentence containing ``<!-- claim-ok -->`` is
    exempt (e.g. quoting a paper to rebut it).
R6  Report drafts (reports/drafts/*.md) contain no hand-written decimal
    numbers. Every value is a ``{{placeholder}}`` that ``make report`` fills
    from reports/eval.json, so a draft cannot invent or mistype a metric.
    A line containing ``<!-- number-ok -->`` is exempt, for numbers that
    are facts rather than results (a course credit count, an arXiv id).
"""

from __future__ import annotations

import ast
import json
import re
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


# --- prose rules -------------------------------------------------------------

PROSE_SKIP_DIRS = {".venv", ".git", "node_modules", ".pytest_cache", ".ruff_cache"}
DRAFTS = "reports/drafts/"
CLAIM_OK = "<!-- claim-ok -->"
NUMBER_OK = "<!-- number-ok -->"
ATTENTION = r"attention(?:[- ](?:weights?|scores?|maps?|patterns?|heads?))?"
OVERCLAIMS = [
    re.compile(
        rf"\b{ATTENTION}\s+(?:is|are)\s+(?:an?\s+|the\s+)?"
        r"(?:faithful\s+|reliable\s+|true\s+|valid\s+)?explanations?\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b{ATTENTION}\s+(?:explains?|explained)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:proves?|proven|proved)\s+(?:that\s+)?(?:the\s+)?attention\b",
        re.IGNORECASE,
    ),
]
HEDGES = re.compile(
    r"\b(?:not|never|no|whether|if|does|do|did|can|could|may|might|"
    r"cannot|claim|claims|assume|assumes)\b|n't|\?",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")
DECIMAL = re.compile(r"(?<![\w.])\d*\.\d+(?![\w.])")


@dataclass(frozen=True)
class Prose:
    path: str
    lines: list[str]  # (cell-flattened for notebooks)


def load_prose(root: Path) -> list[Prose]:
    documents = []
    for path in sorted(root.rglob("*.md")):
        if PROSE_SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        documents.append(
            Prose(path.relative_to(root).as_posix(), path.read_text().splitlines())
        )
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        lines: list[str] = []
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "markdown":
                source = cell["source"]
                text = "".join(source) if isinstance(source, list) else source
                lines += [*text.splitlines(), ""]
        documents.append(Prose(path.relative_to(root).as_posix(), lines))
    return documents


def _paragraphs(lines: list[str]) -> Iterator[tuple[int, str]]:
    """(first line number, text) per block of non-blank lines.

    Sentences wrap across lines in Markdown, so a hedge on the next line
    ("... is a claim we do\\nnot make.") must be seen with its claim.
    """
    start, block = 0, []
    for number, line in enumerate([*lines, ""], start=1):
        if line.strip():
            start = start or number
            block.append(line.strip())
        elif block:
            yield start, " ".join(block)
            start, block = 0, []


def check_overclaims(document: Prose) -> Iterator[Violation]:
    for number, paragraph in _paragraphs(document.lines):
        for sentence in SENTENCE_END.split(paragraph):
            if CLAIM_OK in sentence or HEDGES.search(sentence):
                continue
            for pattern in OVERCLAIMS:
                match = pattern.search(sentence)
                if match:
                    yield Violation(
                        document.path,
                        number,
                        "R5",
                        f"overclaim {match.group(0)!r}: report evidence and "
                        "limits, not that attention is an explanation",
                    )
                    break


def check_draft_numbers(document: Prose) -> Iterator[Violation]:
    if not document.path.startswith(DRAFTS):
        return
    for number, line in enumerate(document.lines, start=1):
        if NUMBER_OK in line:
            continue
        for match in DECIMAL.finditer(PLACEHOLDER.sub("", line)):
            yield Violation(
                document.path,
                number,
                "R6",
                f"hand-written number {match.group(0)!r} in a report draft; "
                "use a {{metric}} placeholder filled by `make report`",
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
    for document in load_prose(root):
        violations += check_overclaims(document)
        violations += check_draft_numbers(document)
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
