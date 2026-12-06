"""Guards the purity rules of the core and the bot runtime by scanning their
imports, float literals and divisions. Bots must be as deterministic as the
core: they run inside the same reproducible match."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "duelab"
PURE_DIRS = (PACKAGE / "core", PACKAGE / "bot")

# Modules that break determinism or pull rendering/ML into pure code.
FORBIDDEN_IMPORTS = {"random", "time", "datetime", "pygame", "numpy", "torch", "gymnasium"}


def _core_sources() -> list[tuple[Path, ast.Module]]:
    sources: list[tuple[Path, ast.Module]] = []
    for directory in PURE_DIRS:
        files = sorted(directory.rglob("*.py"))
        assert files, f"no sources found in {directory}"
        sources += [(f, ast.parse(f.read_text(), filename=str(f))) for f in files]
    return sources


def test_core_has_no_forbidden_imports() -> None:
    for path, tree in _core_sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                assert root not in FORBIDDEN_IMPORTS, f"{path.name}:{node.lineno} imports {name}"


def test_core_has_no_float_literals() -> None:
    for path, tree in _core_sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                assert False, f"{path.name}:{node.lineno} float literal {node.value!r}"


def test_core_division_only_in_intmath() -> None:
    # `/` yields floats; `//` and `%` round differently from C# on negatives.
    for path, tree in _core_sources():
        for node in ast.walk(tree):
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):
                assert False, f"{path.name}:{node.lineno} true division"
            if path.name == "intmath.py":
                continue
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                assert False, f"{path.name}:{node.lineno} use core.intmath instead of // or %"


def test_core_imports() -> None:
    import duelab.core  # noqa: F401