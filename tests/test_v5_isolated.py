"""Tests that V5 stays self-contained."""

# ruff: noqa: S101

import ast
import re
from pathlib import Path


def test_v5_does_not_import_previous_versions() -> None:
    pattern = re.compile(r"\b(?:from|import)\s+v[1-4]\b")
    v5_root = Path(__file__).resolve().parent.parent / "v5"

    offenders: list[str] = []
    for path in sorted(v5_root.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(path.name)

    assert offenders == []


def test_v5_does_not_keep_pipeline_prefixed_modules() -> None:
    v5_root = Path(__file__).resolve().parent.parent / "v5"
    offenders = sorted(path.name for path in v5_root.glob("pipeline_*.py"))
    assert offenders == []


def test_v5_uses_only_top_level_imports() -> None:
    v5_root = Path(__file__).resolve().parent.parent / "v5"
    offenders: list[str] = []

    for path in sorted(v5_root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            for nested in getattr(node, "body", []):
                if isinstance(nested, ast.Import | ast.ImportFrom):
                    offenders.append(f"{path.name}:{nested.lineno}")

    assert offenders == []
