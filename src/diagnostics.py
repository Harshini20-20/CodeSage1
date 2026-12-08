"""Static diagnostics for uploaded Python source (never executes uploaded code)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from pyflakes.checker import Checker

from src.parser import CodeParser


def analyze_file(file_path: Path) -> list[dict[str, Any]]:
    """Return syntax and undefined-name diagnostics for one Python file."""
    parsed = CodeParser().parse_file(file_path)
    if parsed.status == "empty":
        return []
    if parsed.status == "syntax_error":
        return [{
            "file": file_path.name,
            "source_path": str(file_path),
            "line": parsed.error_line or 1,
            "type": "Syntax Error",
            "message": parsed.error or "Invalid Python syntax.",
            "suggestion": "Check the syntax near this line, including brackets, quotes, and indentation.",
            "severity": "error",
        }]

    tree = ast.parse(parsed.content, filename=str(file_path))
    checker = Checker(tree, str(file_path))
    diagnostics: list[dict[str, Any]] = []
    for message in checker.messages:
        if message.__class__.__name__ != "UndefinedName":
            continue
        name = str(message.message_args[0])
        diagnostics.append({
            "file": file_path.name,
            "source_path": str(file_path),
            "line": message.lineno,
            "type": "Name Error",
            "message": f"Variable '{name}' is not defined.",
            "suggestion": f"Define '{name}' before using it, or check for a spelling mistake.",
            "severity": "error",
        })
    return diagnostics


def analyze_files(file_paths: list[Path]) -> list[dict[str, Any]]:
    """Analyze Python files independently so one syntax error cannot stop others."""
    diagnostics: list[dict[str, Any]] = []
    for path in file_paths:
        if not path.is_file() or path.suffix.lower() != ".py":
            continue
        try:
            diagnostics.extend(analyze_file(path))
        except (OSError, UnicodeError, ValueError) as exc:
            diagnostics.append({
                "file": path.name,
                "source_path": str(path),
                "line": 1,
                "type": "File Error",
                "message": f"Could not analyze this file: {exc}",
                "suggestion": "Check that the file is readable UTF-8 Python source.",
                "severity": "error",
            })
    return diagnostics
