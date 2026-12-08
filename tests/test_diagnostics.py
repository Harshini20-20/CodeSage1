from __future__ import annotations

import io
import zipfile
from pathlib import Path

from src.diagnostics import analyze_file, analyze_files


def test_valid_python_has_no_diagnostics(tmp_path: Path) -> None:
    source = tmp_path / "valid.py"
    source.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    assert analyze_file(source) == []


def test_reports_syntax_error_with_file_and_line(tmp_path: Path) -> None:
    source = tmp_path / "broken.py"
    source.write_text("print('hello'\n", encoding="utf-8")
    result = analyze_file(source)
    assert len(result) == 1
    assert result[0]["type"] == "Syntax Error"
    assert result[0]["file"] == "broken.py"
    assert result[0]["line"] == 1
    assert result[0]["source_path"] == str(source)


def test_reports_undefined_name(tmp_path: Path) -> None:
    source = tmp_path / "names.py"
    source.write_text("print(missing_value)\n", encoding="utf-8")
    result = analyze_file(source)
    assert len(result) == 1
    assert result[0]["type"] == "Name Error"
    assert result[0]["line"] == 1
    assert "missing_value" in result[0]["message"]
    assert result[0]["source_path"] == str(source)


def test_syntax_error_does_not_stop_other_files(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    undefined = tmp_path / "undefined.py"
    broken.write_text("if True print('no')\n", encoding="utf-8")
    undefined.write_text("print(unknown)\n", encoding="utf-8")
    results = analyze_files([broken, undefined])
    assert {item["type"] for item in results} == {"Syntax Error", "Name Error"}


def test_zip_python_files_and_ignore_non_python(tmp_path: Path) -> None:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("src/app.py", "print(unknown)\n")
        zf.writestr("README.txt", "not Python")
    with zipfile.ZipFile(io.BytesIO(archive.getvalue())) as zf:
        python_file = tmp_path / "app.py"
        python_file.write_bytes(zf.read("src/app.py"))
    results = analyze_files([python_file, tmp_path / "README.txt"])
    assert len(results) == 1
    assert results[0]["type"] == "Name Error"


def test_empty_file_has_no_diagnostics(tmp_path: Path) -> None:
    source = tmp_path / "empty.py"
    source.write_text("  \n", encoding="utf-8")
    assert analyze_file(source) == []
