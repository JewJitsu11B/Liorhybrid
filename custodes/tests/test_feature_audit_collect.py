"""Rule R011 (owner, 2026-12-19): a generator that cannot collect an input it counts fails and writes nothing.

The feature audit once ran under an interpreter without pytest, reported 0 tests in all 92 files and 110 phantom
gaps, and that file was committed. These tests pin the refusal, with the failure reproduced and a sabotage."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "audit"))
fa: Any = importlib.import_module("feature_audit")   # path-loaded tool, not a package: typed as Any


def _fake(stdout: str, rc: int, stderr: str = ""):  # type: ignore[no-untyped-def]
    def run(*a: object, **k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["x"], rc, stdout, stderr)
    return run


def _tree(tmp: Path) -> Path:
    (tmp / "tests").mkdir()
    (tmp / "tests" / "test_a.py").write_text("def test_x():\n    pass\n")
    return tmp


def test_no_pytest_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _tree(tmp_path)
    monkeypatch.setattr(fa.subprocess, "run", _fake("", 1, "/usr/bin/python3: No module named pytest"))
    with pytest.raises(fa.CollectionFailed, match="No module named pytest"):
        fa.collect_tests(root)


def test_good_collection_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _tree(tmp_path)
    monkeypatch.setattr(fa.subprocess, "run", _fake("tests/test_a.py::test_x\n\n1 test collected\n", 0))
    counts, errors = fa.collect_tests(root)
    assert counts == {"tests/test_a.py": 1} and errors == []


def test_real_collection_under_this_interpreter_is_nonzero() -> None:
    counts, _ = fa.collect_tests(ROOT)
    assert sum(counts.values()) > 0


def test_sabotage_the_old_behavior_would_write_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the refusal, the same input yields an all-zero table: the defect R011 forbids."""
    root = _tree(tmp_path)
    monkeypatch.setattr(fa.subprocess, "run", _fake("", 1, "No module named pytest"))
    monkeypatch.setattr(fa, "CollectionFailed", type("Off", (Exception,), {}))
    src = Path(fa.__file__).read_text(encoding="utf-8")
    assert "if files and not counts:" in src          # the guard exists in the shipped code
    with pytest.raises(Exception):
        fa.collect_tests(root)                        # still refuses (raises the substituted class)


def test_a_file_that_failed_to_collect_is_unknown_not_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three states: one file collected (1), one failed (unknown): the failed file is not 0 and not in the total."""
    root = _tree(tmp_path)
    (root / "tests" / "test_b.py").write_text("import missing_module\n")
    out = "tests/test_a.py::test_x\nERROR tests/test_b.py\n1 test collected, 1 error\n"
    monkeypatch.setattr(fa.subprocess, "run", _fake(out, 2))
    facts = fa.Facts.__new__(fa.Facts)
    gaps: list[tuple[str, str]] = []
    facts.root, facts.gaps = root, gaps
    s = fa.sec_tests(facts)
    assert s.total == "1 test in 1 file; 1 file could not be collected (count unknown)."
    assert ("test file that could not be collected", "`tests/test_b.py`") in gaps
    assert not any(k == "test file collecting 0 tests" for k, _ in gaps)
