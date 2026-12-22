"""tools/beartype_step.failure_text keeps the assertion text of a failing test, so a failure that shows only under
the claw or under load can be read from the step's log (smoke runs of 20 December 2026 printed only the test name).

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_beartype_failure_text.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_scripts.py does
from tools import beartype_step as bs  # noqa: E402

FAILING = """\
.F.
=================================== FAILURES ===================================
____________________________ test_the_count_matches ____________________________
tests/test_x.py:12: in test_the_count_matches
    assert problems == []
E   AssertionError: assert ['count 423: paper 423, got 421'] == []
=============================== warnings summary ===============================
python/x.py:1: SomeWarning
=========================== short test summary info ============================
FAILED tests/test_x.py::test_the_count_matches - AssertionError
1 failed, 2 passed in 0.5s
"""


def test_failure_text_keeps_the_assertion_message() -> None:
    text = bs.failure_text(FAILING)
    assert any("AssertionError: assert ['count 423: paper 423, got 421'] == []" in ln for ln in text)
    assert text[0].strip("=").strip() == "FAILURES"
    assert not any("short test summary" in ln or "warnings summary" in ln for ln in text)


def test_failure_text_is_empty_when_nothing_failed() -> None:
    assert bs.failure_text("...\n3 passed in 0.1s\n") == []


def test_failure_text_is_capped() -> None:
    body = "\n".join(f"E   line {i}" for i in range(1000))
    out = f"=== FAILURES ===\n{body}\n=== short test summary info ===\n"
    assert len(bs.failure_text(out)) == 150
    assert len(bs.failure_text(out, limit=7)) == 7
