"""Every exit code the runner can return has a GUI bottom line, and the line of code 5 (REUSED) says it is never PASS.

The runner's codes are read from `runner._exit_code` itself (every integer it returns), so a code added there
without a GUI line fails here, as the feature audit's gap rule "exit code without a GUI bottom line" does.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from custodes_cert import gui, runner

RUNNER = Path(runner.__file__)


def runner_codes() -> list[int]:
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_exit_code")
    return sorted({int(n.value.value) for n in ast.walk(fn) if isinstance(n, ast.Return)
                   and isinstance(n.value, ast.Constant) and isinstance(n.value.value, int)})


@dataclass
class FakeReport:
    exit_code: int
    outcomes: Sequence[gui.OutcomeLike] = ()
    report_md: Path = Path("report.md")
    report_json: Path = Path("report.json")
    strict_types: bool = True
    waivers: Sequence[Mapping[str, str]] = field(default_factory=lambda: [])


def test_every_runner_exit_code_has_a_bottom_line() -> None:
    codes = runner_codes()
    assert 5 in codes, codes                      # the reading of _exit_code is itself live
    missing = [c for c in codes if c not in gui.BOTTOM_LINES]
    assert not missing, f"runner exit codes without a GUI bottom line: {missing}"


def test_reused_line_says_never_pass() -> None:
    line = gui.BOTTOM_LINES[5]
    assert "REUSED" in line and re.search(r"\bnever PASS\b", line), line
    assert not line.startswith(("All selected steps passed", "PASS")), line
    shown = gui.bottom_line(FakeReport(5), ["g0"])
    assert shown[0] == line, shown
    assert not any(ln == gui.BOTTOM_LINES[0] for ln in shown), shown


def test_unknown_code_is_not_shown_as_pass() -> None:
    shown = gui.bottom_line(FakeReport(97), ["g0"])
    assert shown[0] == "Runner exit code 97.", shown
