"""Mutation-killing tests for custodes_cert/sat.py (the untrusted producer of the F3b Boolean certificates).

In-process only, so tools/mutmut_run.sh can stage this file. The DIMACS and LRAT readers are pinned on small
texts, including each refusal. The tool driver runs against two stand-in executables written to tmp_path
(shell scripts, not the pinned CaDiCaL and drat-trim): they record their arguments and play each outcome the
driver must tell apart (refuted, satisfiable, crashed, unverified, no LRAT file), so the driver's own logic is
tested without the real solvers."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import sat  # noqa: E402

LRAT = "4 2 0 1 0\n4 d 1 0\n\n5 1 0 1 2 0\n6 0 5 3 0\n7 1 0\n"

CADICAL = """#!/bin/sh
d=$(dirname "$0")
printf '%s\\n' "$@" > "$d/cad.args"
cp "$3" "$d/cad.cnf"
printf '1 0\\n' > "$4"
if [ -n "$CAD_OUT" ]; then printf '%s' "$CAD_OUT"; printf '%s' "$CAD_ERR" >&2; fi
exit "${CAD_RC:-20}"
"""
DRATTRIM = """#!/bin/sh
d=$(dirname "$0")
printf '%s\\n' "$@" > "$d/dt.args"
if [ "$DT_MODE" = noverify ]; then printf 's NOT VERIFIED %s\\n' "$DT_PAD"; exit 0; fi
printf 'c done\\ns VERIFIED\\n'
if [ "$DT_MODE" != nofile ]; then printf '%s' "$LRAT_TEXT" > "$4"; fi
exit 0
"""


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    b = tmp_path / "bin"
    b.mkdir()
    for name, text in (("cadical", CADICAL), ("drat-trim", DRATTRIM)):
        p = b / name
        p.write_text(text)
        p.chmod(0o755)
    for k in ("CAD_RC", "CAD_OUT", "CAD_ERR", "DT_MODE", "DT_PAD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LRAT_TEXT", LRAT)
    return b


# ---------------------------------------------------------------- DIMACS

def test_read_dimacs() -> None:
    text = "c a comment\n  c indented comment\np cnf 3 2\n1 -2 0\n2 3\n -1 0\n\n"
    assert sat.read_dimacs(text) == (3, [[1, -2], [2, 3, -1]])
    assert sat.read_dimacs("p cnf 2 2\n1 0 -2 0\n") == (2, [[1], [-2]])
    assert sat.read_dimacs("p cnf 1 1\n0\n") == (1, [[]])
    assert sat.read_dimacs("p cnf 0 0\n") == (0, [])
    assert sat.read_dimacs("p  cnf  7  0") == (7, [])


@pytest.mark.parametrize("text,msg", [
    ("p cnf 3\n1 0\n", "bad DIMACS header 'p cnf 3'"),
    ("p cnf 3 1 9\n1 0\n", "bad DIMACS header 'p cnf 3 1 9'"),
    ("p dnf 3 1\n1 0\n", "bad DIMACS header 'p dnf 3 1'"),
    ("p cnf 1 1\n1\n", "the last clause has no terminating 0"),
    ("1 0\n", "no `p cnf` header"),
    ("", "no `p cnf` header"),
])
def test_read_dimacs_refuses(text: str, msg: str) -> None:
    with pytest.raises(ValueError) as ei:
        sat.read_dimacs(text)
    assert str(ei.value) == msg


def test_write_dimacs() -> None:
    assert sat.write_dimacs(2, [[1, -2], [2]], ["x", "y z"]) == "c x\nc y z\np cnf 2 2\n1 -2 0\n2 0\n"
    assert sat.write_dimacs(1, []) == "p cnf 1 0\n"
    assert sat.write_dimacs(1, [[]], []) == "p cnf 1 1\n 0\n"
    assert sat.read_dimacs(sat.write_dimacs(3, [[1, 2], [-3]], ["c"])) == (3, [[1, 2], [-3]])


# ---------------------------------------------------------------- LRAT

def test_read_lrat_trims() -> None:
    assert sat.read_lrat(LRAT, 3) == [(5, [1], [1, 2]), (6, [], [5, 3])]
    assert sat.read_lrat(LRAT, 3, trim=False) == [(4, [2], [1]), (5, [1], [1, 2]), (6, [], [5, 3])]
    assert sat.read_lrat(LRAT, 3, False) == [(4, [2], [1]), (5, [1], [1, 2]), (6, [], [5, 3])]


def test_read_lrat_follows_hints_through_steps() -> None:
    text = "4 2 0 1 0\n5 1 0 4 2 0\n6 0 5 3 0\n"
    assert sat.read_lrat(text, 3) == [(4, [2], [1]), (5, [1], [4, 2]), (6, [], [5, 3])]
    # a hint at or below nclauses names an input clause, never a step
    assert sat.read_lrat("4 1 0 1 0\n5 0 4 0\n", 4) == [(5, [], [4])]
    # a hint to an id that is no step is ignored
    assert sat.read_lrat("4 0 9 1 0\n", 3) == [(4, [], [9, 1])]
    # a shared hint is visited once
    assert sat.read_lrat("4 1 0 1 0\n5 2 0 4 0\n6 0 4 5 4 0\n", 3) == [(4, [1], [1]), (5, [2], [4]), (6, [], [4, 5, 4])]


def test_read_lrat_refuses() -> None:
    with pytest.raises(ValueError, match="^step id 4 appears twice$"):
        sat.read_lrat("4 1 0 1 0\n4 2 0 1 0\n5 0 4 0\n", 3)
    with pytest.raises(ValueError, match="^the LRAT text derives no empty clause$"):
        sat.read_lrat("4 1 0 1 0\n", 3)
    with pytest.raises(ValueError, match="^the LRAT text derives no empty clause$"):
        sat.read_lrat("", 3)


# ---------------------------------------------------------------- tool location

def test_sat_bin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CUSTODES_SAT_BIN", str(tmp_path / "x"))
    assert sat.sat_bin() == tmp_path / "x"
    monkeypatch.delenv("CUSTODES_SAT_BIN")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert sat.sat_bin() == tmp_path / ".cache" / "custodes" / "sat" / "bin"
    monkeypatch.setenv("CUSTODES_SAT_BIN", "")
    assert sat.sat_bin() == tmp_path / ".cache" / "custodes" / "sat" / "bin"


def test_have_tools(tools: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert sat.have_tools(tools)
    (tools / "drat-trim").unlink()
    assert not sat.have_tools(tools)
    other = tmp_path / "only_dt"
    other.mkdir()
    (other / "drat-trim").write_text("")
    assert not sat.have_tools(other)
    (other / "cadical").write_text("")
    assert sat.have_tools(other)
    monkeypatch.setenv("CUSTODES_SAT_BIN", str(other))
    assert sat.have_tools()
    monkeypatch.setenv("CUSTODES_SAT_BIN", str(tools))
    assert not sat.have_tools()


# ---------------------------------------------------------------- the driver

def test_solve_text_runs_both_tools(tools: Path) -> None:
    out = sat.solve_text(2, [[1], [-1]], tools)
    assert out == LRAT
    args = (tools / "cad.args").read_text().splitlines()
    assert args[:2] == ["--binary=false", "-q"] and len(args) == 4
    assert args[2].endswith("/f.cnf") and args[3].endswith("/f.drat")
    assert (tools / "cad.cnf").read_text() == "p cnf 2 2\n1 0\n-1 0\n"
    dt = (tools / "dt.args").read_text().splitlines()
    assert dt == [args[2], args[3], "-L", args[2][: -len("f.cnf")] + "f.lrat"]


def test_solve_trims(tools: Path) -> None:
    assert sat.solve(2, [[1], [-1], [2]], tools) == [(5, [1], [1, 2]), (6, [], [5, 3])]


def test_solve_uses_sat_bin_by_default(tools: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_SAT_BIN", str(tools))
    assert sat.solve_text(1, [[1], [-1]]) == LRAT
    assert sat.solve(1, [[1], [-1], [1]]) == [(5, [1], [1, 2]), (6, [], [5, 3])]


def test_solve_passes_timeouts(tools: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    real: Any = subprocess.run

    def spy(*a: Any, **k: Any) -> Any:
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(subprocess, "run", spy)
    sat.solve_text(1, [[1], [-1]], tools)
    assert [c["timeout"] for c in calls] == [600, 600]
    assert all(c["capture_output"] is True and c["text"] is True for c in calls)
    calls.clear()
    sat.solve_text(1, [[1], [-1]], tools, timeout=7)
    assert [c["timeout"] for c in calls] == [7, 7]
    calls.clear()
    sat.solve(1, [[1], [-1], [1]], tools)
    assert [c["timeout"] for c in calls] == [600, 600]
    calls.clear()
    sat.solve(1, [[1], [-1], [1]], tools, timeout=9)
    assert [c["timeout"] for c in calls] == [9, 9]


def test_missing_or_not_executable_tool(tools: Path) -> None:
    (tools / "drat-trim").chmod(0o644)
    with pytest.raises(sat.SatToolError) as ei:
        sat.solve_text(1, [[1]], tools)
    assert str(ei.value) == (f"{tools / 'drat-trim'} not found (build it with tools/sat/build_solvers.sh, "
                             "or set CUSTODES_SAT_BIN)")
    (tools / "cadical").unlink()
    with pytest.raises(sat.SatToolError) as ei:
        sat.solve_text(1, [[1]], tools)
    assert str(ei.value).startswith(f"{tools / 'cadical'} not found")
    assert isinstance(ei.value, RuntimeError)


def test_satisfiable_and_crashed_solver(tools: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAD_RC", "10")
    with pytest.raises(sat.SatToolError, match=r"^the CNF is satisfiable \(CaDiCaL exit 10\)$"):
        sat.solve_text(1, [[1]], tools)
    assert not (tools / "dt.args").exists()
    monkeypatch.setenv("CAD_RC", "3")
    monkeypatch.setenv("CAD_OUT", "o" * 299 + "OUT")
    monkeypatch.setenv("CAD_ERR", "e" * 299 + "ERR")
    with pytest.raises(sat.SatToolError) as ei:
        sat.solve_text(1, [[1]], tools)
    assert str(ei.value) == "CaDiCaL exit 3: " + "o" * 297 + "OUT" + "e" * 297 + "ERR"
    monkeypatch.setenv("CAD_RC", "0")
    with pytest.raises(sat.SatToolError, match="^CaDiCaL exit 0: "):
        sat.solve_text(1, [[1]], tools)


def test_unverified_or_missing_lrat(tools: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DT_MODE", "noverify")
    monkeypatch.setenv("DT_PAD", "p" * 400)
    with pytest.raises(sat.SatToolError) as ei:
        sat.solve_text(1, [[1], [-1]], tools)
    full = "s NOT VERIFIED " + "p" * 400 + "\n"
    assert str(ei.value) == "drat-trim did not verify: " + full[-300:]
    monkeypatch.setenv("DT_MODE", "nofile")
    with pytest.raises(sat.SatToolError) as ei:
        sat.solve_text(1, [[1], [-1]], tools)
    assert str(ei.value) == "drat-trim did not verify: c done\ns VERIFIED\n"


def test_temporary_files_are_removed(tools: Path) -> None:
    sat.solve_text(1, [[1], [-1]], tools)
    cnf = Path((tools / "cad.args").read_text().splitlines()[2])
    assert not cnf.parent.exists()
    assert cnf.parent.name.startswith("custodes-sat-")


# ---------------------------------------------------------------- evaluation

def test_satisfies() -> None:
    cls = [[1, -2], [2, 3]]
    assert sat.satisfies({1, 2}, cls)
    assert sat.satisfies({1, 3}, cls)
    assert sat.satisfies({3}, cls)                  # 1 false, 2 false: -2 holds; 3 holds
    assert not sat.satisfies({2}, cls)              # 1 false and 2 true breaks [1, -2]
    assert not sat.satisfies(set(), cls)            # [2, 3] fails
    assert sat.satisfies(set(), [])
    assert not sat.satisfies({1}, [[]])
    assert sat.satisfies(set(), [[-1]])
    # 0 is no DIMACS literal and read_dimacs never puts one into a clause; the function's answer for it is pinned
    # all the same, because "x > 0" and "x >= 0" differ on it
    assert sat.satisfies(set(), [[0]]) and not sat.satisfies({0}, [[0]])


def test_read_lrat_keeps_walking_after_a_skipped_hint() -> None:
    # the stack holds [5, 9]: 9 is no step and is skipped, then 5 must still be visited
    assert sat.read_lrat("4 1 0 1 0\n5 2 0 4 0\n6 0 5 9 0\n", 3) == [(4, [1], [1]), (5, [2], [4]), (6, [], [5, 9])]


def test_solve_writes_the_header_with_nvars(tools: Path) -> None:
    sat.solve(5, [[1], [-1], [2]], tools)
    assert (tools / "cad.cnf").read_text().splitlines()[0] == "p cnf 5 3"
