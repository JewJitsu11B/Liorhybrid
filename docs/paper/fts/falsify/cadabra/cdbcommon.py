"""Shared helpers for the Cadabra checks (copied from docs/paper/nlemmas/falsify/cadabra/cdbcommon.py, unchanged in logic).

Cadabra algorithms look up the active kernel in the calling frame's locals, then in the calling module's globals
(the name `__cdbkernel__`). Every function that calls a Cadabra algorithm or declares a property therefore either lives
in the check script itself, which rebinds its module-global `__cdbkernel__` for each fresh scope, or binds a local
`__cdbkernel__` (as `self_test` does). The reader helpers only read finished expression trees, so they do not depend on
the kernel.

Harness checks (run by every script before its own checks, see `harness`):
  - `self_test` drives Tally through its pass and fail paths with captured output (counts, the FAIL lines, the pinned
    PASS total, the PASS/FAIL line, the timing line on stderr, the return code), and checks `components`, `scalar`,
    `is_zero_form`, `entry` and `det` on inputs with known answers; each fact is one check (20 in all);
  - `child_exit_ok` runs a passing and then a failing Tally in a child interpreter: the first must not exit, the
    second must exit with status 1; and, in a second child with a failing fake self-test, `harness` must print its
    FAIL line and exit with status 1 before any check runs.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import subprocess
import sys
import time
from importlib.metadata import version

import sympy

import cadabra2 as cdb

CADABRA_VERSION: str = version("cadabra2")


class Tally:
    """PASS/FAIL counter with a pinned number of passing checks.

    `report()` prints the totals (a passing count other than `expected` is one more failure) and returns the exit code.
    """

    def __init__(self, title: str, expected: int) -> None:
        self.title = title
        self.expected = expected
        self.passed = 0
        self.failed = 0
        self.t0 = time.time()

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print("FAIL:", msg)

    def report(self) -> int:
        dt = time.time() - self.t0
        print(f"[{self.title}] cadabra2 {CADABRA_VERSION}")
        print(f"[{self.title}] {dt:.1f}s", file=sys.stderr)  # timing on stderr keeps stdout reproducible
        if self.passed != self.expected:
            self.failed += 1
            print(f"FAIL: expected exactly {self.expected} passing checks, counted {self.passed}")
        print(f"PASS {self.passed} / FAIL {self.failed}")
        return 0 if self.failed == 0 else 1


def components(ex: cdb.Ex) -> dict[tuple[int, ...], sympy.Expr]:
    """Nonzero components of an expression after `evaluate`, keyed by index values.

    A scalar result is returned under the empty key; an identically zero result gives the empty dict.
    """
    top = ex.top()
    out: dict[tuple[int, ...], sympy.Expr] = {}
    if top.name != r"\components":
        val = sympy.expand(ex._sympy_())
        if val != 0:
            out[()] = val
        return out
    for child in top.children():
        if child.name != r"\comma":
            continue  # the free index names
        for entry_node in child.children():  # one \equals node per component
            parts = [p.ex() for p in entry_node.children()]
            assert len(parts) == 2, entry_node.ex().input_form()
            key_ex, val_ex = parts
            kt = key_ex.top()
            # Cadabra writes every key as a \comma list, also for a single free index
            assert kt.name == r"\comma", key_ex.input_form()
            key = tuple(int(n.multiplier) for n in kt.children())
            val = sympy.expand(val_ex._sympy_())
            if val != 0:
                out[key] = val
    return out


def scalar(comps: dict[tuple[int, ...], sympy.Expr]) -> sympy.Expr:
    """The value of a scalar (index-free) result of `components`; 0 if it vanished."""
    assert set(comps) <= {()}, sorted(comps)
    return comps[()] if comps else sympy.Integer(0)


def entry(m: sympy.Matrix, r: int, c: int) -> sympy.Expr:
    """m[r, c] with its type narrowed (sympy's stubs type Matrix indexing as a union with list)."""
    v = m[r, c]
    assert isinstance(v, sympy.Expr), type(v)
    return v


def det(m: sympy.Matrix) -> sympy.Expr:
    """Determinant with its type narrowed."""
    v = m.det()
    assert isinstance(v, sympy.Expr), type(v)
    return v


def is_zero_form(ex: cdb.Ex) -> bool:
    """True iff an abstract (non-component) Cadabra expression has simplified to the literal 0."""
    return ex.input_form().strip() == "0"


def exit_with(code: int) -> None:
    sys.stdout.flush()
    if code != 0:
        sys.exit(code)


# ---------------------------------------------------------------- harness self-test
SELF_TEST_OUT: str = (f"[probe] cadabra2 {CADABRA_VERSION}\nPASS 2 / FAIL 0\n"
                      f"FAIL: probe b\nFAIL: probe c\n[probe] cadabra2 {CADABRA_VERSION}\n"
                      "FAIL: expected exactly 2 passing checks, counted 1\nPASS 1 / FAIL 3\n")
TIMING_LINE = re.compile(r"\[probe\] (\d+\.\d)s")


def _evaluated(s: str, rules: str) -> dict[tuple[int, ...], sympy.Expr]:
    __cdbkernel__ = cdb.create_scope()  # noqa: F841 -- read by Cadabra from this frame's locals
    names = "{a,b,c}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=probe, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex("1..3"))
    ex = cdb.Ex(s)
    cdb.evaluate(ex, cdb.Ex(rules), simplify=False)
    return components(ex)


def self_test() -> list[tuple[str, bool]]:
    """Tally bookkeeping and the component readers on inputs with known answers, as (label, holds) pairs."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        good = Tally("probe", 2)
        good.check(True, "probe a")
        good.check(True, "probe a")
        rc_good = good.report()
        bad = Tally("probe", 2)
        bad.check(True, "probe a")
        bad.check(False, "probe b")
        bad.check(False, "probe c")
        counts = (bad.passed, bad.failed)
        rc_bad = bad.report()
    times = [TIMING_LINE.fullmatch(line) for line in err.getvalue().splitlines()]
    seconds = [float(m.group(1)) for m in times if m is not None]
    rules = "{V_{1} = 2, V_{3} = -1, W_{1 2} = 5, W_{2 1} = -5}"
    two, three, five = sympy.Integer(2), sympy.Integer(3), sympy.Integer(5)
    m = sympy.Matrix([[1, 2], [3, 4]])
    return [
        ("captured stdout of a passing and a failing Tally", out.getvalue() == SELF_TEST_OUT),
        ("counts after one pass and two fails", counts == (1, 2)),
        ("the pinned-total mismatch adds one failure", (bad.passed, bad.failed) == (1, 3)),
        ("report() of a passing Tally returns 0", rc_good == 0),
        ("report() of a failing Tally returns 1", rc_bad == 1),
        ("two timing lines on stderr", len(times) == 2),
        ("both timing lines well formed", len(seconds) == 2),
        ("elapsed times are small and nonnegative", all(0 <= x < 600 for x in seconds)),
        ("components of a vector", _evaluated("V_{a}", rules) == {(1,): two, (3,): -1}),
        ("components of a 2-tensor", _evaluated("W_{a b}", rules) == {(1, 2): five, (2, 1): -five}),
        ("components of a contraction", _evaluated("W_{a b} V_{b}", rules) == {(2,): -10}),
        ("a full contraction is a scalar", _evaluated("V_{a} V_{a}", rules) == {(): five}),
        ("a zero scalar has no components", _evaluated("V_{a} V_{a} - 5", rules) == {}),
        ("a zero vector has no components", _evaluated("V_{a} - V_{a}", rules) == {}),
        ("scalar() of a nonzero scalar", scalar({(): five}) == five),
        ("scalar() of a vanished scalar", scalar({}) == 0),
        ("is_zero_form(0)", is_zero_form(cdb.Ex("0"))),
        ("not is_zero_form(x)", not is_zero_form(cdb.Ex("x"))),
        ("entry()", entry(m, 1, 0) == three),
        ("det()", det(m) == -two),
    ]


CHILD: str = """
import sys
sys.path.insert(0, sys.argv[1])
from cdbcommon import Tally, exit_with
ok = Tally("child", 1)
ok.check(True, "child probe")
exit_with(ok.report())
print("continued")
bad = Tally("child", 1)
bad.check(False, "child probe")
exit_with(bad.report())
print("not reached")
"""
CHILD_OUT: str = (f"[child] cadabra2 {CADABRA_VERSION}\nPASS 1 / FAIL 0\ncontinued\nFAIL: child probe\n"
                  f"[child] cadabra2 {CADABRA_VERSION}\nFAIL: expected exactly 1 passing checks, counted 0\nPASS 0 / FAIL 2\n")


CHILD_HARNESS: str = """
import sys
sys.path.insert(0, sys.argv[1])
import cdbcommon
cdbcommon.self_test = lambda: [("probe fact", True), ("broken fact", False)]
cdbcommon.harness(cdbcommon.Tally("child", 0))
print("not reached")
"""
CHILD_HARNESS_OUT: str = "FAIL: harness self-test: broken fact\n"


def run_child(code: str) -> tuple[int, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, "-B", "-c", code, here], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return r.returncode, r.stdout


def child_exit_ok() -> bool:
    """A passing report must not end the run; a failing one must end it with exit status 1; a failing harness
    self-test must stop the run at once with its FAIL line and exit status 1."""
    return [run_child(CHILD), run_child(CHILD_HARNESS)] == [(1, CHILD_OUT), (1, CHILD_HARNESS_OUT)]


def harness(t: Tally) -> None:
    """Stop with status 1 if the bookkeeping is broken; otherwise record each harness fact as a check in `t`."""
    facts = self_test()
    broken = [label for label, holds in facts if not holds]
    if broken:
        print("FAIL: harness self-test:", "; ".join(broken))
        sys.stdout.flush()
        sys.exit(1)
    for label, holds in facts:
        t.check(holds, "harness self-test: " + label)
    t.check(child_exit_ok(), "harness: a passing run continues and a failing run exits with status 1")
