"""Shared helpers for the Z3 falsification scripts (from docs/paper/nlemmas/falsify/z3/zcommon.py; the only change:
the elapsed time goes to stderr, so stdout is byte-identical between runs).

Every claim is checked by asserting its NEGATION and asking Z3 for a model: `unsat` proves the claim on the
named bound, `sat` is a countermodel (printed), `unknown` is reported as a failure (timeout or incompleteness).
Every SAT witness that is used as positive evidence is re-checked in plain Python by the calling script.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import time
from collections.abc import Sequence

import z3


class Tally:
    """PASS/FAIL counter. `report()` prints the totals and returns the process exit code."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.passed = 0
        self.failed = 0
        self.t0 = time.time()

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print("FAIL:", msg)

    def note(self, msg: str) -> None:
        print("  ", msg)

    def report(self) -> int:
        dt = time.time() - self.t0
        print(f"[{self.title}] {dt:.1f}s", file=sys.stderr)  # timing on stderr keeps stdout reproducible
        print(f"[{self.title}] z3 {z3.get_version_string()}")
        print(f"PASS {self.passed} / FAIL {self.failed}")
        return 0 if self.failed == 0 else 1


def solver(timeout_ms: int = 60000) -> z3.Solver:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    return s


def prove(t: Tally, name: str, claim: z3.BoolRef, timeout_ms: int = 60000, quiet: bool = True) -> bool:
    """Assert Not(claim); PASS iff UNSAT (claim proved over the encoded bound)."""
    s = solver(timeout_ms)
    s.add(z3.Not(claim))
    r = s.check()
    if r == z3.unsat:
        if not quiet:
            t.note(f"proved: {name}")
        t.check(True, name)
        return True
    if r == z3.sat:
        t.check(False, f"{name}: COUNTERMODEL {s.model()}")
    else:
        t.check(False, f"{name}: z3 returned {r} ({s.reason_unknown()})")
    return False


def find(t: Tally, name: str, constraints: list[z3.BoolRef], timeout_ms: int = 60000) -> z3.ModelRef | None:
    """Ask for a model of the constraints. Returns the model, or None (counted as FAIL) if UNSAT/unknown."""
    s = solver(timeout_ms)
    s.add(*constraints)
    r = s.check()
    if r == z3.sat:
        return s.model()
    t.check(False, f"{name}: expected SAT, z3 returned {r}")
    return None


def is_unsat(constraints: list[z3.BoolRef], timeout_ms: int = 60000) -> bool | None:
    """True if UNSAT, False if SAT, None if unknown."""
    s = solver(timeout_ms)
    s.add(*constraints)
    r = s.check()
    if r == z3.unsat:
        return True
    if r == z3.sat:
        return False
    return None


def bval(m: z3.ModelRef, e: z3.BoolRef) -> bool:
    v = m.eval(e, model_completion=True)
    return z3.is_true(v)


def ival(m: z3.ModelRef, e: z3.ArithRef) -> int:
    v = m.eval(e, model_completion=True)
    assert isinstance(v, z3.IntNumRef), f"not an integer numeral: {v}"
    return v.as_long()


def rval(m: z3.ModelRef, e: z3.ArithRef) -> tuple[int, int]:
    """Exact rational value of a real term as (numerator, denominator)."""
    v = m.eval(e, model_completion=True)
    if isinstance(v, z3.IntNumRef):
        return (v.as_long(), 1)
    assert isinstance(v, z3.RatNumRef), f"not a rational numeral (irrational algebraic?): {v}"
    return (v.numerator_as_long(), v.denominator_as_long())


def conj(xs: list[z3.BoolRef]) -> z3.BoolRef:
    """And over a list (True for the empty list), typed as BoolRef."""
    if not xs:
        return z3.BoolVal(True)
    r = z3.And(*xs)
    assert isinstance(r, z3.BoolRef)
    return r


def disj(xs: list[z3.BoolRef]) -> z3.BoolRef:
    """Or over a list (False for the empty list), typed as BoolRef."""
    if not xs:
        return z3.BoolVal(False)
    r = z3.Or(*xs)
    assert isinstance(r, z3.BoolRef)
    return r


def neg(x: z3.BoolRef) -> z3.BoolRef:
    r = z3.Not(x)
    assert isinstance(r, z3.BoolRef)
    return r


def imp(a: z3.BoolRef, b: z3.BoolRef) -> z3.BoolRef:
    r = z3.Implies(a, b)
    assert isinstance(r, z3.BoolRef)
    return r


def iff(a: z3.BoolRef, b: z3.BoolRef) -> z3.BoolRef:
    r = a == b
    assert isinstance(r, z3.BoolRef)
    return r


def b2i(x: z3.BoolRef) -> z3.ArithRef:
    r = z3.If(x, z3.IntVal(1), z3.IntVal(0))
    assert isinstance(r, z3.ArithRef)
    return r


def isum(xs: list[z3.ArithRef]) -> z3.ArithRef:
    if not xs:
        return z3.IntVal(0)
    r = z3.Sum(*xs)
    assert isinstance(r, z3.ArithRef)
    return r


def rsum(xs: list[z3.ArithRef]) -> z3.ArithRef:
    if not xs:
        return z3.RealVal(0)
    r = z3.Sum(*xs)
    assert isinstance(r, z3.ArithRef)
    return r


def bools(prefix: str, n: int) -> list[z3.BoolRef]:
    return [z3.Bool(f"{prefix}{i}") for i in range(n)]


def finish(t: Tally, expected: int) -> None:
    """Close a script: pin its check count, run the zcommon self-test, print the totals and exit.

    `expected` is the number of PASS checks the script records before calling finish(); a mismatch (coverage that
    shrank or grew silently) is a FAIL.  The self-test is folded in as one further check, so PASS = expected + 2.
    """
    own = t.passed
    t.check(own == expected, f"check count: expected {expected} PASS before finish(), got {own}")
    bad = selftest()
    t.check(bad == [], f"zcommon self-test: failed controls {bad}")
    sys.exit(t.report())


def refute(t: Tally, name: str, negation: list[z3.BoolRef], timeout_ms: int = 60000) -> bool:
    """PASS iff the given (already negated, prenex) constraints are UNSAT."""
    s = solver(timeout_ms)
    s.add(*negation)
    r = s.check()
    if r == z3.unsat:
        t.check(True, name)
        return True
    if r == z3.sat:
        t.check(False, f"{name}: COUNTERMODEL {s.model()}")
    else:
        t.check(False, f"{name}: z3 returned {r} ({s.reason_unknown()})")
    return False


def B(e: object) -> z3.BoolRef:
    """Narrow a z3 expression (comparison results are typed loosely in z3's sources) to BoolRef."""
    assert isinstance(e, z3.BoolRef), f"expected BoolRef, got {type(e)}"
    return e


def A(e: object) -> z3.ArithRef:
    """Narrow a z3 expression to ArithRef."""
    assert isinstance(e, z3.ArithRef), f"expected ArithRef, got {type(e)}"
    return e


def reals(names: str) -> list[z3.ArithRef]:
    return [A(z3.Real(n)) for n in names.split()]


def intvars(names: str) -> list[z3.ArithRef]:
    return [A(z3.Int(n)) for n in names.split()]


def Q(a: int, b: int) -> z3.ArithRef:
    return A(z3.Q(a, b))


def distinct(xs: Sequence[z3.ExprRef]) -> bool:
    """True iff every entry is an uninterpreted constant and no two share a name (no aliased variables)."""
    consts = all(z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED for x in xs)
    return consts and len({x.decl().name() for x in xs}) == len(xs)


def _php(n: int) -> list[z3.BoolRef]:
    """Pigeonhole principle, n pigeons into n - 1 holes: UNSAT, but far beyond a 1 ms budget for n = 10."""
    p = [[z3.Bool(f"_php{i}_{j}") for j in range(n - 1)] for i in range(n)]
    cs = [disj(row) for row in p]
    cs += [neg(conj([p[i][h], p[k][h]])) for h in range(n - 1) for i in range(n) for k in range(i + 1, n)]
    return cs


def _drain(buf: io.StringIO) -> str:
    v = buf.getvalue()
    buf.seek(0)
    buf.truncate(0)
    return v


def selftest() -> list[str]:  # noqa: C901
    """Positive and negative controls for the helpers above.  Returns the names of the controls that failed.

    Every call runs on a private Tally with stdout captured, so the deliberate failures below never reach the real
    output; the captured text is itself checked (FAIL lines, notes, the report line).  Each control tests one fact.
    """
    bad: list[str] = []

    def ctl(cond: bool, name: str) -> None:
        if not cond:
            bad.append(name)

    a, b, c = z3.Bool("_st_a"), z3.Bool("_st_b"), z3.Bool("_st_c")
    hard = _php(10)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        # Tally
        u = Tally("selftest")
        ctl(u.title == "selftest", "title")
        ctl(u.passed == 0, "fresh passed")
        ctl(u.failed == 0, "fresh failed")
        u.check(True, "c1")
        ctl(u.passed == 1, "check(True) passed")
        ctl(u.failed == 0, "check(True) failed")
        ctl(_drain(buf) == "", "check(True) silent")
        u.note("hello")
        ctl(_drain(buf) == "   hello\n", "note text")
        ctl(u.report() == 0, "report() = 0")
        rep = _drain(buf)
        mt = re.fullmatch(r"\[selftest\] z3 (\S+)\nPASS 1 / FAIL 0\n", rep)
        if mt is None:
            ctl(False, f"report() text {rep!r}")
        else:
            ctl(mt.group(1) == z3.get_version_string(), "report() z3 version")
        u.check(False, "c2")
        ctl(u.passed == 1, "check(False) passed")
        ctl(u.failed == 1, "check(False) failed")
        ctl(_drain(buf) == "FAIL: c2\n", "check(False) text")
        u.check(False, "c3")
        ctl(u.failed == 2, "second FAIL")
        ctl(u.report() == 1, "report() = 1")
        ctl(_drain(buf).endswith("PASS 1 / FAIL 2\n"), "report() totals")
        # prove: proved / countermodel / unknown (1 ms on the pigeonhole instance)
        ctl(prove(u, "p1", disj([a, neg(a)])) is True, "prove tautology")
        ctl(u.passed == 2, "prove tautology passed")
        ctl(_drain(buf) == "", "prove quiet by default")
        ctl(prove(u, "p2", disj([a, neg(a)]), quiet=False) is True, "prove loud")
        ctl(u.passed == 3, "prove loud passed")
        ctl(_drain(buf) == "   proved: p2\n", "prove loud text")
        ctl(prove(u, "p3", a) is False, "prove falsifiable")
        ctl(u.failed == 3, "prove falsifiable failed")
        ctl(_drain(buf).startswith("FAIL: p3: COUNTERMODEL ["), "prove falsifiable text")
        ctl(prove(u, "p4", neg(conj(hard)), timeout_ms=1) is False, "prove timeout")
        ctl(u.failed == 4, "prove timeout failed")
        ctl(_drain(buf).startswith("FAIL: p4: z3 returned unknown ("), "prove timeout text")
        # refute
        ctl(refute(u, "r1", [a, neg(a)]) is True, "refute UNSAT")
        ctl(u.passed == 4, "refute UNSAT passed")
        ctl(_drain(buf) == "", "refute UNSAT silent")
        ctl(refute(u, "r2", [a, b]) is False, "refute SAT")
        ctl(u.failed == 5, "refute SAT failed")
        ctl(_drain(buf).startswith("FAIL: r2: COUNTERMODEL ["), "refute SAT text")
        ctl(refute(u, "r3", hard, timeout_ms=1) is False, "refute timeout")
        ctl(u.failed == 6, "refute timeout failed")
        ctl(_drain(buf).startswith("FAIL: r3: z3 returned unknown ("), "refute timeout text")
        # find
        ctl(find(u, "f1", [a, neg(b)]) is not None, "find SAT")
        ctl(u.failed == 6, "find SAT no FAIL")
        ctl(u.passed == 4, "find SAT no PASS")
        ctl(_drain(buf) == "", "find SAT silent")
        ctl(find(u, "f2", [a, neg(a)]) is None, "find UNSAT")
        ctl(u.failed == 7, "find UNSAT failed")
        ctl(_drain(buf) == "FAIL: f2: expected SAT, z3 returned unsat\n", "find UNSAT text")
        ctl(find(u, "f3", hard, timeout_ms=1) is None, "find timeout")
        ctl(u.failed == 8, "find timeout failed")
        ctl(_drain(buf) == "FAIL: f3: expected SAT, z3 returned unknown\n", "find timeout text")
        ctl(u.passed == 4, "private tally passed")
        ctl(u.report() == 1, "private tally report")
        ctl(_drain(buf).endswith("PASS 4 / FAIL 8\n"), "private tally totals")
        # is_unsat
        ctl(is_unsat([a, neg(a)]) is True, "is_unsat True")
        ctl(is_unsat([a]) is False, "is_unsat False")
        ctl(is_unsat(hard, timeout_ms=1) is None, "is_unsat None")
        # model readers (model_completion must be on: _st_c, _st_y, _st_r are unconstrained)
        x, y = intvars("_st_x _st_y")
        r, r2 = reals("_st_r _st_r2")
        m = find(u, "f4", [a, B(x == 5), B(r2 == Q(-3, 4))])
        ctl(u.failed == 8, "find model for readers no FAIL")
        if m is None:
            ctl(False, "find model for readers")
        else:
            ctl(bval(m, a) is True, "bval a")
            ctl(bval(m, neg(a)) is False, "bval not a")
            ctl(bval(m, neg(c)) is True, "bval completion")
            ctl(ival(m, x) == 5, "ival x")
            ctl(ival(m, A(y + 3)) == 3, "ival completion")
            ctl(ival(m, A(z3.IntVal(-7))) == -7, "ival numeral")
            ctl(rval(m, r2) == (-3, 4), "rval r2")
            ctl(rval(m, A(r + Q(1, 2))) == (1, 2), "rval completion")
            ctl(rval(m, x) == (5, 1), "rval integer variable")
            ctl(rval(m, A(z3.IntVal(7))) == (7, 1), "rval integer numeral")
            ctl(rval(m, Q(6, 8)) == (3, 4), "Q reduced")
            ctl(rval(m, Q(5, 1)) == (5, 1), "Q integral")
            ctl(rval(m, rsum([])) == (0, 1), "rsum empty")
            ctl(rval(m, rsum([Q(1, 2), Q(1, 3), r2])) == (1, 12), "rsum")
            ctl(ival(m, isum([])) == 0, "isum empty")
            ctl(ival(m, isum([x, A(z3.IntVal(2))])) == 7, "isum")
            ctl(ival(m, b2i(a)) == 1, "b2i true")
            ctl(ival(m, b2i(neg(a))) == 0, "b2i false")
            ctl(bval(m, conj([])) is True, "conj empty")
            ctl(bval(m, disj([])) is False, "disj empty")
            ctl(bval(m, conj([a, neg(c)])) is True, "conj true")
            ctl(bval(m, conj([a, c])) is False, "conj false")
            ctl(bval(m, disj([c, a])) is True, "disj true")
            ctl(bval(m, disj([c, neg(a)])) is False, "disj false")
            ctl(bval(m, imp(c, neg(a))) is True, "imp true")
            ctl(bval(m, imp(a, c)) is False, "imp false")
            ctl(bval(m, iff(c, neg(a))) is True, "iff true")
            ctl(bval(m, iff(a, c)) is False, "iff false")
        ctl(rsum([]).sort() == z3.RealSort(), "rsum empty is real")
        ctl(isum([]).sort() == z3.IntSort(), "isum empty is int")
        ctl([str(v) for v in bools("_q", 3)] == ["_q0", "_q1", "_q2"], "bools")
        ctl(bools("_q", 0) == [], "bools empty")
        ctl([str(v) for v in reals("_ra _rb")] == ["_ra", "_rb"], "reals names")
        ctl(all(v.sort() == z3.RealSort() for v in reals("_ra _rb")), "reals sort")
        ctl([str(v) for v in intvars("_ia _ib")] == ["_ia", "_ib"], "intvars names")
        ctl(all(v.sort() == z3.IntSort() for v in intvars("_ia _ib")), "intvars sort")
        ctl(distinct([a, b, x]) is True, "distinct")
        ctl(distinct([a, a]) is False, "distinct: aliased")
        ctl(distinct([a, z3.BoolVal(True)]) is False, "distinct: value")
        ctl(distinct([B(a == b)]) is False, "distinct: compound")
    ctl(_drain(buf) == "", "self-test printed nothing unexpected")
    return bad
