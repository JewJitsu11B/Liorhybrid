"""Shared helpers for the Z3 falsification scripts of the n-lemmas paper.

Every claim is checked by asserting its NEGATION and asking Z3 for a model: `unsat` proves the claim on the
named bound, `sat` is a countermodel (printed), `unknown` is reported as a failure (timeout or incompleteness).
Every SAT witness that is used as positive evidence is re-checked in plain Python by the calling script.
"""
from __future__ import annotations

import sys
import time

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
        print(f"[{self.title}] {dt:.1f}s  z3 {z3.get_version_string()}")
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


def finish(t: Tally) -> None:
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
