"""Shared helpers for the Cadabra checks of the n-lemmas paper (falsify/cadabra/).

Cadabra algorithms look up the active kernel in the calling frame's locals, then in the calling module's globals
(the name `__cdbkernel__`). Every function that calls a Cadabra algorithm or declares a property therefore lives in
the check script itself, which rebinds its module-global `__cdbkernel__` for each fresh scope. The helpers here only
read finished expression trees, so they do not depend on the kernel.
"""
from __future__ import annotations

import sys
import time
from importlib.metadata import version

import sympy

import cadabra2 as cdb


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
        print(f"[{self.title}] cadabra2 {version('cadabra2')}")
        print(f"[{self.title}] {dt:.1f}s", file=sys.stderr)  # timing on stderr keeps stdout reproducible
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
        for entry in child.children():  # one \equals node per component
            parts = [p.ex() for p in entry.children()]
            assert len(parts) == 2, entry.ex().input_form()
            key_ex, val_ex = parts
            kt = key_ex.top()
            if kt.name == r"\comma":
                key = tuple(int(n.multiplier) for n in kt.children())
            else:
                key = (int(kt.multiplier),)
            val = sympy.expand(val_ex._sympy_())
            if val != 0:
                out[key] = val
    return out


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
