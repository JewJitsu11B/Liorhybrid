"""Exhaustive evaluation of the PEP 316 contracts that CrossHair left "not confirmed".

CrossHair (`crosshair check --analysis_kind=PEP316`) confirms the contracts of verdict, su2, u1, cl0, spin_reality
and admissible over all paths. For blade_mul, anti (strong_cp_checks.py) and ip, split (strong_cp_windings.py) it
finds no counterexample within its time limit but does not confirm them. These four functions are only ever
called on finite domains, so this script evaluates their contracts, read verbatim from the docstrings, on every
input in those domains:

  X1  blade_mul: all 256 x 256 pairs of basis blades of Cl(1,7)
  X2  anti: all pairs of Pauli strings over {I, X, Z, E} of length 1..4
  X3  ip: all pairs of roots of E8 (doubled coordinates)
  X4  split: the root systems E8, E7, E6 (8 coordinates) and F4 (4 coordinates) used by the windings script

The function source is taken from the two scripts by parsing them (ast), not retyped. Prints PASS n / FAIL m.
"""
from __future__ import annotations

import ast
import contextlib
import io
import itertools
import os
import sys
from collections.abc import Callable, Iterable

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PASSES: list[int] = [0]
FAILS: list[int] = [0]
Fn = Callable[..., object]


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def check(ok: bool, label: str) -> None:
    print(tally(ok), label)


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def load(script: str, names: list[str], prelude: str) -> dict[str, object]:
    """Execute the named top-level functions of a script (verbatim source) after a prelude of globals."""
    src = open(os.path.join(ROOT, script), encoding="utf-8").read()
    parts = [prelude]
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            parts.append(seg)
    ns: dict[str, object] = {}
    exec(compile("\n\n".join(parts), script, "exec"), ns)
    assert all(n in ns for n in names)
    return ns


def contracts(f: Fn) -> tuple[list[str], list[str]]:
    """The pre: and post: lines of a PEP 316 docstring."""
    doc = f.__doc__ or ""
    pre = [ln.strip()[4:].strip() for ln in doc.splitlines() if ln.strip().startswith("pre:")]
    post = [ln.strip()[5:].strip() for ln in doc.splitlines() if ln.strip().startswith("post:")]
    return pre, post


def violations(f: Fn, ns: dict[str, object], argnames: list[str], inputs: Iterable[tuple[object, ...]]) -> tuple[int, int]:
    """(number of inputs meeting the preconditions, number of postcondition violations among them)"""
    pre, post = contracts(f)
    assert post, f"no postconditions on {getattr(f, '__name__', f)}"
    n = bad = 0
    for args in inputs:
        env = dict(ns); env.update(zip(argnames, args))
        if not all(eval(p, env) for p in pre):
            continue
        n += 1
        env["__return__"] = f(*args)
        if not all(eval(p, env) for p in post):
            bad += 1
    return n, bad


def selftest() -> None:
    """Unit tests of the harness and of violations() on a deliberately wrong contract (silent)."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)

    def half(x: int) -> int:
        """pre: x >= 0
        post: __return__ * 2 == x
        """
        return x // 2
    assert contracts(half) == (["x >= 0"], ["__return__ * 2 == x"])
    assert violations(half, {}, ["x"], [(k,) for k in range(-3, 6)]) == (6, 3)   # 1, 3, 5 violate; -3..-1 skipped

    def tight(x: int) -> int:
        """pre:x >= 1
        post:__return__ == x
        """
        return x
    assert contracts(tight) == (["x >= 1"], ["__return__ == x"])   # PEP 316 allows no space after the keyword


def main() -> None:
    selftest()
    cx = load("strong_cp_checks.py", ["blade_mul", "anti"], "sig = [1] + [-1] * 7; N = 8")
    bm = cx["blade_mul"]; an = cx["anti"]
    assert callable(bm) and callable(an)
    n, bad = violations(bm, cx, ["a", "b"], itertools.product(range(256), repeat=2))
    check(n == 65536 and bad == 0, f"X1 blade_mul: contracts hold on all {n} blade pairs of Cl(1,7) ({bad} violations)")
    strings = [w for m in range(1, 5) for w in itertools.product("IXZE", repeat=m)]
    pairs = [(u, v) for u in strings for v in strings if len(u) == len(v)]
    n, bad = violations(an, cx, ["u", "v"], pairs)
    nanti = sum(1 for u, v in pairs if an(u, v))
    expect = sum((4**m - 1) * 4**m // 2 for m in range(1, 5))   # each non-identity string anticommutes with half of all strings
    check(n == len(pairs) == 4**2 + 16**2 + 64**2 + 256**2 and bad == 0 and nanti == expect,
          f"X2 anti: contracts hold on all {n} pairs of Pauli strings of length 1-4 ({bad} violations); "
          f"{nanti} anticommuting pairs = sum (4^m - 1) 4^m / 2")
    sys.path.insert(0, ROOT)
    with contextlib.redirect_stdout(io.StringIO()):
        import strong_cp_windings as w   # runs the windings checks silently; its exit is behind a main() guard
    wns: dict[str, object] = dict(vars(w))
    n, bad = violations(w.ip, wns, ["a", "b"], itertools.product(w.E8, repeat=2))
    check(n == 240 * 240 and bad == 0, f"X3 ip: contracts hold on all {n} pairs of E8 roots ({bad} violations)")
    res = [violations(w.split, wns, ["R"], [(R,)]) for R in (w.E8, w.E7, w.E6, w.F4)]
    badt = sum(b for _, b in res)
    check(res == [(1, 0)] * 4, f"X4 split: contracts hold on E8, E7, E6, F4 ({badt} violations)")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
