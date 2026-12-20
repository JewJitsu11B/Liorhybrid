"""Exact checks for the two toy models (Props. 4.1 and 4.2).

Prints PASS/FAIL counts. Exact arithmetic (Fraction, SymPy); Z3 refutes the negations;
Hypothesis samples the universally quantified statements.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy as sp
import z3
from beartype import beartype
from hypothesis import given, settings
from hypothesis import strategies as st

PASS = 0
FAIL = 0


@beartype
def record(ok: bool, name: str) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name)


@beartype
def step(wa: Fraction, wb: Fraction, p: Fraction) -> Fraction:
    """Feedback model: p' = p wA / (p wA + (1-p) wB)."""
    return p * wa / (p * wa + (1 - p) * wb)


@beartype
def closed(wa: Fraction, wb: Fraction, p0: Fraction, t: int) -> Fraction:
    """p_t = p0 rho^t / (p0 rho^t + 1 - p0), rho = wA/wB."""
    r = (wa / wb) ** t
    return p0 * r / (p0 * r + 1 - p0)


@beartype
def credibility_map(a: Fraction, m: Fraction, c: Fraction) -> Fraction:
    """Lemons model: F(c) = a c / (a c + m), a = G V / K."""
    if a * c + m == 0:
        return Fraction(0)
    return a * c / (a * c + m)


@beartype
def interior_fixed_point(a: Fraction, m: Fraction) -> Fraction | None:
    """c* = 1 - m/a when m < a, else no interior fixed point."""
    return 1 - m / a if m < a else None


# ---- SymPy: symbolic identities ----
wa, wb, p, a, m, c = sp.symbols("w_A w_B p a m c", positive=True)
s = p * wa / (p * wa + (1 - p) * wb)
record(sp.simplify(s / (1 - s) - (wa / wb) * p / (1 - p)) == 0, "odds step identity")
F = a * c / (a * c + m)
cf = sp.Symbol("c_free")
sols = sp.solve(sp.Eq(F.subs(c, cf), cf), cf)
record(set(sp.simplify(x) for x in sols) == {sp.Integer(0), sp.simplify(1 - m / a)}, "fixed points")
dF0 = sp.diff(F, c).subs(c, 0)
record(sp.simplify(dF0 - a / m) == 0, "F'(0) = a/m")
cstar = 1 - m / a
dFstar = sp.simplify(sp.diff(F, c).subs(c, cstar))
record(sp.simplify(dFstar - m / a) == 0, "F'(c*) = m/a")

# ---- Exact Fraction sweep: recurrence equals closed form ----
for (na, nb) in [(11, 10), (13, 10), (16, 10), (1, 2), (3, 3)]:
    for p0 in [Fraction(1, 20), Fraction(1, 2), Fraction(9, 10)]:
        x = p0
        for t in range(0, 31):
            record(x == closed(Fraction(na), Fraction(nb), p0, t), f"closed form {na}/{nb} t={t}")
            x = step(Fraction(na), Fraction(nb), x)

# ---- Z3: refute negations ----
zs = z3.Solver()
A: Any = z3.Real("A")  # z3 stubs type arithmetic as a broad union
M: Any = z3.Real("M")
C: Any = z3.Real("C")
# (i) interior fixed point: c = aC/(aC+m) with C>0, a,m>0  =>  C = 1 - m/a
zs.add(A > 0, M > 0, C > 0, C * (A * C + M) == A * C, C != 1 - M / A)
record(zs.check() == z3.unsat, "z3 interior fixed point")
zs = z3.Solver()
# (ii) if m >= a then F(c) < c for every c in (0,1]: no interior fixed point, collapse
zs.add(A > 0, M >= A, C > 0, C <= 1, A * C >= C * (A * C + M))
record(zs.check() == z3.unsat, "z3 collapse when m >= a")
zs = z3.Solver()
# (iii) if m < a and 0 < c < c*, then F(c) > c (credibility recovers toward c*)
zs.add(A > 0, M > 0, M < A, C > 0, C < 1 - M / A, A * C <= C * (A * C + M))
record(zs.check() == z3.unsat, "z3 recovery below c*")


# ---- Hypothesis ----
pos = st.fractions(min_value=Fraction(1, 100), max_value=Fraction(100))
unit = st.fractions(min_value=Fraction(1, 100), max_value=Fraction(99, 100))
N_EX = 300


@settings(max_examples=N_EX, deadline=None)
@given(pos, pos, unit, st.integers(min_value=0, max_value=25))
def prop_closed(wa_: Fraction, wb_: Fraction, p0: Fraction, t: int) -> None:
    x = p0
    for _ in range(t):
        x = step(wa_, wb_, x)
    assert x == closed(wa_, wb_, p0, t)


@settings(max_examples=N_EX, deadline=None)
@given(pos, pos)
def prop_fixed(a_: Fraction, m_: Fraction) -> None:
    cs = interior_fixed_point(a_, m_)
    if cs is not None:
        assert credibility_map(a_, m_, cs) == cs
        assert 0 < cs < 1
    else:
        for k in range(1, 21):
            cc = Fraction(k, 20)
            assert credibility_map(a_, m_, cc) < cc


for prop, name in [(prop_closed, "hypothesis closed form"), (prop_fixed, "hypothesis fixed point")]:
    try:
        prop()
        record(True, name)
    except AssertionError:
        record(False, name)

print(f"Hypothesis examples per property: {N_EX}")
print(f"PASS={PASS} FAIL={FAIL}")
raise SystemExit(0 if FAIL == 0 else 1)
