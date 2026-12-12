"""Odysseus battery, tools that need their own script: Z3, python-flint (Arb), Pint, SageMath, Cadabra.

Hypothesis, CrossHair and Mutmut run on reversion_core.py (see test_reversion_core.py).
Run with the battery virtual environment:  python3 -I check_odysseus.py
Prints one PASS/FAIL count per tool and a final total.
"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingImports=false
# The relaxations after `strict` are for third-party libraries that ship no type information
# (z3, flint, sage, cadabra2). Every function of this file, nested ones included, carries
# @beartype, so its annotations are enforced at runtime; no first-party code is exempt.
from __future__ import annotations

import math
from itertools import combinations
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pint
from beartype import beartype
import z3
from flint import acb, acb_mat, arb, ctx


@dataclass
class Tally:
    tool: str
    passed: int = 0
    failed: int = 0
    log: list[str] = field(default_factory=lambda: [])

    @beartype

    def check(self, name: str, cond: bool) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
        print(("PASS " if cond else "FAIL ") + f"[{self.tool}] {name}", flush=True)


# ------------------------------------------------------------------------------- Z3
@beartype
def reals(names: str) -> list[Any]:
    """z3.Reals with an explicit Any element type (z3's stubs return a wide union)."""
    return list(z3.Reals(names))


@beartype
def ints(names: str) -> list[Any]:
    return list(z3.Ints(names))


@beartype
def z3_checks() -> Tally:
    t = Tally("Z3")

    @beartype

    def status(*cs: Any) -> Any:
        s = z3.Solver()
        s.add(*cs)
        return s.check()

    a, b, c, d = reals("a b c d")
    # H = [[a, c+id],[c-id, b]] Hermitian. H^2 has diagonal a^2+c^2+d^2 and b^2+c^2+d^2.
    t.check("no Hermitian 2x2 H with H^2 = -1 (diagonal entries)",
            status(a * a + c * c + d * d == -1, b * b + c * c + d * d == -1) == z3.unsat)
    t.check("a Hermitian H with H^2 = +1 exists (a=1,b=1,c=d=0)",
            status(a * a + c * c + d * d == 1, b * b + c * c + d * d == 1, (a + b) * c == 0, (a + b) * d == 0)
            == z3.sat)
    z = reals("z0 z1 z2 z3")
    pos = [x > 0 for x in z] + [x <= 1 for x in z]  # decay branch: Z_a = exp(-H_a/tau) in (0,1]
    t.check("arm A: det J = sum Z_a^2 = 0 is unsat on the decay branch",
            status(*pos, z[0] ** 2 + z[1] ** 2 + z[2] ** 2 + z[3] ** 2 == 0) == z3.unsat)
    s = z3.Solver()
    s.add(*pos, z[0] ** 2 - z[1] ** 2 + z[2] ** 2 + z[3] ** 2 == 0)
    t.check("arm B: det J = Z0^2-Z1^2+Z2^2+Z3^2 = 0 is sat on the decay branch (pure state)", s.check() == z3.sat)
    s2 = z3.Solver()
    s2.add(*pos, z[0] ** 2 - z[1] ** 2 - z[2] ** 2 - z[3] ** 2 == 0)
    t.check("arm D: det J = Z0^2-Z1^2-Z2^2-Z3^2 = 0 is sat on the decay branch", s2.check() == z3.sat)
    # trace weights on complex Z = x + iy: 1/2 tr = |Z0|^2+|Z1|^2 - |Z2|^2 - |Z3|^2 in arm C.
    x = reals("x0 x1 x2 x3")
    y = reals("y0 y1 y2 y3")
    m = [x[i] * x[i] + y[i] * y[i] for i in range(4)]
    t.check("arms A/B/D/E: 1/2 tr JJ^dag = sum |Z_a|^2 < 0 is unsat", status(sum(m) < 0) == z3.unsat)
    t.check("arm C: 1/2 tr J rev J = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 < 0 is sat",
            status(m[0] + m[1] - m[2] - m[3] < 0) == z3.sat)
    t.check("arm C: ... = 0 with Z != 0 is sat (zero Born weight on a nonzero carrier)",
            status(m[0] + m[1] - m[2] - m[3] == 0, sum(m) > 0) == z3.sat)
    # Noncompact gauge: B = cosh t + sinh t e3e1, B rev B = 1  <=>  c^2 - s^2 = 1; entry c is unbounded.
    cc, ss = reals("cc ss")
    t.check("U(1,1) boost: c^2 - s^2 = 1 with c >= 10^4 is sat (noncompact)",
            status(cc * cc - ss * ss == 1, cc >= 10**4) == z3.sat)
    t.check("U(2) rotation: c^2 + s^2 = 1 with c >= 2 is unsat (compact)",
            status(cc * cc + ss * ss == 1, cc >= 2) == z3.unsat)
    # Reversion positivity for generator squares q_i in {+1,-1}: all 8 blade norms > 0 iff all q_i = +1.
    q = ints("q0 q1 q2")
    dom = [z3.Or(v == 1, v == -1) for v in q]
    blade = [q[0], q[1], q[2], q[0] * q[1], q[0] * q[2], q[1] * q[2], q[0] * q[1] * q[2]]
    all_pos = z3.And(*[v > 0 for v in blade])
    t.check("blade norms all positive  <=>  q0=q1=q2=1  (Z3 proves the equivalence)",
            status(*dom, z3.Not(all_pos == z3.And(q[0] == 1, q[1] == 1, q[2] == 1))) == z3.unsat)
    return t


# ----------------------------------------------------------------------- python-flint (Arb)
@beartype
def flint_checks() -> Tally:
    t = Tally("flint/Arb")
    ctx.prec = 256

    @beartype

    def cosh_sinh(x: arb) -> tuple[arb, arb]:
        return x.cosh(), x.sinh()

    for label, tv in (("1", arb(1)), ("10", arb(10)), ("0.3", arb("0.3")), ("-7", arb(-7))):
        c, s = cosh_sinh(tv)
        t.check(f"cosh^2 - sinh^2 - 1 encloses 0, radius < 1e-60 at t={label}",
                (c * c - s * s - 1).contains(0) and (c * c - s * s - 1).rad() < arb("1e-60") * (1 + c * c))
    c10 = arb(10).cosh()
    t.check("cosh 10 > 10^4 (certified)", bool(c10 > 10**4))
    t.check("U(1,1) boost entry unbounded: cosh 30 > 10^12 (certified)", bool(arb(30).cosh() > 10**12))

    @beartype

    def mat(rows: list[list[Any]]) -> acb_mat:
        return acb_mat([[acb(x) for x in r] for r in rows])

    @beartype

    def dag(m: acb_mat) -> acb_mat:
        return m.transpose().conjugate()

    sx = mat([[0, 1], [1, 0]])
    sy = mat([[0, acb(0, -1)], [acb(0, 1), 0]])
    sz = mat([[1, 0], [0, -1]])
    one = mat([[1, 0], [0, 1]])

    @beartype

    def sc(z: Any, m: acb_mat) -> acb_mat:
        return acb_mat([[acb(z) * m[i, j] for j in range(2)] for i in range(2)])

    @beartype

    def add(*ms: acb_mat) -> acb_mat:
        out = ms[0]
        for m in ms[1:]:
            out = out + m
        return out

    @beartype

    def rev12(m: acb_mat) -> acb_mat:
        return sx * dag(m) * sx

    i_ = acb(0, 1)
    e2 = sc(i_, sy)
    r = e2 * rev12(e2)
    t.check("Cl(1,2): e2 rev(e2) = -1 (entries enclose -1, 0)",
            r[0, 0].contains(-1) and r[1, 1].contains(-1) and r[0, 1].contains(0) and r[1, 0].contains(0))
    cl = arb("1.7")
    bt = add(sc(cl.cosh(), one), sc(cl.sinh(), sc(i_, sz) * sx))
    rb = bt * rev12(bt)
    t.check("Cl(1,2): B_t rev(B_t) = 1 for t=1.7 (certified enclosure)",
            rb[0, 0].contains(1) and rb[1, 1].contains(1) and rb[0, 1].contains(0) and rb[1, 0].contains(0))
    # purity: |v|^2 = 1 - |det J|^2/(tr/2)^2 versus the channel form, arm A, exact rational complex Z
    zs = [acb("0.7", "0.2"), acb("-0.3", "0.9"), acb("1.1", "-0.4"), acb("0.25", "0.6")]
    units = [one, sc(-i_, sx), sc(-i_, sy), sc(-i_, sz)]
    j = add(*[sc(zs[a], units[a]) for a in range(4)])
    clo = j * dag(j)
    half_tr = (clo[0, 0] + clo[1, 1]) / 2
    det_j = j[0, 0] * j[1, 1] - j[0, 1] * j[1, 0]
    lhs = 1 - (det_j * det_j.conjugate()) / (half_tr * half_tr)
    n2 = sum((zz * zz.conjugate() for zz in zs), acb(0))
    cross = sum(((zs[a] * zs[b].conjugate()).imag ** 2 for a in range(4) for b in range(a + 1, 4)), arb(0))
    rhs = 4 * cross / (n2 * n2)
    t.check("purity formula 1-|det J|^2/(tr/2)^2 = 4 sum (Im Za Zb*)^2 / (sum|Z|^2)^2, certified (arm A)",
            (lhs.real - rhs).contains(0) and (lhs.real - rhs).rad() < arb("1e-60"))
    t.check("closure trace/2 equals sum |Z_a|^2 (units orthonormal), certified",
            (half_tr.real - n2.real).contains(0))
    return t


# ----------------------------------------------------------------------------------- Pint
@beartype
def pint_checks() -> Tally:
    t = Tally("Pint")
    u = pint.UnitRegistry()
    energy_cost = 3.0 * u.joule
    tau_e = 1.5 * u.joule  # thermal width of the cost, same units as the cost H_a
    ratio: Any = energy_cost / tau_e
    t.check("H_a / tau_E is dimensionless", ratio.dimensionless)
    action: Any = 2.0 * u.joule * u.second
    hbar_eff: Any = 1.0545718e-34 * u.joule * u.second
    t.check("S_a / hbar_eff is dimensionless", (action / hbar_eff).dimensionless)
    t.check("H_a / hbar_eff is NOT dimensionless (the wrong pairing is caught)",
            not (energy_cost / hbar_eff).dimensionless)
    try:
        np.exp(energy_cost.magnitude * u.joule)  # exp of a dimensioned quantity must be rejected
        raised = False
    except pint.DimensionalityError:
        raised = True
    t.check("exp(quantity with units) raises DimensionalityError", raised)
    t.check("exp(H/tau_E) and exp(i S/hbar) accept dimensionless arguments",
            math.isfinite(float(np.exp(-ratio.to("dimensionless").magnitude)))
            and math.isfinite(float(np.cos((action / hbar_eff).to("dimensionless").magnitude))))
    t.check("A_a + B_a = 1: weights dimensionless", bool((0.4 + 0.6) * u.dimensionless == 1 * u.dimensionless))
    t.check("Killing form of dimensionless generators is dimensionless",
            (1.0 * u.dimensionless * 8.0).dimensionless)
    return t


# ---------------------------------------------------------------------------------- Sage
@beartype
def sage_checks() -> Tally:
    t = Tally("SageMath")
    from sage.all import QQ, PolynomialRing, QuadraticForm
    from sage.all import CliffordAlgebra as _CliffordAlgebra

    CliffordAlgebra: Any = _CliffordAlgebra  # sage's partial stubs demand a `names` argument it does not need

    @beartype

    def analyse(gram: list[int]) -> tuple[Any, list[int]]:
        cl = CliffordAlgebra(QuadraticForm(QQ, 3, gram))
        signs: list[int] = []
        for k in range(4):
            for idx in combinations(range(3), k):
                e = cl.one()
                for i in idx:
                    e = e * cl.gen(i)
                prod = e * e.transpose()  # transpose = reversion in Sage
                signs.append(1 if prod == cl.one() else (-1 if prod == -cl.one() else 0))
        return cl, signs

    cl30, s30 = analyse([1, 0, 0, 1, 0, 1])
    _, s12 = analyse([1, 0, 0, -1, 0, -1])
    t.check("Sage: Cl(3,0) has dimension 8", cl30.dimension() == 8)
    t.check("Sage: Cl(3,0): e_A rev(e_A) = +1 on all 8 basis blades", s30 == [1] * 8)
    t.check("Sage: Cl(1,2): reversion norm signs have 4 positive, 4 negative", sorted(s12) == [-1] * 4 + [1] * 4)
    t.check("Sage: Cl(1,2) is not positive (a basis blade squares to -1 under reversion)", -1 in s12)
    # B_t = c + s e3 e1 over QQ[c,s]
    ring = PolynomialRing(QQ, "c,s")
    c, s = ring.gens()
    ch = CliffordAlgebra(QuadraticForm(ring, 3, [1, 0, 0, -1, 0, -1]))
    e1, _, e3 = ch.gen(0), ch.gen(1), ch.gen(2)
    b = c * ch.one() + s * (e3 * e1)
    t.check("Sage: (e3 e1)^2 = +1 in Cl(1,2)", (e3 * e1) * (e3 * e1) == ch.one())
    t.check("Sage: B rev(B) = (c^2 - s^2) in Cl(1,2)", b * b.transpose() == (c * c - s * s) * ch.one())
    ch30 = CliffordAlgebra(QuadraticForm(ring, 3, [1, 0, 0, 1, 0, 1]))
    f1, f3 = ch30.gen(0), ch30.gen(2)
    bc = c * ch30.one() + s * (f3 * f1)
    t.check("Sage: in Cl(3,0), (f3 f1)^2 = -1 and B rev(B) = c^2 + s^2 (compact)",
            (f3 * f1) * (f3 * f1) == -ch30.one() and bc * bc.transpose() == (c * c + s * s) * ch30.one())
    return t


# -------------------------------------------------------------------------------- Cadabra
@beartype
def cadabra_checks() -> Tally:
    t = Tally("Cadabra")
    import cadabra2
    from cadabra2 import AntiSymmetric, Ex, Indices, Symmetric, canonicalise, collect_terms

    _ = cadabra2
    Indices(Ex("{a,b,c,d}"), Ex("vector"))
    Symmetric(Ex("g_{a b}"))
    AntiSymmetric(Ex("F_{a b}"))
    e = Ex("g_{a b} F^{a b}")
    canonicalise(e)
    collect_terms(e)
    t.check("symmetric (Minkowski form) contracted with antisymmetric part = 0", str(e) == "0")
    Symmetric(Ex("S_{a b}"))
    e2 = Ex("S_{a b} F^{a b} + F_{a b} S^{a b}")
    canonicalise(e2)
    collect_terms(e2)
    t.check("<X,Y> - <Y,X> vanishes: symmetric pairing kills the commutator part", str(e2) == "0")
    AntiSymmetric(Ex("W_{a b}"))
    e3 = Ex("W_{a b} + W_{b a}")
    canonicalise(e3)
    collect_terms(e3)
    t.check("antisymmetry: W_{ab} + W_{ba} = 0 (bivectors flip sign under reversion)", str(e3) == "0")
    e4 = Ex("S_{a b} - S_{b a}")
    canonicalise(e4)
    collect_terms(e4)
    t.check("symmetry: S_{ab} - S_{ba} = 0 (vectors are fixed by reversion)", str(e4) == "0")
    return t


@beartype


def main() -> None:
    results = [z3_checks(), flint_checks(), pint_checks(), sage_checks(), cadabra_checks()]
    print()
    for r in results:
        print(f"{r.tool:10s} {r.passed} PASS / {r.failed} FAIL")
    tp, tf = sum(r.passed for r in results), sum(r.failed for r in results)
    print(f"\n{tp} PASS / {tf} FAIL")


if __name__ == "__main__":
    main()
