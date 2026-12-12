"""Exact / Arb certification of the numerical items attributed to trilemma_test.py and src/figs.py.

  * Proposition 3.3: |B3| = 48, Stab(R) = Stab(N) = Stab({N >= 1}) = S3 (6 elements, f = 0), exactly 18 elements
    map some row to (1,1,1), each with a flip of weight 1; in Sym of the 8 vertices |Stab(R)| = 720 (exhaustive).
  * Proposition 3.6 / Table 1 (SE(3) row): the set of t in [-1,1]^3 with rho_1 + t in [0,1]^3 is the box
    [0,1] x [-1,0] x [-1,0] (exact interval intersection), of volume 1 out of 8, so exactly 7/8 of translations move
    rho_1 out of the cube. (trilemma_test.py prints a Monte Carlo estimate of this number; it is not needed.)
  * Proposition 3.6, Bargmann phase: for real unit vectors the triple product is real, so phi in {0, pi}
    (exact on rational points of S^2); for complex unit vectors phi takes other values (exact Gaussian-rational
    example with phi = pi/4, and an acb enclosure of arg).
  * Lemma 4.4 illustration (Figure m_markov): the generator Q of src/figs.py (seeded numpy draw, its binary64 entries
    taken as exact rationals) and exp(+0.5Q), exp(-0.5Q) by arb_mat.exp (rigorous enclosures): exp(+0.5Q) is entrywise
    positive with column sums enclosing 1; exp(-0.5Q) has certified negative entries exactly where the figure
    highlights them; every 3-decimal number drawn in the figure is certified (enclosure inside its rounding cell).
    The same sign pattern is certified for the exact generator with diagonal -(exact off-diagonal column sum).
Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import itertools
import sys
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.linalg import expm
from flint import acb, arb, arb_mat, ctx, fmpq

Bits = tuple[int, int, int]
B3El = tuple[tuple[int, int, int], tuple[int, int, int]]
Interval = tuple[Fraction, Fraction]

PASSES: int = 0
FAILS: int = 0


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
        print("PASS", label)
    else:
        FAILS += 1
        print("FAIL", label)


def act(g: B3El, v: Bits) -> Bits:
    """(f, tau).v = v o tau^{-1} + f (mod 2); g = (tau as a tuple, f)."""
    tau, f = g
    inv = [0, 0, 0]
    for i in range(3):
        inv[tau[i]] = i
    return ((v[inv[0]] + f[0]) % 2, (v[inv[1]] + f[1]) % 2, (v[inv[2]] + f[2]) % 2)


def deficit(v: Bits) -> int:
    return 3 - sum(v)


def to_q(x: float) -> fmpq:
    fr = Fraction(x)
    return fmpq(fr.numerator, fr.denominator)


def rounds_to(x: arb, shown: str) -> bool:
    """x (a certified enclosure) lies strictly inside the cell of reals that '{:.3f}' formats as `shown`."""
    c = Fraction(shown)
    lo, hi = c - Fraction(1, 2000), c + Fraction(1, 2000)
    return bool(x > arb(fmpq(lo.numerator, lo.denominator))) and bool(x < arb(fmpq(hi.numerator, hi.denominator)))


def main() -> None:
    ctx.prec = 128
    # Proposition 3.3
    cube: list[Bits] = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    taus: list[tuple[int, int, int]] = [(p[0], p[1], p[2]) for p in itertools.permutations(range(3))]
    B3: list[B3El] = [(t, f) for t in taus for f in cube]
    R: set[Bits] = {(0, 1, 1), (1, 0, 1), (1, 1, 0)}
    top: Bits = (1, 1, 1)
    nge1 = set(cube) - {top}
    stabR = [g for g in B3 if {act(g, v) for v in R} == R]
    stabN = [g for g in B3 if all(deficit(act(g, v)) == deficit(v) for v in cube)]
    stabB = [g for g in B3 if {act(g, v) for v in nge1} == nge1]
    s3 = [g for g in B3 if g[1] == (0, 0, 0)]
    check(len(B3) == 48 and len({tuple(act(g, v) for v in cube) for g in B3}) == 48, "3.2: |B3| = 48, acting faithfully")
    check(set(stabR) == set(stabN) == set(stabB) == set(s3) and len(s3) == 6, "3.3: Stab(R) = Stab(N) = Stab(N>=1) = S3 (f = 0)")
    res = [g for g in B3 if any(act(g, v) == top for v in R)]
    check(len(res) == 18 and all(sum(g[1]) == 1 for g in res), "3.3: exactly 18 elements map a row to (1,1,1), each with |f| = 1")
    cnt = 0
    for perm in itertools.permutations(range(8)):
        if {cube[perm[cube.index(v)]] for v in R} == R:
            cnt += 1
    check(cnt == 720, f"3.3: |Stab(R)| in Sym(8 vertices) = {cnt} = 3!*5!")
    # Proposition 3.6 / Table 1: SE(3)
    rho1 = (Fraction(0), Fraction(1), Fraction(1))
    box: list[Interval] = []
    for r in rho1:
        lo, hi = max(Fraction(-1), -r), min(Fraction(1), 1 - r)       # t in [-1,1] and r + t in [0,1]
        box.append((lo, hi))
    vol = Fraction(1)
    for lo, hi in box:
        vol *= max(Fraction(0), hi - lo)
    check(box == [(Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(-1), Fraction(0))],
          "3.6: rho_1 + t in [0,1]^3 iff t1 in [0,1], t2, t3 in [-1,0]")
    check(1 - vol / 8 == Fraction(7, 8), "3.6 / Table 1: exactly 7/8 of translations in [-1,1]^3 move rho_1 out of the cube")
    # Proposition 3.6: Bargmann phase
    def unit_rational(p: int, q: int) -> tuple[Fraction, Fraction, Fraction]:
        d = 1 + p * p + q * q                                          # inverse stereographic projection
        return (Fraction(2 * p, d), Fraction(2 * q, d), Fraction(p * p + q * q - 1, d))
    real_ok = True
    for (p1, q1), (p2, q2), (p3, q3) in itertools.combinations(itertools.product(range(-2, 3), repeat=2), 3):
        a, b, c = unit_rational(p1, q1), unit_rational(p2, q2), unit_rational(p3, q3)
        def dot(x: tuple[Fraction, Fraction, Fraction], y: tuple[Fraction, Fraction, Fraction]) -> Fraction:
            return sum((xi * yi for xi, yi in zip(x, y)), Fraction(0))
        prod = dot(a, b) * dot(b, c) * dot(c, a)                        # exact rational, hence real
        real_ok = real_ok and all(sum((xi * xi for xi in u), Fraction(0)) == 1 for u in (a, b, c)) and isinstance(prod, Fraction)
    check(real_ok, "3.6: on rational points of S^2 every triple product is real (phi in {0, pi} when nonzero)")
    I = sp.I
    e1 = sp.Matrix([1, 0, 0])
    psi1 = sp.Matrix([1, 1, 0]) / sp.sqrt(2)
    psi2 = sp.Matrix([1, I, 0]) / sp.sqrt(2)
    inner = lambda x, y: (x.H * y)[0, 0]                                # noqa: E731
    pr = sp.simplify(inner(e1, psi1) * inner(psi1, psi2) * inner(psi2, e1))
    check(sp.simplify(pr - (1 + I) / 4) == 0 and sp.simplify(sp.arg(pr) - sp.pi / 4) == 0, "3.6: complex example has product (1+i)/4, phi = pi/4 exactly")
    phase = acb(fmpq(1, 4), fmpq(1, 4)).arg()
    check(bool(phase > 0) and bool(phase < arb.pi()) and (phase - arb.pi() / 4).contains(0), f"3.6: acb arg enclosure {phase} lies in (0, pi)")
    # Lemma 4.4 illustration: Figure m_markov
    rng = np.random.default_rng(0)
    Qf = rng.random((3, 3))
    np.fill_diagonal(Qf, 0)
    Qf -= np.diag(Qf.sum(0))
    Qa = arb_mat(3, 3)
    Qe = arb_mat(3, 3)
    for i in range(3):
        for j in range(3):
            Qa[i, j] = arb(to_q(float(Qf[i, j])))
    for j in range(3):
        col = Fraction(0)
        for i in range(3):
            if i != j:
                fr = Fraction(float(Qf[i, j]))
                Qe[i, j] = arb(fmpq(fr.numerator, fr.denominator))
                col += fr
        Qe[j, j] = arb(fmpq(-col.numerator, col.denominator))
    for name, Qm in (("figure Q (binary64 entries)", Qa), ("exact generator", Qe)):
        fwd = (Qm * arb(fmpq(1, 2))).exp()
        bwd = (Qm * arb(fmpq(-1, 2))).exp()
        pos = all(bool(fwd[i, j] > 0) for i in range(3) for j in range(3))
        sums = all((fwd[0, j] + fwd[1, j] + fwd[2, j] - 1).contains(0) and (bwd[0, j] + bwd[1, j] + bwd[2, j] - 1).contains(0) for j in range(3))
        negs = {(i, j) for i in range(3) for j in range(3) if bool(bwd[i, j] < 0)}
        decided = all(bool(bwd[i, j] < 0) or bool(bwd[i, j] > 0) for i in range(3) for j in range(3))
        check(pos and sums, f"Lemma 4.4 fig ({name}): exp(0.5Q) > 0 entrywise, column sums of exp(+-0.5Q) enclose 1")
        check(decided and negs == {(0, 1), (1, 2), (2, 0), (2, 1)}, f"Lemma 4.4 fig ({name}): exp(-0.5Q) negative exactly at {sorted(negs)}")
        if name.startswith("figure"):
            shown_q = [[f"{float(Qf[i, j]):.3f}" for j in range(3)] for i in range(3)]
            qa_ok = all(rounds_to(Qa[i, j], shown_q[i][j]) for i in range(3) for j in range(3))
            # the drawn values of exp(+-0.5Q): scipy.linalg.expm output formatted '{:.3f}' (as in src/figs.py)
            ef, eb = expm(0.5 * Qf), expm(-0.5 * Qf)
            ok_f = all(rounds_to(fwd[i, j], f"{float(ef[i, j]):.3f}") for i in range(3) for j in range(3))
            ok_b = all(rounds_to(bwd[i, j], f"{float(eb[i, j]):.3f}") for i in range(3) for j in range(3))
            check(qa_ok and ok_f and ok_b, "Figure m_markov: all 27 drawn 3-decimal values certified by arb_mat.exp enclosures")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
