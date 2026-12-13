"""Hypothesis property tests for the family-quantified claims of "Strong CP as a Property of the Algebraic Medium".

Every property is evaluated in exact arithmetic (Fraction / Gaussian rationals via sympy) on generated inputs, so a
failure is a counterexample, not rounding. Sampling supports [numerical] at most; its role is falsification.

  H1  Lemma 4.1: for all rational E, B: F^2 = (|E|^2-|B|^2)1 + 2i(E.B)1, F_{mn}F^{mn} = -2(|E|^2-|B|^2),
      eps^{mnrs}F_{mn}F_{rs} = -8 E.B (eps^{0123} = +1).
  H2  Lemma 4.2: for every rational symmetric bilinear form g on R^4 and every pair of slots, the contraction of the
      totally antisymmetric part of F (x) F with g vanishes; its contraction with eps is -8 E.B.
  H3  Theorem 5.1: for all positive rational masses and every unitary V (Cayley transform of a Gaussian-rational
      Hermitian matrix, exactly unitary), det(Mu Md) = m_u m_c m_t m_d m_s m_b, unchanged under M -> Q M Q^dag.
  H4  Lemma 5.3: det[Mu, Md] = 2 i J prod(mass differences), J = Im(V12 V23 conj V13 conj V22); with Md = V^dag Dd V
      the sign reverses.
  H5  Lemma 5.3: det[Mu, Md] = 0 whenever two up-type or two down-type masses coincide.
  H6  Remark 5.4: Md -> Md K with K = diag(e^{i a}, 1, 1) multiplies det Md by e^{i a} and leaves Md Md^dag
      (hence the masses) unchanged; exact with e^{i a} = (1 + i t)/(1 - i t), t rational.
  H7  Appendix C: N(J + e^{iD} J) = 4 cos^2(D/2) N(J) for 2x2 complex J, with e^{iD} = (1 + i t)/(1 - i t) and
      cos^2(D/2) = 1/(1 + t^2), exactly.
Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
from __future__ import annotations

import itertools
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as Fr

import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

PASSES: list[int] = [0]
FAILS: list[int] = [0]
SETTINGS = settings(max_examples=60, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])

rat = st.fractions(min_value=-20, max_value=20, max_denominator=12)
posrat = st.fractions(min_value=Fr(1, 100), max_value=50, max_denominator=100)


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def selftest() -> None:
    """Unit test of the harness (silent): a false check is counted and reported as FAIL, and fails the run."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)
    assert failure(lambda: None) is None
    err = failure(_failing)
    assert isinstance(err, AssertionError) and str(err) == "falsified"


def _failing() -> None:
    raise AssertionError("falsified")


def failure(test: Callable[[], None]) -> AssertionError | None:
    """The AssertionError the test raises (Hypothesis re-raises the falsifying example's), or None."""
    try:
        test()
    except AssertionError as e:
        return e
    return None


def run(label: str, test: Callable[[], None]) -> None:
    err = failure(test)
    if err is None:
        print(tally(True), label)
    else:
        print(tally(False), label, err)


def S(x: Fr) -> sp.Expr:
    return sp.Rational(x.numerator, x.denominator)


PAULI = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
ETA = sp.diag(1, -1, -1, -1)


def levi(*idx: int) -> int:
    return int(sp.LeviCivita(*idx))


def field(E: list[Fr], B: list[Fr]) -> sp.MatrixBase:
    Fl = sp.zeros(4)
    for j in range(3):
        Fl[0, j + 1] = S(E[j])
        Fl[j + 1, 0] = -S(E[j])
    for j, k in itertools.product(range(3), repeat=2):
        Fl[j + 1, k + 1] = -sum((levi(j, k, l) * S(B[l]) for l in range(3)), sp.Integer(0))
    return Fl


@given(st.lists(rat, min_size=3, max_size=3), st.lists(rat, min_size=3, max_size=3))
@SETTINGS
def h1(E: list[Fr], B: list[Fr]) -> None:
    Fm = sp.zeros(2)
    for j in range(3):
        Fm += S(E[j]) * PAULI[j] + sp.I * S(B[j]) * PAULI[j]
    e2 = sum((S(x) ** 2 for x in E), sp.Integer(0))
    b2 = sum((S(x) ** 2 for x in B), sp.Integer(0))
    eb = sum((S(E[j]) * S(B[j]) for j in range(3)), sp.Integer(0))
    assert sp.expand(Fm * Fm - ((e2 - b2) + 2 * sp.I * eb) * sp.eye(2)) == sp.zeros(2), "F^2"
    Fl = field(E, B)
    Fu = ETA * Fl * ETA
    assert sum((Fl[a, b] * Fu[a, b] for a in range(4) for b in range(4)), sp.Integer(0)) == -2 * (e2 - b2), "F F"
    eff = sum((levi(a, b, c, d) * Fl[a, b] * Fl[c, d] for a, b, c, d in itertools.permutations(range(4))), sp.Integer(0))
    assert eff == -8 * eb, "eps F F"


@given(st.lists(rat, min_size=3, max_size=3), st.lists(rat, min_size=3, max_size=3), st.lists(rat, min_size=10, max_size=10))
@SETTINGS
def h2(E: list[Fr], B: list[Fr], gs: list[Fr]) -> None:
    Fl = field(E, B)
    eb = sum((S(E[j]) * S(B[j]) for j in range(3)), sp.Integer(0))
    g = sp.zeros(4)
    it = iter(gs)
    for a in range(4):
        for b in range(a, 4):
            g[a, b] = g[b, a] = S(next(it))
    # totally antisymmetric part: Alt(FF)_{abcd} = (1/24) sum_perm sgn F_{p0 p1} F_{p2 p3}
    alt: dict[tuple[int, ...], sp.Expr] = {}
    for idx in itertools.product(range(4), repeat=4):
        if len(set(idx)) < 4:
            alt[idx] = sp.Integer(0)
            continue
        tot = sp.Integer(0)
        for p in itertools.permutations(range(4)):
            q = tuple(idx[k] for k in p)
            tot += levi(*p) * Fl[q[0], q[1]] * Fl[q[2], q[3]]
        alt[idx] = tot / 24
    assert all(alt[idx] == levi(*idx) * alt[(0, 1, 2, 3)] for idx in alt), "Alt(FF) is a multiple of eps"
    for s1, s2 in itertools.combinations(range(4), 2):
        rest = [k for k in range(4) if k not in (s1, s2)]
        for x, y in itertools.product(range(4), repeat=2):
            tot = sp.Integer(0)
            for u, v in itertools.product(range(4), repeat=2):
                slot = [0, 0, 0, 0]
                slot[s1], slot[s2], slot[rest[0]], slot[rest[1]] = u, v, x, y
                tot += g[u, v] * alt[tuple(slot)]
            assert tot == 0, f"g-contraction in slots {s1},{s2}"
    assert sum((levi(*idx) * alt[idx] for idx in alt), sp.Integer(0)) == -8 * eb, "eps contraction"


def herm(vals: list[Fr]) -> sp.MatrixBase:
    """3x3 Hermitian with Gaussian-rational entries from 9 rationals."""
    d = [S(v) for v in vals]
    H = sp.diag(d[0], d[1], d[2])
    H[0, 1] = d[3] + sp.I * d[4]
    H[1, 2] = d[5] + sp.I * d[6]
    H[0, 2] = d[7] + sp.I * d[8]
    for i, j in ((0, 1), (1, 2), (0, 2)):
        H[j, i] = sp.conjugate(H[i, j])
    return H


def _rad(z: sp.Expr) -> sp.Expr:
    return sp.expand(sp.radsimp(z))


def cayley(vals: list[Fr]) -> sp.MatrixBase:
    H = herm(vals)
    V = ((sp.eye(3) - sp.I * H) * (sp.eye(3) + sp.I * H).inv()).applyfunc(sp.nsimplify)
    V = V.applyfunc(_rad)
    assert (V * V.H).applyfunc(sp.simplify) == sp.eye(3), "Cayley transform is unitary"
    return V


def jarl(V: sp.MatrixBase) -> sp.Expr:
    return sp.im(sp.expand(V[0, 1] * V[1, 2] * sp.conjugate(V[0, 2]) * sp.conjugate(V[1, 1])))


masses = st.lists(posrat, min_size=3, max_size=3)
herms = st.lists(st.fractions(min_value=-3, max_value=3, max_denominator=4), min_size=9, max_size=9)


@given(masses, masses, herms, herms)
@SETTINGS
def h3(mu: list[Fr], md: list[Fr], hv: list[Fr], hq: list[Fr]) -> None:
    V, Q = cayley(hv), cayley(hq)
    Mu = sp.diag(*[S(x) for x in mu])
    Md = V * sp.diag(*[S(x) for x in md]) * V.H
    prod = sp.Integer(1)
    for x in mu + md:
        prod *= S(x)
    assert sp.simplify((Mu * Md).det() - prod) == 0, "det(Mu Md) = product of masses"
    assert prod > 0, "positive"
    assert sp.simplify((Q * Mu * Q.H * Q * Md * Q.H).det() - prod) == 0, "basis independence"


def vandermonde(m: Sequence[sp.Expr]) -> sp.Expr:
    return (m[0] - m[1]) * (m[1] - m[2]) * (m[2] - m[0])


@given(masses, masses, herms)
@SETTINGS
def h4(mu: list[Fr], md: list[Fr], hv: list[Fr]) -> None:
    V = cayley(hv)
    u = [S(x) for x in mu]
    d = [S(x) for x in md]
    Mu, Dd = sp.diag(*u), sp.diag(*d)
    J = jarl(V)
    rhs = 2 * sp.I * J * vandermonde(u) * vandermonde(d)
    Md = V * Dd * V.H
    assert sp.simplify(sp.expand((Mu * Md - Md * Mu).det() - rhs)) == 0, "eq. (4)"
    MdT = V.H * Dd * V
    assert sp.simplify(sp.expand((Mu * MdT - MdT * Mu).det() + rhs)) == 0, "sign reversal"


@given(masses, masses, herms, st.integers(0, 2), st.booleans())
@SETTINGS
def h5(mu: list[Fr], md: list[Fr], hv: list[Fr], k: int, up: bool) -> None:
    V = cayley(hv)
    u = [S(x) for x in mu]
    d = [S(x) for x in md]
    tgt = u if up else d
    tgt[(k + 1) % 3] = tgt[k]
    Mu, Md = sp.diag(*u), V * sp.diag(*d) * V.H
    assert sp.simplify(sp.expand((Mu * Md - Md * Mu).det())) == 0, "degenerate masses give det[Mu, Md] = 0"


@given(masses, herms, rat)
@SETTINGS
def h6(md: list[Fr], hv: list[Fr], t: Fr) -> None:
    V = cayley(hv)
    Md = V * sp.diag(*[S(x) for x in md]) * V.H
    ph = (1 + sp.I * S(t)) / (1 - sp.I * S(t))
    K = sp.diag(ph, 1, 1)
    assert sp.simplify((Md * K).det() - ph * Md.det()) == 0, "det shifts by det K"
    assert sp.simplify(sp.expand(ph * sp.conjugate(ph))) == 1, "|det K| = 1"
    assert ((Md * K) * (Md * K).H - Md * Md.H).applyfunc(sp.simplify) == sp.zeros(3), "masses unchanged"


@given(st.lists(rat, min_size=8, max_size=8), rat)
@SETTINGS
def h7(js: list[Fr], t: Fr) -> None:
    Jm = sp.Matrix(2, 2, [S(js[2 * k]) + sp.I * S(js[2 * k + 1]) for k in range(4)])
    ph = (1 + sp.I * S(t)) / (1 - sp.I * S(t))          # e^{iD} with tan(D/2) = t
    cos2 = 1 / (1 + S(t) ** 2)                          # cos^2(D/2)
    N = (Jm + ph * Jm) * (Jm + ph * Jm).H
    assert (N - 4 * cos2 * Jm * Jm.H).applyfunc(sp.simplify) == sp.zeros(2), "two paths"


def main() -> None:
    selftest()
    for label, test in [("H1 Lemma 4.1: F^2, F F, eps F F for all rational E, B", h1),
                        ("H2 Lemma 4.2: Alt(F F) = c eps, every g-contraction vanishes, eps-contraction -8 E.B", h2),
                        ("H3 Theorem 5.1: det(Mu Md) = prod masses > 0, basis independent (exact unitary V, Q)", h3),
                        ("H4 Lemma 5.3: Jarlskog identity and its sign reversal (exact unitary V)", h4),
                        ("H5 Lemma 5.3: coinciding masses give det[Mu, Md] = 0", h5),
                        ("H6 Remark 5.4: right rotation shifts det by det K, keeps Md Md^dag", h6),
                        ("H7 Appendix C: two-path identity N(J + e^{iD}J) = 4 cos^2(D/2) N(J)", h7)]:
        run(label, test)
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
