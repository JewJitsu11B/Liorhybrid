"""CrossHair (PEP 316) contracts for the check-script helpers of "Field Theoretic Self-Attention" (Matrix edition 5,
Category edition 3).

Each `c_*` function feeds bounded symbolic integers to helpers of the check scripts (imported through helpers.py,
never copied) and returns their output converted to exact Python values (Fraction, Gaussian rationals as pairs of
Fractions); the `post:` lines state the paper's claim the helpers compute, written with the independent
specifications `spec_*` below (plain-Python exact arithmetic on literal Pauli matrices; no sympy, no shared code with
the helpers). `pre:` lines bound the inputs so the analysis terminates. The helpers call sympy, python-flint and
pint, which CrossHair cannot run on symbolic values, so each contract first maps its symbolic arguments to concrete
ones with `conc` (one branch per value: CrossHair explores the bounded domain path by path). "No counterexample
within the bound" is numerical-level support only.
Run: python3 run_crosshair.py (this directory). main() evaluates every pre and post line of every contract on
concrete inputs that meet its preconditions (so no precondition is vacuous), with pinned input counts and digests.
"""
from __future__ import annotations

import hashlib
import inspect
import random
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import permutations, product

from typing import TypeVar

import pint
import sympy as sp
from crosshair.tracers import NoTracing, is_tracing
from flint import acb

import helpers as h

GQ = tuple[Fraction, Fraction]           # Gaussian rational a + i b
M2 = tuple[GQ, GQ, GQ, GQ]               # 2x2 matrix, row-major
R4 = tuple[Fraction, ...]                # 4x4 real matrix, row-major (16 entries)
Args = tuple[object, ...]
Fn = Callable[..., object]
T = TypeVar("T")

# ----------------------------------------------------------------------------- independent specifications


def g(a: Fraction | int, b: Fraction | int = 0) -> GQ:
    return (Fraction(a), Fraction(b))


def gadd(x: GQ, y: GQ) -> GQ:
    return (x[0] + y[0], x[1] + y[1])


def gsub(x: GQ, y: GQ) -> GQ:
    return (x[0] - y[0], x[1] - y[1])


def gmul(x: GQ, y: GQ) -> GQ:
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def gconj(x: GQ) -> GQ:
    return (x[0], -x[1])


def mk(a: GQ, b: GQ, c: GQ, d: GQ) -> M2:
    return (a, b, c, d)


def mmul(A: M2, B: M2) -> M2:
    return mk(gadd(gmul(A[0], B[0]), gmul(A[1], B[2])), gadd(gmul(A[0], B[1]), gmul(A[1], B[3])),
              gadd(gmul(A[2], B[0]), gmul(A[3], B[2])), gadd(gmul(A[2], B[1]), gmul(A[3], B[3])))


def madd(A: M2, B: M2) -> M2:
    return mk(gadd(A[0], B[0]), gadd(A[1], B[1]), gadd(A[2], B[2]), gadd(A[3], B[3]))


def mscal(c: GQ, A: M2) -> M2:
    return mk(gmul(c, A[0]), gmul(c, A[1]), gmul(c, A[2]), gmul(c, A[3]))


def mdag(A: M2) -> M2:
    return mk(gconj(A[0]), gconj(A[2]), gconj(A[1]), gconj(A[3]))


def madj(A: M2) -> M2:
    """Adjugate [[d, -b], [-c, a]] (Clifford conjugation)."""
    return mk(A[3], gsub(g(0), A[1]), gsub(g(0), A[2]), A[0])


def mdet(A: M2) -> GQ:
    return gsub(gmul(A[0], A[3]), gmul(A[1], A[2]))


def mtr(A: M2) -> GQ:
    return gadd(A[0], A[3])


def mone() -> M2:
    return mk(g(1), g(0), g(0), g(1))


def mzero() -> M2:
    return mk(g(0), g(0), g(0), g(0))


def spec_pauli(a: int) -> M2:
    """sigma_0 = 1, sigma_1 = sigma_x, sigma_2 = sigma_y, sigma_3 = sigma_z, written out."""
    table: dict[int, M2] = {
        0: mk(g(1), g(0), g(0), g(1)),
        1: mk(g(0), g(1), g(1), g(0)),
        2: mk(g(0), g(0, -1), g(0, 1), g(0)),
        3: mk(g(1), g(0), g(0), g(-1)),
    }
    return table[a]


def spec_eps(j: int, k: int, m: int) -> int:
    """Levi-Civita symbol on {0, 1, 2}."""
    return (j - k) * (k - m) * (m - j) // 2


def spec_levi(j: int, k: int) -> M2:
    """sigma_j sigma_k = delta_jk 1 + i sum_l eps_jkl sigma_l (j, k in {0, 1, 2} for x, y, z)."""
    out = mscal(g(1 if j == k else 0), mone())
    for m in range(3):
        out = madd(out, mscal(g(0, spec_eps(j, k, m)), spec_pauli(m + 1)))
    return out


def spec_herm(t: int, x: int, y: int, z: int) -> M2:
    """X = t 1 + x.sigma = [[t + z, x - i y], [x + i y, t - z]]."""
    return mk(g(t + z), g(x, -y), g(x, y), g(t - z))


def spec_gm(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> M2:
    """The matrix with entries a_k + i b_k, row-major."""
    return mk(g(a0, b0), g(a1, b1), g(a2, b2), g(a3, b3))


def spec_eta(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> int:
    """Minkowski form of signature (1, 3)."""
    return t * u - x * v - y * w - z * s


def spec_hcoords(X: M2) -> R4:
    """(t, x, y, z) of a Hermitian X (the entries must be those of a Hermitian matrix)."""
    assert X[0][1] == 0 and X[3][1] == 0 and X[1] == gconj(X[2])
    return ((X[0][0] + X[3][0]) / 2, X[2][0], X[2][1], (X[0][0] - X[3][0]) / 2)


def spec_lorentz(G: M2) -> R4:
    """Lambda(G): column nu holds the coordinates of G sigma_nu G^+ (the action X -> G X G^+)."""
    cols = [spec_hcoords(mmul(mmul(G, spec_pauli(n)), mdag(G))) for n in range(4)]
    return tuple(cols[c][r] for r in range(4) for c in range(4))


def spec_det4(L: R4) -> Fraction:
    """Leibniz formula."""
    tot = Fraction(0)
    for p in permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
        term = Fraction(-1 if inv % 2 else 1)
        for r in range(4):
            term *= L[4 * r + p[r]]
        tot += term
    return tot


def spec_so13_plus(L: R4) -> bool:
    """L^T eta L = eta, det L = 1 and L_00 >= 1: L lies in SO+(1,3)."""
    eta = (1, -1, -1, -1)
    gram = all(sum(eta[k] * L[4 * k + i] * L[4 * k + j] for k in range(4)) == (eta[i] if i == j else 0)
               for i in range(4) for j in range(4))
    return gram and spec_det4(L) == 1 and L[0] >= 1


def spec_su2(p: int, q: int, r: int, s: int, n: int) -> M2:
    """[[a, -conj b], [b, conj a]], a = (p + i q)/n, b = (r + i s)/n."""
    a, b = (Fraction(p, n), Fraction(q, n)), (Fraction(r, n), Fraction(s, n))
    return mk(a, gsub(g(0), gconj(b)), b, gconj(a))


def spec_blade(mask: int) -> M2:
    """sigma_{j1} ... sigma_{jk} for the bits j1 < ... < jk of mask (x = bit 0, y = bit 1, z = bit 2)."""
    out = mone()
    for j in range(3):
        if (mask >> j) & 1:
            out = mmul(out, spec_pauli(j + 1))
    return out


def spec_grade(mask: int) -> int:
    return bin(mask).count("1")


def spec_psd_minors(X: M2) -> bool:
    """A Hermitian 2x2 matrix is PSD iff its principal minors are >= 0 (diagonal entries and determinant)."""
    return X[0][0] >= 0 and X[3][0] >= 0 and mdet(X)[0] >= 0


def spec_killing_gl2(A: M2, B: M2) -> GQ:
    """Killing form of gl(2, C) as printed (Matrix p. 12): 4 tr(A' B'), A' = A - (1/2)(tr A) 1."""
    a = madd(A, mscal(gmul(g(Fraction(-1, 2)), mtr(A)), mone()))
    b = madd(B, mscal(gmul(g(Fraction(-1, 2)), mtr(B)), mone()))
    return mtr(mscal(g(4), mmul(a, b)))


def spec_comm(A: M2, B: M2) -> M2:
    return madd(mmul(A, B), mscal(g(-1), mmul(B, A)))


def spec_unit(m: int) -> M2:
    """E_11, E_12, E_21, E_22 for m = 0..3."""
    return mk(*(g(1 if k == m else 0) for k in range(4)))


def spec_slice6(r1: int, r2: int, r3: int, b1: int, b2: int, b3: int) -> M2:
    """sum r_j e_j + sum b_j sigma_j with e_j = -i sigma_j (rotations r, boosts b)."""
    out = mzero()
    for j, (rj, bj) in enumerate(((r1, b1), (r2, b2), (r3, b3))):
        out = madd(out, mscal(g(bj, -rj), spec_pauli(j + 1)))
    return out


def spec_kron(A: M2, B: M2) -> tuple[GQ, ...]:
    """Kronecker product (4x4, row-major): (A x B)[2i + k][2j + l] = A[i][j] B[k][l]."""
    return tuple(gmul(A[2 * i + j], B[2 * k + m]) for i in range(2) for k in range(2) for j in range(2) for m in range(2))


# Pint: units (SI 2019: the electronvolt is exactly 1.602176634e-19 J), their base dimensions and SI factors
UNITS: tuple[str, ...] = ("m", "km", "cm", "s", "ms", "minute", "eV", "J")
SPEC_DIM: dict[str, tuple[int, int, int]] = {  # exponents of (mass, length, time)
    "m": (0, 1, 0), "km": (0, 1, 0), "cm": (0, 1, 0), "s": (0, 0, 1), "ms": (0, 0, 1), "minute": (0, 0, 1),
    "eV": (1, 2, -2), "J": (1, 2, -2)}
SPEC_SI: dict[str, Fraction] = {
    "m": Fraction(1), "km": Fraction(1000), "cm": Fraction(1, 100), "s": Fraction(1), "ms": Fraction(1, 1000),
    "minute": Fraction(60), "eV": Fraction(1602176634, 10 ** 28), "J": Fraction(1)}


def spec_dimstr(u1: str, u2: str) -> str:
    """Dimension of a quantity in u1 times one in u2, as a pint dimension string."""
    e = [a + b for a, b in zip(SPEC_DIM[u1], SPEC_DIM[u2])]
    return " * ".join(f"[{n}] ** {k}" for n, k in zip(("mass", "length", "time"), e) if k != 0)


# check_axioms.py: a pool of declaration names and axioms, and the Lean output and source lines built from them
NAMES: tuple[str, ...] = ("CalChecks.A.alpha_one", "CalChecks.B.beta_two", "CalChecks.Category.gamma_three",
                          "CalChecks.delta")
AXIOMS: tuple[str, ...] = ("propext", "Classical.choice", "Quot.sound", "sorryAx", "Lean.ofReduceBool")
SPEC_ALLOWED_MASK = 0b00111     # propext, Classical.choice, Quot.sound
EXTRA = "CalChecks.Category.instPartialOrderEvent"
PRINT_POOL: tuple[str, ...] = NAMES + (EXTRA, "CalChecks.Other.alpha_one")
SOURCE_LINES: tuple[str, ...] = (
    "#print axioms CalChecks.A.alpha_one", "#print axioms CalChecks.B.beta_two  ", "-- #print axioms CalChecks.delta",
    "#print axioms CalChecks.delta extra", "  #print axioms CalChecks.A.alpha_one", "#check CalChecks.B.beta_two",
    "", "#print axioms CalChecks.Category.gamma_three\t")


def spec_printed(lines: Sequence[str]) -> list[str]:
    """Names of the `#print axioms NAME` commands that start a line and have nothing after NAME but blanks."""
    out: list[str] = []
    head = "#print axioms "
    for ln in lines:
        if ln.startswith(head) and ln[len(head):][:1] not in ("", " ", "\t"):
            rest = ln[len(head):].rstrip()
            if rest and not any(c.isspace() for c in rest):
                out.append(rest)
    return out


def report_line(name: int, mask: int, wrap: int) -> str:
    """One `#print axioms` report as Lean prints it (long axiom lists wrap onto new lines)."""
    axs = [AXIOMS[i] for i in range(5) if (mask >> i) & 1]
    if not axs:
        return f"'{NAMES[name]}' does not depend on any axioms"
    return f"'{NAMES[name]}' depends on axioms: [" + (",\n " if wrap else ", ").join(axs) + "]"


def spec_reports(reps: Sequence[tuple[int, int, int]]) -> dict[str, list[frozenset[str]]]:
    out: dict[str, list[frozenset[str]]] = {}
    for name, mask, _ in reps:
        out.setdefault(NAMES[name], []).append(frozenset(AXIOMS[i] for i in range(5) if (mask >> i) & 1))
    return out


def spec_audit(em: int, reps: Sequence[tuple[int, int, int]], rc: int, err: int, allowed: int = SPEC_ALLOWED_MASK) -> bool:
    """rc 0, no error line, every expected name reported once with axioms in `allowed` (default {propext,
    Classical.choice, Quot.sound}), and no report of an unexpected name (computed from the structured data, not
    from the text)."""
    exp = [i for i in range(4) if (em >> i) & 1]
    once = all(sum(1 for n, _, _ in reps if n == i) == 1 for i in exp)
    clean = all(m & ~allowed == 0 for n, m, _ in reps if n in exp)
    return rc == 0 and err == 0 and once and clean and all(n in exp for n, _, _ in reps)


def spec_coverage(cm: int, printed: Sequence[int]) -> bool:
    """Every cited short name is the last component of exactly one printed name; every printed name is cited or the
    extra instance; no printed name twice."""
    short = [NAMES[i].split(".")[-1] for i in range(4) if (cm >> i) & 1]
    names = [PRINT_POOL[p] for p in printed]
    tails = [n.split(".")[-1] for n in names]
    return (all(tails.count(s) == 1 for s in short) and all(t in short or n == EXTRA for n, t in zip(names, tails))
            and len(set(names)) == len(names))


# ----------------------------------------------------------------------------- exact conversion of helper output


def conc(v: int, lo: int, hi: int) -> int:
    """The concrete integer equal to v (lo <= v <= hi): one branch per value, so CrossHair explores the domain."""
    for c in range(lo, hi + 1):
        if v == c:
            return c
    raise ValueError(f"argument outside [{lo}, {hi}]")


def fr(e: sp.Basic) -> Fraction:
    if isinstance(e, sp.Rational):
        return Fraction(int(e.p), int(e.q))
    raise TypeError(f"not an exact rational: {e}")


def gq(e: sp.Basic) -> GQ:
    """An exact Gaussian rational from a sympy number (raises unless both parts are rational)."""
    z = sp.expand(e)
    return (fr(sp.re(z)), fr(sp.im(z)))


def ent(M: sp.Matrix, i: int, j: int) -> sp.Basic:
    e = M[i, j]
    if not isinstance(e, sp.Basic):
        raise TypeError("matrix entry is not a sympy object")
    return e


def m2(M: sp.Matrix) -> M2:
    if M.shape != (2, 2):
        raise TypeError("not 2x2")
    return mk(gq(ent(M, 0, 0)), gq(ent(M, 0, 1)), gq(ent(M, 1, 0)), gq(ent(M, 1, 1)))


def r4(M: sp.Matrix) -> R4:
    if M.shape != (4, 4):
        raise TypeError("not 4x4")
    return tuple(fr(ent(M, r, c)) for r in range(4) for c in range(4))


def plain(f: Callable[..., T], *args: int) -> T:
    """f(*args) with CrossHair's tracer switched off (when it is on). The arguments are concrete ints by then (see
    conc), so the helpers run as ordinary Python: sympy, python-flint and pint are not traced (tracing them on
    concrete values gains nothing and trips over gmpy2 constructors)."""
    if is_tracing():
        with NoTracing():
            return f(*args)
    return f(*args)


def gm(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int, lo: int, hi: int) -> sp.Matrix:
    """The sympy matrix with entries a_k + i b_k (each concretized in [lo, hi])."""
    vals = [conc(v, lo, hi) for v in (a0, b0, a1, b1, a2, b2, a3, b3)]
    return sp.Matrix(2, 2, [sp.Integer(vals[2 * k]) + sp.I * vals[2 * k + 1] for k in range(4)])


def hm(t: int, x: int, y: int, z: int, lo: int, hi: int) -> sp.Matrix:
    return h.herm(conc(t, lo, hi), conc(x, lo, hi), conc(y, lo, hi), conc(z, lo, hi))


def slice6(r1: int, r2: int, r3: int, b1: int, b2: int, b3: int) -> sp.Matrix:
    """sum r_j e_j + sum b_j sigma_j, built from the check scripts' own e_j (fts_common.EU) and sigma_j."""
    out = sp.zeros(2, 2)
    for j, (rj, bj) in enumerate(((r1, b1), (r2, b2), (r3, b3))):
        out = out + h.EU[j + 1] * conc(rj, -1, 1) + h.SIG[j] * conc(bj, -1, 1)
    return out


# ----------------------------------------------------------------------------- contracts: fts_common (Matrix pp. 1-12)


def _herm_coords(t: int, x: int, y: int, z: int) -> tuple[M2, R4, R4, R4]:
    """Body of c_herm_coords, run on concrete arguments with tracing off."""
    X = hm(t, x, y, z, -3, 3)
    return m2(X), tuple(fr(e) for e in h.coords(X)), tuple(fr(e) for e in h.hcoords(X)), tuple(fr(e) for e in h.herm_coords_of(X))


def c_herm_coords(t: int, x: int, y: int, z: int) -> tuple[M2, R4, R4, R4]:
    """Herm(2) = {t 1 + x.sigma} (Matrix p. 1, dictionary grades 0+1): fts_common.herm writes X = t 1 + x.sigma, and
    fts_common.coords, check_matrix_sec2.hcoords and check_matrix_sec1.herm_coords_of all read (t, x, y, z) back.

    pre: -3 <= t <= 3 and -3 <= x <= 3 and -3 <= y <= 3 and -3 <= z <= 3
    post: __return__[0] == spec_herm(t, x, y, z) and __return__[1] == __return__[2] == __return__[3] == (t, x, y, z)
    """
    return plain(_herm_coords, conc(t, -3, 3), conc(x, -3, 3), conc(y, -3, 3), conc(z, -3, 3))


def _adj_det(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> tuple[M2, GQ, bool]:
    """Body of c_adj_det, run on concrete arguments with tracing off."""
    M = gm(a0, b0, a1, b1, a2, b2, a3, b3, -2, 2)
    A = h.adj(M)
    d = h.det(M)
    return m2(A), gq(d), h.meq(M * A, h.ONE * d)


def c_adj_det(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> tuple[M2, GQ, bool]:
    """Dictionary (Matrix p. 2): Clifford conjugation is the adjugate and the norm is det, q adj q = det q 1, on all
    of M2(C) (fts_common.adj, det, meq; Gaussian-integer entries).

    pre: all(-2 <= v <= 2 for v in (a0, b0, a1, b1, a2, b2, a3, b3))
    post: __return__[0] == madj(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3)) and __return__[1] == mdet(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3)) and mmul(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3), __return__[0]) == mscal(__return__[1], mone()) and __return__[2]
    """
    return plain(_adj_det, conc(a0, -2, 2), conc(b0, -2, 2), conc(a1, -2, 2), conc(b1, -2, 2), conc(a2, -2, 2), conc(b2, -2, 2), conc(a3, -2, 2), conc(b3, -2, 2))


def _mink(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Body of c_mink, run on concrete arguments with tracing off."""
    X, Y = hm(t, x, y, z, -2, 2), hm(u, v, w, s, -2, 2)
    return fr(h.mink(X, Y)), fr(h.mink(Y, X)), fr(h.mink(X, X)), fr(h.det(X))


def c_mink(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Lorentz signature (Matrix p. 9): <X, Y> = (1/2) tr(X adj Y) is the symmetric Minkowski form of signature
    (1, 3) and <X, X> = det X = t^2 - |x|^2 (fts_common.mink, det).

    pre: all(-2 <= a <= 2 for a in (t, x, y, z, u, v, w, s))
    post: __return__[0] == __return__[1] == spec_eta(t, x, y, z, u, v, w, s) and __return__[2] == __return__[3] == spec_eta(t, x, y, z, t, x, y, z)
    """
    return plain(_mink, conc(t, -2, 2), conc(x, -2, 2), conc(y, -2, 2), conc(z, -2, 2), conc(u, -2, 2), conc(v, -2, 2), conc(w, -2, 2), conc(s, -2, 2))


def _pauli(j: int, k: int) -> M2:
    """Body of c_pauli, run on concrete arguments with tracing off."""
    jj, kk = conc(j, 0, 2), conc(k, 0, 2)
    return m2(h.SIG[jj] * h.SIG[kk])


def c_pauli(j: int, k: int) -> M2:
    """Dictionary (Matrix p. 1): the Pauli matrices of fts_common satisfy sigma_j sigma_k = delta_jk 1 + i eps_jkl sigma_l
    (hence the Clifford relations of Cl(3,0)).

    pre: 0 <= j <= 2 and 0 <= k <= 2
    post: __return__ == mmul(spec_pauli(j + 1), spec_pauli(k + 1)) == spec_levi(j, k)
    """
    return plain(_pauli, conc(j, 0, 2), conc(k, 0, 2))


def _channel_units(a: int, b: int) -> tuple[Fraction, M2]:
    """Body of c_channel_units, run on concrete arguments with tracing off."""
    aa, bb = conc(a, 0, 3), conc(b, 0, 3)
    val = gq(h.tr(h.EU[aa] * h.dag(h.EU[bb])))
    return val[0] / 2, m2(h.EU[aa])


def c_channel_units(a: int, b: int) -> tuple[Fraction, M2]:
    """Carrier (Matrix p. 6): e_0 = 1, e_j = -i sigma_j, orthonormal for (1/2) Re tr(J K^+), e_j^2 = -1
    (fts_common.EU, tr, dag).

    pre: 0 <= a <= 3 and 0 <= b <= 3
    post: __return__[0] == (1 if a == b else 0) and __return__[1] == mscal(g(1) if a == 0 else g(0, -1), spec_pauli(a)) and (a == 0 or mmul(__return__[1], __return__[1]) == mscal(g(-1), mone()))
    """
    return plain(_channel_units, conc(a, 0, 3), conc(b, 0, 3))


def _kron(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[tuple[GQ, ...], GQ, GQ]:
    """Body of c_kron, run on concrete arguments with tracing off."""
    K = h.kron(hm(t, x, y, z, -1, 1), hm(u, v, w, s, -1, 1))
    return tuple(gq(ent(K, r, c)) for r in range(4) for c in range(4)), gq(h.tr(K)), gq(h.det(K))


def c_kron(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[tuple[GQ, ...], GQ, GQ]:
    """Entanglement (Matrix p. 12): fts_common.kron is the Kronecker product, tr(X x Y) = tr X tr Y and
    det(X x Y) = (det X)^2 (det Y)^2 for 2x2 factors (fts_common.kron, tr, det).

    pre: all(-1 <= a <= 1 for a in (t, x, y, z, u, v, w, s))
    post: __return__[0] == spec_kron(spec_herm(t, x, y, z), spec_herm(u, v, w, s)) and __return__[1] == gmul(mtr(spec_herm(t, x, y, z)), mtr(spec_herm(u, v, w, s))) and __return__[2] == gmul(gmul(mdet(spec_herm(t, x, y, z)), mdet(spec_herm(t, x, y, z))), gmul(mdet(spec_herm(u, v, w, s)), mdet(spec_herm(u, v, w, s))))
    """
    return plain(_kron, conc(t, -1, 1), conc(x, -1, 1), conc(y, -1, 1), conc(z, -1, 1), conc(u, -1, 1), conc(v, -1, 1), conc(w, -1, 1), conc(s, -1, 1))


def _su2_rotation(p: int, q: int, r: int, s: int, n: int) -> tuple[M2, M2, R4]:
    """Body of c_su2_rotation, run on concrete arguments with tracing off."""
    pp, qq, rr, ss, nn = conc(p, -3, 3), conc(q, -3, 3), conc(r, -3, 3), conc(s, -3, 3), conc(n, 1, 3)
    U = h.su2_exact(pp, qq, rr, ss, nn)
    return m2(U), m2(h.unitary_from(pp, qq, rr, ss, nn)), r4(h.lorentz_matrix(U))


def c_su2_rotation(p: int, q: int, r: int, s: int, n: int) -> tuple[M2, M2, R4]:
    """Born / Lorentz (Matrix pp. 8-10; Category p. 7): su2_exact (Matrix checks) and unitary_from (Category checks)
    build the same unitary of determinant 1, and fts_common.lorentz_matrix sends it to a rotation: Lambda(U) is
    G sigma_nu G^+ read in coordinates, lies in SO+(1,3) and fixes the time axis (SU(2) -> SO(3)).

    pre: 1 <= n <= 3
    pre: -n <= p <= n and -n <= q <= n and -n <= r <= n and -n <= s <= n
    pre: p * p + q * q + r * r + s * s == n * n
    post: __return__[0] == __return__[1] == spec_su2(p, q, r, s, n) and mmul(__return__[0], mdag(__return__[0])) == mone() and mdet(__return__[0]) == g(1)
    post: __return__[2] == spec_lorentz(__return__[0]) and spec_so13_plus(__return__[2]) and __return__[2][0:4] == (1, 0, 0, 0) and __return__[2][0::4] == (1, 0, 0, 0)
    """
    return plain(_su2_rotation, conc(p, -3, 3), conc(q, -3, 3), conc(r, -3, 3), conc(s, -3, 3), conc(n, 1, 3))


def _sl2_lorentz(a: int, b: int, c: int, d: int, k: int) -> R4:
    """Body of c_sl2_lorentz, run on concrete arguments with tracing off."""
    G = sp.Matrix([[conc(a, -3, 3), conc(b, -3, 3)], [conc(c, -3, 3), conc(d, -3, 3)]])
    kk = conc(k, 0, 3)
    D = sp.Matrix([[sp.I ** kk, 0], [0, sp.I ** (-kk)]])
    return r4(h.lorentz_matrix(G * D))


def c_sl2_lorentz(a: int, b: int, c: int, d: int, k: int) -> R4:
    """Lorentz (Matrix p. 9): for G in SL(2, C), Lambda(G) (fts_common.lorentz_matrix) lies in SO+(1,3) and is the
    action X -> G X G^+ in coordinates; G = [[a, b], [c, d]] diag(i^k, i^-k) with ad - bc = 1 (boosts and rotations).

    pre: all(-3 <= v <= 3 for v in (a, b, c, d))
    pre: a * d - b * c == 1
    pre: 0 <= k <= 3
    post: __return__ == spec_lorentz(mmul(spec_gm(a, 0, b, 0, c, 0, d, 0), mk(g(*((1, 0), (0, 1), (-1, 0), (0, -1))[k]), g(0), g(0), g(*((1, 0), (0, -1), (-1, 0), (0, 1))[k])))) and spec_so13_plus(__return__)
    """
    return plain(_sl2_lorentz, conc(a, -3, 3), conc(b, -3, 3), conc(c, -3, 3), conc(d, -3, 3), conc(k, 0, 3))


# ----------------------------------------------------------------------------- contracts: check_matrix_sec1 (dictionary)


def _blade(mask: int) -> tuple[M2, M2, M2]:
    """Body of c_blade, run on concrete arguments with tracing off."""
    mm = conc(mask, 0, 7)
    B = h.blade(h.SIG, tuple(j for j in range(3) if (mm >> j) & 1))
    return m2(B), m2(h.dag(B)), m2(h.adj(B))


def c_blade(mask: int) -> tuple[M2, M2, M2]:
    """Dictionary (Matrix p. 1): the blade sigma_{j1}...sigma_{jk} (check_matrix_sec1.blade); reversion is the
    conjugate transpose (sign (-1)^{k(k-1)/2}) and Clifford conjugation the adjugate (sign (-1)^{k(k+1)/2});
    the pseudoscalar sigma_x sigma_y sigma_z is i 1.

    pre: 0 <= mask <= 7
    post: __return__[0] == spec_blade(mask) and __return__[1] == mscal(g((-1) ** (spec_grade(mask) * (spec_grade(mask) - 1) // 2)), __return__[0]) == mdag(__return__[0]) and __return__[2] == mscal(g((-1) ** (spec_grade(mask) * (spec_grade(mask) + 1) // 2)), __return__[0]) == madj(__return__[0]) and (mask != 7 or __return__[0] == mscal(g(0, 1), mone()))
    """
    return plain(_blade, conc(mask, 0, 7))


def _real_coords(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> R4:
    """Body of c_real_coords, run on concrete arguments with tracing off."""
    return tuple(fr(e) for e in h.real_coords(gm(a0, b0, a1, b1, a2, b2, a3, b3, -3, 3)))


def c_real_coords(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> R4:
    """Dictionary (Matrix p. 1): real dimension of M2(C) is 8; check_matrix_sec1.real_coords lists (Re, Im) of the
    four entries, row-major.

    pre: all(-3 <= v <= 3 for v in (a0, b0, a1, b1, a2, b2, a3, b3))
    post: __return__ == (a0, b0, a1, b1, a2, b2, a3, b3)
    """
    return plain(_real_coords, conc(a0, -3, 3), conc(b0, -3, 3), conc(a1, -3, 3), conc(b1, -3, 3), conc(a2, -3, 3), conc(b2, -3, 3), conc(a3, -3, 3), conc(b3, -3, 3))


# ----------------------------------------------------------------------------- contracts: check_matrix_sec2 (Born)


def _born_cone(t: int, x: int, y: int, z: int) -> bool:
    """Body of c_born_cone, run on concrete arguments with tracing off."""
    return h.is_psd2(hm(t, x, y, z, -3, 3))


def c_born_cone(t: int, x: int, y: int, z: int) -> bool:
    """Born (Matrix p. 8; Category p. 8): the PSD Hermitian matrices are the cone t >= |x| (check_matrix_sec2.is_psd2,
    tr >= 0 and det >= 0, on X = t 1 + x.sigma); for t > 0 that is the closed Bloch ball |v| <= 1, v = x / t.

    pre: -3 <= t <= 3 and -3 <= x <= 3 and -3 <= y <= 3 and -3 <= z <= 3
    post: __return__ == spec_psd_minors(spec_herm(t, x, y, z))
    post: __return__ == (t >= 0 and t * t >= x * x + y * y + z * z) and (t <= 0 or __return__ == (Fraction(x, t) ** 2 + Fraction(y, t) ** 2 + Fraction(z, t) ** 2 <= 1))
    """
    return plain(_born_cone, conc(t, -3, 3), conc(x, -3, 3), conc(y, -3, 3), conc(z, -3, 3))


# ----------------------------------------------------------------------------- contracts: check_matrix_sec3 (Killing, wedge)


def _killing_c(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int,
                c0: int, c1: int, c2: int, c3: int) -> GQ:
    """Body of c_killing_c, run on concrete arguments with tracing off."""
    return gq(h.kappa_c(gm(a0, b0, a1, b1, a2, b2, a3, b3, -1, 1), gm(c0, 0, c1, 0, c2, 0, c3, 0, -2, 2)))


def c_killing_c(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int,
                c0: int, c1: int, c2: int, c3: int) -> GQ:
    """Killing form (Matrix p. 12): check_matrix_sec3.kappa_c = tr(ad_A ad_B) on gl(2, C) is the printed
    4 tr(A' B'), A' = A - (1/2)(tr A) 1, so kappa(A, B) = 4 tr(AB) on sl(2, C) and the centre is in its kernel (A Gaussian, B real).

    pre: all(-1 <= v <= 1 for v in (a0, b0, a1, b1, a2, b2, a3, b3))
    pre: all(-2 <= v <= 2 for v in (c0, c1, c2, c3))
    post: __return__ == spec_killing_gl2(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3), spec_gm(c0, 0, c1, 0, c2, 0, c3, 0)) and (mtr(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3)) != g(0) or __return__ == mtr(mscal(g(4), mmul(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3), spec_gm(c0, 0, c1, 0, c2, 0, c3, 0)))))
    """
    return plain(_killing_c, conc(a0, -1, 1), conc(b0, -1, 1), conc(a1, -1, 1), conc(b1, -1, 1), conc(a2, -1, 1), conc(b2, -1, 1), conc(a3, -1, 1), conc(b3, -1, 1), conc(c0, -2, 2), conc(c1, -2, 2),
                 conc(c2, -2, 2), conc(c3, -2, 2))


def _killing_r(r1: int, r2: int, r3: int, b1: int, b2: int, b3: int, k: int) -> tuple[Fraction, Fraction]:
    """Body of c_killing_r, run on concrete arguments with tracing off."""
    A = slice6(r1, r2, r3, b1, b2, b3)
    E = slice6(*(1 if i == k else 0 for i in range(6)))
    return fr(h.kappa_r(A, E)), fr(h.kappa_r(A, A))


def c_killing_r(r1: int, r2: int, r3: int, b1: int, b2: int, b3: int, k: int) -> tuple[Fraction, Fraction]:
    """Killing form of the real Lie algebra sl(2, C)_R (Matrix p. 12): check_matrix_sec3.kappa_r (6x6 trace) is
    8 Re tr(AB) on A = r.e + b.sigma and the basis element B_k (e_1, e_2, e_3, sigma_x, sigma_y, sigma_z), which fixes
    the bilinear form: kappa_R(A, e_j) = -16 r_j, kappa_R(A, sigma_j) = 16 b_j, and kappa_R(A, A) = 16 (|b|^2 - |r|^2):
    signature (3, 3), rotations negative, boosts positive.

    pre: all(-1 <= v <= 1 for v in (r1, r2, r3, b1, b2, b3)) and 0 <= k <= 5
    post: __return__[0] == 8 * mtr(mmul(spec_slice6(r1, r2, r3, b1, b2, b3), spec_slice6(*(1 if i == k else 0 for i in range(6)))))[0] == (-16, -16, -16, 16, 16, 16)[k] * (r1, r2, r3, b1, b2, b3)[k] and __return__[1] == 8 * mtr(mmul(spec_slice6(r1, r2, r3, b1, b2, b3), spec_slice6(r1, r2, r3, b1, b2, b3)))[0] == 16 * (b1 * b1 + b2 * b2 + b3 * b3 - r1 * r1 - r2 * r2 - r3 * r3)
    """
    return plain(_killing_r, conc(r1, -1, 1), conc(r2, -1, 1), conc(r3, -1, 1), conc(b1, -1, 1), conc(b2, -1, 1),
                 conc(b3, -1, 1), conc(k, 0, 5))


def _ad_matrix(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> tuple[GQ, ...]:
    """Body of c_ad_matrix, run on concrete arguments with tracing off."""
    M = h.ad_matrix(gm(a0, b0, a1, b1, a2, b2, a3, b3, -1, 1))
    if M.shape != (4, 4):
        raise TypeError("ad_matrix is not 4x4")
    return tuple(gq(ent(M, r, c)) for r in range(4) for c in range(4))


def c_ad_matrix(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int) -> tuple[GQ, ...]:
    """Killing form (Matrix p. 12): check_matrix_sec3.ad_matrix is the matrix of ad_A = [A, .] on gl(2, C) in the
    basis E_11, E_12, E_21, E_22 (column m holds [A, E_m]); in particular ad vanishes on the centre.

    pre: all(-1 <= v <= 1 for v in (a0, b0, a1, b1, a2, b2, a3, b3))
    post: __return__ == tuple(spec_comm(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3), spec_unit(col))[row] for row in range(4) for col in range(4))
    """
    return plain(_ad_matrix, conc(a0, -1, 1), conc(b0, -1, 1), conc(a1, -1, 1), conc(b1, -1, 1), conc(a2, -1, 1), conc(b2, -1, 1), conc(a3, -1, 1), conc(b3, -1, 1))


def _wedge(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[M2, M2, Fraction]:
    """Body of c_wedge, run on concrete arguments with tracing off."""
    U, V = hm(t, x, y, z, -2, 2), hm(u, v, w, s, -2, 2)
    return m2(h.wedge(U, V)), m2(h.wedge(V, U)), fr(h.gram_det(U, V))


def c_wedge(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[M2, M2, Fraction]:
    """Wedge and Gram (Matrix p. 13): A = (U adj V - V adj U)/4 (check_matrix_sec3.wedge) is traceless and
    antisymmetric, and -det h = -(<U,U><V,V> - <U,V>^2) (check_matrix_sec3.gram_det) = (1/4) kappa_R(A, A) with the
    real Killing form kappa_R = 8 Re tr(AB).

    pre: all(-2 <= a <= 2 for a in (t, x, y, z, u, v, w, s))
    post: mtr(__return__[0]) == g(0) and __return__[1] == mscal(g(-1), __return__[0]) and __return__[2] == spec_eta(t, x, y, z, t, x, y, z) * spec_eta(u, v, w, s, u, v, w, s) - spec_eta(t, x, y, z, u, v, w, s) ** 2 and -__return__[2] == Fraction(1, 4) * 8 * mtr(mmul(__return__[0], __return__[0]))[0]
    """
    return plain(_wedge, conc(t, -2, 2), conc(x, -2, 2), conc(y, -2, 2), conc(z, -2, 2), conc(u, -2, 2), conc(v, -2, 2), conc(w, -2, 2), conc(s, -2, 2))


def _threeway(t: int, x: int, y: int, z: int) -> tuple[Fraction, Fraction, GQ]:
    """Body of c_threeway, run on concrete arguments with tracing off."""
    X = hm(t, x, y, z, -3, 3)
    iX = X * sp.I
    return fr(h.det(X)), fr(h.tr(X)), gq(h.kappa_c(iX, iX))


def c_threeway(t: int, x: int, y: int, z: int) -> tuple[Fraction, Fraction, GQ]:
    """Three-way identity (Matrix p. 13): det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX) and
    |x|^2 = -(1/8) kappa(iX, iX) (fts_common.det, tr; check_matrix_sec3.kappa_c).

    pre: all(-3 <= a <= 3 for a in (t, x, y, z))
    post: __return__[2][1] == 0 and __return__[0] == __return__[1] ** 2 / 4 + __return__[2][0] / 8 == t * t - x * x - y * y - z * z and -__return__[2][0] / 8 == x * x + y * y + z * z
    """
    return plain(_threeway, conc(t, -3, 3), conc(x, -3, 3), conc(y, -3, 3), conc(z, -3, 3))


# ----------------------------------------------------------------------------- contracts: falsify/arb, falsify/pint


def _arb_rational(n: int, d: int, n2: int, d2: int) -> tuple[bool, bool, bool, bool]:
    """Body of c_arb_rational, run on concrete arguments with tracing off."""
    x, y = Fraction(conc(n, -20, 20), conc(d, 1, 9)), Fraction(conc(n2, -20, 20), conc(d2, 1, 9))
    b = h.arb_q(x)
    return h.contains_exact(b, x), h.contains_exact(b, y), h.pos(b), h.neg(b)


def c_arb_rational(n: int, d: int, n2: int, d2: int) -> tuple[bool, bool, bool, bool]:
    """Certified enclosures (fts_arb.q, contains_exact, pos, neg at 200 bits): the ball of n/d contains n/d and no
    other rational of denominator <= 9 in range, and its certified sign is the sign of n/d.

    pre: -20 <= n <= 20 and 1 <= d <= 9 and -20 <= n2 <= 20 and 1 <= d2 <= 9
    post: __return__[0] and __return__[1] == (Fraction(n, d) == Fraction(n2, d2)) and __return__[2] == (n > 0) and __return__[3] == (n < 0)
    """
    return plain(_arb_rational, conc(n, -20, 20), conc(d, 1, 9), conc(n2, -20, 20), conc(d2, 1, 9))


def _arb_complex(n: int, d: int, k: int, m: int) -> tuple[bool, bool, bool]:
    """Body of c_arb_complex, run on concrete arguments with tracing off."""
    x, y = Fraction(conc(n, -12, 12), conc(d, 1, 4)), Fraction(conc(k, -6, 6), conc(d, 1, 4))
    z = acb(h.arb_q(x), h.arb_q(y))
    return (h.acb_contains(z, x, y), h.acb_contains(z, x, y + Fraction(1, 10)),
            h.is_integer_ball(acb(h.arb_q(x)), conc(m, -3, 3)))


def c_arb_complex(n: int, d: int, k: int, m: int) -> tuple[bool, bool, bool]:
    """Certified enclosures (fts_arb.acb_contains, is_integer_ball): the complex ball of x + i y contains x + i y but
    not x + i (y + 1/10); the integer test (winding numbers) accepts the ball of x at m iff x = m.

    pre: -12 <= n <= 12 and 1 <= d <= 4 and -6 <= k <= 6 and -3 <= m <= 3
    post: __return__[0] and not __return__[1] and __return__[2] == (Fraction(n, d) == m)
    """
    return plain(_arb_complex, conc(n, -12, 12), conc(d, 1, 4), conc(k, -6, 6), conc(m, -3, 3))


def _pint_units(n1: int, d1: int, u1: int, n2: int, d2: int, u2: int) -> tuple[Fraction | None, bool]:
    """Body of c_pint_units, run on concrete arguments with tracing off."""
    a, b = UNITS[conc(u1, 0, 7)], UNITS[conc(u2, 0, 7)]
    x = h.pint_q(Fraction(conc(n1, 1, 9), conc(d1, 1, 4)), a)
    y = h.pint_q(Fraction(conc(n2, 1, 9), conc(d2, 1, 4)), b)
    try:
        ratio: Fraction | None = h.frac(x / y)
    except pint.DimensionalityError:
        ratio = None
    return ratio, h.has_dim(x * y, spec_dimstr(a, b))


def c_pint_units(n1: int, d1: int, u1: int, n2: int, d2: int, u2: int) -> tuple[Fraction | None, bool]:
    """Dimensional analysis (fts_pint.q, frac, has_dim; exact Fraction magnitudes): a ratio of two quantities is
    dimensionless iff their units have the same dimension, and its exact value is the ratio of the SI magnitudes;
    a product has the sum of the dimension exponents.

    pre: 1 <= n1 <= 9 and 1 <= d1 <= 4 and 1 <= n2 <= 9 and 1 <= d2 <= 4
    pre: 0 <= u1 < 8 and 0 <= u2 < 8
    post: (__return__[0] is None) == (SPEC_DIM[UNITS[u1]] != SPEC_DIM[UNITS[u2]]) and __return__[1]
    post: __return__[0] is None or __return__[0] == Fraction(n1, d1) * SPEC_SI[UNITS[u1]] / (Fraction(n2, d2) * SPEC_SI[UNITS[u2]])
    """
    return plain(_pint_units, conc(n1, 1, 9), conc(d1, 1, 4), conc(u1, 0, 7), conc(n2, 1, 9), conc(d2, 1, 4), conc(u2, 0, 7))


def _pint_alpha(n: int, d: int) -> tuple[Fraction, bool]:
    """Body of c_pint_alpha, run on concrete arguments with tracing off."""
    J = h.pint_q(Fraction(conc(n, -9, 9), conc(d, 1, 4)), "ampl")
    out = h.alpha_J(J)
    return h.frac(out / h.pint_q(1, "ampl")), h.has_dim(out, "[amplitude]")


def c_pint_alpha(n: int, d: int) -> tuple[Fraction, bool]:
    """CAL at alpha = 2 (Matrix p. 5, U5 of fts_pint): fts_pint.alpha_J doubles the amplitude and keeps its dimension.

    pre: -9 <= n <= 9 and 1 <= d <= 4
    post: __return__ == (2 * Fraction(n, d), True)
    """
    return plain(_pint_alpha, conc(n, -9, 9), conc(d, 1, 4))


# ----------------------------------------------------------------------------- contracts: lean/check_axioms.py


def _printed_names(l0: int, l1: int, l2: int, l3: int) -> list[str]:
    """Body of c_printed_names, run on concrete arguments with tracing off."""
    return h.printed_names("\n".join(SOURCE_LINES[conc(v, 0, 7)] for v in (l0, l1, l2, l3)) + "\n")


def c_printed_names(l0: int, l1: int, l2: int, l3: int) -> list[str]:
    """check_axioms.printed_names reads exactly the `#print axioms NAME` commands of Axioms.lean (one per line,
    from column 0, nothing after the name).

    pre: all(0 <= v <= 7 for v in (l0, l1, l2, l3))
    post: __return__ == spec_printed([SOURCE_LINES[i] for i in (l0, l1, l2, l3)])
    """
    return plain(_printed_names, conc(l0, 0, 7), conc(l1, 0, 7), conc(l2, 0, 7), conc(l3, 0, 7))


def _audit(em: int, nrep: int, n0: int, m0: int, w0: int, n1: int, m1: int, w1: int, n2: int, m2_: int, w2: int,
            rc: int, err: int) -> tuple[tuple[bool, list[str]], dict[str, list[frozenset[str]]]]:
    """Body of c_audit, run on concrete arguments with tracing off."""
    ee, kk, rr, er = conc(em, 0, 15), conc(nrep, 0, 3), conc(rc, 0, 1), conc(err, 0, 1)
    reps = [(conc(n0, 0, 3), conc(m0, 0, 31), conc(w0, 0, 1)), (conc(n1, 0, 3), conc(m1, 0, 31), conc(w1, 0, 1)),
            (conc(n2, 0, 3), conc(m2_, 0, 31), conc(w2, 0, 1))][:kk]
    text = "\n".join(report_line(*r) for r in reps) + ("\nAxioms.lean:3:0: error: unknown constant\n" if er else "\n")
    return h.audit([NAMES[i] for i in range(4) if (ee >> i) & 1], rr, text), h.parse_reports(text)


def c_audit(em: int, nrep: int, n0: int, m0: int, w0: int, n1: int, m1: int, w1: int, n2: int, m2_: int, w2: int,
            rc: int, err: int) -> tuple[tuple[bool, list[str]], dict[str, list[frozenset[str]]]]:
    """Type-check protocol (#print axioms of every cited theorem within {propext, Classical.choice, Quot.sound}):
    check_axioms.parse_reports reads Lean's reports (wrapped or not), and check_axioms.audit accepts iff Lean exited
    0 without error and every expected name is reported exactly once, cleanly, with no unexpected report.

    pre: 0 <= em <= 15 and 0 <= nrep <= 3 and 0 <= rc <= 1 and 0 <= err <= 1
    pre: all(0 <= v <= 3 for v in (n0, n1, n2)) and all(0 <= v <= 31 for v in (m0, m1, m2_)) and all(0 <= v <= 1 for v in (w0, w1, w2))
    post: __return__[0][0] == spec_audit(em, [(n0, m0, w0), (n1, m1, w1), (n2, m2_, w2)][:nrep], rc, err) and __return__[0][0] == (__return__[0][1] == [])
    post: __return__[1] == spec_reports([(n0, m0, w0), (n1, m1, w1), (n2, m2_, w2)][:nrep])
    """
    return plain(_audit, conc(em, 0, 15), conc(nrep, 0, 3), conc(n0, 0, 3), conc(m0, 0, 31), conc(w0, 0, 1), conc(n1, 0, 3), conc(m1, 0, 31), conc(w1, 0, 1), conc(n2, 0, 3), conc(m2_, 0, 31), conc(w2, 0, 1), conc(rc, 0, 1), conc(err, 0, 1))


def _coverage(cm: int, np_: int, p0: int, p1: int, p2: int, p3: int) -> tuple[bool, list[str]]:
    """Body of c_coverage, run on concrete arguments with tracing off."""
    cc, kk = conc(cm, 0, 15), conc(np_, 0, 4)
    printed = [PRINT_POOL[conc(v, 0, 5)] for v in (p0, p1, p2, p3)][:kk]
    return h.coverage({NAMES[i].split(".")[-1] for i in range(4) if (cc >> i) & 1}, printed)


def c_coverage(cm: int, np_: int, p0: int, p1: int, p2: int, p3: int) -> tuple[bool, list[str]]:
    """check_axioms.coverage: every cited short name has exactly one #print line, every #print line is cited or the
    PartialOrder instance, and no line is duplicated.

    pre: 0 <= cm <= 15 and 0 <= np_ <= 4
    pre: all(0 <= v <= 5 for v in (p0, p1, p2, p3))
    post: __return__[0] == spec_coverage(cm, [p0, p1, p2, p3][:np_]) and __return__[0] == (__return__[1] == [])
    """
    return plain(_coverage, conc(cm, 0, 15), conc(np_, 0, 4), conc(p0, 0, 5), conc(p1, 0, 5), conc(p2, 0, 5), conc(p3, 0, 5))


CONTRACTS: list[str] = [name for name in list(globals()) if name.startswith("c_")]


# ----------------------------------------------------------------------------- concrete evaluation of the contracts


def conditions(fn: Fn, kind: str) -> list[str]:
    """The `pre:` or `post:` expressions of fn's docstring, in order."""
    return [ln.strip()[len(kind) + 1:].strip() for ln in (fn.__doc__ or "").splitlines()
            if ln.strip().startswith(kind + ":")]


def canon(v: object) -> str:
    """Order-independent text of a return value or argument (sets and dict keys sorted), for the pinned digests."""
    if isinstance(v, (set, frozenset)):
        return "{" + ",".join(sorted(canon(e) for e in v)) + "}"
    if isinstance(v, dict):
        return "{" + ",".join(sorted(canon(k) + ":" + canon(e) for k, e in v.items())) + "}"
    if isinstance(v, list):
        return "[" + ",".join(canon(e) for e in v) + "]"
    if isinstance(v, tuple):
        return "(" + ",".join(canon(e) for e in v) + ")"
    return repr(v)


def evaluate(fn: Fn, args: Args) -> tuple[list[bool], list[bool], object]:
    """Call fn(*args) and evaluate every pre and post line of its docstring there, as CrossHair's PEP 316 reading does."""
    names = list(inspect.signature(fn).parameters)
    env: dict[str, object] = dict(globals())
    env.update(zip(names, args))
    pre = [eval(c, env) is True for c in conditions(fn, "pre")]  # noqa: S307 - the expressions are this file's own docstrings
    ret = fn(*args)
    env["__return__"] = ret
    post = [eval(c, env) is True for c in conditions(fn, "post")]  # noqa: S307
    return pre, post, ret


def run_cases(fn: Fn, cases: Sequence[Args]) -> tuple[int, int, int, int, str]:
    """(inputs, pre and post lines evaluated, inputs violating a pre line, inputs violating a post line, digest of all
    inputs and returns)."""
    lines = bad_pre = bad_post = 0
    dig = hashlib.sha256()
    for args in cases:
        pre, post, ret = evaluate(fn, args)
        lines += len(pre) + len(post)
        bad_pre += not all(pre)
        bad_post += not all(post)
        dig.update((canon(args) + "->" + canon(ret) + "\n").encode())
    return len(cases), lines, bad_pre, bad_post, dig.hexdigest()[:16]


def selftest_identity(k: int) -> int:
    """Test object for the evaluator (not a contract): the post line is false for every k != 0.

    pre: k >= 0
    post: __return__ == 0
    """
    return k


def ints(rng: random.Random, n: int, lo: int, hi: int) -> tuple[int, ...]:
    return tuple(rng.randint(lo, hi) for _ in range(n))


def domains(rng: random.Random) -> dict[str, Sequence[Args]]:
    """Concrete inputs inside each contract's preconditions: exhaustive where small, else drawn from rng."""
    quads = [(p, q, r, s, n) for n in (1, 2, 3) for p, q, r, s in product(range(-n, n + 1), repeat=4)
             if p * p + q * q + r * r + s * s == n * n]
    sl2 = [(a, b, c, d, k) for a, b, c, d in product(range(-3, 4), repeat=4) if a * d - b * c == 1 for k in range(4)]
    herm3 = [(t, x, y, z) for t, x, y, z in product(range(-3, 4), repeat=4)]
    return {
        "c_herm_coords": [herm3[i] for i in range(0, len(herm3), 7)] + [(1, 2, -3, 0)],
        "c_adj_det": [ints(rng, 8, -2, 2) for _ in range(80)] + [(1, 0, 0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 0, 0, 0)],
        "c_mink": [ints(rng, 8, -2, 2) for _ in range(80)],
        "c_pauli": [(j, k) for j in range(3) for k in range(3)],
        "c_channel_units": [(a, b) for a in range(4) for b in range(4)],
        "c_kron": [ints(rng, 8, -1, 1) for _ in range(30)],
        "c_su2_rotation": quads[::3],
        "c_sl2_lorentz": sl2[::5],
        "c_blade": [(m,) for m in range(8)],
        "c_real_coords": [ints(rng, 8, -3, 3) for _ in range(40)],
        "c_born_cone": herm3,
        "c_killing_c": [ints(rng, 8, -1, 1) + ints(rng, 4, -2, 2) for _ in range(40)],
        "c_killing_r": [ints(rng, 6, -1, 1) + (k,) for k in range(6) for _ in range(4)],
        "c_ad_matrix": [ints(rng, 8, -1, 1) for _ in range(30)] + [(1, 0, 0, 0, 0, 0, 1, 0)],
        "c_wedge": [ints(rng, 8, -2, 2) for _ in range(40)],
        "c_threeway": herm3[::9],
        "c_arb_rational": [(rng.randint(-20, 20), rng.randint(1, 9), rng.randint(-20, 20), rng.randint(1, 9))
                           for _ in range(150)] + [(2, 4, 1, 2), (-6, 9, -2, 3), (0, 5, 0, 1), (3, 1, 3, 1)],
        "c_arb_complex": [(rng.randint(-12, 12), rng.randint(1, 4), rng.randint(-6, 6), rng.randint(-3, 3))
                          for _ in range(100)] + [(4, 2, 1, 2), (-9, 3, 0, -3), (0, 1, 0, 0)],
        "c_pint_units": [(rng.randint(1, 9), rng.randint(1, 4), u1, rng.randint(1, 9), rng.randint(1, 4), u2)
                         for u1 in range(8) for u2 in range(8)],
        "c_pint_alpha": [(n, d) for n in range(-9, 10) for d in range(1, 5)],
        "c_printed_names": [ints(rng, 4, 0, 7) for _ in range(60)] + [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 7, 0)],
        "c_audit": [(rng.randint(0, 15), rng.randint(0, 3), *ints(rng, 1, 0, 3), *ints(rng, 1, 0, 31), *ints(rng, 1, 0, 1),
                     *ints(rng, 1, 0, 3), *ints(rng, 1, 0, 31), *ints(rng, 1, 0, 1), *ints(rng, 1, 0, 3),
                     *ints(rng, 1, 0, 31), *ints(rng, 1, 0, 1), rng.randint(0, 1), rng.randint(0, 1)) for _ in range(200)]
        + [(0b0011, 2, 0, 0b111, 1, 1, 0, 0, 0, 0, 0, 0, 0), (0b0011, 2, 0, 0b1001, 0, 1, 0, 0, 0, 0, 0, 0, 0),
           (0b0001, 2, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0), (0b0001, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0)],
        "c_coverage": [(rng.randint(0, 15), rng.randint(0, 4), *ints(rng, 4, 0, 5)) for _ in range(200)]
        + [(0b0011, 3, 0, 1, 4, 0), (0b0001, 2, 0, 5, 0, 0), (0b0001, 2, 0, 0, 0, 0)],
    }


# (number of inputs, digest of inputs and returns), recorded from the passing run; the post lines are checked anyway.
PINNED: dict[str, tuple[int, str]] = {
    "c_herm_coords": (344, "843e4cea58a9bc3c"),
    "c_adj_det": (82, "d59fcc97ea5ef8c9"),
    "c_mink": (80, "31ebea6298f3e5e1"),
    "c_pauli": (9, "f2b5efafcda94412"),
    "c_channel_units": (16, "d19b27d5a2eb1686"),
    "c_kron": (30, "7a768739c3a1d284"),
    "c_su2_rotation": (46, "684589d5b863441b"),
    "c_sl2_lorentz": (93, "045543fe66445891"),
    "c_blade": (8, "8a0615e7ec670a22"),
    "c_real_coords": (40, "c84009722454ba9c"),
    "c_born_cone": (2401, "89f0c6af34795f4f"),
    "c_killing_c": (40, "e6c95772f30eb576"),
    "c_killing_r": (24, "8c198d6e57db4921"),
    "c_ad_matrix": (31, "fffa4e563f4e03fc"),
    "c_wedge": (40, "6b6f223d26a11e87"),
    "c_threeway": (267, "cb30bd6ebd226793"),
    "c_arb_rational": (154, "c3319c9227e810eb"),
    "c_arb_complex": (103, "7b17832b4842d9c1"),
    "c_pint_units": (64, "437e0f79bddb2768"),
    "c_pint_alpha": (76, "b1c2e85a12e995de"),
    "c_printed_names": (63, "7061e3900bfa4704"),
    "c_audit": (204, "d6b88ee4744b2c08"),
    "c_coverage": (203, "341e38f7b2b3549e"),
}


# predicates whose both outcomes the concrete inputs must reach (so the post lines are not tested on one side only)
COVER: dict[str, Callable[[object], bool]] = {
    "c_born_cone": lambda r: r is True,
    "c_arb_rational": lambda r: isinstance(r, tuple) and r[1] is True,
    "c_arb_complex": lambda r: isinstance(r, tuple) and r[2] is True,
    "c_pint_units": lambda r: isinstance(r, tuple) and r[0] is None,
    "c_printed_names": lambda r: isinstance(r, list) and len(r) == 4,
    "c_audit": lambda r: isinstance(r, tuple) and isinstance(r[0], tuple) and r[0][0] is True,
    "c_coverage": lambda r: isinstance(r, tuple) and r[0] is True,
}

# ----------------------------------------------------------------------------- concrete smoke run


def _rejected(thunk: Callable[[], object]) -> bool:
    """thunk() raises helpers.HelperTypeError."""
    try:
        thunk()
    except h.HelperTypeError:
        return True
    return False


def main() -> None:
    """Spec values by hand, loader checks, then every pre and post line of every contract on concrete inputs."""
    ok = bad = 0

    def chk(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok += cond
        bad += not cond
        if not cond:
            print("FAIL", name)

    chk("loading the helpers printed nothing", h.IMPORT_STDOUT == "")
    # --- loader and type guards (helpers.py)
    chk("type guard rejects a helper of another signature (det as adj)", not h.is_mat1(h.det, "M"))
    chk("type guard rejects a parameter-name mismatch (mink with A, B)", not h.is_scal2(h.mink, "A", "B"))
    chk("type guard rejects a non-callable", not h.is_printed(h.ALLOWED))
    chk("data guard rejects a list of 2x2 matrices of the wrong length", _rejected(lambda: h._mats([h.ONE] * 3, 4, "probe")))
    chk("data guard rejects a list holding a 3x3 matrix", _rejected(lambda: h._mats([h.ONE] * 3 + [sp.eye(3)], 4, "probe")))
    chk("loaded helpers keep their source modules", (h.kappa_r.__module__, h.alpha_J.__module__, h.audit.__module__)
        == ("check_matrix_sec3", "fts_pint", "check_axioms"))
    chk("check_axioms constants as used by the specs",
        h.ALLOWED == {AXIOMS[i] for i in range(5) if (SPEC_ALLOWED_MASK >> i) & 1} and h.EXTRA_PRINTS == {EXTRA})
    chk("the check scripts' Pauli matrices are the literal ones", [m2(s) for s in h.SIG4] == [spec_pauli(a) for a in range(4)])
    chk("the check scripts' eta is diag(1, -1, -1, -1)", r4(h.ETA) == (1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1))
    # --- independent specifications, by hand
    chk("gmul i * i = -1", gmul(g(0, 1), g(0, 1)) == g(-1))
    chk("mmul of units", mmul(spec_unit(1), spec_unit(2)) == spec_unit(0))
    chk("madj of [[1,2],[3,4]]", madj(spec_gm(1, 0, 2, 0, 3, 0, 4, 0)) == spec_gm(4, 0, -2, 0, -3, 0, 1, 0))
    chk("mdet of [[1,2],[3,4]]", mdet(spec_gm(1, 0, 2, 0, 3, 0, 4, 0)) == g(-2))
    chk("mdag conjugates and transposes", mdag(spec_gm(0, 1, 2, 3, 0, 0, 0, 0)) == spec_gm(0, -1, 0, 0, 2, -3, 0, 0))
    chk("spec_eps is the Levi-Civita symbol", [spec_eps(*p) for p in ((0, 1, 2), (1, 0, 2), (0, 0, 1), (2, 0, 1))] == [1, -1, 0, 1])
    chk("spec_levi: sigma_x sigma_y = i sigma_z", spec_levi(0, 1) == mscal(g(0, 1), spec_pauli(3)))
    chk("spec_herm(1, 2, 3, 4)", spec_herm(1, 2, 3, 4) == spec_gm(5, 0, 2, -3, 2, 3, -3, 0))
    chk("spec_hcoords inverts spec_herm", spec_hcoords(spec_herm(1, -2, 3, 0)) == (1, -2, 3, 0))
    chk("spec_lorentz(1) is the identity", spec_lorentz(mone()) == tuple(Fraction(int(r == c)) for r in range(4) for c in range(4)))
    boost = spec_gm(2, 0, 1, 0, 1, 0, 1, 0)
    chk("spec_lorentz of a real SL(2) element is an orthochronous boost-type matrix", spec_so13_plus(spec_lorentz(boost)))
    chk("spec_so13_plus rejects the parity diag(1, -1, 1, 1)",
        not spec_so13_plus(tuple(Fraction(v) for v in (1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))))
    chk("spec_so13_plus rejects time reversal -1",
        not spec_so13_plus(tuple(Fraction(-int(r == c)) for r in range(4) for c in range(4))))
    chk("spec_det4 of diag(1, 2, 3, 4)", spec_det4(tuple(Fraction((r + 1) * int(r == c)) for r in range(4) for c in range(4))) == 24)
    chk("spec_su2(1, 2, 2, 4, 5) is unitary of det 1",
        mmul(spec_su2(1, 2, 2, 4, 5), mdag(spec_su2(1, 2, 2, 4, 5))) == mone() and mdet(spec_su2(1, 2, 2, 4, 5)) == g(1))
    chk("spec_blade(7) = i 1", spec_blade(7) == mscal(g(0, 1), mone()))
    chk("spec_psd_minors: the null ray (1, 1, 0, 0)", spec_psd_minors(spec_herm(1, 1, 0, 0)))
    chk("spec_psd_minors rejects (1, 2, 0, 0) and (-1, 0, 0, 0)",
        not spec_psd_minors(spec_herm(1, 2, 0, 0)) and not spec_psd_minors(spec_herm(-1, 0, 0, 0)))
    chk("spec_killing_gl2(1, 1) = 0 (the centre is in the kernel)", spec_killing_gl2(mone(), mone()) == g(0))
    chk("spec_killing_gl2(E_11, E_11) = 4 tr(E_11) - 2 (tr E_11)^2 = 2", spec_killing_gl2(spec_unit(0), spec_unit(0)) == g(2))
    chk("spec_killing_gl2(sigma_z, sigma_z) = 8", spec_killing_gl2(spec_pauli(3), spec_pauli(3)) == g(8))
    chk("spec_slice6 e_1 = -i sigma_x", spec_slice6(1, 0, 0, 0, 0, 0) == mscal(g(0, -1), spec_pauli(1)))
    chk("spec_kron(1, sigma_x) is block diagonal",
        spec_kron(mone(), spec_pauli(1)) == tuple(g(v) for v in (0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0)))
    chk("spec_dimstr(m, s) and (eV, J)", (spec_dimstr("m", "s"), spec_dimstr("eV", "J"))
        == ("[length] ** 1 * [time] ** 1", "[mass] ** 2 * [length] ** 4 * [time] ** -4"))
    chk("SPEC_SI[eV] = 1.602176634e-19", SPEC_SI["eV"] == Fraction("1.602176634e-19"))
    chk("spec_printed on the source pool", spec_printed(SOURCE_LINES) ==
        ["CalChecks.A.alpha_one", "CalChecks.B.beta_two", "CalChecks.Category.gamma_three"])
    chk("report_line wraps", report_line(0, 0b111, 1) == "'CalChecks.A.alpha_one' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]")
    chk("report_line without axioms", report_line(3, 0, 0) == "'CalChecks.delta' does not depend on any axioms")
    chk("spec_audit accepts a clean run", spec_audit(0b11, [(0, 7, 0), (1, 0, 1)], 0, 0))
    chk("spec_audit rejects sorryAx", not spec_audit(0b1, [(0, 0b1001, 0)], 0, 0))
    chk("spec_audit rejects a duplicate, a missing and an unexpected report",
        not spec_audit(0b1, [(0, 1, 0), (0, 1, 0)], 0, 0) and not spec_audit(0b11, [(0, 1, 0)], 0, 0)
        and not spec_audit(0b1, [(0, 1, 0), (2, 1, 0)], 0, 0))
    chk("spec_audit rejects rc 1 and an error line", not spec_audit(0, [], 1, 0) and not spec_audit(0, [], 0, 1))
    chk("spec_coverage accepts cited + extra", spec_coverage(0b11, [0, 1, 4]))
    chk("spec_coverage rejects a duplicate short name and an uncited line",
        not spec_coverage(0b1, [0, 5]) and not spec_coverage(0b1, [0, 1]) and not spec_coverage(0b1, [0, 0]))
    # --- every contract, concretely
    table: dict[str, Fn] = {n: f for n, f in globals().items() if n.startswith("c_") and callable(f)}
    chk("every contract has concrete inputs", sorted(table) == sorted(CONTRACTS))
    chk("23 contracts", len(CONTRACTS) == 23)
    doms = domains(random.Random(20261214))
    chk("domains cover exactly the contracts", sorted(doms) == sorted(CONTRACTS))
    chk("evaluator counts lines and violations", run_cases(selftest_identity, [(0,), (2,), (-1,), (5,)])[:4] == (4, 8, 1, 3))
    try:
        conc(4, 0, 3)
        conc_raises = False
    except ValueError:
        conc_raises = True
    chk("conc is the identity on its range and raises outside it", [conc(v, -2, 2) for v in range(-2, 3)] == list(range(-2, 3)) and conc_raises)
    for name in CONTRACTS:
        fn = table[name]
        n, lines, bad_pre, bad_post, dig = run_cases(fn, doms[name])
        n_lines = len([ln for ln in (fn.__doc__ or "").splitlines() if ln.strip().startswith(("pre:", "post:"))])
        chk(f"{name}: every pre and post line evaluated on every input", lines == n * n_lines > 0)
        chk(f"{name}: every input meets the pre lines", bad_pre == 0)
        chk(f"{name}: every post line holds", bad_post == 0)
        chk(f"{name}: {n} inputs, digest {dig} as pinned", PINNED.get(name) == (n, dig))
        outs = {COVER[name](evaluate(fn, args)[2]) for args in doms[name]} if name in COVER else set()
        chk(f"{name}: the inputs reach both outcomes of the tested predicate" if name in COVER else f"{name}: no outcome split",
            outs == {False, True} if name in COVER else True)
    print(f"PASS {ok} / FAIL {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
