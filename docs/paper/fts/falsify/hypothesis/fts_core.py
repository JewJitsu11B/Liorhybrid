"""Exact Gaussian-rational 2 x 2 (and 4 x 4) matrix arithmetic and Hypothesis strategies for the FTS paper checks.

Papers: docs/paper/fts/pdf/FieldTheoretic_SelfAttention_Born_Lorentz_Killing_{Matrix_5,Category_3}.pdf.
All arithmetic is exact: a complex number is a pair of Fractions (Gaussian rationals Q(i)); matrices are tuples of rows.
Group elements are generated so that they lie exactly in the stated group:
  SL(2, C): products of elementary unipotents and diagonal elements diag(z, 1/z) with Gaussian-rational entries
            (SL(2, Z[i]) -- a lattice, Zariski dense by Borel density -- is contained in the generated family);
  U(2), SU(2): Cayley transforms U = (1 - A)(1 + A)^(-1) of anti-Hermitian (traceless for SU(2)) Gaussian-rational A,
            times a Gaussian-rational phase (p + qi)/(p - qi) for U(2);
  observers u in H3: u = G G^dagger with G in SL(2, C);  boosts: Hermitian positive elements G G^dagger of SL(2, C);
  unit vectors of R^3: inverse stereographic images of rational points (exact rationals on S^2).
No numpy arrays are used anywhere in this suite, so jaxtyping does not apply.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

# ----------------------------------------------------------------------------- registry and settings

COVERAGE: Counter[str] = Counter()


def cover(key: str) -> None:
    """Record that a non-vacuous case of a property was exercised (reported by run_all.py)."""
    COVERAGE[key] += 1


@dataclass(frozen=True)
class Prop:
    name: str
    location: str
    max_examples: int
    run: Callable[[], None]


TestFn = Callable[..., None]


def cfg(max_examples: int) -> Callable[[TestFn], TestFn]:
    """Deterministic settings: derandomize=True, no example database, no deadline, fixed max_examples.

    The return type is written as the decorator type that a `settings` object is: beartype rejects the class
    `hypothesis.settings` itself as a hint (its repr() is inconsistent under PEP 604)."""
    return settings(max_examples=max_examples, derandomize=True, database=None, deadline=None, print_blob=False,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large,
                                           HealthCheck.filter_too_much])


# ----------------------------------------------------------------------------- Gaussian rationals

@dataclass(frozen=True)
class C:
    """Gaussian rational re + i im."""
    re: Fraction
    im: Fraction

    def __add__(self, o: C) -> C:
        return C(self.re + o.re, self.im + o.im)

    def __sub__(self, o: C) -> C:
        return C(self.re - o.re, self.im - o.im)

    def __mul__(self, o: C) -> C:
        return C(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def __neg__(self) -> C:
        return C(-self.re, -self.im)

    def conj(self) -> C:
        return C(self.re, -self.im)

    def norm2(self) -> Fraction:
        return self.re * self.re + self.im * self.im

    def inv(self) -> C:
        n = self.norm2()
        assert n != 0, "inverse of 0"
        return C(self.re / n, -self.im / n)

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def is_real(self) -> bool:
        return self.im == 0


def c(re: int | Fraction, im: int | Fraction = 0) -> C:
    return C(Fraction(re), Fraction(im))


ZERO: C = c(0)
ONE: C = c(1)
I: C = c(0, 1)

Mat = tuple[tuple[C, ...], ...]


def dim(a: Mat) -> int:
    return len(a)


def mat(rows: list[list[C]]) -> Mat:
    return tuple(tuple(r) for r in rows)


def eye(n: int) -> Mat:
    return tuple(tuple(ONE if i == j else ZERO for j in range(n)) for i in range(n))


def zeros(n: int) -> Mat:
    return tuple(tuple(ZERO for _ in range(n)) for _ in range(n))


def madd(a: Mat, b: Mat) -> Mat:
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def msub(a: Mat, b: Mat) -> Mat:
    return tuple(tuple(x - y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def smul(s: C, a: Mat) -> Mat:
    return tuple(tuple(s * x for x in r) for r in a)


def mmul(a: Mat, b: Mat) -> Mat:
    n, m, k = len(a), len(b[0]), len(b)
    out: list[list[C]] = []
    for i in range(n):
        row: list[C] = []
        for j in range(m):
            s = ZERO
            for t in range(k):
                s = s + a[i][t] * b[t][j]
            row.append(s)
        out.append(row)
    return mat(out)


def mprod(*ms: Mat) -> Mat:
    out = ms[0]
    for m in ms[1:]:
        out = mmul(out, m)
    return out


def dag(a: Mat) -> Mat:
    n = len(a)
    return tuple(tuple(a[j][i].conj() for j in range(n)) for i in range(n))


def transpose(a: Mat) -> Mat:
    n = len(a)
    return tuple(tuple(a[j][i] for j in range(n)) for i in range(n))


def conjm(a: Mat) -> Mat:
    return tuple(tuple(x.conj() for x in r) for r in a)


def tr(a: Mat) -> C:
    s = ZERO
    for i in range(len(a)):
        s = s + a[i][i]
    return s


def det2(a: Mat) -> C:
    assert len(a) == 2
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def det(a: Mat) -> C:
    """Determinant by fraction-exact Laplace expansion (n <= 4 in this suite)."""
    n = len(a)
    if n == 1:
        return a[0][0]
    if n == 2:
        return det2(a)
    s = ZERO
    for j in range(n):
        minor = tuple(tuple(a[i][k] for k in range(n) if k != j) for i in range(1, n))
        term = a[0][j] * det(minor)
        s = s + term if j % 2 == 0 else s - term
    return s


def adj2(a: Mat) -> Mat:
    """Adjugate of a 2 x 2 matrix: [[d, -b], [-c, a]]."""
    return mat([[a[1][1], -a[0][1]], [-a[1][0], a[0][0]]])


def inv2(a: Mat) -> Mat:
    d = det2(a)
    return smul(d.inv(), adj2(a))


def kron(a: Mat, b: Mat) -> Mat:
    n, m = len(a), len(b)
    return tuple(tuple(a[i // m][j // m] * b[i % m][j % m] for j in range(n * m)) for i in range(n * m))


def is_herm(a: Mat) -> bool:
    return a == dag(a)


def is_unitary(a: Mat) -> bool:
    return mmul(a, dag(a)) == eye(len(a))


def is_zero(a: Mat) -> bool:
    return all(x.is_zero() for r in a for x in r)


def rank2(a: Mat) -> int:
    if is_zero(a):
        return 0
    return 1 if det2(a).is_zero() else 2


def realpart(z: C) -> Fraction:
    return z.re


# Pauli matrices, channel units e_a (e_0 = 1, e_j = -i sigma_j), spinor form epsilon
SX: Mat = mat([[ZERO, ONE], [ONE, ZERO]])
SY: Mat = mat([[ZERO, -I], [I, ZERO]])
SZ: Mat = mat([[ONE, ZERO], [ZERO, -ONE]])
SIG: tuple[Mat, Mat, Mat] = (SX, SY, SZ)
E1: Mat = eye(2)
EUNITS: tuple[Mat, Mat, Mat, Mat] = (eye(2), smul(-I, SX), smul(-I, SY), smul(-I, SZ))
EPS: Mat = mat([[ZERO, ONE], [-ONE, ZERO]])


def herm(t: Fraction, x: Fraction, y: Fraction, z: Fraction) -> Mat:
    """X = t 1 + x sigma_x + y sigma_y + z sigma_z."""
    return mat([[C(t + z, Fraction(0)), C(x, -y)], [C(x, y), C(t - z, Fraction(0))]])


def coords(a: Mat) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """(t, x, y, z) of a Hermitian matrix."""
    assert is_herm(a)
    t = (a[0][0].re + a[1][1].re) / 2
    z = (a[0][0].re - a[1][1].re) / 2
    return (t, a[1][0].re, a[1][0].im, z)


def carrier(zs: tuple[C, C, C, C]) -> Mat:
    """J = sum_a Z_a e_a."""
    out = zeros(2)
    for za, ea in zip(zs, EUNITS):
        out = madd(out, smul(za, ea))
    return out


def channels(j: Mat) -> tuple[C, C, C, C]:
    """Z_a = (1/2) tr(e_a^dagger J) (the e_a are orthonormal for (1/2) tr(J K^dagger))."""
    half = c(Fraction(1, 2))
    z = [half * tr(mmul(dag(ea), j)) for ea in EUNITS]
    return (z[0], z[1], z[2], z[3])


def closure(j: Mat) -> Mat:
    return mmul(j, dag(j))


def mink(x: Mat, y: Mat) -> Fraction:
    """<X, Y> = (1/2) tr(X adj Y) (real for Hermitian X, Y)."""
    v = tr(mmul(x, adj2(y)))
    assert v.is_real(), "Minkowski pairing of Hermitian matrices must be real"
    return v.re / 2


def killing_c(a: Mat, b: Mat) -> C:
    """Complex Killing form of gl(2): kappa(A, B) = 4 tr(A'B'), A' = A - (1/2)(tr A) 1."""
    half = c(Fraction(1, 2))
    ap = msub(a, smul(half * tr(a), eye(2)))
    bp = msub(b, smul(half * tr(b), eye(2)))
    return c(4) * tr(mmul(ap, bp))


# basis of M2(C) as a complex vector space, used to compute ad_A as a 4 x 4 complex matrix
EIJ: tuple[Mat, Mat, Mat, Mat] = (mat([[ONE, ZERO], [ZERO, ZERO]]), mat([[ZERO, ONE], [ZERO, ZERO]]),
                                  mat([[ZERO, ZERO], [ONE, ZERO]]), mat([[ZERO, ZERO], [ZERO, ONE]]))


def ad(a: Mat) -> Mat:
    """Matrix of ad_A = [A, -] on M2(C) in the basis E11, E12, E21, E22 (complex-linear, 4 x 4)."""
    cols: list[list[C]] = []
    for e in EIJ:
        br = msub(mmul(a, e), mmul(e, a))
        cols.append([br[0][0], br[0][1], br[1][0], br[1][1]])
    return tuple(tuple(cols[j][i] for j in range(4)) for i in range(4))


def killing_ad(a: Mat, b: Mat) -> C:
    """tr(ad_A ad_B), computed from the 4 x 4 matrices (independent of killing_c)."""
    return tr(mmul(ad(a), ad(b)))


def ptrace_right(rho: Mat) -> Mat:
    """Partial trace over the second (column) factor of a 4 x 4 matrix on C^2 (x) C^2."""
    out: list[list[C]] = [[ZERO, ZERO], [ZERO, ZERO]]
    for i in range(2):
        for j in range(2):
            s = ZERO
            for k in range(2):
                s = s + rho[2 * i + k][2 * j + k]
            out[i][j] = s
    return mat(out)


def bent(j: Mat) -> tuple[C, C, C, C]:
    """|J>> = (J (x) 1)|cup>, |cup> = sum_k |k>|k>: components J_{ik} at index 2 i + k."""
    return (j[0][0], j[0][1], j[1][0], j[1][1])


def outer(v: tuple[C, ...], w: tuple[C, ...]) -> Mat:
    return tuple(tuple(a * b.conj() for b in w) for a in v)


# ----------------------------------------------------------------------------- strategies

def fracs(lo: int = -6, hi: int = 6, maxden: int = 4) -> st.SearchStrategy[Fraction]:
    return st.builds(lambda n, d: Fraction(n, d), st.integers(lo, hi), st.integers(1, maxden))


def gq(lo: int = -4, hi: int = 4, maxden: int = 3) -> st.SearchStrategy[C]:
    return st.builds(C, fracs(lo, hi, maxden), fracs(lo, hi, maxden))


def gq_nonzero() -> st.SearchStrategy[C]:
    return gq().filter(lambda z: not z.is_zero())


def mat2(lo: int = -4, hi: int = 4) -> st.SearchStrategy[Mat]:
    return st.builds(lambda a, b, cc, d: mat([[a, b], [cc, d]]), gq(lo, hi), gq(lo, hi), gq(lo, hi), gq(lo, hi))


def invertible2() -> st.SearchStrategy[Mat]:
    return mat2().filter(lambda m: not det2(m).is_zero())


def _elem(kind: int, z: C) -> Mat:
    if kind == 0:
        return mat([[ONE, z], [ZERO, ONE]])
    if kind == 1:
        return mat([[ONE, ZERO], [z, ONE]])
    zz = z if not z.is_zero() else c(2)
    return mat([[zz, ZERO], [ZERO, zz.inv()]])


@st.composite
def sl2(draw: st.DrawFn) -> Mat:
    """An element of SL(2, C) with Gaussian-rational entries: a product of 1 to 4 elementary factors, possibly times -1."""
    n = draw(st.integers(1, 4))
    g = eye(2)
    for _ in range(n):
        g = mmul(g, _elem(draw(st.integers(0, 2)), draw(gq(-3, 3, 2))))
    if draw(st.booleans()):
        g = smul(-ONE, g)
    assert det2(g) == ONE
    return g


@st.composite
def gl2(draw: st.DrawFn) -> Mat:
    """An element of GL(2, C): an SL(2, C) element times a nonzero Gaussian-rational scalar."""
    return smul(draw(gq_nonzero()), draw(sl2()))


def cayley(a: Mat) -> Mat:
    """(1 - A)(1 + A)^(-1); unitary for anti-Hermitian A (1 + A is then invertible)."""
    return mmul(msub(eye(2), a), inv2(madd(eye(2), a)))


@st.composite
def su2(draw: st.DrawFn) -> Mat:
    """SU(2) element: Cayley transform of a traceless anti-Hermitian Gaussian-rational matrix i(a . sigma)."""
    x, y, z = draw(fracs()), draw(fracs()), draw(fracs())
    a = smul(I, herm(Fraction(0), x, y, z))
    u = cayley(a)
    if draw(st.booleans()):
        u = smul(-ONE, u)
    assert is_unitary(u) and det2(u) == ONE
    return u


@st.composite
def u2(draw: st.DrawFn) -> Mat:
    """U(2) element: an SU(2) element times a Gaussian-rational phase (p + qi)/(p - qi)."""
    p, q = draw(st.integers(-5, 5)), draw(st.integers(-5, 5))
    if p == 0 and q == 0:
        p = 1
    w = c(p, q) * c(p, -q).inv()
    u = smul(w, draw(su2()))
    assert is_unitary(u)
    return u


@st.composite
def hermitian(draw: st.DrawFn) -> Mat:
    return herm(draw(fracs()), draw(fracs()), draw(fracs()), draw(fracs()))


@st.composite
def observer(draw: st.DrawFn) -> Mat:
    """u = G G^dagger in H3 (det u = 1, tr u > 0)."""
    g = draw(sl2())
    u = mmul(g, dag(g))
    assert det2(u) == ONE and tr(u).re > 0
    return u


@st.composite
def unit3(draw: st.DrawFn) -> tuple[Fraction, Fraction, Fraction]:
    """Rational point on S^2: inverse stereographic projection of a rational (p, q)."""
    p, q = draw(fracs(-5, 5, 3)), draw(fracs(-5, 5, 3))
    d = p * p + q * q + 1
    v = (2 * p / d, 2 * q / d, (p * p + q * q - 1) / d)
    assert v[0] ** 2 + v[1] ** 2 + v[2] ** 2 == 1
    return v


def dot_sigma(v: tuple[Fraction, Fraction, Fraction]) -> Mat:
    return herm(Fraction(0), v[0], v[1], v[2])


@st.composite
def unit_c(draw: st.DrawFn) -> C:
    """Gaussian-rational point on the unit circle, (1 - s^2 + 2 s i)/(1 + s^2), or -1."""
    if draw(st.integers(0, 9)) == 0:
        return c(-1)
    s = draw(fracs(-6, 6, 4))
    d = 1 + s * s
    return C((1 - s * s) / d, 2 * s / d)
