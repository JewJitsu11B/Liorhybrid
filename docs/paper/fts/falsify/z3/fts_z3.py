"""Z3 checks of the finite existence / non-existence / uniqueness / impossibility claims of the FTS paper
(both editions: Matrix_5.pdf "M p.N", Category_3.pdf "C p.N").

Method (zcommon): every claim is checked by asserting its NEGATION and asking Z3 for a model; UNSAT proves the claim
over the encoded domain, SAT is a countermodel.  Every claim proved this way also gets a NON-VACUITY check: a weakened
hypothesis (a dropped equivariance generator, a dropped determinant condition, ...) must be SAT, so the refuted formula
is not trivially false.  Every counterexample the papers say exists (to a previously printed claim) is found by Z3 and
re-checked in exact Python arithmetic.

Encodings and bounds.
  * Group equivariance is imposed on FINITE generating sets with exact Gaussian-rational entries:
      S = SL(2, C): the elementary matrices [[1,1],[0,1]], [[1,i],[0,1]], [[1,0],[1,1]], [[1,0],[i,1]], which generate
          SL(2, Z[i]) (Z[i] is Euclidean), a lattice in SL(2, C) and hence Zariski dense (Borel density);
      U(2): diag(w, 1) with w = (3 + 4i)/5 (infinite order), the rotation [[3/5, 4/5], [-4/5, 3/5]] and
          [[3/5, 4i/5], [4i/5, 3/5]];  SU(2): Cayley transforms of i sigma_x / 2 and i sigma_z / 2 (infinite order).
    Equivariance under a generating set of a subgroup is implied by equivariance under the whole group, so a
    "the only solutions are ..." result proved for the generators holds a fortiori for the group; the converse
    (the named solutions are equivariant for the whole group) is checked separately for every generator here and
    for random group elements in falsify/hypothesis.
  * Linear-algebra claims (Hom-spaces) are linear real arithmetic over all of R^n: no bound is needed.
  * Polynomial claims (kernels, centre, uniqueness, Bell, planes) are nonlinear real arithmetic over all reals (nlsat,
    complete for the theory of real closed fields); no bound is needed, the timeout is 120 s per query.
  * Causal paths: path lengths 1..8 over an arbitrary strict order (uninterpreted relation with axioms).
  * CHSH answer sheets: the full finite set {+-1}^4 and all convex mixtures of its 16 sheets.
No numpy arrays are used, so jaxtyping does not apply.  Run: python3 fts_z3.py (or through tools/bt_run.py).
"""
from __future__ import annotations

from fractions import Fraction
from typing import TypeAlias
from itertools import product

import z3

from zcommon import A, B, Q, Tally, conj, disj, finish, find, iff, imp, neg, prove, refute

# ----------------------------------------------------------------------------- typed real terms for nonlinear formulas

class T:
    """A z3 real term with typed arithmetic (z3's own operators are typed as wide unions, which static checkers reject in
    chained expressions).  Comparisons return z3.BoolRef."""
    __slots__ = ("e",)

    def __init__(self, e: z3.ArithRef) -> None:
        self.e = e

    @staticmethod
    def lift(o: Operand) -> z3.ArithRef:
        if isinstance(o, T):
            return o.e
        if isinstance(o, Fraction):
            return Q(o.numerator, o.denominator)
        if isinstance(o, int):
            return A(z3.RealVal(o))
        return o

    def __add__(self, o: Operand) -> T:
        return T(A(self.e + T.lift(o)))

    def __radd__(self, o: Operand) -> T:
        return T(A(T.lift(o) + self.e))

    def __sub__(self, o: Operand) -> T:
        return T(A(self.e - T.lift(o)))

    def __rsub__(self, o: Operand) -> T:
        return T(A(T.lift(o) - self.e))

    def __mul__(self, o: Operand) -> T:
        return T(A(self.e * T.lift(o)))

    def __rmul__(self, o: Operand) -> T:
        return T(A(T.lift(o) * self.e))

    def __truediv__(self, o: Operand) -> T:
        return T(A(self.e / T.lift(o)))

    def __neg__(self) -> T:
        return T(A(-self.e))

    def __le__(self, o: Operand) -> z3.BoolRef:
        return B(self.e <= T.lift(o))

    def __lt__(self, o: Operand) -> z3.BoolRef:
        return B(self.e < T.lift(o))

    def __ge__(self, o: Operand) -> z3.BoolRef:
        return B(self.e >= T.lift(o))

    def __gt__(self, o: Operand) -> z3.BoolRef:
        return B(self.e > T.lift(o))

    def __eq__(self, o: Operand) -> z3.BoolRef:  # type: ignore[override]  # z3 semantics: == builds a formula, not a bool
        return B(self.e == T.lift(o))

    def __ne__(self, o: Operand) -> z3.BoolRef:  # type: ignore[override]  # as for __eq__
        return B(self.e != T.lift(o))

    __hash__ = None  # type: ignore[assignment]  # terms are not hashable (== is a formula); mirrors defining __eq__


Operand: TypeAlias = T | int | Fraction | z3.ArithRef   # a z3 constant (e.g. Q(1, 2)) may appear on either side


def treals(names: str) -> list[T]:
    return [T(A(z3.Real(n))) for n in names.split()]


def tsum(xs: list[T]) -> T:
    out = T.lift(0)
    for x in xs:
        out = A(out + x.e)
    return T(out)


def tq(a: int, b: int = 1) -> T:
    return T(Q(a, b))


# ----------------------------------------------------------------------------- exact Gaussian-rational matrices

Cq = tuple[Fraction, Fraction]
M2 = tuple[tuple[Cq, Cq], tuple[Cq, Cq]]
RMat = list[list[Fraction]]


def cq(re: int | Fraction, im: int | Fraction = 0) -> Cq:
    return (Fraction(re), Fraction(im))


def cmul(a: Cq, b: Cq) -> Cq:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cadd(a: Cq, b: Cq) -> Cq:
    return (a[0] + b[0], a[1] + b[1])


def m2(a: Cq, b: Cq, c: Cq, d: Cq) -> M2:
    return ((a, b), (c, d))


def mm(x: M2, y: M2) -> M2:
    return tuple(tuple(cadd(cmul(x[i][0], y[0][j]), cmul(x[i][1], y[1][j])) for j in range(2))  # type: ignore[return-value]  # tuple() of a generator is typed tuple[X, ...]; the shape is 2 x 2 by construction
                 for i in range(2))


def dg(x: M2) -> M2:
    return m2((x[0][0][0], -x[0][0][1]), (x[1][0][0], -x[1][0][1]), (x[0][1][0], -x[0][1][1]), (x[1][1][0], -x[1][1][1]))


def tp(x: M2) -> M2:
    return m2(x[0][0], x[1][0], x[0][1], x[1][1])


def flat8(x: M2) -> list[Fraction]:
    """Real coordinates of J in M2(C): (Re, Im) of J11, J12, J21, J22."""
    return [x[0][0][0], x[0][0][1], x[0][1][0], x[0][1][1], x[1][0][0], x[1][0][1], x[1][1][0], x[1][1][1]]


def unflat8(v: list[Fraction]) -> M2:
    return m2((v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7]))


def herm4(v: list[Fraction]) -> M2:
    """X = t 1 + x sigma_x + y sigma_y + z sigma_z from (t, x, y, z)."""
    t, x, y, z = v
    return m2((t + z, Fraction(0)), (x, -y), (x, y), (t - z, Fraction(0)))


def coords4(m: M2) -> list[Fraction]:
    assert m[0][0][1] == 0 and m[1][1][1] == 0 and m[0][1] == (m[1][0][0], -m[1][0][1]), "not Hermitian"
    return [(m[0][0][0] + m[1][1][0]) / 2, m[1][0][0], m[1][0][1], (m[0][0][0] - m[1][1][0]) / 2]


def basis(n: int, k: int) -> list[Fraction]:
    return [Fraction(int(i == k)) for i in range(n)]


def rho_v(g: M2, u: M2) -> RMat:
    """8 x 8 real matrix of J -> G J U^dag on M2(C) = R^8 (column k = image of basis vector k)."""
    cols = [flat8(mm(mm(g, unflat8(basis(8, k))), dg(u))) for k in range(8)]
    return [[cols[k][i] for k in range(8)] for i in range(8)]


def rho_cong(g: M2) -> RMat:
    """8 x 8 real matrix of q -> G q G^dag on M2(C) (congruence, as used for H and A)."""
    cols = [flat8(mm(mm(g, unflat8(basis(8, k))), dg(g))) for k in range(8)]
    return [[cols[k][i] for k in range(8)] for i in range(8)]


def rho_h(g: M2) -> RMat:
    """4 x 4 real matrix of X -> G X G^dag on Herm(2) = R^4 in the coordinates (t, x, y, z)."""
    cols = [coords4(mm(mm(g, herm4(basis(4, k))), dg(g))) for k in range(4)]
    return [[cols[k][i] for k in range(4)] for i in range(4)]


ONE_: Cq = cq(1)
ZERO_: Cq = cq(0)
I2: M2 = m2(ONE_, ZERO_, ZERO_, ONE_)
T1: M2 = m2(ONE_, ONE_, ZERO_, ONE_)
TI: M2 = m2(ONE_, cq(0, 1), ZERO_, ONE_)
L1: M2 = m2(ONE_, ZERO_, ONE_, ONE_)
LI: M2 = m2(ONE_, ZERO_, cq(0, 1), ONE_)
S_GENS: list[M2] = [T1, TI, L1, LI]
W_ = cq(Fraction(3, 5), Fraction(4, 5))
U_GENS: list[M2] = [m2(W_, ZERO_, ZERO_, ONE_), m2(cq(Fraction(3, 5)), cq(Fraction(4, 5)), cq(Fraction(-4, 5)), cq(Fraction(3, 5))),
                    m2(cq(Fraction(3, 5)), cq(0, Fraction(4, 5)), cq(0, Fraction(4, 5)), cq(Fraction(3, 5)))]


def inv_m2(x: M2) -> M2:
    a, b = x[0]
    c, d = x[1]
    det_ = cadd(cmul(a, d), cmul((-b[0], -b[1]), c))
    n = det_[0] ** 2 + det_[1] ** 2
    di = (det_[0] / n, -det_[1] / n)
    return m2(cmul(di, d), cmul(di, (-b[0], -b[1])), cmul(di, (-c[0], -c[1])), cmul(di, a))


def cayley_half(axis: int) -> M2:
    """Cayley transform (1 - A)(1 + A)^(-1) of A = (i/2) sigma_axis: an SU(2) element of infinite order."""
    sig = [m2(ZERO_, ONE_, ONE_, ZERO_), m2(ZERO_, cq(0, -1), cq(0, 1), ZERO_), m2(ONE_, ZERO_, ZERO_, cq(-1))][axis]
    a = tuple(tuple(cmul(cq(0, Fraction(1, 2)), sig[i][j]) for j in range(2)) for i in range(2))
    one_minus = m2(cadd(ONE_, (-a[0][0][0], -a[0][0][1])), (-a[0][1][0], -a[0][1][1]), (-a[1][0][0], -a[1][0][1]),
                   cadd(ONE_, (-a[1][1][0], -a[1][1][1])))
    one_plus = m2(cadd(ONE_, a[0][0]), a[0][1], a[1][0], cadd(ONE_, a[1][1]))
    u = mm(one_minus, inv_m2(one_plus))
    assert mm(u, dg(u)) == I2
    return u


SU_GENS: list[M2] = [cayley_half(0), cayley_half(2)]


def rmul(a: RMat, b: RMat) -> RMat:
    return [[sum((a[i][k] * b[k][j] for k in range(len(b))), Fraction(0)) for j in range(len(b[0]))] for i in range(len(a))]


def rtrans(a: RMat) -> RMat:
    return [[a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


# ----------------------------------------------------------------------------- z3 linear-algebra helpers

def lin(coeffs: list[Fraction], xs: list[z3.ArithRef]) -> z3.ArithRef:
    terms = [A(Q(cf.numerator, cf.denominator) * x) for cf, x in zip(coeffs, xs) if cf != 0]
    if not terms:
        return A(z3.RealVal(0))
    return A(z3.Sum(*terms))


def zmat(prefix: str, rows: int, cols: int) -> list[list[z3.ArithRef]]:
    return [[A(z3.Real(f"{prefix}_{i}_{j}")) for j in range(cols)] for i in range(rows)]


def eq_matprod_left(r: RMat, x: list[list[z3.ArithRef]]) -> list[list[z3.ArithRef]]:
    """R X for a constant R and a matrix of z3 terms X."""
    return [[lin([r[i][k] for k in range(len(x))], [x[k][j] for k in range(len(x))]) for j in range(len(x[0]))]
            for i in range(len(r))]


def eq_matprod_right(x: list[list[z3.ArithRef]], r: RMat) -> list[list[z3.ArithRef]]:
    """X R for a matrix of z3 terms X and a constant R."""
    return [[lin([r[k][j] for k in range(len(r))], [x[i][k] for k in range(len(r))]) for j in range(len(r[0]))]
            for i in range(len(x))]


def mat_eq(x: list[list[z3.ArithRef]], y: list[list[z3.ArithRef]]) -> list[z3.BoolRef]:
    return [B(x[i][j] == y[i][j]) for i in range(len(x)) for j in range(len(x[0]))]


def nonzero(x: list[list[z3.ArithRef]]) -> z3.BoolRef:
    return disj([B(v != 0) for row in x for v in row])


def sym(prefix: str, n: int) -> list[list[z3.ArithRef]]:
    """Symmetric n x n matrix of fresh reals."""
    v: dict[tuple[int, int], z3.ArithRef] = {}
    for i in range(n):
        for j in range(i, n):
            v[(i, j)] = A(z3.Real(f"{prefix}_{i}_{j}"))
    return [[v[(min(i, j), max(i, j))] for j in range(n)] for i in range(n)]


def quad_equiv(ms: list[list[list[z3.ArithRef]]], rv: RMat, rh: RMat) -> list[z3.BoolRef]:
    """Quadratic map a -> (a^T M_k a)_k is equivariant: rv^T M_k rv = sum_l rh[k][l] M_l for every k."""
    out: list[z3.BoolRef] = []
    rvt = rtrans(rv)
    for k in range(len(ms)):
        lhs = eq_matprod_right(eq_matprod_left(rvt, ms[k]), rv)
        n = len(ms[k])
        for i in range(n):
            for j in range(i, n):
                rhs = A(z3.Sum(*[A(Q(rh[k][l].numerator, rh[k][l].denominator) * ms[l][i][j]) for l in range(len(ms)) if rh[k][l] != 0])) \
                    if any(rh[k][l] != 0 for l in range(len(ms))) else A(z3.RealVal(0))
                out.append(B(lhs[i][j] == rhs))
    return out


# ----------------------------------------------------------------------------- nonlinear complex helpers (z3 terms)

ZC = tuple[T, T]
ZM = tuple[tuple[ZC, ZC], tuple[ZC, ZC]]


def zc(re: T, im: T) -> ZC:
    return (re, im)


def zcmul(a: ZC, b: ZC) -> ZC:
    return ((a[0] * b[0] - a[1] * b[1]), (a[0] * b[1] + a[1] * b[0]))


def zcadd(a: ZC, b: ZC) -> ZC:
    return ((a[0] + b[0]), (a[1] + b[1]))


def zmm(x: ZM, y: ZM) -> ZM:
    return ((zcadd(zcmul(x[0][0], y[0][0]), zcmul(x[0][1], y[1][0])), zcadd(zcmul(x[0][0], y[0][1]), zcmul(x[0][1], y[1][1]))),
            (zcadd(zcmul(x[1][0], y[0][0]), zcmul(x[1][1], y[1][0])), zcadd(zcmul(x[1][0], y[0][1]), zcmul(x[1][1], y[1][1]))))


def zdg(x: ZM) -> ZM:
    def cj(a: ZC) -> ZC:
        return (a[0], (-a[1]))
    return ((cj(x[0][0]), cj(x[1][0])), (cj(x[0][1]), cj(x[1][1])))


def zconst(x: M2) -> ZM:
    def k(a: Cq) -> ZC:
        return (T(Q(a[0].numerator, a[0].denominator)), T(Q(a[1].numerator, a[1].denominator)))
    return ((k(x[0][0]), k(x[0][1])), (k(x[1][0]), k(x[1][1])))


def zvar(prefix: str) -> ZM:
    v = treals(" ".join(f"{prefix}{i}" for i in range(8)))
    return (((v[0], v[1]), (v[2], v[3])), ((v[4], v[5]), (v[6], v[7])))


def zdet(x: ZM) -> ZC:
    p, q = zcmul(x[0][0], x[1][1]), zcmul(x[0][1], x[1][0])
    return ((p[0] - q[0]), (p[1] - q[1]))


def zeq(x: ZM, y: ZM) -> z3.BoolRef:
    return conj([B(x[i][j][r] == y[i][j][r]) for i in range(2) for j in range(2) for r in range(2)])


def zflat(x: ZM) -> list[T]:
    return [x[i][j][r] for i in range(2) for j in range(2) for r in range(2)]


SIGMAS: list[M2] = [m2(ZERO_, ONE_, ONE_, ZERO_), m2(ZERO_, cq(0, -1), cq(0, 1), ZERO_), m2(ONE_, ZERO_, ZERO_, cq(-1))]
HERM_BASIS: list[M2] = [I2] + SIGMAS


def check_hom_spaces(t: Tally) -> None:
    """Motivation (M p.5, C p.4): Hom_K(V, Herm) = 0 and Hom_K(Sym^2 V, Herm) = R c; Def. 1 (M p.4, C p.4)."""
    # ---- Hom_K(V, Herm) = 0 (and with the left action alone, cat_hom_left_herm_zero)
    for label, gens in (("K = S x U(2)", [(g, I2) for g in S_GENS] + [(I2, u) for u in U_GENS]),
                        ("left S action alone", [(g, I2) for g in S_GENS])):
        lmat = zmat("L" + str(len(gens)), 4, 8)
        cons: list[z3.BoolRef] = []
        for g, u in gens:
            cons += mat_eq(eq_matprod_right(lmat, rho_v(g, u)), eq_matprod_left(rho_h(g), lmat))
        refute(t, f"M p.5 / C p.4: Hom(V, Herm) = 0 for {label} (no nonzero equivariant real-linear map)", cons + [nonzero(lmat)])
    # non-vacuity: under congruence q -> G q G^dag the projection H: M2(C) -> Herm IS equivariant and nonzero
    lmat = zmat("Lc", 4, 8)
    cons = []
    for g in S_GENS:
        cons += mat_eq(eq_matprod_right(lmat, rho_cong(g)), eq_matprod_left(rho_h(g), lmat))
    t.check(find(t, "non-vacuity: congruence admits a nonzero intertwiner M2(C) -> Herm (H)", cons + [nonzero(lmat)]) is not None,
            "non-vacuity: Hom_S(M2(C) under congruence, Herm) != 0")

    # ---- Hom_K(Sym^2 V, Herm) = R . c
    def closure_quad() -> list[RMat]:
        """The 8 x 8 symmetric matrices M_k with (t, x, y, z)(JJ^dag)_k = a^T M_k a."""
        mats: list[RMat] = []
        for k in range(4):
            m: RMat = [[Fraction(0)] * 8 for _ in range(8)]
            for i in range(8):
                for j in range(8):
                    # polarization: B(e_i, e_j) = (q(e_i + e_j) - q(e_i) - q(e_j)) / 2
                    def q(v: list[Fraction]) -> Fraction:
                        jm = unflat8(v)
                        return coords4(mm(jm, dg(jm)))[k]
                    m[i][j] = (q([x + y for x, y in zip(basis(8, i), basis(8, j))]) - q(basis(8, i)) - q(basis(8, j))) / 2
            mats.append(m)
        return mats
    cm = closure_quad()
    # c itself is equivariant for every generator (exact)
    for g, u in [(g, I2) for g in S_GENS] + [(I2, u) for u in U_GENS]:
        rv, rh = rho_v(g, u), rho_h(g)
        ok = all(rmul(rmul(rtrans(rv), cm[k]), rv) == [[sum((rh[k][l] * cm[l][i][j] for l in range(4)), Fraction(0)) for j in range(8)] for i in range(8)] for k in range(4))
        t.check(ok, "M p.5 / C p.4: c(J) = JJ^dag is equivariant for each generator (exact)")
    for label, gens in (("K = S x U(2)", [(g, I2) for g in S_GENS] + [(I2, u) for u in U_GENS]),):
        ms = [sym(f"Q{k}", 8) for k in range(4)]
        cons = []
        for g, u in gens:
            cons += quad_equiv(ms, rho_v(g, u), rho_h(g))
        # lambda = coefficient of |J11|^2 in the time component (c has 1/2 there? read off from cm)
        piv = cm[0][0][0]
        assert piv != 0
        lam = A(ms[0][0][0] / Q(piv.numerator, piv.denominator))
        off = disj([B(ms[k][i][j] != lam * Q(cm[k][i][j].numerator, cm[k][i][j].denominator)) for k in range(4) for i in range(8) for j in range(i, 8)])
        refute(t, f"M p.5 / C p.4: every equivariant quadratic map V -> Herm is a real multiple of c ({label})", cons + [off])
    # non-vacuity: with the left S action alone, J -> J M J^dag (M Hermitian, not scalar) is a further solution
    ms = [sym(f"P{k}", 8) for k in range(4)]
    cons = []
    for g in S_GENS:
        cons += quad_equiv(ms, rho_v(g, I2), rho_h(g))
    piv = cm[0][0][0]
    lam = A(ms[0][0][0] / Q(piv.numerator, piv.denominator))
    off = disj([B(ms[k][i][j] != lam * Q(cm[k][i][j].numerator, cm[k][i][j].denominator)) for k in range(4) for i in range(8) for j in range(i, 8)])
    t.check(find(t, "non-vacuity: without U(2), non-multiples of c exist", cons + [off]) is not None,
            "non-vacuity: Sym^2 claim needs the right U(2) action")

    # ---- Definition 1 [corrected]: invariant functionals, separation
    f = [A(z3.Real(f"f{i}")) for i in range(4)]
    cons = []
    for g in S_GENS:
        rh = rho_h(g)
        cons += [B(lin([rh[k][i] for k in range(4)], f) == f[i]) for i in range(4)]
    refute(t, "M p.4 / C p.4 [corrected]: the only SL(2,C)-invariant linear functional on Herm(2) is 0", cons + [disj([B(x != 0) for x in f])])
    refute(t, "M p.4 / C p.4 [corrected]: printed claim false: X = 1, Y = 0 are separated by no invariant functional",
           cons + [B(f[0] != 0)])   # f(1) - f(0) = f_t != 0 impossible
    cons_su: list[z3.BoolRef] = []
    for g in SU_GENS:
        rh = rho_h(g)
        cons_su += [B(lin([rh[k][i] for k in range(4)], f) == f[i]) for i in range(4)]
    t.check(find(t, "non-vacuity: SU(2)-invariant functional (Born at u = 1)", cons_su + [B(f[0] == 1)]) is not None,
            "non-vacuity: the Born functional (1/2) tr is SU(2)-invariant (natural in the slice)")
    d = treals("d0 d1 d2 d3")
    refute(t, "M p.4 / C p.4: tr(E .) with E in {1, sigma_j} separate Herm(2) (tomographic completeness)",
           [disj([B(x != 0) for x in d])] + [B(2 * x == 0) for x in d])   # tr(D) = 2 d0, tr(sigma_j D) = 2 d_j
    # the same with POSITIVE effects 1, 1 + sigma_j: tr((1 + sigma_j) D) = 2 d0 + 2 d_j
    refute(t, "M p.9, 17 / C p.8, 16: positive effects {1, 1 + sigma_j} separate Herm(2)",
           [disj([B(x != 0) for x in d]), B(2 * d[0] == 0)] + [B(2 * d[0] + 2 * d[k] == 0) for k in (1, 2, 3)])


def check_effect_cone(t: Tally) -> None:
    """[corrected] Effects are the positive dual cone: E >= 0 iff tr(EX) >= 0 for every X >= 0 (M p.9, 17; C p.8, 16)."""
    te, e1, e2, e3, s, x1, x2, x3, r = treals("te e1 e2 e3 s x1 x2 x3 r")
    ee = (e1 * e1 + e2 * e2 + e3 * e3)
    xx = (x1 * x1 + x2 * x2 + x3 * x3)
    pair = (2 * (te * s + e1 * x1 + e2 * x2 + e3 * x3))   # tr(E X)
    prove(t, "positive dual cone, forward: E >= 0 and X >= 0 imply tr(EX) >= 0",
          imp(conj([B(te >= 0), B(te * te >= ee), B(s >= 0), B(s * s >= xx)]), B(pair >= 0)), timeout_ms=120000)
    # converse with explicit witnesses: X = 1 if tr E < 0; X = r 1 - e.sigma (r = |e|) otherwise
    w_pair = (2 * (te * r - ee))
    prove(t, "positive dual cone, converse: E not >= 0 gives a positive X with tr(EX) < 0",
          imp(conj([disj([B(te < 0), B(te * te < ee)]), B(r >= 0), B(r * r == ee)]),
              conj([imp(B(te < 0), B(2 * te < 0)), imp(B(te >= 0), conj([B(w_pair < 0), B(r >= 0), B(r * r >= ee)]))])))


def check_kernels(t: Tally) -> None:
    g = zvar("g")
    one: ZM = zconst(I2)
    det1 = conj([B(zdet(g)[0] == 1), B(zdet(g)[1] == 0)])
    fixes = conj([zeq(zmm(zmm(g, zconst(b)), zdg(g)), zconst(b)) for b in HERM_BASIS])
    pm1 = disj([zeq(g, one), zeq(g, zconst(m2(cq(-1), ZERO_, ZERO_, cq(-1))))])
    prove(t, "M p.9 / C p.9: kernel of SL(2,C) -> GL(Herm(2)) is {+1, -1}", imp(conj([det1, fixes]), pm1), timeout_ms=120000)
    t.check(find(t, "kernel element +1", [det1, fixes, zeq(g, one)]) is not None, "kernel contains +1")
    t.check(find(t, "kernel element -1", [det1, fixes, zeq(g, zconst(m2(cq(-1), ZERO_, ZERO_, cq(-1))))]) is not None, "kernel contains -1")
    t.check(find(t, "non-vacuity: without det G = 1, G = i 1 also acts trivially", [fixes, neg(pm1)]) is not None,
            "non-vacuity: dropping det G = 1 admits phases e^{i phi} 1")
    # stabilizer of u = 1 in SL(2,C) is SU(2): G 1 G^dag = 1 iff G G^dag = 1 (identity) -- and boosts move it
    # (SU(2) x SU(2))/Z2 = SO(4): kernel of (p, q) -> (J -> p J q^dag) is {(1,1), (-1,-1)}
    p, q = zvar("p"), zvar("q")
    unit_p = conj([zeq(zmm(p, zdg(p)), one), B(zdet(p)[0] == 1), B(zdet(p)[1] == 0)])
    unit_q = conj([zeq(zmm(q, zdg(q)), one), B(zdet(q)[0] == 1), B(zdet(q)[1] == 0)])
    acts_trivially = conj([zeq(zmm(zmm(p, zconst(b)), zdg(q)), zconst(b)) for b in [I2] + SIGMAS])
    m1 = zconst(m2(cq(-1), ZERO_, ZERO_, cq(-1)))
    prove(t, "M p.9 / C p.8: kernel of SU(2) x SU(2) -> SO(4) is {(1,1), (-1,-1)}",
          imp(conj([unit_p, unit_q, acts_trivially]), disj([conj([zeq(p, one), zeq(q, one)]), conj([zeq(p, m1), zeq(q, m1)])])),
          timeout_ms=120000)
    # centre: square roots of -1 commuting with every Pauli matrix are exactly +-i 1 (cat_iso_Ips: every R-algebra iso
    # Cl(3,0) -> M2(C) sends the central pseudoscalar I to +i or -i; there are exactly two possible images)
    z = zvar("z")
    central = conj([zeq(zmm(z, zconst(s)), zmm(zconst(s), z)) for s in SIGMAS])
    sq = zeq(zmm(z, z), zconst(m2(cq(-1), ZERO_, ZERO_, cq(-1))))
    plus_i, minus_i = zconst(m2(cq(0, 1), ZERO_, ZERO_, cq(0, 1))), zconst(m2(cq(0, -1), ZERO_, ZERO_, cq(0, -1)))
    prove(t, "M p.1, 10 / C p.1, 9: central square roots of -1 in M2(C) are exactly +i 1 and -i 1",
          imp(conj([central, sq]), disj([zeq(z, plus_i), zeq(z, minus_i)])))
    t.check(find(t, "+i 1", [central, sq, zeq(z, plus_i)]) is not None and find(t, "-i 1", [central, sq, zeq(z, minus_i)]) is not None,
            "both images +-i occur")
    t.check(find(t, "non-vacuity: non-central square roots of -1 (i sigma_z)", [sq, neg(disj([zeq(z, plus_i), zeq(z, minus_i)]))]) is not None,
            "non-vacuity: without centrality there are more square roots of -1")


def check_spinor_form(t: Tally) -> None:
    """eps is the unique S-invariant bilinear form on C^2 up to a complex scalar (M p.17; C p.16)."""
    b = zvar("b")
    cons: list[z3.BoolRef] = []
    for g in S_GENS:
        gz = zconst(g)
        gt = zconst(tp(g))
        cons.append(zeq(zmm(zmm(gt, b), gz), b))
    is_mult = conj([B(b[0][0][0] == 0), B(b[0][0][1] == 0), B(b[1][1][0] == 0), B(b[1][1][1] == 0),
                    B(b[0][1][0] == -b[1][0][0]), B(b[0][1][1] == -b[1][0][1])])
    refute(t, "M p.17 / C p.16: G^T B G = B for the SL(2,C) generators forces B = lambda eps", cons + [neg(is_mult)])
    t.check(find(t, "non-vacuity: upper unipotents alone admit B = E22", [cons[0], cons[1], neg(is_mult)]) is not None,
            "non-vacuity: eps uniqueness needs the lower unipotents too")
    eps = m2(ZERO_, ONE_, cq(-1), ZERO_)
    t.check(all(mm(mm(tp(g), eps), g) == eps for g in S_GENS), "eps is invariant under each generator (exact)")


def check_invariant_quadratics(t: Tally) -> None:
    """Hom(Sym^2(1 + 3), 1) under SU(2) is 2-dimensional (t^2, |x|^2), none from 1 (x) 3; on the adjoint 3 it is
    1-dimensional; under SL(2,C) the invariant quadratic forms on Herm are the multiples of det (M p.12-13; C p.11-12)."""
    m = sym("H", 4)
    cons: list[z3.BoolRef] = []
    for g in SU_GENS:
        rh = rho_h(g)
        lhs = eq_matprod_right(eq_matprod_left(rtrans(rh), m), rh)
        cons += [B(lhs[i][j] == m[i][j]) for i in range(4) for j in range(i, 4)]
    span2 = conj([B(m[0][1] == 0), B(m[0][2] == 0), B(m[0][3] == 0), B(m[1][2] == 0), B(m[1][3] == 0), B(m[2][3] == 0),
                  B(m[1][1] == m[2][2]), B(m[2][2] == m[3][3])])
    refute(t, "SU(2)-invariant quadratic forms on Herm = span(t^2, |x|^2) (dimension <= 2)", cons + [neg(span2)])
    t.check(find(t, "t^2 invariant", cons + [B(m[0][0] == 1), B(m[1][1] == 0)]) is not None
            and find(t, "|x|^2 invariant", cons + [B(m[0][0] == 0), B(m[1][1] == 1)]) is not None,
            "both t^2 and |x|^2 are SU(2)-invariant (dimension exactly 2)")
    # adjoint 3 alone: restrict to t = 0
    refute(t, "SU(2)-invariant quadratic forms on the adjoint 3 = multiples of |x|^2 (Hom(Sym^2 3, 1) = 1-dim)",
           cons + [B(m[0][0] == 0), B(m[0][1] == 0), B(m[0][2] == 0), B(m[0][3] == 0), neg(span2)])
    cons_s: list[z3.BoolRef] = []
    for g in S_GENS:
        rh = rho_h(g)
        lhs = eq_matprod_right(eq_matprod_left(rtrans(rh), m), rh)
        cons_s += [B(lhs[i][j] == m[i][j]) for i in range(4) for j in range(i, 4)]
    is_det = conj([span2, B(m[1][1] == -m[0][0])])
    refute(t, "SL(2,C)-invariant quadratic forms on Herm = multiples of det (Sym^2 Herm -> 1 is 1-dim)", cons_s + [neg(is_det)])
    t.check(find(t, "non-vacuity: without invariance other forms exist", [neg(span2)]) is not None, "non-vacuity: quadratic forms")


def cs3(t: Tally) -> None:
    """Cauchy-Schwarz in R^3: (w.v)^2 <= |w|^2 |v|^2 (Lagrange identity; all reals)."""
    w = treals("cw1 cw2 cw3")
    v = treals("cv1 cv2 cv3")
    dot = (w[0] * v[0] + w[1] * v[1] + w[2] * v[2])
    prove(t, "CS3: (w.v)^2 <= |w|^2 |v|^2",
          B(dot * dot <= (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])))


def check_planes(t: Tally) -> None:
    """[corrected W4] Nambu-Goto root real iff -det h >= 0; trichotomy; printed W4 counterexample (M p.13; C p.12)."""
    u0, u1, u2, u3, v0, v1, v2, v3, a, b = treals("u0 u1 u2 u3 v0 v1 v2 v3 a b")

    def mk(x0: T, x1: T, x2: T, x3: T, y0: T, y1: T,
           y2: T, y3: T) -> T:
        return (x0 * y0 - x1 * y1 - x2 * y2 - x3 * y3)
    huu = mk(u0, u1, u2, u3, u0, u1, u2, u3)
    huv = mk(u0, u1, u2, u3, v0, v1, v2, v3)
    hvv = mk(v0, v1, v2, v3, v0, v1, v2, v3)
    mdet = (huv * huv - huu * hvv)
    qab = (a * a * huu + 2 * a * b * huv + b * b * hvv)
    # forward: -det h >= 0 gives a nonzero (a, b) with q(a, b) >= 0 -- explicit piecewise witness
    def q_at(x: T, y: T) -> T:
        return (x * x * huu + 2 * x * y * huv + y * y * hvv)
    w1 = conj([B(huu >= 0)])
    w2 = conj([B(hvv >= 0)])
    w3 = conj([B(hvv < 0), B(q_at(hvv, (-huv)) >= 0)])
    prove(t, "root real => some nonzero (a, b) with <aU+bV, aU+bV> >= 0 (witnesses (1,0), (0,1), (hvv, -huv))",
          imp(B(mdet >= 0), disj([w1, w2, w3])), timeout_ms=120000)
    prove(t, "witness (hvv, -huv) is nonzero when hvv < 0", imp(B(hvv < 0), B(hvv != 0)))
    # backward: q(a, b) >= 0 for some nonzero (a, b) => -det h >= 0.  Asked directly (10 real variables) nlsat times
    # out, so the proof is split into four Z3 lemmas, each over all reals, glued by the argument in the comments:
    #  (CS3) Cauchy-Schwarz in R^3; (RCS) reverse Cauchy-Schwarz for a causal W (<W,W> >= 0) in signature (1,3),
    #  in the scalars w0, v0, A = |w|^2, Bv = |v|^2, s = w.v (sound by CS3: s^2 <= A Bv);
    #  (ID) a^2 (-det h) = <W,V>^2 - <W,W><V,V> and b^2 (-det h) = <W,U>^2 - <W,W><U,U> for W = aU + bV;
    #  (GLUE) RCS for the pairs (W, V) and (W, U), with <W,W> = q(a, b) >= 0 and (a, b) != 0, gives -det h >= 0.
    cs3(t)
    w0, v0_, aa, bv, ss = treals("rw0 rv0 rA rB rs")
    prove(t, "RCS: w0^2 >= |w|^2 (causal W) => (w0 v0 - w.v)^2 >= (w0^2 - |w|^2)(v0^2 - |v|^2)",
          imp(conj([B(aa >= 0), B(bv >= 0), B(ss * ss <= aa * bv), B(w0 * w0 >= aa)]),
              B(((w0 * v0_ - ss) * (w0 * v0_ - ss)) >= ((w0 * w0 - aa) * (v0_ * v0_ - bv)))), timeout_ms=120000)
    xuu, xuv, xvv = treals("xuu xuv xvv")
    qx = (a * a * xuu + 2 * a * b * xuv + b * b * xvv)
    mdx = (xuv * xuv - xuu * xvv)
    prove(t, "ID: a^2 (-det h) = <W,V>^2 - <W,W><V,V> and b^2 (-det h) = <W,U>^2 - <W,W><U,U>, W = aU + bV",
          conj([B(a * a * mdx == ((a * xuv + b * xvv) * (a * xuv + b * xvv)) - qx * xvv),
                B(b * b * mdx == ((a * xuu + b * xuv) * (a * xuu + b * xuv)) - qx * xuu)]))
    prove(t, "GLUE: RCS for (W, V) and (W, U) with q(a, b) >= 0, (a, b) != 0 gives -det h >= 0 (cat_root_real_iff, <=)",
          imp(conj([disj([B(a != 0), B(b != 0)]), B(qx >= 0),
                    B(((a * xuv + b * xvv) * (a * xuv + b * xvv)) >= qx * xvv),
                    B(((a * xuu + b * xuv) * (a * xuu + b * xuv)) >= qx * xuu)]), B(mdx >= 0)))
    # timelike (strict) part: -det h > 0 iff U, V independent and q > 0 somewhere (cat_plane_timelike_iff).
    #  (NULL) a null vector orthogonal to a timelike vector is 0 (scalars as in RCS, n = the null vector);
    #  (RAD) if -det h = 0 and q(a, b) > 0, the radical vector N = cU + dV with (c, d) = (xuv, -xuu) or (xvv, -xuv) is
    #        nonzero as a coefficient pair and orthogonal to U and V (hence null and orthogonal to the timelike W), so by
    #        NULL N = 0 and U, V are dependent; contrapositive: independent and q > 0 => -det h > 0 (with the >= above).
    n0, nn = treals("rn0 rNn")
    prove(t, "NULL: <N,N> = 0, <N,W> = 0, <W,W> > 0 => N = 0",
          imp(conj([B(aa >= 0), B(nn >= 0), B(ss * ss <= nn * aa), B(n0 * n0 == nn), B(n0 * w0 == ss), B(w0 * w0 > aa)]),
              conj([B(n0 == 0), B(nn == 0)])), timeout_ms=120000)
    prove(t, "RAD: -det h = 0 and q(a, b) > 0 give a nonzero radical coefficient pair orthogonal to U and V",
          imp(conj([B(mdx == 0), B(qx > 0)]),
              disj([conj([disj([B(xuv != 0), B(xuu != 0)]), B(xuv * xuu - xuu * xuv == 0), B(xuv * xuv - xuu * xvv == 0)]),
                    conj([disj([B(xvv != 0), B(xuv != 0)]), B(xvv * xuu - xuv * xuv == 0), B(xvv * xuv - xuv * xvv == 0)])])))
    # printed W4 ('a real root => boost-like plane'): countermodel U = 1 + sigma_z, V = sigma_x
    nullU = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    sxV = [Fraction(0), Fraction(1), Fraction(0), Fraction(0)]
    sub = [B(x == Q(val.numerator, val.denominator)) for x, val in zip([u0, u1, u2, u3, v0, v1, v2, v3], nullU + sxV)]
    t.check(find(t, "printed W4 countermodel: root real (-det h = 0)", sub + [B(mdet == 0)]) is not None,
            "W4 null plane: -det h = 0 (root real)")
    refute(t, "W4 null plane: no (a, b) gives a timelike vector (q(a, b) = -b^2 <= 0)", sub + [B(qab > 0)])
    # exact re-check in Python: Gram entries <U,U> = 0, <U,V> = 0, <V,V> = -1
    def py_m(x: list[Fraction], y: list[Fraction]) -> Fraction:
        return x[0] * y[0] - x[1] * y[1] - x[2] * y[2] - x[3] * y[3]
    t.check((py_m(nullU, nullU), py_m(nullU, sxV), py_m(sxV, sxV)) == (0, 0, -1), "W4 countermodel re-checked in Python")
    # real Killing form 8 Re tr(AB): negative definite on su(2), positive on traceless Hermitian, cross term 0: (3,3)
    x1, x2, x3, y1, y2, y3 = treals("kx1 kx2 kx3 ky1 ky2 ky3")
    rot = (-16 * (x1 * x1 + x2 * x2 + x3 * x3))     # 8 Re tr((i x.sigma)^2) = -16 |x|^2
    boo = (16 * (y1 * y1 + y2 * y2 + y3 * y3))      # 8 Re tr((y.sigma)^2) = 16 |y|^2
    prove(t, "real Killing form negative definite on su(2) (3 dims) and positive definite on boosts (3 dims)",
          conj([imp(disj([B(x1 != 0), B(x2 != 0), B(x3 != 0)]), B(rot < 0)), imp(disj([B(y1 != 0), B(y2 != 0), B(y3 != 0)]), B(boo > 0))]))
    # exact: the cross term 8 Re tr((i x.sigma)(y.sigma)) = 8 Re(2 i x.y) = 0, and the formulas above
    def tr_re(p: M2, q: M2) -> Fraction:
        r = mm(p, q)
        return r[0][0][0] + r[1][1][0]
    ok = True
    for j, k in product(range(3), range(3)):
        isj = tuple(tuple(cmul(cq(0, 1), SIGMAS[j][r][s]) for s in range(2)) for r in range(2))
        isj_m = m2(isj[0][0], isj[0][1], isj[1][0], isj[1][1])
        ok = ok and 8 * tr_re(isj_m, SIGMAS[k]) == 0
        ok = ok and 8 * tr_re(isj_m, m2(*(cmul(cq(0, 1), SIGMAS[k][r][s]) for r in range(2) for s in range(2)))) == (-16 if j == k else 0)
        ok = ok and 8 * tr_re(SIGMAS[j], SIGMAS[k]) == (16 if j == k else 0)
    t.check(ok, "real Killing Gram matrix on (i sigma_j, sigma_k) is diag(-16 x3, +16 x3): signature (3, 3), exact")


def check_flux_and_concurrence(t: Tally) -> None:
    """[corrected] C -> C under the flux exactly when e^{i Phi} != -1 (M p.14; C p.13); C = 1 / C = 0 characterizations
    (M p.11; C p.10-11)."""
    a, b, tt, x, y, z = treals("wa wb ct cx cy cz")
    unit = B(a * a + b * b == 1)
    f = ((1 + a) * (1 + a) + b * b)
    prove(t, "|1 + w|^2 = 0 on the unit circle iff w = -1", imp(unit, iff(B(f == 0), conj([B(a == -1), B(b == 0)]))))
    prove(t, "|1 + w|^2 = 2 + 2 Re w = 4 cos^2(Phi/2)", imp(unit, B(f == 2 + 2 * a)))
    det_x = (tt * tt - x * x - y * y - z * z)
    # C^2 = 4 det X / (tr X)^2 = det X / t^2; scaling X by f > 0 leaves it unchanged
    prove(t, "C^2 of f X equals C^2 of X for f > 0, t != 0 (C -> C for e^{i Phi} != -1)",
          imp(conj([B(f > 0), B(tt != 0), unit]), B((f * f * det_x) * (tt * tt) == (det_x) * (f * tt * f * tt))))
    # Phi = pi: closure 0; Lean concRatio(0) = 0 (x/0 = 0) vs concRatio(1) = 1 -- the printed C = 2|det J|/tr JJ^dag is 0/0
    t.check(find(t, "Phi = pi countermodel: J = 1, w = -1 gives closure 0 and C(1) = 1",
                 [B(a == -1), B(b == 0), B(f == 0)]) is not None, "flux at Phi = pi kills the closure")
    # C = 1 iff the closure is scalar (J a multiple of a unitary); C = 0 iff det = 0 (Hermitian closure t + x.sigma)
    prove(t, "C^2 = 1 iff the closure is scalar (x = 0), for t > 0",
          imp(B(tt > 0), iff(B(det_x == tt * tt), conj([B(x == 0), B(y == 0), B(z == 0)]))))


def check_bell(t: Tally) -> None:
    """CHSH: answer sheets give S = +-2, mixtures |S| <= 2; Tsirelson |S| <= 2 sqrt 2, attained iff b . b' = 0
    (M p.17; C p.16)."""
    aa, ab, ba, bb = (T(A(z3.Int(n))) for n in ("sA", "sA2", "sB", "sB2"))
    pm = conj([disj([B(v == 1), B(v == -1)]) for v in (aa, ab, ba, bb)])
    s = (aa * (ba - bb) + ab * (ba + bb))
    prove(t, "local answer sheet: S = (B - B') + A'(B + B') = +-2", imp(pm, disj([B(s == 2), B(s == -2)])))
    sheets = list(product((-1, 1), repeat=4))
    w = [T(A(z3.Real(f"w{k}"))) for k in range(16)]
    vals = [p * (r - q_) + p2 * (r + q_) for p, p2, r, q_ in sheets]
    smix = tsum([wi * v for v, wi in zip(vals, w)])
    refute(t, "convex mixtures of the 16 answer sheets: |S| <= 2",
           [B(wi >= 0) for wi in w] + [B(tsum(w) == 1), disj([B(smix > 2), B(smix < -2)])])
    # quantum: S = -a.(b - b') - a'.(b + b') over unit vectors of R^3
    av = treals("qa0 qa1 qa2")
    a2 = treals("qc0 qc1 qc2")
    bv = treals("qb0 qb1 qb2")
    b2 = treals("qd0 qd1 qd2")

    def dot(p: list[T], q_: list[T]) -> T:
        return (p[0] * q_[0] + p[1] * q_[1] + p[2] * q_[2])
    units = conj([B(dot(v, v) == 1) for v in (av, a2, bv, b2)])
    sq = (-dot(av, [(bv[i] - b2[i]) for i in range(3)]) - dot(a2, [(bv[i] + b2[i]) for i in range(3)]))
    # Tsirelson |S| <= 2 sqrt 2: asked directly (12 real variables) nlsat times out; split into
    #  (CS3) |a.w| <= |a||w| = |w| for unit a (instances w = b - b', w = b + b');
    #  (SUM) with x = a.(b - b'), y = a'.(b + b'), x^2 <= p^2, y^2 <= q^2, p^2 + q^2 = |b-b'|^2 + |b+b'|^2 = 4:
    #        S^2 = (x + y)^2 <= 8.
    cs3(t)
    prove(t, "|b - b'|^2 + |b + b'|^2 = 4 for unit b, b'",
          imp(conj([B(dot(bv, bv) == 1), B(dot(b2, b2) == 1)]),
              B((dot([(bv[i] - b2[i]) for i in range(3)], [(bv[i] - b2[i]) for i in range(3)])
                  + dot([(bv[i] + b2[i]) for i in range(3)], [(bv[i] + b2[i]) for i in range(3)])) == 4)))
    xs, ys, ps, qs = treals("tx ty tp tq")
    prove(t, "SUM: x^2 <= p^2, y^2 <= q^2, p^2 + q^2 = 4 => (x + y)^2 <= 8 (Tsirelson S^2 <= 8)",
          imp(conj([B(xs * xs <= ps * ps), B(ys * ys <= qs * qs), B(ps * ps + qs * qs == 4)]), B(((xs + ys) * (xs + ys)) <= 8)))
    r, p, q_ = treals("r2 pn qn")
    dd = dot(bv, b2)
    prove(t, "Tsirelson attained iff b . b' = 0: |b + b'| + |b - b'| = 2 sqrt 2 iff b . b' = 0 (unit b, b')",
          imp(conj([B(dot(bv, bv) == 1), B(dot(b2, b2) == 1), B(r > 0), B(r * r == 2), B(p >= 0), B(q_ >= 0),
                    B(p * p == 2 + 2 * dd), B(q_ * q_ == 2 - 2 * dd)]), iff(B(p + q_ == 2 * r), B(dd == 0))),
          timeout_ms=120000)
    # the stated configuration: b = e_x, b' = e_y, a = -(b - b')/sqrt 2, a' = -(b + b')/sqrt 2 gives S = 2 sqrt 2
    rinv = (r / 2)   # 1/sqrt 2 = sqrt 2 / 2
    zero = tq(0)
    one = tq(1)
    cfg = conj([B(bv[0] == one), B(bv[1] == zero), B(bv[2] == zero), B(b2[0] == zero), B(b2[1] == one), B(b2[2] == zero),
                B(av[0] == -rinv), B(av[1] == rinv), B(av[2] == zero), B(a2[0] == -rinv), B(a2[1] == -rinv), B(a2[2] == zero)])
    prove(t, "the stated configuration has unit settings and S = 2 sqrt 2",
          imp(conj([B(r > 0), B(r * r == 2), cfg]), conj([units, B(sq == 2 * r)])))
    t.check(find(t, "Tsirelson configuration exists", [B(r > 0), B(r * r == 2), cfg]) is not None, "the bound 2 sqrt 2 is attained")


def check_uniqueness_alpha(t: Tally) -> None:
    """Legend: alpha J = JJ^dag on J = 1 + lam n.sigma (|lam| = 1, |n| = 1) forces alpha = 2 and lam = +-1 (M p.17; C p.16)."""
    al, lr, li, n1, n2, n3 = treals("al lr li n1 n2 n3")
    lam: ZC = (lr, li)
    rn: ZM = (((n3, tq(0)), (n1, (-n2))), ((n1, n2), ((-n3), tq(0))))
    one: ZM = zconst(I2)
    j: ZM = tuple(tuple(zcadd(one[i][k], zcmul(lam, rn[i][k])) for k in range(2)) for i in range(2))  # type: ignore[assignment]  # tuple() of a generator is typed tuple[X, ...]; the shape is 2 x 2 by construction
    jj = zmm(j, zdg(j))
    aj: ZM = tuple(tuple(((al * j[i][k][0]), (al * j[i][k][1])) for k in range(2)) for i in range(2))  # type: ignore[assignment]  # as above
    hyp = conj([B(lr * lr + li * li == 1), B(n1 * n1 + n2 * n2 + n3 * n3 == 1), zeq(aj, jj)])
    prove(t, "alpha J = J J^dag forces alpha = 2 and lam in {1, -1}",
          imp(hyp, conj([B(al == 2), B(li == 0), disj([B(lr == 1), B(lr == -1)])])), timeout_ms=120000)
    t.check(find(t, "lam = 1 solution", [hyp, B(lr == 1)]) is not None and find(t, "lam = -1 solution", [hyp, B(lr == -1)]) is not None,
            "both solutions lam = +1 and lam = -1 exist (the identity alone does not select lam = -1)")
    t.check(find(t, "non-vacuity: without alpha J = JJ^dag other (alpha, lam) exist",
                 [B(lr * lr + li * li == 1), B(n1 * n1 + n2 * n2 + n3 * n3 == 1), B(li != 0)]) is not None,
            "non-vacuity: uniqueness")


def check_causal_paths(t: Tally) -> None:
    """On forward-directed causal paths no nonempty path closes (any strict order, lengths 1..8); the two-edge quiver
    s => t with phases 0 and 1 has only empty loops but its holonomy is not thin (M p.7; C p.6)."""
    ev = z3.DeclareSort("Event")
    lt = z3.Function("lt", ev, ev, z3.BoolSort())
    xa, xb, xc = z3.Consts("xa xb xc", ev)
    axioms = [z3.ForAll([xa], neg(B(lt(xa, xa)))),
              z3.ForAll([xa, xb, xc], imp(conj([B(lt(xa, xb)), B(lt(xb, xc))]), B(lt(xa, xc))))]
    for k in range(1, 9):
        ps = [z3.Const(f"pth{k}_{i}", ev) for i in range(k)]
        steps = [B(lt(ps[i], ps[(i + 1) % k])) for i in range(k)]
        refute(t, f"no closed forward causal path of length {k}", [B(ax) for ax in axioms] + steps)
    t.check(find(t, "non-vacuity: open forward paths exist", [B(ax) for ax in axioms] + [B(lt(xa, xb)), B(lt(xb, xc))]) is not None,
            "non-vacuity: causal paths")
    # two parallel edges s -> t with phases e^{i0} = 1 and e^{i1}; no loop exists, but the two parallel paths differ
    c1, s1, c2, s2 = treals("hc1 hs1 hc2 hs2")
    t.check(find(t, "s => t: two unit phases with different holonomy (not thin); s, t distinct so no nonempty loop",
                 [B(c1 * c1 + s1 * s1 == 1), B(c2 * c2 + s2 * s2 == 1), disj([B(c1 != c2), B(s1 != s2)]), B(lt(xa, xb))]
                 + [B(ax) for ax in axioms]) is not None, "cat_hol_loops_not_imp_thin countermodel")


def check_scope_and_transpose(t: Tally) -> None:
    """Existence claims the papers state: v^2 is not monotone in the real branch (Z = (0, i, 0, 0), offset 1/2: v^2 0 -> 3/4);
    tr(JJ^T) vanishes on a nonzero J; JJ^T need not be Hermitian; tr(JJ^dag) = 0 only at
    J = 0 (M p.5, 11, 12; C p.5, 10, 11)."""
    def vsq(z: list[tuple[Fraction, Fraction]]) -> Fraction:
        n2 = sum((a * a + b * b for a, b in z), Fraction(0))
        s = (sum((a * a - b * b for a, b in z), Fraction(0)), sum((2 * a * b for a, b in z), Fraction(0)))
        return 1 - (s[0] ** 2 + s[1] ** 2) / n2 ** 2
    z0 = [(Fraction(0), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(0), Fraction(0)), (Fraction(0), Fraction(0))]
    z1 = [(a + Fraction(1, 2), b) for a, b in z0]
    t.check(vsq(z0) == 0 and vsq(z1) == Fraction(3, 4), "cat_vsq_not_monotone witness re-checked: v^2 0 -> 3/4")
    zs = treals("zr0 zi0 zr1 zi1 zr2 zi2 zr3 zi3")
    rr = T(A(z3.Real("roff")))
    n2 = tsum([(zs[2 * k] * zs[2 * k] + zs[2 * k + 1] * zs[2 * k + 1]) for k in range(4)])
    sre = tsum([(zs[2 * k] * zs[2 * k] - zs[2 * k + 1] * zs[2 * k + 1]) for k in range(4)])
    sim = tsum([(2 * zs[2 * k] * zs[2 * k + 1]) for k in range(4)])
    zo = [(zs[k] + rr) if k % 2 == 0 else zs[k] for k in range(8)]
    n2o = tsum([(zo[2 * k] * zo[2 * k] + zo[2 * k + 1] * zo[2 * k + 1]) for k in range(4)])
    sreo = tsum([(zo[2 * k] * zo[2 * k] - zo[2 * k + 1] * zo[2 * k + 1]) for k in range(4)])
    simo = tsum([(2 * zo[2 * k] * zo[2 * k + 1]) for k in range(4)])
    # v^2(Z) < v^2(Z + r) <=> (sre^2 + sim^2) / n2^2 > (sreo^2 + simo^2) / n2o^2
    t.check(find(t, "adding a real offset can raise v^2 (Z3's own countermodel)",
                 [B(rr > 0), B(n2 > 0), B(((sre * sre + sim * sim) * n2o * n2o) > ((sreo * sreo + simo * simo) * n2 * n2))]) is not None,
            "v^2 not monotone in the real branch")
    j = zvar("tj")
    jt = (((j[0][0], j[1][0]), (j[0][1], j[1][1])))
    jjt = zmm(j, jt)
    tr_jjt = zcadd(jjt[0][0], jjt[1][1])
    nz = disj([B(v != 0) for v in zflat(j)])
    t.check(find(t, "tr(JJ^T) = 0 with J != 0", [nz, B(tr_jjt[0] == 0), B(tr_jjt[1] == 0)]) is not None, "tr(JJ^T) not definite")
    jjd = zmm(j, zdg(j))
    tr_jjd = zcadd(jjd[0][0], jjd[1][1])
    refute(t, "tr(JJ^dag) = 0 only at J = 0", [nz, B(tr_jjd[0] == 0)])
    t.check(find(t, "JJ^T not Hermitian", [neg(zeq(jjt, zdg(jjt)))]) is not None, "JJ^T leaves the Hermitian slice")


def main() -> None:
    t = Tally("fts_z3: Field Theoretic Self-Attention, Matrix_5 and Category_3")
    check_hom_spaces(t)
    check_effect_cone(t)
    check_kernels(t)
    check_spinor_form(t)
    check_invariant_quadratics(t)
    check_planes(t)
    check_flux_and_concurrence(t)
    check_bell(t)
    check_uniqueness_alpha(t)
    check_causal_paths(t)
    check_scope_and_transpose(t)
    finish(t, EXPECTED)


EXPECTED: int = 79


if __name__ == "__main__":
    main()
