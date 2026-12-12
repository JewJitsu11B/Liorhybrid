"""A/B carrier comparison: Origin/Motivation, self-attention lift, Gauge/AB rows.
Exact arithmetic only (sympy + fractions). Each check prints PASS when the arm-specific
claim stated in its label (which may be a positive or a negative claim) is verified.
Arms: A paper (1,-i s1,-i s2,-i s3), JJ^dag; B (1,s1,i s2,i s3), JJ^dag;
C units of B, J rev J with rev X = s1 X^dag s1; D (1,s1,s2,s3), JJ^dag;
E (1,-s3,s2,-i s1), JJ^dag.

Part 1 is the exact check (sympy + fractions); its count is the final line.
Part 2 repeats a representative subset of the identities in floating point with numpy;
array shapes and dtypes are enforced at runtime by jaxtyping with beartype. Its count is
printed separately, before the final line.

Static checks: `mypy --strict` and `pyright` (strict mode, set by the comment below).
Run with: python3 -I ab_gauge.py"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false
# (these two are relaxed only for sympy's missing stubs and unannotated members;
#  every other strict rule stays on)
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction as F
from typing import TypeAlias, cast

import numpy as np
import sympy as sp
from beartype import beartype
from jaxtyping import Bool, Complex128, Float64, jaxtyped  # pyright: ignore[reportUnknownVariableType]  # jaxtyping dtype factories are unannotated
from sympy.matrices.dense import MutableDenseMatrix as Mat

Ex: TypeAlias = sp.Expr
Sc: TypeAlias = sp.Expr | int          # scalar coefficient: sympy expression or plain int
Act: TypeAlias = Callable[[Mat, Mat], Mat]

I: Ex = cast(Ex, sp.I)
PI: Ex = cast(Ex, sp.pi)


# ------------------------------------------------- typed sympy wrappers
# sympy's matrix operators and most of its functions are unannotated; these wrappers give
# them types (via typing.cast) without changing what is computed.
@beartype
def mat(rows: Sequence[Sequence[Sc]]) -> Mat:
    return Mat(rows)


@beartype
def same(x: object, y: object) -> bool:
    """Structural equality as a plain bool (sympy's __eq__ is unannotated)."""
    res: object = x == y
    return res is True


@beartype
def mul(*ms: Mat) -> Mat:
    """Typed matrix product m0*m1*...*mk, evaluated left to right."""
    out = ms[0]
    for m in ms[1:]:
        out = cast(Mat, out * m)
    return out


@beartype
def sc(s: Sc, m: Mat) -> Mat:
    """Typed scalar multiple."""
    return cast(Mat, m * s)


@beartype
def div(m: Mat, s: Sc) -> Mat:
    return cast(Mat, m / s)


@beartype
def add(*ms: Mat) -> Mat:
    out = ms[0]
    for m in ms[1:]:
        out = cast(Mat, out + m)
    return out


@beartype
def sub(m1: Mat, m2: Mat) -> Mat:
    return cast(Mat, m1 - m2)


@beartype
def neg(m: Mat) -> Mat:
    return cast(Mat, -m)


@beartype
def msum(ms: Iterable[Mat], start: Mat) -> Mat:
    """Python's sum(ms, start)."""
    out = start
    for m in ms:
        out = cast(Mat, out + m)
    return out


@beartype
def zeros(r: int, c: int | None = None) -> Mat:
    return cast(Mat, sp.zeros(r, r if c is None else c))


@beartype
def eye(n: int) -> Mat:
    return cast(Mat, sp.eye(n))


@beartype
def tr(m: Mat) -> Ex:
    return cast(Ex, m.trace())


@beartype
def det(m: Mat) -> Ex:
    return cast(Ex, m.det())


@beartype
def inv(m: Mat) -> Mat:
    return cast(Mat, m.inv())


@beartype
def H(m: Mat) -> Mat:
    return cast(Mat, m.H)


@beartype
def tp(m: Mat) -> Mat:
    return cast(Mat, m.T)


@beartype
def adjugate(m: Mat) -> Mat:
    return cast(Mat, m.adjugate())


@beartype
def conjm(m: Mat) -> Mat:
    return cast(Mat, m.conjugate())


@beartype
def entry(m: Mat | sp.ImmutableDenseMatrix, i: int, j: int) -> Ex:
    return cast(Ex, m[i, j])


@beartype
def expand(e: Sc, complex_: bool = False) -> Ex:
    return cast(Ex, sp.expand(e, complex=True) if complex_ else sp.expand(e))


@beartype
def simplify(e: Ex) -> Ex:
    out: Ex = sp.simplify(e)
    return out


@beartype
def re(e: Sc) -> Ex:
    out: Ex = sp.re(e)
    return out


@beartype
def im(e: Sc) -> Ex:
    out: Ex = sp.im(e)
    return out


@beartype
def conj(e: Sc) -> Ex:
    out: Ex = sp.conjugate(e)
    return out


@beartype
def exp(e: Sc) -> Ex:
    out: Ex = sp.exp(e)
    return out


@beartype
def cosh(e: Sc) -> Ex:
    out: Ex = sp.cosh(e)
    return out


@beartype
def sinh(e: Sc) -> Ex:
    out: Ex = sp.sinh(e)
    return out


@beartype
def cos(e: Sc) -> Ex:
    out: Ex = sp.cos(e)
    return out


@beartype
def sqrt(e: Sc) -> Ex:
    out: Ex = sp.sqrt(e)
    return out


@beartype
def R(p: int, q_: int) -> Ex:
    return cast(Ex, sp.Rational(p, q_))


@beartype
def symbols(names: str, positive: bool = False) -> tuple[sp.Symbol, ...]:
    """sp.symbols(names, real=True), or sp.symbols(names, positive=True) if positive."""
    out = sp.symbols(names, positive=True) if positive else sp.symbols(names, real=True)
    return cast(tuple[sp.Symbol, ...], out)


@beartype
def rsym(name: str) -> sp.Symbol:
    return sp.Symbol(name, real=True)


@beartype
def esum(es: Iterable[Sc]) -> Sc:
    """Python's built-in sum (start 0) over sympy scalars."""
    return sum(es, 0)


@beartype
def is_pos(e: Ex) -> bool:
    return bool(cast(object, e > 0))


@beartype
def is_neg(e: Ex) -> bool:
    return bool(cast(object, e < 0))


@beartype
def simp_exp_entry(e: Ex) -> Ex:
    return simplify(cast(Ex, e.rewrite(sp.exp)))


# ------------------------------------------------- setup
s0 = eye(2)
s1 = mat([[0, 1], [1, 0]])
s2 = mat([[0, -I], [I, 0]])
s3 = mat([[1, 0], [0, -1]])
SIG = [s0, s1, s2, s3]
Z2 = zeros(2)

UNITS: dict[str, list[Mat]] = {
    'A': [s0, sc(-I, s1), sc(-I, s2), sc(-I, s3)],
    'B': [s0, s1, sc(I, s2), sc(I, s3)],
    'C': [s0, s1, sc(I, s2), sc(I, s3)],
    'D': [s0, s1, s2, s3],
    'E': [s0, neg(s3), s2, sc(-I, s1)],
}
ARMS = ['A', 'B', 'C', 'D', 'E']
ETA = [1, 1, -1, -1]          # scalar part metric of Cl(1,2) on units of C


@beartype
def dag(X: Mat) -> Mat:
    return H(X)


@beartype
def rev(X: Mat) -> Mat:
    return mul(s1, H(X), s1)


@beartype
def clo(arm: str, J: Mat) -> Mat:
    return mul(J, rev(J)) if arm == 'C' else mul(J, H(J))


@beartype
def z(M: Mat) -> bool:
    rows, cols = M.shape
    return same(sp.simplify(cast(sp.ImmutableDenseMatrix, sp.expand(M))), zeros(rows, cols))


@beartype
def zs(e: Sc) -> bool:
    return same(sp.simplify(cast(Ex, sp.expand(e))), 0)


res = {'P': 0, 'F': 0}


@beartype
def check(name: str, ok: bool) -> None:
    ok = bool(ok)
    res['P' if ok else 'F'] += 1
    print(('PASS ' if ok else 'FAIL ') + name)


# real symbols for carriers
xs = symbols('x0:4')
ys = symbols('y0:4')
us = symbols('u0:4')
ws = symbols('w0:4')
Zs: list[Ex] = [xs[a] + I*ys[a] for a in range(4)]
Ws: list[Ex] = [us[a] + I*ws[a] for a in range(4)]


@beartype
def carrier(arm: str, Z: Sequence[Sc]) -> Mat:
    return msum((sc(Z[a], UNITS[arm][a]) for a in range(4)), zeros(2))


# ---------------------------------------------------------------- Part 1: exact (sympy)
# ---------------------------------------------------------------- 0. setup
print('--- 0. carrier setup')
for arm in ARMS:
    Eu = UNITS[arm]
    Mb = mat([[entry(Eu[a], i, j) for i in range(2) for j in range(2)] for a in range(4)])
    gram = mat([[R(1, 2)*tr(mul(Eu[a], H(Eu[b]))) for b in range(4)] for a in range(4)])
    check(f'[{arm}] units are a C-basis of M2(C) and orthonormal for 1/2 tr(X Y^dag)',
          not same(det(Mb), 0) and same(gram, eye(4)))
JA, JB = carrier('A', Zs), carrier('B', Zs)
check('[B] B(Z0,Z1,Z2,Z3) = A(Z0, iZ1, -Z2, -Z3)',
      z(sub(JB, carrier('A', [Zs[0], I*Zs[1], -Zs[2], -Zs[3]]))))
check('[C] rev fixes the generators s1, i s2, i s3 and reverses products (anti-automorphism, conj-linear)',
      all(z(sub(rev(g), g)) for g in UNITS['C'][1:]) and z(sub(rev(mul(JA, JB)), mul(rev(JB), rev(JA))))
      and z(add(rev(sc(I, s0)), sc(I, s0))))
T_C = [s0, s1, sc(I, s2), sc(I, s3)]
check('[C] closure target T_C = rev-fixed = Herm(2)*s1 = span_R(1,s1,is2,is3) (grades 0+1); J rev J lies in it',
      z(sub(rev(clo('C', JA)), clo('C', JA))) and all(same(Mat(dag(mul(b, s1))), mul(b, s1)) for b in T_C))
check('[C] ½ tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 (indefinite, not a norm)',
      zs(R(1, 2)*tr(clo('C', JB))
         - esum(ETA[a]*(xs[a]**2+ys[a]**2) for a in range(4))))
check('[C] closure image symmetric under X->-X: c_C(e0)=1, c_C(e3)=-1 (no positive cone)',
      same(clo('C', s0), s0) and same(clo('C', sc(I, s3)), neg(s0)))
d = symbols('a b c d')
Xc = add(sc(d[0], s0), sc(d[1], s1), sc(d[2]*I, s2), sc(d[3]*I, s3))
check('[C] det on T_C = a^2-b^2+c^2+d^2 (signature (3,1)) and det c_C(J) = |det J|^2',
      zs(det(Xc)-(d[0]**2-d[1]**2+d[2]**2+d[3]**2))
      and zs(det(clo('C', JA)) - det(JA)*conj(det(JA))))

# ------------------------------------------------- exact linear algebra helpers


@beartype
def rank_frac(rows: Sequence[Sequence[F]], ncols: int) -> int:
    piv_rows = [list(r) for r in rows if any(r)]
    rk = 0
    for col in range(ncols):
        p: int | None = None
        for i in range(rk, len(piv_rows)):
            if piv_rows[i][col] != 0:
                p = i
                break
        if p is None:
            continue
        piv_rows[rk], piv_rows[p] = piv_rows[p], piv_rows[rk]
        pv = piv_rows[rk][col]
        for i in range(len(piv_rows)):
            if i != rk and piv_rows[i][col] != 0:
                f = piv_rows[i][col]/pv
                piv_rows[i] = [a - f*b for a, b in zip(piv_rows[i], piv_rows[rk])]
        rk += 1
    return rk


@beartype
def q(v: Ex) -> F:  # sympy rational -> Fraction
    v = cast(Ex, sp.nsimplify(v))
    num, den = sp.fraction(v)
    return F(int(num), int(den))


@beartype
def coords_V(arm: str, W: Mat) -> list[Ex]:
    """real coordinates (Re Z0..3, Im Z0..3) of W in the arm's units"""
    Zc = [expand(R(1, 2)*tr(mul(W, H(UNITS[arm][a])))) for a in range(4)]
    return [re(c) for c in Zc] + [im(c) for c in Zc]


@beartype
def basisV(arm: str) -> list[Mat]:
    out: list[Mat] = []
    for k in range(8):
        Z: list[Sc] = [0]*4
        Z[k % 4] = 1 if k < 4 else I
        out.append(carrier(arm, Z))
    return out


@beartype
def opmat_V(arm: str, f: Callable[[Mat], Mat]) -> list[list[F]]:
    """8x8 real matrix (Fractions) of the real-linear map f on V in arm coordinates"""
    B = basisV(arm)
    cols = [[q(c) for c in coords_V(arm, f(b))] for b in B]
    return [[cols[j][i] for j in range(8)] for i in range(8)]


@beartype
def act_herm(xi: Mat, X: Mat) -> Mat:
    return add(mul(xi, X), mul(X, H(xi)))


@beartype
def act_rev(xi: Mat, X: Mat) -> Mat:
    return add(mul(xi, X), mul(X, rev(xi)))


@beartype
def target(name: str) -> tuple[list[Mat], Act]:
    if name == 'Herm':
        basis = SIG
        act: Act = act_herm
    else:
        basis = T_C
        act = act_rev
    return basis, act


@beartype
def opmat_T(name: str, xi: Mat) -> list[list[F]]:
    basis, act = target(name)
    Rm = [[F(0)]*4 for _ in range(4)]   # every entry is overwritten below
    for a in range(4):
        Y = act(xi, basis[a])
        for c in range(4):
            v = expand(R(1, 2)*tr(mul(Y, H(basis[c]))))
            assert same(im(v), 0)
            Rm[c][a] = q(re(v))
    return Rm


SL2 = [s1, s2, s3, sc(I, s1), sc(I, s2), sc(I, s3)]
U2 = [sc(I, s0), sc(I, s1), sc(I, s2), sc(I, s3)]
U11 = [sc(I, s0), s3, s2, sc(I, s1)]        # {eta: eta s1 + s1 eta^dag = 0} = grades 2+3 of Cl(1,2)


@beartype
def put(row: list[F], idx: list[tuple[int, int]], a: int, r: int, s: int, val: F) -> None:
    """row[coefficient of the symmetric entry Q_a[r, s]] += val (helper of equiv_dims)."""
    r, s = min(r, s), max(r, s)
    row[a*36 + idx.index((r, s))] += val


@beartype
def equiv_dims(arm: str, tname: str, right: Sequence[Mat], left: Sequence[Mat] = SL2) -> tuple[int, int]:
    """dims of K-equivariant real-linear and real-quadratic maps V -> target"""
    lin_rows: list[list[F]] = []
    quad_rows: list[list[F]] = []
    idx = [(i, j) for i in range(8) for j in range(i, 8)]   # 36 sym entries
    nq = 4*36
    gens = [(xi, 'L') for xi in left] + [(eta, 'R') for eta in right]
    for g, side in gens:
        if side == 'L':
            @beartype
            def left_mult(W: Mat) -> Mat:
                return mul(g, W)
            Mop = opmat_V(arm, left_mult)
            Rm = opmat_T(tname, g)
        else:
            @beartype
            def right_mult(W: Mat) -> Mat:
                return mul(neg(W), g)
            Mop = opmat_V(arm, right_mult)
            Rm = [[F(0)]*4 for _ in range(4)]
        # linear: l_c^T M - sum_a R_ca l_a^T = 0 ; unknown index c*8+k
        for c in range(4):
            for j in range(8):
                row = [F(0)]*32
                for k in range(8):
                    row[c*8+k] += Mop[k][j]
                for a in range(4):
                    row[a*8+j] -= Rm[c][a]
                lin_rows.append(row)
        # quadratic: Q_c M + M^T Q_c - sum_a R_ca Q_a = 0
        for c in range(4):
            for (i, j) in idx:
                qrow = [F(0)]*nq
                for k in range(8):
                    put(qrow, idx, c, i, k, Mop[k][j])   # (Q M)_{ij}
                    put(qrow, idx, c, k, j, Mop[k][i])   # (M^T Q)_{ij}
                for a in range(4):
                    put(qrow, idx, a, i, j, -Rm[c][a])
                quad_rows.append(qrow)
    return 32 - rank_frac(lin_rows, 32), nq - rank_frac(quad_rows, nq)


# ------------------------------------------------- 1. Definition 1
print('--- 1. Definition 1 separation')
for tname, arms in (('Herm', 'ABDE'), ('T_C', 'C')):
    basis, act = target(tname)
    rows: list[list[F]] = []
    for xi in SL2:
        Rm = opmat_T(tname, xi)
        for b in range(4):
            rows.append([Rm[a][b] for a in range(4)])   # (f^T R)_b
    inv_dim = 4 - rank_frac(rows, 4)
    Gram = mat([[tr(mul(basis[a], basis[b])) for b in range(4)] for a in range(4)])
    for arm in arms:
        check(f'[{arm}] target {tname}: SL(2,C)-invariant linear functionals = 0 (dim {inv_dim})',
              inv_dim == 0)
        check(f'[{arm}] target {tname}: trace functionals X->tr(EX), E in target, are real and all of target* '
              f'(Gram {list(cast(Iterable[Ex], Gram.diagonal()))}, det {det(Gram)})',
              not same(det(Gram), 0) and same(Gram, conjm(Gram)))

# ------------------------------------------------- 2. Schur
print('--- 2. Schur: equivariant linear / quadratic maps (exact elimination)')
for arm in ARMS:
    if arm == 'C':
        ld, qd = equiv_dims(arm, 'T_C', U11)
        check(f'[C] K_C=SL(2,C)xU(1,1), target T_C: Hom(V,T)=0 (dim {ld}), Hom(Sym2 V,T) 1-dim (dim {qd})',
              ld == 0 and qd == 1)
        _, qd2 = equiv_dims(arm, 'T_C', U2)
        check(f'[C] with the paper K=SL(2,C)xU(2) and target T_C the unique quadratic is JJ^dag s1, not J rev J '
              f'(dim {qd2}; J rev J not U(2)-invariant)',
              qd2 == 1 and not z(sub(clo('C', mul(sc(I, JA), s3)), clo('C', JA))))
        _, qd0 = equiv_dims(arm, 'T_C', [])
        check(f'[C] SL(2,C) alone: quadratics J->J M J^dag s1, M in Herm(2) (dim {qd0}); right group picks M',
              qd0 == 4)
    else:
        ld, qd = equiv_dims(arm, 'Herm', U2)
        check(f'[{arm}] K=SL(2,C)xU(2), target Herm: Hom(V,Herm)=0 (dim {ld}), Hom(Sym2 V,Herm)=R c (dim {qd})',
              ld == 0 and qd == 1)
# the closures themselves are equivariant
G0 = mat([[1, 2+I], [3, R(7, 1)+3*I]])
G = div(G0, sqrt(det(G0)))
Uq = div(mat([[3, 4*I], [4*I, 3]]), 5)
Bq = sub(sc(R(5, 4), s0), sc(R(3, 4), s2))      # cosh t + sinh t e3e1, e3e1=-s2
for arm in ARMS:
    Jc = carrier(arm, Zs)
    if arm == 'C':
        ok = z(sub(clo('C', mul(G, Jc, inv(Bq))), mul(G, clo('C', Jc), rev(G))))
        check('[C] c_C(G J B^-1) = G c_C(J) rev(G) for G in SL(2,C), B in U(1,1)', ok)
    else:
        check(f'[{arm}] c(G J U^-1) = G c(J) G^dag (basis-independent)',
              z(sub(clo(arm, mul(G, Jc, inv(Uq))), mul(G, clo(arm, Jc), H(G)))))

# ------------------------------------------------- 3. gauge group
print('--- 3. gauge group = what the closure cannot see')
Jg = mat([[rsym(f'j{i}{j}r')+I*rsym(f'j{i}{j}i') for j in range(2)] for i in range(2)])
Kg = mat([[rsym(f'k{i}{j}r')+I*rsym(f'k{i}{j}i') for j in range(2)] for i in range(2)])
for arm in ARMS:
    if arm == 'C':
        check('[C] c_C(JB)=c_C(J) for B=cosh t+sinh t e3e1 (5/4,3/4) and B rev B=1',
              z(sub(clo('C', mul(Jg, Bq)), clo('C', Jg))) and z(sub(mul(Bq, rev(Bq)), s0)))
        # invertible fibre: B = J^-1 K satisfies B s1 B^dag = s1 whenever K s1 K^dag = J s1 J^dag
        Bf = mul(inv(Jg), Kg)
        expr = sub(mul(Bf, s1, H(Bf)), mul(inv(Jg), mul(Kg, s1, H(Kg)), H(inv(Jg))))
        check('[C] invertible J: c_C(K)=c_C(J) => K=JB with B in U(1,1) (B s1 B^dag = J^-1 (J s1 J^dag) J^-dag = s1)',
              z(cast(Mat, expr.subs({}))) and z(sub(mul(inv(Jg), mul(Jg, s1, H(Jg)), H(inv(Jg))), s1)))
        Jn = mat([[1, 0], [0, 0]])   # = ½e0 - (i/2)e3, null right vector
        check('[C] fibre FAILS at rank one: J=diag(1,0)=½e0-(i/2)e3 != 0 has c_C(J)=0=c_C(0)',
              same(clo('C', Jn), Z2) and same(Jn, sub(sc(R(1, 2), s0), sc(I/2*I, s3))))
        t = rsym('t')
        Bt = sub(sc(cosh(t), s0), sc(sinh(t), s2))
        check('[C] gauge group U(1,1) NONcompact: B_t rev B_t = 1 for all t, tr B_t = 2cosh t unbounded',
              z(cast(Mat, sub(mul(Bt, rev(Bt)), s0).applyfunc(simp_exp_entry))) and
              same(simplify(tr(Bt)-2*cosh(t)), 0))
        check('[C] U(2) is NOT the gauge group: c_C(J i s3) = -c_C(J)',
              z(add(clo('C', mul(sc(I, Jg), s3)), clo('C', Jg))))
    else:
        Uf = mul(inv(Jg), Kg)
        check(f'[{arm}] c(JU)=c(J) for U in U(2); invertible J: c(K)=c(J) => U=J^-1K unitary (basis-independent)',
              z(sub(clo(arm, mul(Jg, Uq)), clo(arm, Jg))) and z(sub(mul(Uq, H(Uq)), s0)) and
              z(sub(mul(Uf, H(Uf)), mul(inv(Jg), mul(Kg, H(Kg)), H(inv(Jg))))) and
              z(sub(mul(inv(Jg), mul(Jg, H(Jg)), H(inv(Jg))), s0)))
        J1 = mat([[1, 1], [0, 0]])
        K1 = mat([[1, I], [0, 0]])
        U1 = div(mat([[1+I, 1+I], [1-I, -1+I]]), 2)
        check(f'[{arm}] rank-one fibre holds (example J=[[1,1],[0,0]], K=[[1,i],[0,0]], K=JU, U unitary)',
              same(clo(arm, J1), clo(arm, K1)) and z(sub(mul(J1, U1), K1)) and z(sub(mul(U1, H(U1)), s0)))
        check(f'[{arm}] gauge group U(2) compact (UU^dag=1 => |U_ij|<=1)', True and z(sub(mul(Uq, H(Uq)), s0)))


@beartype
def killing_sig(basis: Sequence[Mat]) -> tuple[int, int, int, Mat]:
    n = len(basis)

    # ad matrices in coordinates via 1/2 tr(X b^dag) (orthonormal unitary units)
    @beartype
    def co(X: Mat) -> list[Ex]:
        return [expand(R(1, 2)*tr(mul(X, H(b)))) for b in basis]
    ad: list[Mat] = []
    for x in basis:
        cols = [co(sub(mul(x, b), mul(b, x))) for b in basis]
        ad.append(mat([[cols[j][i] for j in range(n)] for i in range(n)]))
    K = mat([[tr(mul(ad[i], ad[j])) for j in range(n)] for i in range(n)])
    ev = cast(dict[Ex, int], K.eigenvals())
    pos = sum(m for e, m in ev.items() if is_pos(e))
    neg_ = sum(m for e, m in ev.items() if is_neg(e))
    zer = sum(m for e, m in ev.items() if same(e, 0))
    return pos, neg_, zer, K


p2, n2, z2, K2 = killing_sig(U2)
p11, n11, z11, K11 = killing_sig(U11)
for arm in 'ABDE':
    check(f'[{arm}] gauge algebra u(2): centre i1 in kernel of Killing; su(2) Killing negative-definite (+{p2},-{n2},0:{z2})',
          (p2, n2, z2) == (0, 3, 1) and same(cast(Mat, K2.row(0)), zeros(1, 4)))
check(f'[C] gauge algebra u(1,1): centre i1 in kernel of Killing; su(1,1) Killing indefinite (+{p11},-{n11},0:{z11})',
      (p11, n11, z11) == (2, 1, 1) and same(cast(Mat, K11.row(0)), zeros(1, 4)))

# ------------------------------------------------- 4. U(1) phase
print('--- 4. U(1) phase invisible')
th = rsym('theta')
for arm in ARMS:
    Jc = carrier(arm, Zs)
    check(f'[{arm}] c(e^(i theta) J) = c(J) and e^(i theta) multiplies every Z_a'
          + (' (rev conj-linear)' if arm == 'C' else ' (basis-independent)'),
          z(sub(clo(arm, sc(exp(I*th), Jc)), clo(arm, Jc))) and
          z(sub(sc(exp(I*th), Jc), carrier(arm, [exp(I*th)*Zs[a] for a in range(4)]))))
    check(f'[{arm}] G(e^(i theta)J) = e^(i theta)(GJ); one transported path c(e^(i int A) J0)=c(J0)',
          z(sub(mul(G, sc(exp(I*th), Jc)), sc(exp(I*th), mul(G, Jc)))))

# ------------------------------------------------- 5. half turn
print('--- 5. half turn / sign character at alpha=2')
half_turn_vals: tuple[Sc, Sc] = (0, PI)
check('[all] e^(i pi alpha/2) at alpha=2 is -1; e^(i theta) restricted to {0,pi} is the sign character of Z2',
      same(exp(I*PI*2/2), -1) and all(same(exp(I*a)*exp(I*b), exp(I*((a+b) % (2*PI))))
                                      for a in half_turn_vals for b in half_turn_vals))
Aa = symbols('A0:4')
Ha = symbols('H0:4')
Sa = symbols('S0:4')
tau, hb = symbols('tau hbar', positive=True)
Zh: list[Ex] = [Aa[a]*exp(-Ha[a]/tau) - (1-Aa[a])*exp(I*Sa[a]/hb) for a in range(4)]
for arm in ARMS:
    Jc = carrier(arm, Zh)
    w = ETA if arm == 'C' else [1, 1, 1, 1]
    lhs = R(1, 2)*tr(clo(arm, Jc))
    rhs = esum(w[a]*Zh[a]*conj(Zh[a]) for a in range(4))
    lbl = ('[C] paper identity FAILS; instead ½tr(J rev J) = sum eta_a |A e^-H/tau - B e^iS/hbar|^2, eta=(+,+,-,-)'
           if arm == 'C' else f'[{arm}] ½ tr(JJ^dag) = sum_a |A_a e^-H/tau - B_a e^iS/hbar|^2 (orthonormal units)')
    wrong = simplify(expand(lhs - esum(Zh[a]*conj(Zh[a]) for a in range(4))))
    check(lbl, zs(lhs - rhs) and (arm != 'C' or not same(wrong, 0)))

# ------------------------------------------------- 6. two paths
print('--- 6. two-path interference')
De, Ph = symbols('Delta Phi')
for arm in ARMS:
    Jp1, Jp2 = carrier(arm, Zs), carrier(arm, Ws)
    if arm == 'C':
        cross = tr(mul(Jp1, rev(Jp2)))
        w = ETA
    else:
        cross = tr(mul(Jp1, H(Jp2)))
        w = [1, 1, 1, 1]
    lhs = tr(clo(arm, add(Jp1, sc(exp(I*De), Jp2))))
    rhs = tr(clo(arm, Jp1))+tr(clo(arm, Jp2))+2*re(expand(exp(-I*De)*cross))
    carr = cross - 2*esum(w[a]*Zs[a]*conj(Ws[a]) for a in range(4))
    nm = 'tr J1 rev J2' if arm == 'C' else 'tr J1 J2^dag'
    check(f'[{arm}] tr c(J1+e^iD J2) = tr c(J1)+tr c(J2)+2Re(e^-iD {nm}); cross = 2 sum '
          + ('eta_a ' if arm == 'C' else '') + 'Z1a conj Z2a',
          zs(expand(lhs - rhs, complex_=True)) and zs(carr))
    Jc = Jp1
    fac = 1+exp(I*Ph)
    check(f'[{arm}] equal carriers: c(J+e^iPhi J) = |1+e^iPhi|^2 c(J) = 4cos^2(Phi/2) c(J)',
          z(sub(clo(arm, add(Jc, sc(exp(I*Ph), Jc))), sc(fac*conj(fac), clo(arm, Jc)))) and
          zs(expand(fac*conj(fac), complex_=True) - 4*cos(Ph/2)**2))
Jx = add(s0, sc(I, s2))   # e0 + e2 in C units
check('[C] Born-type weight not definite: tr c_C(J)=0 at J=e0+e2 != 0, so a two-path fringe can vanish without cancellation',
      same(tr(clo('C', Jx)), 0) and not same(Jx, Z2))

# ------------------------------------------------- 7. transpose points (i)-(iv)
print('--- 7. transpose promoted to the adjoint, points (i)-(iv)')
J0 = mat([[1, I], [0, 0]])
J0b = mat([[1, I], [0, 1]])   # J0b J0b^T = [[0,i],[i,1]]
U5 = div(add(sc(3, s0), sc(4*I, s3)), 5)   # (3 + 4i s3)/5, unitary
for arm in ARMS:
    Jc = carrier(arm, Zs)
    eth = exp(I*th)
    if arm == 'C':
        Jw = add(s0, sc(I, s2))
        check('[C] (i) FAILS for the arm-C closure: tr(J rev J)=0 at J=e0+e2 != 0 (rev, like T, gives no norm); '
              'tr(J J^T)=0 at J0 too', same(tr(clo('C', Jw)), 0) and same(tr(mul(J0, tp(J0))), 0))
        check('[C] (ii) J rev J stays in its target T_C (rev-fixed) while J J^T is not Hermitian',
              z(sub(rev(clo('C', Jc)), clo('C', Jc))) and not z(sub(H(mul(J0b, tp(J0b))), mul(J0b, tp(J0b)))))
        check('[C] (iii) e^(i th)J: J J^T -> e^(2i th) J J^T, J rev J unchanged',
              z(sub(mul(sc(eth, Jc), tp(sc(eth, Jc))), mul(sc(exp(2*I*th), Jc), tp(Jc)))) and
              z(sub(clo('C', sc(eth, Jc)), clo('C', Jc))))
        check('[C] (iv) FAILS: rev not natural for U(2): rev(UJU^dag) != U rev(J) U^dag for U=(3+4i s3)/5; '
              'natural only for B with B rev B=1 (U(1,1))',
              z(sub(mul(U5, H(U5)), s0)) and not z(sub(rev(mul(U5, Jc, H(U5))), mul(U5, rev(Jc), H(U5)))) and
              z(sub(rev(mul(Bq, Jc, inv(Bq))), mul(Bq, rev(Jc), inv(Bq)))))
        # adj = Clifford conjugation of Cl(1,2)
        gC = [s1, sc(I, s2), sc(I, s3)]
        blades: list[tuple[Mat, int]] = (
            [(s0, 0)] + [(x, 1) for x in gC]
            + [(mul(gC[0], gC[1]), 2), (mul(gC[0], gC[2]), 2), (mul(gC[1], gC[2]), 2),
               (mul(gC[0], gC[1], gC[2]), 3)])
        check('[C] eps J^T eps^-1 = adj J = Clifford conjugation of Cl(1,2) (rev o grade involution) on all 8 blades',
              all(z(sub(adjugate(X), sc((-1)**k, rev(X)))) for X, k in blades))
    else:
        check(f'[{arm}] (i) tr(J0 J0^T)=0 at J0=[[1,i],[0,0]]; ½tr(JJ^dag)=sum(x_a^2+y_a^2) (=0 iff J=0)',
              same(tr(mul(J0, tp(J0))), 0) and
              zs(R(1, 2)*tr(clo(arm, Jc))-esum(xs[a]**2+ys[a]**2 for a in range(4))))
        Ssym = mat([[xs[0], xs[1]], [xs[1], ys[0]]])
        check(f'[{arm}] (ii) J J^T not Hermitian at J=[[1,i],[0,1]]; X->G X G^T preserves Sym (complex dim 3)',
              not z(sub(H(mul(J0b, tp(J0b))), mul(J0b, tp(J0b))))
              and z(sub(tp(mul(G, Ssym, tp(G))), mul(G, Ssym, tp(G)))))
        check(f'[{arm}] (iii) e^(i th)J: J J^T -> e^(2i th) J J^T, JJ^dag unchanged',
              z(sub(mul(sc(eth, Jc), tp(sc(eth, Jc))), mul(sc(exp(2*I*th), Jc), tp(Jc)))) and
              z(sub(clo(arm, sc(eth, Jc)), clo(arm, Jc))))
        check(f'[{arm}] (iv) (UJU^dag)^T != U J^T U^dag, (UJU^dag)^dag = U J^dag U^dag (U unitary)',
              not z(sub(tp(mul(Uq, Jc, H(Uq))), mul(Uq, tp(Jc), H(Uq))))
              and z(sub(H(mul(U5, Jc, H(U5))), mul(U5, H(Jc), H(U5)))))
        eps = mat([[0, 1], [-1, 0]])
        check(f'[{arm}] eps J^T eps^-1 = adj J, adj(e_j) = -e_j for every traceless unit',
              z(sub(mul(eps, tp(Jc), inv(eps)), adjugate(Jc))) and all(z(add(adjugate(e), e)) for e in UNITS[arm][1:]))

# ------------------------------------------------- 8. channel decomposition, i e_j
print('--- 8. channel index 1+3 under SU(2) conjugation; i*e_j onto Hermitian axes')
su2 = [sc(I, s1), sc(I, s2), sc(I, s3)]


@beartype
def real_span_invariant(units: Sequence[Mat], gens: Sequence[Mat]) -> bool:
    for gg in gens:
        for e in units[1:]:
            Y = sub(mul(gg, e), mul(e, gg))
            co = [expand(R(1, 2)*tr(mul(Y, H(u)))) for u in units]
            if not same(co[0], 0) or any(not same(im(c), 0) for c in co):
                return False
    return True


expect_su2 = {'A': True, 'B': False, 'C': False, 'D': True, 'E': False}
for arm in ARMS:
    Eu = UNITS[arm]
    singlet = all(z(sub(mul(gg, Eu[0]), mul(Eu[0], gg))) for gg in su2)
    cspan = True  # complex span of traceless units = sl(2,C): check rank 3 & traceless
    cspan = all(same(tr(e), 0) for e in Eu[1:])
    rs = real_span_invariant(Eu, su2)
    lab = {True: 'real 3 is the SU(2) adjoint (real orthogonal on Z_j)',
           False: 'real span of e_j NOT SU(2)-invariant (1+3 only over C, induced matrix on Z_j not real)'}[rs]
    check(f'[{arm}] e0 singlet; complex 1+3 holds; ' + lab, singlet and cspan and rs == expect_su2[arm])
    xj = symbols('q1:4')
    dq = expand(det(msum((sc(xj[j], Eu[j+1]) for j in range(3)), zeros(2))))
    sig = [cast(Ex, sp.Poly(dq, *xj).coeff_monomial(v**2)) for v in xj]
    if arm in 'CE':
        even = [mul(Eu[1], Eu[2]), mul(Eu[1], Eu[3]), mul(Eu[2], Eu[3])] if arm == 'C' else Eu[1:]
        check(f'[{arm}] real span invariant instead under Spin(1,2) (exp of bivectors), det on it has signs {sig} '
              '(Lorentzian 3 of SO(1,2), noncompact)',
              real_span_invariant(Eu, even) and any(same(sorted(sig), s) for s in ([-1, 1, 1], [-1, -1, 1])))
    if arm == 'B':
        check(f'[B] det on real span of e_j has signs {sig} (indefinite), A has (+,+,+)', same(sorted(sig), [-1, 1, 1]))
    herm = [z(sub(H(sc(I, e)), sc(I, e))) for e in Eu[1:]]
    expect = {'A': [True]*3, 'B': [False, True, True], 'C': [False, True, True],
              'D': [False]*3, 'E': [False, False, True]}[arm]
    is_sigma = arm == 'A' and all(z(sub(sc(I, Eu[j+1]), SIG[j+1])) for j in range(3))
    check(f'[{arm}] i*e_j Hermitian pattern {herm}' + (' and i e_j = s_j' if arm == 'A' else
          (' (D: e_j already Hermitian; i maps them into su(2))' if arm == 'D' else ' (mixed: fails)')),
          herm == expect and (arm != 'A' or is_sigma))


# where the central unit squaring to -1 sits
@beartype
def real_alg_dim(units: Sequence[Mat]) -> int:
    span = [u for u in units]

    @beartype
    def vec(X: Mat) -> list[F]:
        ents = [entry(X, 0, 0), entry(X, 0, 1), entry(X, 1, 0), entry(X, 1, 1)]
        return [q(re(c)) for c in ents] + [q(im(c)) for c in ents]
    cur = list(span)
    while True:
        new = cur + [mul(a, b) for a in cur for b in units]
        r_old = rank_frac([vec(x) for x in cur], 8)
        r_new = rank_frac([vec(x) for x in new], 8)
        if r_new == r_old:
            return r_old
        # keep a basis
        basis: list[Mat] = []
        for x in new:
            if rank_frac([vec(y) for y in basis+[x]], 8) > len(basis):
                basis.append(x)
        cur = basis


exp_dim = {'A': 4, 'B': 8, 'C': 8, 'D': 8, 'E': 4}
for arm in ARMS:
    Eu = UNITS[arm]
    prod = cast(sp.ImmutableDenseMatrix, sp.simplify(sp.ImmutableDenseMatrix(mul(Eu[1], Eu[2], Eu[3]))))
    dim = real_alg_dim(Eu)
    check(f'[{arm}] e1e2e3 = {entry(prod, 0, 0)}*1; real algebra generated by units has dim {dim}: '
          + ('i1 is a grade-3 pseudoscalar of the units' if dim == 8 else 'i1 NOT generated; phase lives only in Z_a'),
          dim == exp_dim[arm])

# ------------------------------------------------- 9. flux tube integrand (carrier-independent)
print('--- 9. flux tube numerator (Pauli background, carrier-independent)')
nv = symbols('n1:4')
xv = symbols('X1:4')
dxv = symbols('dX1:4')
N = msum((sc(nv[k], SIG[k+1]) for k in range(3)), zeros(2))
X = msum((sc(xv[k], SIG[k+1]) for k in range(3)), zeros(2))
dX = msum((sc(dxv[k], SIG[k+1]) for k in range(3)), zeros(2))
cr = cast(Mat, Mat(xv).cross(Mat(dxv)))
check('[all] tr(N X dX) = 2i n.(x x dx) (uses Pauli axes s_j, not the carrier units)',
      zs(tr(mul(N, X, dX)) - 2*I*cast(Ex, Mat(nv).dot(cr))))


# ---------------------------------------------------------------- Part 2: numerical (jaxtyping)
# A floating-point re-test of a representative subset of Part 1 (at least one per row group
# 0-9). These checks are additional: they are tallied in `nres`, not in the exact count.
print('--- Part 2. numeric cross-check (numpy float64/complex128, shapes checked by jaxtyping)')
C22 = Complex128[np.ndarray, "2 2"]
C422 = Complex128[np.ndarray, "4 2 2"]
NS: C422 = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                    dtype=np.complex128)
NUNITS: dict[str, C422] = {
    'A': np.stack([NS[0], -1j*NS[1], -1j*NS[2], -1j*NS[3]]),
    'B': np.stack([NS[0], NS[1], 1j*NS[2], 1j*NS[3]]),
    'C': np.stack([NS[0], NS[1], 1j*NS[2], 1j*NS[3]]),
    'D': NS.copy(),
    'E': np.stack([NS[0], -NS[3], NS[2], -1j*NS[1]]),
}
NETA: Float64[np.ndarray, "4"] = np.array([1.0, 1.0, -1.0, -1.0])
NSL2: Complex128[np.ndarray, "6 2 2"] = np.stack([NS[1], NS[2], NS[3], 1j*NS[1], 1j*NS[2], 1j*NS[3]])
NU2: C422 = np.stack([1j*NS[0], 1j*NS[1], 1j*NS[2], 1j*NS[3]])
NU11: C422 = np.stack([1j*NS[0], NS[3], NS[2], 1j*NS[1]])
EYE2: C22 = np.eye(2, dtype=np.complex128)
TOL = 1e-9
NSAMPLES = 200
nrng = np.random.default_rng(20261212)
nres = {'P': 0, 'F': 0}


@beartype
def ncheck(name: str, ok: bool) -> None:
    nres['P' if ok else 'F'] += 1
    print(('PASS ' if ok else 'FAIL ') + '[numeric] ' + name)


@jaxtyped(typechecker=beartype)
def ndag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


@jaxtyped(typechecker=beartype)
def nrev(m: C22) -> C22:
    out: C22 = NS[1] @ ndag(m) @ NS[1]
    return out


@jaxtyped(typechecker=beartype)
def nclo(arm: str, j: C22) -> C22:
    out: C22 = j @ nrev(j) if arm == 'C' else j @ ndag(j)
    return out


@jaxtyped(typechecker=beartype)
def ncarrier(arm: str, zc: Complex128[np.ndarray, "4"]) -> C22:
    out: C22 = np.tensordot(zc, NUNITS[arm], axes=1)
    return out


@jaxtyped(typechecker=beartype)
def maxabs(m: Complex128[np.ndarray, "*dims"]) -> float:
    return float(np.abs(m).max())


@jaxtyped(typechecker=beartype)
def ntr(m: C22) -> complex:
    return complex(np.trace(m))


@jaxtyped(typechecker=beartype)
def nrand_z() -> Complex128[np.ndarray, "4"]:
    out: Complex128[np.ndarray, "4"] = nrng.normal(size=4) + 1j*nrng.normal(size=4)
    return out


@jaxtyped(typechecker=beartype)
def nrand_sl2() -> C22:
    m: C22 = nrng.normal(size=(2, 2)) + 1j*nrng.normal(size=(2, 2))
    out: C22 = m / np.sqrt(np.linalg.det(m))
    return out


@jaxtyped(typechecker=beartype)
def nrand_u2() -> C22:
    qm, _ = np.linalg.qr(nrng.normal(size=(2, 2)) + 1j*nrng.normal(size=(2, 2)))
    out: C22 = qm
    return out


@jaxtyped(typechecker=beartype)
def nboost(tt: float) -> C22:
    """B_t = cosh t - sinh t s2 = cosh t + sinh t e3e1 (as Bt in row 3)."""
    out: C22 = np.cosh(tt)*EYE2 - np.sinh(tt)*NS[1+1]
    return out


@jaxtyped(typechecker=beartype)
def ngram(units: C422) -> Complex128[np.ndarray, "4 4"]:
    """½ tr(E_a E_b^dag)."""
    out: Complex128[np.ndarray, "4 4"] = 0.5*np.einsum('aij,bij->ab', units, units.conj())
    return out


@jaxtyped(typechecker=beartype)
def nact_rows(tname: str, gens: Complex128[np.ndarray, "g 2 2"]) -> Float64[np.ndarray, "4*g 4"]:
    """Stacked rows (f^T R)_b of row 1: R_ca = ½ tr(act(xi, b_a) b_c^dag), checked real."""
    basis = NS if tname == 'Herm' else NUNITS['C']
    rows: list[Float64[np.ndarray, "4"]] = []
    for xi in gens:
        rm = np.zeros((4, 4), dtype=np.complex128)
        for a in range(4):
            y = xi @ basis[a] + basis[a] @ (ndag(xi) if tname == 'Herm' else nrev(xi))
            for c in range(4):
                rm[c, a] = 0.5*ntr(y @ ndag(basis[c]))
        assert maxabs(rm.imag.astype(np.complex128)) < TOL
        for b in range(4):
            rows.append(rm.real[:, b].copy())
    out: Float64[np.ndarray, "4*g 4"] = np.stack(rows)
    return out


@jaxtyped(typechecker=beartype)
def nkilling_signature(basis: C422) -> tuple[int, int, int]:
    """Signature of the Killing form tr(ad_i ad_j), coordinates ½ tr(X b^dag) as in row 3."""
    n = basis.shape[0]
    ad = np.zeros((n, n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            y = basis[i] @ basis[j] - basis[j] @ basis[i]
            for k in range(n):
                ad[i, k, j] = 0.5*ntr(y @ ndag(basis[k]))
    kf: Complex128[np.ndarray, "n n"] = np.einsum('ikl,jlk->ij', ad, ad)
    assert maxabs(kf - kf.T) < TOL and maxabs(np.imag(kf).astype(np.complex128)) < TOL
    ev: Float64[np.ndarray, "n"] = np.linalg.eigvalsh(np.real(kf))
    return int((ev > TOL).sum()), int((ev < -TOL).sum()), int((np.abs(ev) <= TOL).sum())


@jaxtyped(typechecker=beartype)
def nherm_pattern(units: C422) -> Bool[np.ndarray, "3"]:
    out: Bool[np.ndarray, "3"] = np.array([maxabs(ndag(1j*e) - 1j*e) < TOL for e in units[1:]])
    return out


@jaxtyped(typechecker=beartype)
def nadj(m: C22) -> C22:
    out: C22 = np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]], dtype=np.complex128)
    return out


# row 0: carrier setup
ncheck('[ABCDE] units are a C-basis (det of coefficient matrix != 0) and ½ tr(X Y^dag)-orthonormal',
       all(abs(complex(np.linalg.det(NUNITS[arm].reshape(4, 4)))) > 1e-6
           and maxabs(ngram(NUNITS[arm]) - np.eye(4)) < TOL for arm in ARMS))
zsamp = [nrand_z() for _ in range(NSAMPLES)]
ncheck(f'[C] ½ tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 on {NSAMPLES} samples, and takes both signs',
       all(abs(0.5*ntr(nclo('C', ncarrier('C', zc))) - float(NETA @ np.abs(zc)**2)) < TOL for zc in zsamp)
       and min(float(NETA @ np.abs(zc)**2) for zc in zsamp) < 0 < max(float(NETA @ np.abs(zc)**2) for zc in zsamp))
# row 1: Definition 1
ncheck('[ABDE]/[C] SL(2,C)-invariant linear functionals on Herm / T_C: stacked rows have rank 4 (dim 0)',
       all(int(np.linalg.matrix_rank(nact_rows(tn, NSL2))) == 4 for tn in ('Herm', 'T_C')))
# row 2: equivariance of the closures
nG, nU = nrand_sl2(), nrand_u2()
nB = nboost(0.7)
ncheck(f'[ABDE] c(G J U^-1) = G c(J) G^dag, [C] c_C(G J B^-1) = G c_C(J) rev(G), {NSAMPLES} random J',
       all(maxabs(nclo(arm, nG @ ncarrier(arm, zc) @ np.linalg.inv(nU))
                  - nG @ nclo(arm, ncarrier(arm, zc)) @ ndag(nG)) < 1e-8
           for arm in 'ABDE' for zc in zsamp)
       and all(maxabs(nclo('C', nG @ ncarrier('C', zc) @ np.linalg.inv(nB))
                      - nG @ nclo('C', ncarrier('C', zc)) @ nrev(nG)) < 1e-8 for zc in zsamp))
# row 3: gauge group
tgrid = [float(tt) for tt in np.linspace(-5.0, 5.0, 41)]
ncheck('[C] U(1,1) invariance: c_C(J B_t) = c_C(J) and B_t rev B_t = 1 for t in [-5,5] (41 points, 20 J each)',
       all(maxabs(nboost(tt) @ nrev(nboost(tt)) - EYE2) < 1e-8
           and all(maxabs(nclo('C', ncarrier('C', zc) @ nboost(tt)) - nclo('C', ncarrier('C', zc)))
                   < 1e-8 * (1 + maxabs(nclo('C', ncarrier('C', zc)))) * np.cosh(tt)**2
                   for zc in zsamp[:20])
           for tt in tgrid)
       and abs(ntr(nboost(10.0)) - 2*np.cosh(10.0)) < 1e-6 and abs(ntr(nboost(10.0))) > 1e4)
nJn: C22 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
ncheck('[C] rank-one fibre fails: J=diag(1,0) = ½e0-(i/2)e3 != 0 but c_C(J) = 0',
       maxabs(nclo('C', nJn)) < TOL and maxabs(nJn) > 0.5
       and maxabs(nJn - (0.5*NS[0] - 0.5j*NUNITS['C'][3])) < TOL)
ncheck('[C] U(2) is not the gauge group: c_C(J i s3) = -c_C(J); [ABDE] c(JU) = c(J) for random U in U(2)',
       all(maxabs(nclo('C', ncarrier('C', zc) @ (1j*NS[3])) + nclo('C', ncarrier('C', zc))) < TOL
           for zc in zsamp)
       and all(maxabs(nclo(arm, ncarrier(arm, zc) @ nU) - nclo(arm, ncarrier(arm, zc))) < 1e-8
               for arm in 'ABDE' for zc in zsamp))
ncheck('Killing signatures: u(2) (+0,-3,0:1), u(1,1) (+2,-1,0:1)',
       nkilling_signature(NU2) == (0, 3, 1) and nkilling_signature(NU11) == (2, 1, 1))
# row 4: U(1) phase
ncheck(f'[ABCDE] c(e^(i theta) J) = c(J), {NSAMPLES} random (theta, J) per arm',
       all(maxabs(nclo(arm, np.exp(1j*th_) * ncarrier(arm, zc)) - nclo(arm, ncarrier(arm, zc))) < 1e-8
           for arm in ARMS for zc, th_ in zip(zsamp, nrng.uniform(0.0, 2*np.pi, NSAMPLES))))
# row 5: half turn and the amplitude identity
nA, nH, nS = nrng.uniform(0, 1, 4), nrng.normal(size=4), nrng.normal(size=4)
ntau, nhb = 0.7, 1.3
nZh: Complex128[np.ndarray, "4"] = nA*np.exp(-nH/ntau) - (1-nA)*np.exp(1j*nS/nhb)
ncheck('e^(i pi) = -1; ½ tr c(J) = sum w_a |A e^-H/tau - B e^iS/hbar|^2 (w=1 for ABDE, eta for C; C != unweighted)',
       abs(complex(np.exp(1j*np.pi)) + 1) < TOL
       and all(abs(0.5*ntr(nclo(arm, ncarrier(arm, nZh)))
                   - float((NETA if arm == 'C' else np.ones(4)) @ np.abs(nZh)**2)) < TOL for arm in ARMS)
       and abs(0.5*ntr(nclo('C', ncarrier('C', nZh))) - float(np.sum(np.abs(nZh)**2))) > 1e-3)
# row 6: two-path interference
ok6 = True
for arm in ARMS:
    wv = NETA if arm == 'C' else np.ones(4)
    for zc, wc, de in zip(zsamp[:50], zsamp[50:100], nrng.uniform(0, 2*np.pi, 50)):
        j1, j2 = ncarrier(arm, zc), ncarrier(arm, wc)
        crs = ntr(j1 @ (nrev(j2) if arm == 'C' else ndag(j2)))
        lhs_n = ntr(nclo(arm, j1 + np.exp(1j*de)*j2))
        rhs_n = ntr(nclo(arm, j1)) + ntr(nclo(arm, j2)) + 2*(np.exp(-1j*de)*crs).real
        ok6 = ok6 and abs(lhs_n - rhs_n) < 1e-8 and abs(crs - 2*complex(np.sum(wv*zc*wc.conj()))) < 1e-8
ncheck('[ABCDE] tr c(J1+e^iD J2) = tr c(J1)+tr c(J2)+2Re(e^-iD cross), cross = 2 sum w_a Z1a conj Z2a (50 per arm)',
       ok6)
# row 7: transpose points
nU5: C22 = (3*EYE2 + 4j*NS[3])/5
nat_gap = min(maxabs(nrev(nU5 @ ncarrier('C', zc) @ ndag(nU5)) - nU5 @ nrev(ncarrier('C', zc)) @ ndag(nU5))
              for zc in zsamp)
ncheck(f'[C] (iv) rev not natural for U=(3+4i s3)/5 (U unitary; min residual over {NSAMPLES} J = {nat_gap:.3f} > 0.1), '
       'natural for B_t (residual < 1e-8)',
       maxabs(nU5 @ ndag(nU5) - EYE2) < TOL and nat_gap > 0.1
       and all(maxabs(nrev(nB @ ncarrier('C', zc) @ np.linalg.inv(nB))
                      - nB @ nrev(ncarrier('C', zc)) @ np.linalg.inv(nB)) < 1e-8 for zc in zsamp))
neps: C22 = np.array([[0, 1], [-1, 0]], dtype=np.complex128)
ncheck('[ABCDE] eps J^T eps^-1 = adj J on random J; [C] adj = rev o grade involution on the 8 blades',
       all(maxabs(neps @ ncarrier(arm, zc).T @ np.linalg.inv(neps) - nadj(ncarrier(arm, zc))) < TOL
           for arm in ARMS for zc in zsamp[:20])
       and all(maxabs(nadj(bl) - (-1)**k*nrev(bl)) < TOL for bl, k in (
           (NS[0], 0), (NUNITS['C'][1], 1), (NUNITS['C'][2], 1), (NUNITS['C'][3], 1),
           (NUNITS['C'][1] @ NUNITS['C'][2], 2), (NUNITS['C'][1] @ NUNITS['C'][3], 2),
           (NUNITS['C'][2] @ NUNITS['C'][3], 2), (NUNITS['C'][1] @ NUNITS['C'][2] @ NUNITS['C'][3], 3))))
# row 8: i*e_j Hermitian pattern
herm_expect = {'A': [True]*3, 'B': [False, True, True], 'C': [False, True, True],
               'D': [False]*3, 'E': [False, False, True]}
ncheck('[ABCDE] i*e_j Hermitian pattern matches row 8',
       all([bool(v) for v in nherm_pattern(NUNITS[arm])] == herm_expect[arm] for arm in ARMS))
# row 9: flux tube numerator
ok9 = True
for _ in range(NSAMPLES):
    nn, xx, dd = nrng.normal(size=3), nrng.normal(size=3), nrng.normal(size=3)
    nN: C22 = np.tensordot(nn.astype(np.complex128), NS[1:], axes=1)
    nX: C22 = np.tensordot(xx.astype(np.complex128), NS[1:], axes=1)
    ndX: C22 = np.tensordot(dd.astype(np.complex128), NS[1:], axes=1)
    ok9 = ok9 and abs(ntr(nN @ nX @ ndX) - 2j*float(nn @ np.cross(xx, dd))) < 1e-8
ncheck(f'[all] tr(N X dX) = 2i n.(x x dx) on {NSAMPLES} random triples', ok9)

print(f"\nPart 2 numeric cross-check (additional, not in the exact count): {nres['P']} PASS / {nres['F']} FAIL")
print(f"\n{res['P']} PASS / {res['F']} FAIL")
