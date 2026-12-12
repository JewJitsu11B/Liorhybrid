"""A/B carrier comparison: Lorentz / Killing / dictionary rows, arms A-E.

Part 1 is exact sympy.  Each check states an arm-specific claim (true or false);
PASS = the stated claim was verified as stated (a stated FAILURE verified by an
exact counterexample also counts as PASS).

Part 2 re-tests a representative subset of the Part 1 identities (at least one per
row group R0-R11) in floating point with numpy.  Array shapes and dtypes are enforced
at runtime by jaxtyping with beartype.  Part 2 is counted separately and does not
enter the Part 1 total printed on the last line.

Static checks: `mypy --strict` and `pyright` (strict mode, set by the comment below).
Run with: python3 -I ab_lorentz.py
"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false
# (these two are relaxed only because sympy ships no stubs and leaves many members
#  unannotated; every other strict rule stays on)
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias, cast

import numpy as np
import numpy.typing as npt
import sympy as sp
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped  # pyright: ignore[reportUnknownVariableType]  # jaxtyped's `typechecker` parameter is unannotated in jaxtyping
from sympy.matrices import MatrixBase
from sympy.matrices.dense import MutableDenseMatrix as Mat

Scalar: TypeAlias = sp.Expr | int
MatFn: TypeAlias = Callable[[Mat], Mat]

I_ = cast(sp.Expr, sp.I)


# ---------------------------------------------------------------- typed sympy helpers
# sympy's operator overloads and most Matrix members are unannotated; these wrappers
# give each operation a precise type without changing what is computed.

@beartype
def mat(rows: Sequence[Sequence[Scalar]]) -> Mat:
    return Mat([list(r) for r in rows])


@beartype
def mat_fn(nr: int, nc: int, f: Callable[[int, int], object]) -> Mat:
    return Mat(nr, nc, f)


@beartype
def col(entries: Sequence[Scalar]) -> Mat:
    return Mat(list(entries))


@beartype
def mul(*ms: Mat) -> Mat:
    """Typed matrix product (left to right)."""
    out = ms[0]
    for m in ms[1:]:
        out = cast(Mat, out * m)
    return out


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
def sc(s: Scalar, m: Mat) -> Mat:
    """Typed scalar multiple."""
    return cast(Mat, m * s)


@beartype
def ent(m: Mat, i: int, j: int) -> sp.Expr:
    return cast(sp.Expr, m[i, j])


@beartype
def entries(m: Mat) -> list[sp.Expr]:
    """Flat row-major entries (same order as iterating the matrix)."""
    return [ent(m, i, j) for i in range(m.rows) for j in range(m.cols)]


@beartype
def tr(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.trace())


@beartype
def det(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.det())


@beartype
def dag(m: Mat) -> Mat:
    return cast(Mat, m.H)


@beartype
def transpose(m: Mat) -> Mat:
    return cast(Mat, m.T)


@beartype
def inv(m: Mat) -> Mat:
    return cast(Mat, m.inv())


@beartype
def ex(e: Scalar) -> sp.Expr:
    return cast(sp.Expr, sp.expand(e))


@beartype
def simp(e: Scalar) -> sp.Expr:
    return sp.simplify(sp.sympify(e))


@beartype
def simp_mat(m: Mat) -> MatrixBase:
    """sympy.simplify on a matrix returns an immutable matrix, hence the base-class type."""
    # sympy annotates simplify(expr: Basic) but it also accepts matrices
    return cast(MatrixBase, sp.simplify(cast(sp.Basic, m)))


@beartype
def same(x: object, y: object) -> bool:
    """Structural equality as a plain bool (sympy's __eq__ is unannotated)."""
    res: object = x == y
    return res is True


@beartype
def truth(r: object) -> bool:
    """Truth value of a sympy relational / boolean (as `bool(...)` or `and` would take it)."""
    return bool(r)


@beartype
def gt(e: Scalar, v: Scalar) -> bool:
    """bool(e > v); sympy's comparison operators are unannotated."""
    res = cast(object, e > v)
    return truth(res)


@beartype
def lt(e: Scalar, v: Scalar) -> bool:
    res = cast(object, e < v)
    return truth(res)


@beartype
def ge(e: Scalar, v: Scalar) -> bool:
    res = cast(object, e >= v)
    return truth(res)


@beartype
def symbols(names: str, real: bool = False) -> tuple[sp.Symbol, ...]:
    if real:
        return cast(tuple[sp.Symbol, ...], sp.symbols(names, real=True))
    return cast(tuple[sp.Symbol, ...], sp.symbols(names))


@beartype
def esum(terms: Sequence[Scalar]) -> sp.Expr:
    return sp.Add(*terms)


# ---------------------------------------------------------------- tally
@dataclass
class Tally:
    results: list[bool] = field(default_factory=lambda: list[bool]())

    @beartype
    def check(self, name: str, ok: bool) -> None:
        self.results.append(ok)
        print(("PASS " if ok else "FAIL ") + name)

    @beartype
    def counts(self) -> tuple[int, int]:
        n = sum(self.results)
        return n, len(self.results) - n


RES = Tally()       # Part 1 (exact) -- the baseline count
NRES = Tally()      # Part 2 (numeric cross-check) -- reported separately


@beartype
def check(name: str, ok: bool) -> None:
    RES.check(name, ok)


@beartype
def Z0(M: Mat) -> bool:  # exact zero test
    return all(same(simp(ex(x)), 0) for x in entries(M))


s0: Mat = cast(Mat, sp.eye(2))
s1 = mat([[0, 1], [1, 0]])
s2 = mat([[0, -I_], [I_, 0]])
s3 = mat([[1, 0], [0, -1]])
SIG = [s0, s1, s2, s3]
ZERO2: Mat = cast(Mat, sp.zeros(2))
ZERO4: Mat = cast(Mat, sp.zeros(4))
ID2: Mat = cast(Mat, sp.eye(2))
ID4: Mat = cast(Mat, sp.eye(4))


@beartype
def adj(M: Mat) -> Mat:
    return mat([[ent(M, 1, 1), -ent(M, 0, 1)], [-ent(M, 1, 0), ent(M, 0, 0)]])


eps = mat([[0, 1], [-1, 0]])


@beartype
def revC(M: Mat) -> Mat:  # Cl(1,2) reversion = Ad(sigma1) o dagger
    return mul(s1, dag(M), s1)


UNITS: dict[str, list[Mat]] = {
    'A': [s0, sc(-I_, s1), sc(-I_, s2), sc(-I_, s3)],
    'B': [s0, s1, sc(I_, s2), sc(I_, s3)],
    'C': [s0, s1, sc(I_, s2), sc(I_, s3)],
    'D': [s0, s1, s2, s3],
    'E': [s0, sc(-1, s3), s2, sc(-I_, s1)],
}


@beartype
def clos_dag(J: Mat) -> Mat:
    return mul(J, dag(J))


@beartype
def clos_rev(J: Mat) -> Mat:
    return mul(J, revC(J))


CLOS: dict[str, MatFn] = {k: clos_dag for k in 'ABDE'}
CLOS['C'] = clos_rev
ARMS = 'ABCDE'

a = symbols('a0:4', real=True)
b = symbols('b0:4', real=True)
Zs: list[sp.Expr] = [a[k] + I_ * b[k] for k in range(4)]
z = symbols('z0:4')   # complex (generic) symbols for complex-bilinear identities


@beartype
def carrier(arm: str, Z: Sequence[Scalar]) -> Mat:
    return add(ZERO2, *[sc(Z[k], UNITS[arm][k]) for k in range(4)])


@beartype
def herm_coords(X: Mat) -> list[sp.Expr]:  # X = t + x.sigma (X Hermitian) -> (t,x,y,z)
    return [simp(tr(mul(X, S)) / 2) for S in SIG]


@beartype
def real_sig(Q: sp.Expr, vars_: Sequence[sp.Symbol]) -> tuple[int, int]:
    H = cast(Mat, cast(Mat, sp.hessian(Q, list(vars_))) / 2)
    ev = cast(dict[sp.Expr, int], H.eigenvals())
    p = sum(m for e, m in ev.items() if gt(e, 0))
    n = sum(m for e, m in ev.items() if lt(e, 0))
    return (p, n)


# ================================================================ Part 1: exact (sympy)
print("=== R0 carrier basics per arm ===")
for arm in ARMS:
    U = UNITS[arm]
    gg = mat_fn(4, 4, lambda i, j: tr(mul(U[i], dag(U[j]))) / 2)
    check(f"R0.{arm} units orthonormal for 1/2 tr(J K^dag) (complex span = M2(C))", same(gg, ID4))


# frame changes to arm A
@beartype
def JA(W: Sequence[Scalar]) -> Mat:
    return carrier('A', W)


check("R0.B frame change: J_B(Z) = J_A(Z0, iZ1, -Z2, -Z3)", Z0(sub(carrier('B', z), JA([z[0], I_*z[1], -z[2], -z[3]]))))
check("R0.D frame change: J_D(Z) = J_A(Z0, iZ1, iZ2, iZ3)", Z0(sub(carrier('D', z), JA([z[0], I_*z[1], I_*z[2], I_*z[3]]))))
check("R0.E frame change: J_E(Z) = J_A(Z0, Z3, iZ2, -iZ1)", Z0(sub(carrier('E', z), JA([z[0], z[3], I_*z[2], -I_*z[1]]))))

print("=== R1 det on the closure target: Minkowski form, signature (1,3) ===")
t, x, y, w = symbols('t x y w', real=True)
Xg = add(sc(t, s0), sc(x, s1), sc(y, s2), sc(w, s3))
check("R1.basis-indep det(t+x.sigma) = t^2-x^2-y^2-z^2, signature (1,3) on Herm(2)",
      same(ex(det(Xg) - (t**2-x**2-y**2-w**2)), 0) and real_sig(det(Xg), [t, x, y, w]) == (1, 3))
for arm in 'ABDE':
    jm = carrier(arm, Zs)
    xm = CLOS[arm](jm)
    okH = Z0(sub(xm, dag(xm)))
    okdet = same(ex(det(xm) - ex(det(jm)*sp.conjugate(det(jm)))), 0)
    tX = herm_coords(xm)[0]
    check(f"R1.{arm} closure JJ^dag Hermitian, det c(J)=|det J|^2>=0, tr c = 2 sum|Z|^2 >0 (lands in closed future cone)",
          okH and okdet and same(ex(tX - esum([a[k]**2+b[k]**2 for k in range(4)])), 0))
# arm C
jm = carrier('C', Zs)
xm = CLOS['C'](jm)
Jc = carrier('C', [1+I_, 0, 0, 1])
check("R1.C closure J rev(J) NOT Hermitian (counterexample Z=(1+i,0,0,1))", not Z0(sub(CLOS['C'](Jc), dag(CLOS['C'](Jc)))))
check("R1.C closure target = Herm(2).sigma1 (c sigma1 Hermitian), det c = |det J|^2",
      Z0(sub(mul(xm, s1), dag(mul(xm, s1)))) and same(ex(det(xm) - ex(det(jm)*sp.conjugate(det(jm)))), 0))
XC = mul(Xg, s1)
check("R1.C det on target Herm(2).sigma1 has signature (3,1), not (1,3)", real_sig(ex(det(XC)), [t, x, y, w]) == (3, 1))
c_iz2 = CLOS['C'](carrier('C', [0, 0, 1, 0]))
check("R1.C closure trace indefinite: c(i sigma2) = -1, tr = -2 < 0 (no positive cone)", same(c_iz2, sc(-1, ID2)))

print("=== R2 Minkowski pairing <X,Y> = 1/2 tr(X adj Y) ===")
P = mat_fn(2, 2, lambda i, j: symbols('p0:4')[2*i + j])
Q = mat_fn(2, 2, lambda i, j: symbols('q0:4')[2*i + j])


@beartype
def mink(xm: Mat, Y: Mat) -> sp.Expr:
    return tr(mul(xm, adj(Y))) / 2


check("R2.basis-indep symmetric, <X,X>=det X, polarizes det on all M2(C)",
      same(ex(mink(P, Q)-mink(Q, P)), 0) and same(ex(mink(P, P)-det(P)), 0)
      and same(ex(mink(P, Q) - (det(add(P, Q))-det(P)-det(Q))/2), 0))
Gm = mat([[1, 1+I_], [0, 1]])
Gb = mat([[2, 0], [0, sp.Rational(1, 2)]])
Xr = mat_fn(2, 2, lambda i, j: 0)
Hx = Xg
Hy_s = symbols('T X Y W', real=True)
Hy = add(sc(Hy_s[0], s0), sc(Hy_s[1], s1), sc(Hy_s[2], s2), sc(Hy_s[3], s3))
check("R2.basis-indep SL(2,C)-invariant on Herm: <GXG^dag,GYG^dag>=<X,Y> (G parabolic, G boost)",
      all(same(ex(mink(mul(gg, Hx, dag(gg)), mul(gg, Hy, dag(gg))) - mink(Hx, Hy)), 0) for gg in (Gm, Gb)))


@beartype
def Rg(gg: Mat, M: Mat) -> Mat:
    return mul(gg, M, revC(gg))


for arm in ARMS:
    if arm == 'C':
        ym2 = mul(Hy, s1)
        xm2 = mul(Xg, s1)
        check("R2.C pairing restricted to target Herm.sigma1 invariant under X->G X rev(G), but form there is (3,1)",
              all(same(ex(mink(Rg(gg, xm2), Rg(gg, ym2)) - mink(xm2, ym2)), 0) for gg in (Gm, Gb)))
    else:
        j1 = carrier(arm, Zs)
        K = symbols('k0:8', real=True)
        J2 = carrier(arm, [K[i]+I_*K[i+4] for i in range(4)])
        check(f"R2.{arm} pairing on closure target: <c(J),c(J)> = det c(J)",
              same(ex(mink(CLOS[arm](j1), CLOS[arm](j1)) - det(CLOS[arm](j1))), 0))

print("=== R3 Clifford conjugation = adj; eps J^T eps^-1 = adj J ===")
check("R3.basis-indep eps J^T eps^-1 = adj J and J adj J = det J 1 on all M2(C)",
      Z0(sub(mul(eps, transpose(P), inv(eps)), adj(P))) and Z0(sub(mul(P, adj(P)), sc(det(P), ID2))))


@beartype
def blades(g: Sequence[Mat]) -> list[tuple[Mat, int]]:
    g1, g2, g3 = g
    return [(ID2, 0), (g1, 1), (g2, 1), (g3, 1), (mul(g1, g2), 2), (mul(g1, g3), 2), (mul(g2, g3), 2),
            (mul(g1, g2, g3), 3)]


GEN: dict[str, list[Mat]] = {'A': [s1, s2, s3], 'D': [s1, s2, s3], 'B': [s1, sc(I_, s2), sc(I_, s3)],
                             'C': [s1, sc(I_, s2), sc(I_, s3)], 'E': [s1, sc(I_, s2), sc(I_, s3)]}


@beartype
def ccsign(k: int) -> int:
    return 1 if k in (0, 3) else -1


@beartype
def rsign(k: int) -> int:
    return 1 if k in (0, 1) else -1


for arm in ARMS:
    bl = blades(GEN[arm])
    ok = all(Z0(sub(adj(B), sc(ccsign(k), B))) for B, k in bl)
    sq = [simp(ent(mul(g, g), 0, 0)) for g in GEN[arm]]
    check(f"R3.{arm} Clifford conjugation (flip grades 1,2) of the arm's Clifford structure Cl{tuple(sq)} = adj on all 8 blades", ok)

print("=== R4 reversion <-> dagger ===")
for arm in ARMS:
    bl = blades(GEN[arm])
    if arm in 'AD':
        check(f"R4.{arm} Cl(3,0) reversion (flip grades 2,3) = dagger on all 8 blades",
              all(Z0(sub(dag(B), sc(rsign(k), B))) for B, k in bl))
    else:
        okrev = all(Z0(sub(revC(B), sc(rsign(k), B))) for B, k in bl)
        okdag = not Z0(sub(dag(sc(I_, s2)), sc(I_, s2)))
        check(f"R4.{arm} Cl(1,2) reversion = sigma1 X^dag sigma1 on all 8 blades, and != dagger (rev(i sigma2)=i sigma2, dagger gives -i sigma2)",
              okrev and okdag)
# E: on its own real span reversion = adj
JE = carrier('E', list(a))
check("R4.E on E's real span (even subalgebra) reversion = adj, dagger differs ((-sigma3)^dag=-sigma3)",
      Z0(sub(revC(JE), adj(JE))) and not Z0(sub(dag(JE), adj(JE))))
JB = carrier('B', list(a))
check("R4.B on B's real span (grades 0+1) reversion = identity, so JJ^dag is not J rev J", Z0(sub(revC(JB), JB)))

print("=== R5 H^3 observers; boosts change the trace, keep det ===")
u = ID2
ub = mul(Gb, u, dag(Gb))
check("R5.basis-indep u=1 in H^3; boost u->GuG^dag stays in H^3 (det 1, tr>0) with tr changed 2 -> 17/4",
      same(det(ub), 1) and same(tr(ub), sp.Rational(17, 4)))
for arm in 'ABDE':
    j1 = carrier(arm, [1, 0, 0, 0])  # Z=(1,0,0,0) is J=1 in every arm
    xm1 = CLOS[arm](j1)
    xm2 = CLOS[arm](mul(Gb, j1))
    check(f"R5.{arm} Born weight 1/2 tr c changes under boost J->GJ (1 -> 17/8), det c invariant (=1)",
          same(tr(xm1)/2, 1) and same(tr(xm2)/2, sp.Rational(17, 8)) and same(det(xm1), det(xm2)) and same(det(xm2), 1))
# C: observer sheet and closure sheet incompatible
Jrot = sub(carrier('C', [1, 0, 0, 0]), sc(I_, s3))   # J = 1 - i sigma3 written in C's units: Z=(1,0,0,-1)
Jrot = carrier('C', [1, 0, 0, -1])
Xr = CLOS['C'](Jrot)
check("R5.C closure takes values with det>=0 on the (3,1) target, the det>0 side of a (3,1) form (no future cone); e.g. c(1)=1 but c(i sigma2)=-1: both det=1, opposite tr -> no H^3/Klein structure",
      same(det(CLOS['C'](ID2)), 1) and same(det(c_iz2), 1) and lt(tr(CLOS['C'](ID2))*tr(c_iz2), 0))

print("=== R6 SL(2,C) acts through SO+(1,3) ===")
eta = cast(Mat, sp.diag(1, -1, -1, -1))


@beartype
def Lam(gg: Mat) -> Mat:
    return mat_fn(4, 4, lambda m, n: simp(tr(mul(SIG[m], gg, SIG[n], dag(gg))) / 2))


for gg in (Gm, Gb, mul(Gm, Gb)):
    L = Lam(gg)
    check(f"R6.basis-indep Lambda(G) in SO+(1,3) for G={entries(gg)} (L^T eta L=eta, det 1, L00>=1); Lambda(-G)=Lambda(G)",
          same(simp_mat(sub(mul(transpose(L), eta, L), eta)), ZERO4) and same(simp(det(L)), 1)
          and ge(ent(L, 0, 0), 1) and same(Lam(sc(-1, gg)), L))
check("R6.basis-indep det(GXG^dag) = |det G|^2 det X (generic G)",
      same(ex(det(mul(P, Xg, dag(P))) - det(P)*sp.conjugate(det(P))*det(Xg)), 0))
for arm in 'ABDE':
    j1 = carrier(arm, Zs)
    check(f"R6.{arm} equivariance c(GJ) = G c(J) G^dag (left action on carrier -> congruence on closure)",
          Z0(sub(CLOS[arm](mul(Gm, j1)), mul(Gm, CLOS[arm](j1), dag(Gm)))))
j1 = carrier('C', Zs)
check("R6.C c(GJ) = G c(J) rev(G) (twisted action, not congruence; on c.sigma1 it is congruence, image SO(3,1) of the (3,1) form)",
      Z0(sub(CLOS['C'](mul(Gm, j1)), mul(Gm, CLOS['C'](j1), revC(Gm))))
      and not Z0(sub(CLOS['C'](mul(Gm, j1)), mul(Gm, CLOS['C'](j1), dag(Gm)))))

print("=== R7 carrier's own quadratic form det J in Z-coordinates (distinct from det on closure target) ===")
EXP: dict[str, tuple[sp.Expr, tuple[int, int]]] = {
    'A': (z[0]**2+z[1]**2+z[2]**2+z[3]**2, (4, 0)),
    'B': (z[0]**2-z[1]**2+z[2]**2+z[3]**2, (3, 1)),
    'C': (z[0]**2-z[1]**2+z[2]**2+z[3]**2, (3, 1)),
    'D': (z[0]**2-z[1]**2-z[2]**2-z[3]**2, (1, 3)),
    'E': (z[0]**2-z[1]**2-z[2]**2+z[3]**2, (2, 2))}
for arm in ARMS:
    dJ = ex(det(carrier(arm, z)))
    want, sg = EXP[arm]
    check(f"R7.{arm} det J = {want}; real-Z signature {sg}",
          same(ex(dJ - want), 0) and real_sig(dJ.subs(dict(zip(z, a))), list(a)) == sg)
for arm in ARMS:
    j1 = carrier(arm, Zs)
    check(f"R7.{arm} link: det(closure) = |det J|^2 (complex form -> its modulus squared; closure-target signature not inherited)",
          same(ex(det(CLOS[arm](j1)) - ex(det(j1)*sp.conjugate(det(j1)))), 0))
# Boltzmann (real-Z) branch
for arm in 'ABDE':
    j1 = carrier(arm, list(a))
    xm = CLOS[arm](j1)
    lands_obs = Z0(sub(xm, sc(det(j1), ID2)))
    if arm == 'A':
        check("R7.A real Z (Boltzmann branch): JJ^dag = (sum Z^2) 1, state = observer, v=0; never pure (form definite)", lands_obs)
    else:
        null = {'B': [1, 1, 0, 0], 'D': [1, 1, 0, 0], 'E': [1, 1, 0, 0]}[arm]
        Jn = carrier(arm, null)
        check(f"R7.{arm} real Z does NOT force JJ^dag = det J 1; real Z={null} gives a rank-one (pure) closure",
              (not lands_obs) and same(det(Jn), 0) and not same(Jn, ZERO2) and same(det(CLOS[arm](Jn)), 0))

print("=== R8 det(iX) = -det X ===")
check("R8.basis-indep det(iX) = -det X on all M2(C); on iHerm: det(y0 i1 + y.(-i sigma)) = -(y0)^2+|y|^2",
      same(ex(det(sc(I_, P)) + det(P)), 0) and
      same(ex(det(add(sc(I_, sc(t, s0)), sc(x, sc(-I_, s1)), sc(y, sc(-I_, s2)), sc(w, sc(-I_, s3))))
              - (-t**2+x**2+y**2+w**2)), 0))
for arm in ARMS:
    antiH = [k for k in range(1, 4) if Z0(add(dag(UNITS[arm][k]), UNITS[arm][k]))]
    want_idx = {'A': [1, 2, 3], 'B': [2, 3], 'C': [2, 3], 'D': [], 'E': [3]}[arm]
    check(f"R8.{arm} carrier units in su(2) (anti-Hermitian): indices {want_idx} (paper's 'e_j span the generator slice' holds iff all of 1,2,3)",
          antiH == want_idx)

print("=== R9 Killing form ===")


# gl(2) complex Killing via ad on basis E11,E12,E21,E22
@beartype
def unit_mat(p: int, q: int) -> Mat:
    return mat_fn(2, 2, lambda i, j: 1 if (i, j) == (p, q) else 0)


Eb = [unit_mat(p, q) for p in range(2) for q in range(2)]


@beartype
def vec(M: Mat) -> Mat:
    return col([ent(M, 0, 0), ent(M, 0, 1), ent(M, 1, 0), ent(M, 1, 1)])


@beartype
def br(A: Mat, B: Mat) -> Mat:
    return sub(mul(A, B), mul(B, A))


@beartype
def adm(A: Mat) -> Mat:
    return cast(Mat, Mat.hstack(*[vec(br(A, E)) for E in Eb]))


@beartype
def kap(A: Mat, B: Mat) -> sp.Expr:
    return tr(mul(adm(A), adm(B)))


@beartype
def prime(A: Mat) -> Mat:
    return sub(A, sc(tr(A)/2, ID2))


check("R9.basis-indep kappa(A,B)=tr(ad A ad B) = 4 tr(A'B') on gl(2,C), centre in kernel",
      same(ex(kap(P, Q) - 4*tr(mul(prime(P), prime(Q)))), 0) and same(ex(kap(ID2, Q)), 0))
Xs = mat_fn(2, 2, lambda i, j: symbols('r0:4')[2*i + j])
check("R9.basis-indep ad-invariance kappa([X,A],B)+kappa(A,[X,B]) = 0",
      same(ex(kap(br(Xs, P), Q) + kap(P, br(Xs, Q))), 0))
# real Killing form of sl(2,C)_R
RB = [s1, s2, s3, sc(I_, s1), sc(I_, s2), sc(I_, s3)]


@beartype
def rcoords(M: Mat) -> list[sp.Expr]:
    c = [tr(mul(M, S))/2 for S in (s1, s2, s3)]
    return [sp.re(ex(ci)) for ci in c] + [sp.im(ex(ci)) for ci in c]


@beartype
def adR(A: Mat) -> Mat:
    return cast(Mat, Mat.hstack(*[col(rcoords(br(A, E))) for E in RB]))


KR = mat_fn(6, 6, lambda i, j: tr(mul(adR(RB[i]), adR(RB[j]))))
K8 = mat_fn(6, 6, lambda i, j: 8*sp.re(tr(mul(RB[i], RB[j]))))
ev = cast(dict[sp.Expr, int], KR.eigenvals())
check("R9.basis-indep real Killing form of sl(2,C)_R = 8 Re tr(AB), signature (3,3): boosts sigma_j +16, rotations i sigma_j -16",
      same(KR, K8) and same(KR, cast(Mat, sp.diag(16, 16, 16, -16, -16, -16))))
for arm in ARMS:
    trl = [k for k in range(1, 4)]
    vals = [8*sp.re(tr(mul(UNITS[arm][k], UNITS[arm][k]))) for k in trl]
    want_k = {'A': [-16]*3, 'B': [16, -16, -16], 'C': [16, -16, -16], 'D': [16]*3, 'E': [16, 16, -16]}[arm]
    check(f"R9.{arm} real Killing on the arm's traceless units e1..e3: {want_k} (form itself unchanged; which units are rotations/boosts changes)",
          same(vals, want_k))

print("=== R10 three readouts on one line; Killing reads Bloch radius = Born at rank one ===")
check("R10.basis-indep det X = 1/4 (tr X)^2 + 1/8 kappa(iX,iX) holds identically on ALL of M2(C)",
      same(ex(det(P) - tr(P)**2/4 - kap(sc(I_, P), sc(I_, P))/8), 0))
for arm in 'ABDE':
    j1 = carrier(arm, Zs)
    xm = CLOS[arm](j1)
    hc = herm_coords(xm)
    r2 = esum([c**2 for c in hc[1:]])
    ok1 = same(ex(det(xm) - tr(xm)**2/4 - kap(sc(I_, xm), sc(I_, xm))/8), 0)
    ok2 = same(ex(-kap(sc(I_, xm), sc(I_, xm))/8 - r2), 0)
    null_tbl: dict[str, list[Scalar]] = {'A': [1, I_, 0, 0], 'B': [1, 1, 0, 0], 'D': [1, 1, 0, 0], 'E': [1, 1, 0, 0]}
    nullZ = null_tbl[arm]
    Xn = CLOS[arm](carrier(arm, nullZ))
    ok3 = same(det(Xn), 0) and same(simp(-kap(sc(I_, Xn), sc(I_, Xn))/8 - tr(Xn)**2/4), 0) and not same(Xn, ZERO2)
    check(f"R10.{arm} closure: identity holds, -kappa/8 = |x|^2 >= 0 (sum of squares), rank one Z={nullZ}: |x|^2 = (tr/2)^2 (Bloch radius 1)",
          ok1 and ok2 and ok3)
# C
j1 = carrier('C', Zs)
xm = CLOS['C'](j1)
ok1 = same(ex(det(xm) - tr(xm)**2/4 - kap(sc(I_, xm), sc(I_, xm))/8), 0)
Xr = CLOS['C'](Jrot)
check("R10.C identity holds algebraically, but -kappa(iX,iX)/8 is not a squared radius: J=1-i sigma3 (Z=(1,0,0,-1)) gives c=diag(-2i,2i), -kappa/8 = -4 < 0",
      ok1 and lt(simp(-kap(sc(I_, Xr), sc(I_, Xr))/8), 0))
print("    R10.C detail: c(1 - i sigma3) =", entries(Xr), " -kappa/8 =", simp(-kap(sc(I_, Xr), sc(I_, Xr))/8))

print("=== R11 positivity of reversion: <x rev x>_0 = sum_A (prod e_i^2) x_A^2 ===")
xs = symbols('x0:8', real=True)
for arm in ARMS:
    bl = blades(GEN[arm])
    xm = add(ZERO2, *[sc(xs[k], bl[k][0]) for k in range(8)])
    rv: MatFn = dag if arm in 'AD' else revC
    sq = [ent(mul(g, g), 0, 0) for g in GEN[arm]]
    signs: list[Scalar] = [1, sq[0], sq[1], sq[2], sq[0]*sq[1], sq[0]*sq[2], sq[1]*sq[2], sq[0]*sq[1]*sq[2]]
    # sign rule for <x rev x>_0: rev(B)B = prod e_i^2 for blade e_{i1..ik}
    formula = esum([signs[k]*xs[k]**2 for k in range(8)])
    lhs = ex(sp.re(tr(mul(xm, rv(xm)))/2))
    sig = (signs.count(1), signs.count(-1))
    want_s = (8, 0) if arm in 'AD' else (4, 4)
    check(f"R11.{arm} 1/2 Re tr(x rev x) = sum (prod e_i^2) x_A^2, signature {want_s} ({'positive definite' if want_s==(8,0) else 'indefinite: rev not positive'})",
          same(ex(lhs - formula), 0) and sig == want_s)
# real-span restriction: positivity form vs carrier det form
for arm in ARMS:
    j1 = carrier(arm, list(a))
    rv = dag if arm in 'AD' else revC
    q = ex(sp.re(tr(mul(j1, rv(j1)))/2))
    want_s = {'A': (4, 0), 'B': (2, 2), 'C': (2, 2), 'D': (4, 0), 'E': (2, 2)}[arm]
    check(f"R11.{arm} reversion norm on the arm's real-Z slice has signature {want_s} (compare carrier det form R7)", real_sig(q, list(a)) == want_s)
# B: closure JJ^dag positive though Cl(1,2) reversion is not
j1 = carrier('B', Zs)
check("R11.B positivity of JJ^dag (1/2 tr = sum|Z|^2) comes from dagger = Cl(3,0) reversion, not Cl(1,2) reversion",
      same(ex(tr(mul(j1, dag(j1)))/2 - esum([a[k]**2+b[k]**2 for k in range(4)])), 0))
j1 = carrier('C', [0, 0, 1, 0])
check("R11.C 1/2 tr(J rev J) is not the channel sum: Z=(0,0,1,0) gives -1 while sum|Z|^2 = 1", same(tr(clos_rev(j1))/2, -1))


# ================================================================ Part 2: numerical (jaxtyping)
# Independent float64 / complex128 re-test of a representative subset of Part 1, at least one
# per row group.  Matrices are rebuilt from scratch here (not converted from Part 1).
print("=== Part 2: numeric cross-check (numpy float, jaxtyping shapes) ===")
C22 = Complex128[np.ndarray, "2 2"]
C422 = Complex128[np.ndarray, "4 2 2"]
C322 = Complex128[np.ndarray, "3 2 2"]
NREV = Callable[[C22], C22]
TOL = 1e-9
NSAMP = 200

NS0: C22 = np.eye(2, dtype=np.complex128)
NS1: C22 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
NS2: C22 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
NS3: C22 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
NSIG: C422 = np.stack([NS0, NS1, NS2, NS3])
NEPS: C22 = np.array([[0, 1], [-1, 0]], dtype=np.complex128)
NUNITS: dict[str, C422] = {
    'A': np.stack([NS0, -1j * NS1, -1j * NS2, -1j * NS3]),
    'B': np.stack([NS0, NS1, 1j * NS2, 1j * NS3]),
    'C': np.stack([NS0, NS1, 1j * NS2, 1j * NS3]),
    'D': np.stack([NS0, NS1, NS2, NS3]),
    'E': np.stack([NS0, -NS3, NS2, -1j * NS1]),
}
NGEN: dict[str, C322] = {
    'A': np.stack([NS1, NS2, NS3]), 'D': np.stack([NS1, NS2, NS3]),
    'B': np.stack([NS1, 1j * NS2, 1j * NS3]), 'C': np.stack([NS1, 1j * NS2, 1j * NS3]),
    'E': np.stack([NS1, 1j * NS2, 1j * NS3]),
}
NGB: C22 = np.array([[2, 0], [0, 0.5]], dtype=np.complex128)
nrng = np.random.default_rng(11)
# npt.ArrayLike already covers Python scalars statically; at runtime beartype only sees
# numpy's protocols plus `complex`, so int and float are listed explicitly.
Num = npt.ArrayLike | complex | float | int


@beartype
def close(u: Num, v: Num) -> bool:
    return bool(np.allclose(u, v, rtol=TOL, atol=TOL))


@jaxtyped(typechecker=beartype)
def ndag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


@jaxtyped(typechecker=beartype)
def nrev(m: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = NS1 @ ndag(m) @ NS1
    return out


@jaxtyped(typechecker=beartype)
def nadj(m: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]],
                                                  dtype=np.complex128)
    return out


@jaxtyped(typechecker=beartype)
def ndet(m: Complex128[np.ndarray, "2 2"]) -> complex:
    return complex(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])


@jaxtyped(typechecker=beartype)
def ntr(m: Complex128[np.ndarray, "n n"]) -> complex:
    return complex(np.trace(m))


@jaxtyped(typechecker=beartype)
def ncarrier(units: Complex128[np.ndarray, "4 2 2"], zz: Complex128[np.ndarray, "4"]
             ) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = np.tensordot(zz, units, axes=1)
    return out


@jaxtyped(typechecker=beartype)
def nclos(arm: str, j: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = j @ (nrev(j) if arm == 'C' else ndag(j))
    return out


@jaxtyped(typechecker=beartype)
def nrand_z() -> Complex128[np.ndarray, "4"]:
    out: Complex128[np.ndarray, "4"] = nrng.normal(size=4) + 1j * nrng.normal(size=4)
    return out


@jaxtyped(typechecker=beartype)
def nrand_m() -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = nrng.normal(size=(2, 2)) + 1j * nrng.normal(size=(2, 2))
    return out


@jaxtyped(typechecker=beartype)
def nrand_herm() -> Complex128[np.ndarray, "2 2"]:
    v: Float64[np.ndarray, "4"] = nrng.normal(size=4)
    out: Complex128[np.ndarray, "2 2"] = np.tensordot(v.astype(np.complex128), NSIG, axes=1)
    return out


@jaxtyped(typechecker=beartype)
def nrand_sl2() -> Complex128[np.ndarray, "2 2"]:
    m = nrand_m()
    out: Complex128[np.ndarray, "2 2"] = m / np.sqrt(ndet(m))
    return out


@jaxtyped(typechecker=beartype)
def nmink(u: Complex128[np.ndarray, "2 2"], v: Complex128[np.ndarray, "2 2"]) -> complex:
    return ntr(u @ nadj(v)) / 2


@jaxtyped(typechecker=beartype)
def nlam(g: Complex128[np.ndarray, "2 2"]) -> Float64[np.ndarray, "4 4"]:
    out: Float64[np.ndarray, "4 4"] = np.array(
        [[ntr(NSIG[m] @ g @ NSIG[n] @ ndag(g)).real / 2 for n in range(4)] for m in range(4)])
    return out


@jaxtyped(typechecker=beartype)
def nblades(g: Complex128[np.ndarray, "3 2 2"]) -> Complex128[np.ndarray, "8 2 2"]:
    out: Complex128[np.ndarray, "8 2 2"] = np.stack(
        [NS0, g[0], g[1], g[2], g[0] @ g[1], g[0] @ g[2], g[1] @ g[2], g[0] @ g[1] @ g[2]])
    return out


NGRADE = (0, 1, 1, 1, 2, 2, 2, 3)


@jaxtyped(typechecker=beartype)
def nad(m: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "4 4"]:
    """ad m on gl(2,C) in the basis E11, E12, E21, E22 (columns = row-major vec of [m, E])."""
    cols: list[Complex128[np.ndarray, "4"]] = []
    for p in range(2):
        for q in range(2):
            e: C22 = np.zeros((2, 2), dtype=np.complex128)
            e[p, q] = 1
            cols.append((m @ e - e @ m).reshape(4))
    out: Complex128[np.ndarray, "4 4"] = np.stack(cols, axis=1)
    return out


@jaxtyped(typechecker=beartype)
def nkap(u: Complex128[np.ndarray, "2 2"], v: Complex128[np.ndarray, "2 2"]) -> complex:
    return ntr(nad(u) @ nad(v))


@jaxtyped(typechecker=beartype)
def nrcoords(m: Complex128[np.ndarray, "2 2"]) -> Float64[np.ndarray, "6"]:
    c = np.array([ntr(m @ NSIG[k]) / 2 for k in (1, 2, 3)], dtype=np.complex128)
    out: Float64[np.ndarray, "6"] = np.concatenate([c.real, c.imag])
    return out


@jaxtyped(typechecker=beartype)
def nadR(m: Complex128[np.ndarray, "2 2"], basis: Complex128[np.ndarray, "6 2 2"]) -> Float64[np.ndarray, "6 6"]:
    out: Float64[np.ndarray, "6 6"] = np.stack([nrcoords(m @ e - e @ m) for e in basis], axis=1)
    return out


@jaxtyped(typechecker=beartype)
def nsig(s: Float64[np.ndarray, "n n"]) -> tuple[int, int]:
    """(positive, negative) eigenvalue counts of a real symmetric matrix."""
    ev_: Float64[np.ndarray, "n"] = np.linalg.eigvalsh(s)
    return int(np.sum(ev_ > TOL)), int(np.sum(ev_ < -TOL))


@jaxtyped(typechecker=beartype)
def nrev_gram(bl: Complex128[np.ndarray, "8 2 2"], rev: NREV) -> Float64[np.ndarray, "8 8"]:
    """Gram matrix of x -> 1/2 Re tr(x rev x) on the 8 blades (symmetrised)."""
    g: Float64[np.ndarray, "8 8"] = np.array(
        [[ntr(bl[i] @ rev(bl[j])).real / 2 for j in range(8)] for i in range(8)])
    out: Float64[np.ndarray, "8 8"] = (g + g.T) / 2
    return out


@jaxtyped(typechecker=beartype)
def ndet_form(units: Complex128[np.ndarray, "4 2 2"]) -> Complex128[np.ndarray, "4 4"]:
    """Symmetric matrix M with det J(Z) = Z^T M Z, recovered by polarisation."""
    ee: Complex128[np.ndarray, "4 4"] = np.eye(4, dtype=np.complex128)
    qd = [ndet(ncarrier(units, ee[i])) for i in range(4)]
    out: Complex128[np.ndarray, "4 4"] = np.array(
        [[qd[i] if i == j else (ndet(ncarrier(units, ee[i] + ee[j])) - qd[i] - qd[j]) / 2
          for j in range(4)] for i in range(4)], dtype=np.complex128)
    return out


# N.R0 orthonormal units
for arm in ARMS:
    nu = NUNITS[arm]
    gram = np.array([[ntr(nu[i] @ ndag(nu[j])) / 2 for j in range(4)] for i in range(4)])
    NRES.check(f"N.R0.{arm} (numeric) units orthonormal for 1/2 tr(J K^dag)", close(gram, np.eye(4)))

# N.R1 closure: Hermitian, det c = |det J|^2, 1/2 tr c = sum|Z|^2 > 0
for arm in 'ABDE':
    ok = True
    for _ in range(NSAMP):
        zz = nrand_z()
        jj = ncarrier(NUNITS[arm], zz)
        cc = nclos(arm, jj)
        ok = ok and close(cc, ndag(cc)) and close(ndet(cc), abs(ndet(jj)) ** 2) \
            and close(ntr(cc) / 2, float(np.sum(np.abs(zz) ** 2))) and ntr(cc).real > 0
    NRES.check(f"N.R1.{arm} (numeric, {NSAMP} samples) c=JJ^dag Hermitian, det c = |det J|^2, 1/2 tr c = sum|Z|^2 > 0", ok)
okC, nonherm = True, False
for _ in range(NSAMP):
    jj = ncarrier(NUNITS['C'], nrand_z())
    cc = nclos('C', jj)
    okC = okC and close(cc @ NS1, ndag(cc @ NS1)) and close(ndet(cc), abs(ndet(jj)) ** 2)
    nonherm = nonherm or not close(cc, ndag(cc))
NRES.check(f"N.R1.C (numeric, {NSAMP} samples) c sigma1 Hermitian, det c = |det J|^2, c itself not Hermitian on some sample",
           okC and nonherm)

# N.R2 Minkowski pairing
ok = True
for _ in range(NSAMP):
    pm, qm, g = nrand_m(), nrand_m(), nrand_sl2()
    hx, hy = nrand_herm(), nrand_herm()
    ok = ok and close(nmink(pm, qm), nmink(qm, pm)) and close(nmink(pm, pm), ndet(pm)) \
        and close(nmink(g @ hx @ ndag(g), g @ hy @ ndag(g)), nmink(hx, hy))
NRES.check(f"N.R2 (numeric, {NSAMP} samples) <X,Y> symmetric, <X,X> = det X, SL(2,C)-invariant on Herm", ok)

# N.R3 Clifford conjugation = adj
ok = True
for _ in range(NSAMP):
    pm = nrand_m()
    ok = ok and close(NEPS @ pm.T @ np.linalg.inv(NEPS), nadj(pm)) and close(pm @ nadj(pm), ndet(pm) * NS0)
NRES.check(f"N.R3 (numeric, {NSAMP} samples) eps J^T eps^-1 = adj J, J adj J = det J 1", ok)

# N.R4 reversion sign rule on blades
for arm in ARMS:
    nrv: NREV = ndag if arm in 'AD' else nrev
    nbl = nblades(NGEN[arm])
    ok = all(close(nrv(nbl[i]), (1 if NGRADE[i] in (0, 1) else -1) * nbl[i]) for i in range(8))
    NRES.check(f"N.R4.{arm} (numeric) {'dagger' if arm in 'AD' else 'sigma1 X^dag sigma1'} flips grades 2,3 on the 8 blades", ok)

# N.R5 boost changes the trace, keeps det
for arm in 'ABDE':
    j1 = ncarrier(NUNITS[arm], np.array([1, 0, 0, 0], dtype=np.complex128))
    x1, x2 = nclos(arm, j1), nclos(arm, NGB @ j1)
    ok = close(ntr(x1) / 2, 1) and close(ntr(x2) / 2, 17 / 8) and close(ndet(x1), 1) and close(ndet(x2), 1)
    moved = False
    for _ in range(NSAMP):
        jj, g = ncarrier(NUNITS[arm], nrand_z()), nrand_sl2()
        ok = ok and close(ndet(nclos(arm, g @ jj)), ndet(nclos(arm, jj)))
        moved = moved or not close(ntr(nclos(arm, g @ jj)), ntr(nclos(arm, jj)))
    NRES.check(f"N.R5.{arm} (numeric) boost J->GJ: Born weight 1 -> 17/8, det c kept; random SL(2,C) keeps det c, moves tr c", ok and moved)

# N.R6 SL(2,C) -> SO+(1,3)
NETA: Float64[np.ndarray, "4 4"] = np.diag([1.0, -1.0, -1.0, -1.0])
ok = True
for _ in range(NSAMP):
    g = nrand_sl2()
    lm = nlam(g)
    ok = ok and close(lm.T @ NETA @ lm, NETA) and close(float(np.linalg.det(lm)), 1.0) \
        and float(lm[0, 0]) >= 1 - TOL and close(nlam(-g), lm)
NRES.check(f"N.R6 (numeric, {NSAMP} samples) Lambda(G) in SO+(1,3): L^T eta L = eta, det 1, L00 >= 1, Lambda(-G) = Lambda(G)", ok)

# N.R7 det J as a quadratic form in Z
NEXP: dict[str, tuple[list[float], tuple[int, int]]] = {
    'A': ([1, 1, 1, 1], (4, 0)), 'B': ([1, -1, 1, 1], (3, 1)), 'C': ([1, -1, 1, 1], (3, 1)),
    'D': ([1, -1, -1, -1], (1, 3)), 'E': ([1, -1, -1, 1], (2, 2))}
for arm in ARMS:
    form = ndet_form(NUNITS[arm])
    coef, sgn = NEXP[arm]
    NRES.check(f"N.R7.{arm} (numeric) det J = Z^T diag{tuple(coef)} Z, real-Z signature {sgn}",
               close(form, np.diag(np.array(coef, dtype=np.complex128))) and nsig(np.real(form)) == sgn)

# N.R8 det(iX) = -det X; anti-Hermitian units
ok = all(close(ndet(1j * pm), -ndet(pm)) for pm in (nrand_m() for _ in range(NSAMP)))
NRES.check(f"N.R8 (numeric, {NSAMP} samples) det(iX) = -det X", ok)
for arm in ARMS:
    nu = NUNITS[arm]
    anti = [k for k in range(1, 4) if close(ndag(nu[k]), -nu[k])]
    want_n = {'A': [1, 2, 3], 'B': [2, 3], 'C': [2, 3], 'D': [], 'E': [3]}[arm]
    NRES.check(f"N.R8.{arm} (numeric) anti-Hermitian units: indices {want_n}", anti == want_n)

# N.R9 Killing form
NRB: Complex128[np.ndarray, "6 2 2"] = np.stack([NS1, NS2, NS3, 1j * NS1, 1j * NS2, 1j * NS3])
nkr: Float64[np.ndarray, "6 6"] = np.array(
    [[float(np.trace(nadR(NRB[i], NRB) @ nadR(NRB[j], NRB))) for j in range(6)] for i in range(6)])
nk8: Float64[np.ndarray, "6 6"] = np.array(
    [[8 * ntr(NRB[i] @ NRB[j]).real for j in range(6)] for i in range(6)])
NRES.check("N.R9 (numeric) real Killing form of sl(2,C)_R = 8 Re tr(AB) = diag(16,16,16,-16,-16,-16), eigenvalue signature (3,3)",
           close(nkr, nk8) and close(nkr, np.diag([16.0, 16, 16, -16, -16, -16])) and nsig(nkr) == (3, 3))
ok = True
for _ in range(NSAMP):
    pm, qm = nrand_m(), nrand_m()
    pp, qp = pm - ntr(pm) / 2 * NS0, qm - ntr(qm) / 2 * NS0
    ok = ok and close(nkap(pm, qm), 4 * ntr(pp @ qp)) and close(nkap(NS0, qm), 0)
NRES.check(f"N.R9 (numeric, {NSAMP} samples) kappa(A,B) = 4 tr(A'B'), centre in kernel", ok)

# N.R10 det X = 1/4 (tr X)^2 + 1/8 kappa(iX,iX); -kappa/8 >= 0 on closures (A,B,D,E)
ok = all(close(ndet(pm), ntr(pm) ** 2 / 4 + nkap(1j * pm, 1j * pm) / 8) for pm in (nrand_m() for _ in range(NSAMP)))
NRES.check(f"N.R10 (numeric, {NSAMP} samples) det X = 1/4 (tr X)^2 + 1/8 kappa(iX,iX) on M2(C)", ok)
for arm in 'ABDE':
    vals_n = [-nkap(1j * cc, 1j * cc) / 8 for cc in (nclos(arm, ncarrier(NUNITS[arm], nrand_z())) for _ in range(NSAMP))]
    NRES.check(f"N.R10.{arm} (numeric, {NSAMP} samples) -kappa(ic,ic)/8 real and >= 0 on closures",
               all(abs(v.imag) < TOL and v.real >= -TOL for v in vals_n))

# N.R11 <x rev x>_0 signature per arm
for arm in ARMS:
    nrv = ndag if arm in 'AD' else nrev
    want_g = (8, 0) if arm in 'AD' else (4, 4)
    NRES.check(f"N.R11.{arm} (numeric) Gram of 1/2 Re tr(x rev x) on 8 blades has eigenvalue signature {want_g}",
               nsig(nrev_gram(nblades(NGEN[arm]), nrv)) == want_g)

nn, nm = NRES.counts()
print(f"\nPart 2 numeric cross-check: {nn} PASS / {nm} FAIL")
n, m = RES.counts()
print(f"\n{n} PASS / {m} FAIL")
