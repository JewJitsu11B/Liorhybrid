"""A/B carrier slice: entanglement rows (Schmidt, concurrence), Bell/CHSH, correlation bullet, Necessity chain.
Arms A-E share Z_a; differ in units e_a and closure. Exact sympy. PASS = the stated arm-specific claim
(which may be a 'holds' or a 'fails' claim) was verified exactly.

Part 1 checks the claims exactly with sympy (this is the count of record).
Part 2 re-tests a representative subset in floating point with numpy; array shapes and dtypes are
enforced at runtime by jaxtyping with beartype. Part 2 is reported separately.

Static checks: `mypy --strict` and `pyright` (strict mode, set by the comment below).
Run with: python3 -I ab_ent.py
"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false
# (these two are relaxed only because sympy ships no stubs and leaves many members unannotated;
#  every other strict rule stays on)
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product as P_
from typing import Any, TypeAlias, cast

import numpy as np
import sympy as sp
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped  # pyright: ignore[reportUnknownVariableType]  (jaxtyping re-exports are untyped to pyright)
from sympy.matrices.dense import DenseMatrix as Mat  # common base of the mutable and immutable dense matrices
from sympy.matrices.dense import MutableDenseMatrix
from sympy.physics.quantum import TensorProduct

Scalar: TypeAlias = sp.Expr | int


# ---------------------------------------------------------------- typed sympy helpers
@beartype
def mat(rows: Sequence[Sequence[object]]) -> Mat:
    return MutableDenseMatrix(rows)


@beartype
def col(entries: Sequence[object]) -> Mat:
    return MutableDenseMatrix(entries)


@beartype
def same(x: object, y: object) -> bool:
    """Structural equality as a plain bool (sympy's __eq__ is unannotated)."""
    res: object = x == y
    return res is True


@beartype
def truth(x: object) -> bool:
    """bool() of a sympy Boolean (e.g. an evaluated inequality), as the original check() applied."""
    return bool(x)


@beartype
def H(m: Mat) -> Mat:
    return cast(Mat, m.H)


@beartype
def tr(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.trace())


@beartype
def det(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.det())


@beartype
def ent(m: Mat, i: int, j: int) -> sp.Expr:
    return cast(sp.Expr, m[i, j])


@beartype
def flat(m: Mat) -> list[sp.Expr]:
    return [cast(sp.Expr, m[k]) for k in range(len(m))]


@beartype
def kron(x: Mat, y: Mat) -> Mat:
    # sympy annotates TensorProduct(*args: Basic), but it accepts (and here receives) dense matrices
    return cast(Mat, TensorProduct(cast(Any, x), cast(Any, y)))


@beartype
def esum(xs: Iterable[sp.Expr]) -> sp.Expr:
    """Python sum() of sympy expressions (start 0)."""
    out: sp.Expr = sp.Integer(0)
    for x in xs:
        out = out + x
    return out


@beartype
def msum(xs: Iterable[Mat], start: Mat) -> Mat:
    """Python sum() of matrices with an explicit zero start."""
    out = start
    for x in xs:
        out = cast(Mat, out + x)
    return out


@beartype
def expo(x: sp.Expr) -> sp.Expr:
    return sp.exp(x)


@beartype
def rsyms(names: str) -> tuple[sp.Symbol, ...]:
    """sp.symbols(names, real=True) for a range spec such as 'x0:4'."""
    return cast(tuple[sp.Symbol, ...], sp.symbols(names, real=True))


@beartype
def psyms(names: str) -> tuple[sp.Symbol, ...]:
    """sp.symbols(names, positive=True) for a range spec such as 'Z0:4'."""
    return cast(tuple[sp.Symbol, ...], sp.symbols(names, positive=True))


@beartype
def psym(name: str) -> sp.Symbol:
    """sp.symbols(name, positive=True) for a single name."""
    return cast(sp.Symbol, sp.symbols(name, positive=True))


@beartype
def expand(x: object) -> sp.Expr:
    return cast(sp.Expr, sp.expand(x))


@beartype
def mexpand(m: Mat) -> Mat:
    """sp.expand of a matrix (sympy returns an ImmutableDenseMatrix)."""
    return cast(Mat, sp.expand(m))


@beartype
def simp(x: object) -> sp.Expr:
    return cast(sp.Expr, sp.simplify(cast(Any, x)))  # sympy annotates simplify(expr: Basic); it also takes ints


@beartype
def msimp(m: Mat) -> Mat:
    return cast(Mat, sp.simplify(cast(Any, m)))  # sympy annotates simplify(expr: Basic); it also takes matrices


@beartype
def el(m: Mat, k: int) -> sp.Expr:
    """Flat-index entry m[k]."""
    return cast(sp.Expr, m[k])


@beartype
def linsolve(basis: Mat, vec: Mat) -> object:
    return cast(object, sp.linsolve((basis, vec)))


@beartype
def eigvals(m: Mat) -> dict[sp.Expr, int]:
    return cast(dict[sp.Expr, int], m.eigenvals())


@dataclass
class Tally:
    passed: int = 0
    failed: int = 0

    @beartype
    def check(self, lab: str, ok: bool, txt: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        print(("PASS " if ok else "FAIL ") + lab + " :: " + txt)


EXACT = Tally()
check = EXACT.check

I = cast(sp.Expr, sp.I)
PI = cast(sp.Expr, sp.pi)
EMPTY = cast(object, sp.EmptySet)
one = cast(Mat, sp.eye(2))
s1 = mat([[0, 1], [1, 0]]); s2 = mat([[0, -I], [I, 0]]); s3 = mat([[1, 0], [0, -1]])


@beartype
def z(e: object) -> bool:
    return same(simp(expand(e)), 0)


@beartype
def mz(M: Mat) -> bool:
    return all(z(v) for v in flat(M))


UNITS: dict[str, list[Mat]] = {
    'A': [one, cast(Mat, -I*s1), cast(Mat, -I*s2), cast(Mat, -I*s3)],
    'B': [one, s1, cast(Mat, I*s2), cast(Mat, I*s3)],
    'C': [one, s1, cast(Mat, I*s2), cast(Mat, I*s3)],
    'D': [one, s1, s2, s3],
    'E': [one, cast(Mat, -s3), s2, cast(Mat, -I*s1)],
}


@beartype
def Jof(arm: str, Z: Sequence[Scalar]) -> Mat:
    return mexpand(msum((cast(Mat, Z[a]*UNITS[arm][a]) for a in range(4)), cast(Mat, sp.zeros(2))))


@beartype
def rev(J: Mat) -> Mat:
    return cast(Mat, s1*J.H*s1)


@beartype
def clos(arm: str, J: Mat) -> Mat:
    return mexpand(cast(Mat, J*rev(J)) if arm == 'C' else cast(Mat, J*J.H))


@beartype
def conc(arm: str, J: Mat) -> sp.Expr:
    X = clos(arm, J); return simp(2*sp.Abs(det(J))/tr(X))


Zr = psyms('Z0:4')                    # decay branch: Z_a = exp(-H_a/tau) > 0
zc = rsyms('x0:4'); w = rsyms('y0:4')   # generic complex Z_a = x_a + i y_a (real symbols)
Zc: list[sp.Expr] = [zc[a] + I*w[a] for a in range(4)]
th = rsyms('t0:4')

# ---------- 0. frame changes and reversion ----------


@beartype
def Ap(Z: Sequence[Scalar]) -> Mat:
    return Jof('A', Z)


check('F1 B=A(Z0,iZ1,-Z2,-Z3)', mz(cast(Mat, Jof('B', Zc) - Ap([Zc[0], I*Zc[1], -Zc[2], -Zc[3]]))), 'arm B is arm A after a complex frame change')
check('F2 D=A(Z0,iZ1,iZ2,iZ3)', mz(cast(Mat, Jof('D', Zc) - Ap([Zc[0], I*Zc[1], I*Zc[2], I*Zc[3]]))), 'arm D is arm A with Z_j -> iZ_j')
check('F3 E=A(Z0,Z3,iZ2,-iZ1)', mz(cast(Mat, Jof('E', Zc) - Ap([Zc[0], Zc[3], I*Zc[2], -I*Zc[1]]))), 'arm E is arm A with a permutation and phases')
g: list[Mat] = [s1, cast(Mat, I*s2), cast(Mat, I*s3)]
sq: list[sp.Expr] = [simp(ent(cast(Mat, x*x), 0, 0)) for x in g]
check('F4 Cl(1,2) signature', same(sq, [1, -1, -1]) and all(mz(cast(Mat, g[i]*g[j] + g[j]*g[i])) for i in range(3) for j in range(i+1, 3)), 'B/C generators square to (+,-,-) and anticommute')
blades: list[Mat] = [one] + g + [cast(Mat, g[0]*g[1]), cast(Mat, g[0]*g[2]), cast(Mat, g[1]*g[2]), cast(Mat, g[0]*g[1]*g[2])]
sgn = [1, 1, 1, 1, -1, -1, -1, -1]
check('F5 rev=s1 dag s1 on Cl(1,2)', all(mz(cast(Mat, rev(b_) - s*b_)) for b_, s in zip(blades, sgn)), 'sigma1-twisted dagger fixes grades 0,1, flips 2,3 on all 8 blades')
check('F6 dag != rev in Cl(1,2)', not mz(cast(Mat, H(cast(Mat, I*s2)) - I*s2)), '(i s2)^dag = -i s2: dagger is not reversion for the B/C generators')
gA = [s1, s2, s3]; bA: list[Mat] = [one] + gA + [cast(Mat, gA[0]*gA[1]), cast(Mat, gA[0]*gA[2]), cast(Mat, gA[1]*gA[2]), cast(Mat, gA[0]*gA[1]*gA[2])]
check('F7 dag=rev in Cl(3,0)', all(mz(cast(Mat, H(b_) - s*b_)) for b_, s in zip(bA, sgn)), 'paper identification reversion = dagger holds for Cl(3,0) generators sigma_j (A, D)')

# ---------- 1. closure = partial trace; Schmidt weights ----------


@beartype
def ptrace_right(J: Mat) -> Mat:
    v = col([ent(J, i, j) for i in range(2) for j in range(2)])
    R = cast(Mat, v*v.H)
    return mat([[esum(ent(R, 2*i+j, 2*k+j) for j in range(2)) for k in range(2)] for i in range(2)])


for arm in 'ABDE':
    Jm = Jof(arm, Zc)
    check('S1-%s tr_right|J>><<J|=c(J)' % arm, mz(cast(Mat, ptrace_right(Jm) - clos(arm, Jm))), 'basis-independent: closure JJ^dag is the reduced row state')
Jm = Jof('C', Zr)
check('S1-C closure != partial trace', not mz(cast(Mat, ptrace_right(Jm) - clos('C', Jm))), 'J rev J is not tr_right|J>><<J| (decay branch, generic Z)')
# Schmidt identities (generic matrix, basis-independent)
m = rsyms('m0:8')
Jg = mat([[m[0]+I*m[1], m[2]+I*m[3]], [m[4]+I*m[5], m[6]+I*m[7]]])
X = cast(Mat, Jg*Jg.H); t = tr(X); d = det(X)
rho = cast(Mat, X / t)
check('S2 p+ + p- = 1, p+p- = detX/trX^2',
      z(expand(d) - expand(det(Jg)*sp.conjugate(det(Jg))))
      and z(sp.simplify(tr(rho) - 1))
      and z(sp.simplify(det(rho) - d/t**2)),
      'det X = |det J|^2; rho = X/trX has tr rho = 1 = p+ + p- and det rho = detX/trX^2 = p+p-')
# arm C: closure eigenvalues complex / trace nonpositive on decay branch
Jc = Jof('C', [1, 1, 1, 1]); Xc = clos('C', Jc)
ev = [expand(x) for x in eigvals(Xc).keys()]
check('S3-C Schmidt ill-posed: complex eigenvalues, tr=0', same(tr(Xc), 0) and same(set(ev), {2*I, -2*I}), 'Z=(1,1,1,1): J rev J = J^2 has eigenvalues +-2i and trace 0')
Xc2 = clos('C', Jof('C', [1, 1, 2, 2]))
check('S4-C trace negative', truth(cast(object, tr(Xc2) < 0)), 'Z=(1,1,2,2): tr J rev J = %s < 0' % tr(Xc2))
JX = Jof('C', Zc)
check('S5-C closure sigma1-selfadjoint, not Hermitian', mz(cast(Mat, rev(clos('C', JX)) - clos('C', JX))) and not mz(cast(Mat, Xc.H - Xc)), 'J rev J is selfadjoint for the indefinite form sigma1 only')
check('S6-C closure*s1 spacelike', z(expand(det(cast(Mat, clos('C', JX)*s1)) + det(JX)*sp.conjugate(det(JX)))), 'det(J s1 J^dag) = -|det J|^2 <= 0: covariant Hermitian part is spacelike, no H^3 point')

# ---------- 2. concurrence in Z-coordinates, decay branch ----------
S2 = esum(x**2 for x in Zr)
formulas: dict[str, sp.Expr] = {'A': S2, 'B': Zr[0]**2-Zr[1]**2+Zr[2]**2+Zr[3]**2, 'D': Zr[0]**2-Zr[1]**2-Zr[2]**2-Zr[3]**2,
                                'E': Zr[0]**2-Zr[1]**2-Zr[2]**2+Zr[3]**2}
for arm in 'ABDE':
    Jm = Jof(arm, Zr)
    ok = z(det(Jm) - formulas[arm]) and z(tr(cast(Mat, Jm*Jm.H)) - 2*S2)
    check('C1-%s det J, tr JJ^dag' % arm, ok, 'decay: C = |%s|/sum Z^2' % formulas[arm])
check('C2-A decay => C=1', z(conc('A', Jof('A', Zr)) - 1) and mz(cast(Mat, Jof('A', Zr)*Jof('A', Zr).H - S2*one)), 'arm A real Z: J = |Z| x unitary, C = 1 identically')
gap: dict[str, sp.Expr] = {'B': 4*Zr[1]**2*(Zr[0]**2+Zr[2]**2+Zr[3]**2), 'D': 4*Zr[0]**2*(Zr[1]**2+Zr[2]**2+Zr[3]**2),
                           'E': 4*(Zr[1]**2+Zr[2]**2)*(Zr[0]**2+Zr[3]**2)}
for arm in 'BDE':
    check('C2-%s decay => C<1 strictly' % arm, z(S2**2 - formulas[arm]**2 - gap[arm]), '1-C^2 = %s/(sum Z^2)^2 > 0 for all Z_a>0' % gap[arm])
prod: dict[str, list[Scalar]] = {'B': [1, 3, 2, 2], 'D': [3, 2, 2, 1], 'E': [1, 1, 1, 1]}
for arm, Zv in prod.items():
    Jm = Jof(arm, Zv)
    check('C3-%s decay reaches C=0' % arm, same(det(Jm), 0) and same(Jm.rank(), 1) and same(conc(arm, Jm), 0), 'Z=%s>0: rank-one J, product state' % Zv)
check('C3-A decay never C=0', z(conc('A', Jof('A', Zr)) - 1), 'arm A: product states unreachable on decay branch')
Jph = Jof('A', [1, I, 1, I])  # phase branch: Z_a = exp(i S_a/hbar), S = (0, pi/2, 0, pi/2)*hbar
check('C4-A phase branch reaches C=0', same(det(Jph), 0) and same(conc('A', Jph), 0), 'Z=(1,i,1,i), |Z_a|=1: rank one')
JphA = Jof('A', [expo(I*x) for x in th])
check('C5-A phase branch C formula', z(simp(sp.Abs(det(JphA))**2 - sp.Abs(esum(expo(2*I*x) for x in th))**2)) and z(tr(cast(Mat, JphA*JphA.H))-8), 'C = |sum e^{2i theta_a}|/4')
# C = sech d_H3 identity (basis independent), with observer u = 1
eta = psym('eta')
Xb = cast(Mat, sp.diag(expo(eta), expo(-eta)))  # boosted closure, rest frame u=1
coshd = tr(Xb)/(2*sp.sqrt(det(Xb)))
check('C6 C=2sqrt(det X)/trX = sech d, p+-=e^{+-eta}/2cosh', z((2*sp.sqrt(det(Xb))/tr(Xb) - 1/sp.cosh(eta)).rewrite(sp.exp)) and z((expo(eta)/tr(Xb) - expo(eta)/(2*sp.cosh(eta))).rewrite(sp.exp)) and z((coshd - sp.cosh(eta)).rewrite(sp.exp)), 'basis-independent (function of X only): holds A,B,D,E')
Jc2 = Jof('C', [2, 1, 1, 1])
check('C7-C "concurrence" > 1', same(conc('C', Jc2), sp.Rational(5, 3)), 'Z=(2,1,1,1) decay: 2|detJ|/tr(J rev J) = 10/6 > 1, no sech reading')
# C=1 iff multiple of unitary; arm B decay maximal only on boundary
check('C8-B C=1 only at Z1=0 (boundary)', z(conc('B', Jof('B', [Zr[0], 0, Zr[2], Zr[3]])) - 1), 'B decay attains C=1 only off the open orthant')

# ---------- 3. gauge / covariance of the closure ----------
U = cast(Mat, sp.diag(2, sp.Rational(1, 2)))
check('G1-C gauge group U(1,1)', mz(cast(Mat, U*s1*U.H - s1)) and mz(cast(Mat, clos('C', cast(Mat, JX*U)) - clos('C', JX))) and not mz(cast(Mat, clos('B', cast(Mat, Jof('B', Zr)*U)) - clos('B', Jof('B', Zr)))), 'J->J diag(2,1/2) fixes J rev J, moves JJ^dag: arm C gauge is noncompact U(1,1)')
G = mat([[1, 1], [0, 1]])
J0 = Jof('C', [1, 2, 3, 4])
lhs = clos('C', cast(Mat, G*J0))
check('G2-C closure not SL(2,C)-covariant', not mz(cast(Mat, lhs - G*clos('C', J0)*G.H)) and not mz(cast(Mat, lhs - G*clos('C', J0)*G.inv())), 'c_C(GJ) is neither G c G^dag nor G c G^-1')
check('G3-C c_C(GJ) = G c_C(J) s1 G^dag s1', mz(cast(Mat, lhs - G*clos('C', J0)*s1*G.H*s1)), 'only c_C(J) s1 transforms as a Hermitian vector (spacelike)')
for arm in 'ABDE':
    Jm = Jof(arm, Zc)
    check('G4-%s c(GJ)=G c(J) G^dag' % arm, mz(cast(Mat, clos(arm, cast(Mat, G*Jm)) - G*clos(arm, Jm)*G.H)), 'basis-independent')
# Kronecker
Ja, Jb = Jof('C', [1, 2, 3, 4]), Jof('C', [2, 1, 1, 3])
S11 = kron(s1, s1)
check('K1-C rev on tensor', mz(cast(Mat, kron(Ja, Jb)*S11*kron(Ja, Jb).H*S11 - kron(clos('C', Ja), clos('C', Jb)))), 'arm C closure still multiplicative on Kronecker products')
for arm in 'ABDE':
    Ja, Jb = Jof(arm, [1, 2, 3, 4]), Jof(arm, [2, 1, 1, 3])
    check('K1-%s' % arm, mz(cast(Mat, kron(Ja, Jb)*kron(Ja, Jb).H - kron(cast(Mat, Ja*Ja.H), cast(Mat, Jb*Jb.H)))), 'basis-independent')

# ---------- 4. Bell / CHSH ----------
eps = col([0, 1, -1, 0])
singlet2 = cast(Mat, 2*eps*eps.H/2)  # 2|e><e| with |e>=(01-10)/sqrt2 normalisation absorbed: eps unnormalised, |eps|^2=2
P_eps = cast(Mat, 2*eps*eps.H)  # |eps>> = vec of the form matrix [[0,1],[-1,0]], unnormalised


@beartype
def bellbox(arm: str) -> Mat:
    return msum((kron(e, e) for e in UNITS[arm]), cast(Mat, sp.zeros(4)))


check('B1-A sum e_a(x)e_a = 2|eps><eps|', mz(cast(Mat, bellbox('A') - P_eps)), 'arm A: Bell box is the spinor form epsilon')
for arm in 'BDE':
    check('B1-%s sum e_a(x)e_a != 2|eps><eps|' % arm, not mz(cast(Mat, bellbox(arm) - P_eps)), 'units change the Bell box')
evB = eigvals(bellbox('B')); evD = eigvals(bellbox('D')); evE = eigvals(bellbox('E'))
check('B2-B box not positive', same(evB, {2: 3, -2: 1}), 'eigenvalues %s: rho_B=box/4 not a state' % evB)
check('B2-D box not positive', same(evD, {2: 3, -2: 1}), 'eigenvalues %s: box = 2 SWAP, not a state' % evD)
phim = col([1, 0, 0, -1])
check('B2-E box = 2|Phi-><Phi-| (positive, rank 1)', mz(cast(Mat, bellbox('E') - 2*phim*phim.H)), 'arm E: a maximally entangled state, but not epsilon')
Gs = mat([[1, 1], [0, 1]])
check('B3 epsilon SL2-invariant, Phi- not', mz(cast(Mat, kron(Gs, Gs)*eps - eps)) and not mz(cast(Mat, kron(Gs, Gs)*phim - phim)), 'only epsilon is the invariant cap; arm E loses SL(2,C) invariance of the box')
a = rsyms('a1:4'); b = rsyms('b1:4')
asig = msum((cast(Mat, a[i]*[s1, s2, s3][i]) for i in range(3)), cast(Mat, sp.zeros(2))); bsig = msum((cast(Mat, b[i]*[s1, s2, s3][i]) for i in range(3)), cast(Mat, sp.zeros(2)))
corr: dict[str, sp.Expr] = {}
for arm in 'ABDE':
    rho = cast(Mat, bellbox(arm)/4)
    corr[arm] = expand(tr(cast(Mat, kron(asig, bsig)*rho)))
check('B4-A E(a,b) = -a.b', z(corr['A'] + a[0]*b[0] + a[1]*b[1] + a[2]*b[2]), 'singlet correlation')
check('B4-B E = a.diag(1,-1,-1).b', z(corr['B'] - (a[0]*b[0] - a[1]*b[1] - a[2]*b[2])), 'formal correlation of a non-state')
check('B4-D E = +a.b', z(corr['D'] - (a[0]*b[0] + a[1]*b[1] + a[2]*b[2])), 'formal correlation of a non-state (no quantum state has E=+a.b)')
check('B4-E E = a.diag(-1,1,1).b', z(corr['E'] - (-a[0]*b[0] + a[1]*b[1] + a[2]*b[2])), 'Phi- correlation')

Setting: TypeAlias = Sequence[Scalar]


@beartype
def S_of(arm: str, A_: Setting, A2: Setting, B_: Setting, B2: Setting) -> sp.Expr:
    @beartype
    def E(u: Setting, v: Setting) -> sp.Expr:
        return corr[arm].subs(dict(zip(a + b, list(u) + list(v))))
    return simp(E(A_, B_) - E(A_, B2) + E(A2, B_) + E(A2, B2))


r = 1/sp.sqrt(2)
Rm: dict[str, Mat] = {'A': cast(Mat, -sp.eye(3)), 'B': cast(Mat, sp.diag(1, -1, -1)), 'D': cast(Mat, sp.eye(3)), 'E': cast(Mat, sp.diag(-1, 1, 1))}
sett: dict[str, tuple[Setting, Setting, Setting, Setting]] = {}
for arm in 'ABDE':
    bb = cast(Mat, Rm[arm].T*col([r, 0, r])); bp = cast(Mat, Rm[arm].T*col([r, 0, -r]))
    sett[arm] = ((0, 0, 1), (1, 0, 0), tuple(flat(bb)), tuple(flat(bp)))
for arm in 'ABDE':
    A_, A2, B_, B2 = sett[arm]
    check('B5-%s |S| = 2sqrt2 attained' % arm, z(sp.Abs(S_of(arm, A_, A2, B_, B2)) - 2*sp.sqrt(2)), 'formal maximum over unit settings (orthogonal R); a genuine state only in A, E')
# Tsirelson upper bound for a positive state (basis-independent): S^2 operator identity
Aop, Apop = s3, s1
Bop, Bpop = cast(Mat, (s1+s3)/sp.sqrt(2)), cast(Mat, (s1-s3)/sp.sqrt(2))
Sop = cast(Mat, kron(Aop, Bop) + kron(Aop, Bpop) + kron(Apop, Bop) - kron(Apop, Bpop))
comm = cast(Mat, Aop*Apop - Apop*Aop); commB = cast(Mat, Bop*Bpop - Bpop*Bop)
check('B6 S^2 = 4 - [A,A\'](x)[B,B\']', mz(cast(Mat, Sop*Sop - 4*sp.eye(4) + kron(comm, commB))), 'Landau identity => |S|<=2sqrt2 for positive states, basis-independent (A,B,D,E in their positive-state sense)')
# local bound
check('B7 local answer sheets |S| = 2 for all 16 (so |S|<=2)', all(abs(A_*(B_-B2)+A2*(B_+B2)) == 2 for A_, A2, B_, B2 in P_([1, -1], repeat=4)), 'basis-independent; all arms with positive form')
# arm C: indefinite sigma1 form breaks even the local bound
tt = cast(sp.Expr, sp.Integer(2))
Aind = mat([[0, tt], [1/tt, 0]])
check('B8-C Aind is sigma1-selfadjoint involution', mz(cast(Mat, s1*Aind.H*s1 - Aind)) and mz(cast(Mat, Aind*Aind - one)), 'a "+-1 observable" for the sigma1 form')
phi = cast(Mat, col([1, 1])/sp.sqrt(2))
nrm = el(cast(Mat, phi.H*s1*phi), 0); mA = simp(el(cast(Mat, phi.H*s1*Aind*phi), 0))
check('B9-C one-site expectation > 1', same(nrm, 1) and same(mA, sp.Rational(5, 4)), '<phi|s1 A|phi> = 5/4 with sigma1-norm 1: no [-1,1] range')
psi = kron(phi, phi); eta2 = kron(s1, s1)


@beartype
def Ec(X1: Mat, Y1: Mat) -> sp.Expr:
    return simp(el(cast(Mat, psi.H*eta2*kron(X1, Y1)*psi), 0))


Sc = Ec(Aind, Aind) - Ec(Aind, cast(Mat, -Aind)) + Ec(Aind, Aind) + Ec(Aind, cast(Mat, -Aind))
check('B10-C product vector, CHSH > 2sqrt2', same(el(cast(Mat, psi.H*eta2*psi), 0), 1) and same(Sc, sp.Rational(25, 8)) and truth(cast(object, Sc > 2*sp.sqrt(2))), 'S = 25/8 > 2sqrt2 > 2 from a PRODUCT vector: both bounds ill-posed under the indefinite form')
T = psym('T')
AT = mat([[0, T], [1/T, 0]])
mT = simp(el(cast(Mat, phi.H*s1*AT*phi), 0))
check('B11-C unbounded', z(mT - (T + 1/T)/2), 'S = 2((T+1/T)/2)^2 -> infinity')

# ---------- 5. Necessity chain ----------


@beartype
def realspan_closed(arm: str) -> bool:
    E_ = UNITS[arm]
    # closure: each product e_i e_j must be a REAL combination of the units
    basis = cast(Mat, mat([[x for e in E_ for x in [sp.re(e[k]) for k in range(4)] + [sp.im(e[k]) for k in range(4)]]]).reshape(4, 8).T)
    for ei in E_:
        for ej in E_:
            p = cast(Mat, ei*ej)
            vec = col([sp.re(p[k]) for k in range(4)] + [sp.im(p[k]) for k in range(4)])
            sol = linsolve(basis, vec)
            if same(sol, EMPTY): return False
    return True


check('N1-A real span = H (closed, e_j^2=-1)', realspan_closed('A') and all(mz(cast(Mat, e*e + one)) for e in UNITS['A'][1:]), 'J in C(x)H with channels = quaternion units')
check('N1-B real span not a subalgebra', not realspan_closed('B'), 's1 * i s2 = -s3 not in span: "C(x)H" reading of channels fails')
check('N1-D real span not a subalgebra', not realspan_closed('D'), 's1 s2 = i s3 not in span (paravectors, grade 0+1)')
check('N1-E real span closed, split quaternions', realspan_closed('E') and same([simp(ent(cast(Mat, e*e), 0, 0)) for e in UNITS['E'][1:]], [1, 1, -1]), 'subalgebra = M2(R)-type, not H')
Rz = mat([[expo(-I*PI/8), 0], [0, expo(I*PI/8)]])


@beartype
def slice_stable(arm: str) -> bool:
    E_ = UNITS[arm]
    basis = cast(Mat, mat([[x for e in E_ for x in [sp.re(e[k]) for k in range(4)] + [sp.im(e[k]) for k in range(4)]]]).reshape(4, 8).T)
    for e in E_[1:]:
        p = msimp(cast(Mat, Rz*e*Rz.H))
        vec = col([simp(sp.re(p[k])) for k in range(4)] + [simp(sp.im(p[k])) for k in range(4)])
        sol = linsolve(basis, vec)
        if same(sol, EMPTY): return False
    return True


for arm, exp_ in [('A', True), ('D', True), ('B', False), ('E', False)]:
    check('N2-%s decay slice SU(2)-stable = %s' % (arm, exp_), slice_stable(arm) == exp_, 'real-Z carriers under rotation about z by pi/4')
for arm in 'ABCDE':
    check('N3-%s C-span of e_j = sl2 (1+3 split over C)' % arm, all(same(tr(e), 0) for e in UNITS[arm][1:]) and same(mat([flat(e) for e in UNITS[arm][1:]]).rank(), 3), 'basis-independent for complex Z')
Hd = mat([[2, 1], [1, 1]])
check('N4 non-unitary conj moves C (corrected row)', not same(conc('A', cast(Mat, Hd*Jof('A', [1, 1, 1, 1])*Hd.inv())), 1), 'algebra iso not carrying rev to dag moves C: in arm C the closure itself uses rev != dag')


# ---------------------------------------------------------------- Part 2: numerical (jaxtyping)
# Floating-point re-test of a representative subset of Part 1, one or more per row group.
# Independent of Part 1: units and settings are re-entered as numpy arrays, not converted from sympy.
# Counted separately from the exact (Part 1) total.
NUM = Tally()
TOL = 1e-9
C2 = Complex128[np.ndarray, "2 2"]
C4 = Complex128[np.ndarray, "4 4"]
NONE: C2 = np.eye(2, dtype=np.complex128)
NS1: C2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
NS2: C2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
NS3: C2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
NUNITS: dict[str, Complex128[np.ndarray, "4 2 2"]] = {
    'A': np.stack([NONE, -1j*NS1, -1j*NS2, -1j*NS3]),
    'B': np.stack([NONE, NS1, 1j*NS2, 1j*NS3]),
    'C': np.stack([NONE, NS1, 1j*NS2, 1j*NS3]),
    'D': np.stack([NONE, NS1, NS2, NS3]),
    'E': np.stack([NONE, -NS3, NS2, -1j*NS1]),
}
nrng = np.random.default_rng(20261212)


@jaxtyped(typechecker=beartype)
def nrand_c(n: int) -> Complex128[np.ndarray, "n"]:
    out: Complex128[np.ndarray, "n"] = nrng.normal(size=n) + 1j*nrng.normal(size=n)
    return out


@jaxtyped(typechecker=beartype)
def nrand_pos() -> Complex128[np.ndarray, "4"]:
    """Decay branch: Z_a = exp(-H_a/tau) > 0."""
    out: Complex128[np.ndarray, "4"] = np.exp(-nrng.uniform(0.0, 3.0, size=4)).astype(np.complex128)
    return out


@jaxtyped(typechecker=beartype)
def nunit3() -> Float64[np.ndarray, "3"]:
    v: Float64[np.ndarray, "3"] = nrng.normal(size=3)
    out: Float64[np.ndarray, "3"] = v/np.linalg.norm(v)
    return out


@jaxtyped(typechecker=beartype)
def njof(arm: str, Z: Complex128[np.ndarray, "4"]) -> C2:
    out: C2 = np.tensordot(Z, NUNITS[arm], axes=1)
    return out


@jaxtyped(typechecker=beartype)
def ndag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


@jaxtyped(typechecker=beartype)
def nrev(m: C2) -> C2:
    out: C2 = NS1 @ ndag(m) @ NS1
    return out


@jaxtyped(typechecker=beartype)
def nclos(arm: str, J: C2) -> C2:
    out: C2 = J @ nrev(J) if arm == 'C' else J @ ndag(J)
    return out


@jaxtyped(typechecker=beartype)
def nptrace_right(J: C2) -> C2:
    """tr_right |J>><<J| with |J>> = sum_ij J_ij |i>|j>."""
    v: Complex128[np.ndarray, "4"] = J.reshape(4)
    R: C4 = np.outer(v, v.conj())
    out: C2 = np.trace(R.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    return out


@jaxtyped(typechecker=beartype)
def nconc(arm: str, J: C2) -> float:
    """2|det J| / tr c(J); for arm C only the real part of the trace is meaningful on the decay branch."""
    return float(2*abs(np.linalg.det(J))/np.trace(nclos(arm, J)).real)


@jaxtyped(typechecker=beartype)
def nmaxabs(m: Complex128[np.ndarray, "*dims"]) -> float:
    return float(np.abs(m).max())


@jaxtyped(typechecker=beartype)
def nbellbox(arm: str) -> C4:
    out: C4 = np.zeros((4, 4), dtype=np.complex128)
    units: Complex128[np.ndarray, "4 2 2"] = NUNITS[arm]
    for k in range(4):
        e: C2 = units[k]
        term: C4 = np.kron(e, e)
        out = out + term
    return out


@jaxtyped(typechecker=beartype)
def nsig(v: Float64[np.ndarray, "3"]) -> C2:
    out: C2 = v[0]*NS1 + v[1]*NS2 + v[2]*NS3
    return out


@jaxtyped(typechecker=beartype)
def ncorr(box: C4, u: Float64[np.ndarray, "3"], v: Float64[np.ndarray, "3"]) -> float:
    """E(u, v) = tr((u.sigma (x) v.sigma) box/4)."""
    return float(np.trace(np.kron(nsig(u), nsig(v)) @ box/4).real)


@jaxtyped(typechecker=beartype)
def nchsh(box: C4, A_: Float64[np.ndarray, "3"], A2: Float64[np.ndarray, "3"],
          B_: Float64[np.ndarray, "3"], B2: Float64[np.ndarray, "3"]) -> float:
    return ncorr(box, A_, B_) - ncorr(box, A_, B2) + ncorr(box, A2, B_) + ncorr(box, A2, B2)


@jaxtyped(typechecker=beartype)
def nreal8(m: C2) -> Float64[np.ndarray, "8"]:
    flat4: Complex128[np.ndarray, "4"] = m.reshape(4)
    out: Float64[np.ndarray, "8"] = np.concatenate([np.real(flat4), np.imag(flat4)])
    return out


@jaxtyped(typechecker=beartype)
def nspan_residual(arm: str) -> float:
    """Largest least-squares residual of e_i e_j against the REAL span of the units (0 iff closed)."""
    basis: Float64[np.ndarray, "8 4"] = np.stack([nreal8(e) for e in NUNITS[arm]], axis=1)
    worst = 0.0
    for ei in NUNITS[arm]:
        for ej in NUNITS[arm]:
            target = nreal8(ei @ ej)
            coef = np.linalg.lstsq(basis, target, rcond=None)[0]
            worst = max(worst, float(np.abs(basis @ coef - target).max()))
    return worst




@beartype
def ncheck(lab: str, ok: bool | np.bool_, txt: str) -> None:
    """NUM.check with numpy bools converted to Python bools."""
    NUM.check(lab, bool(ok), txt)


# -- group 0: frame changes and reversion
NZS = [nrand_c(4) for _ in range(200)]
ncheck('nF1 B=A(Z0,iZ1,-Z2,-Z3)', max(nmaxabs(njof('B', Zn) - njof('A', Zn*np.array([1, 1j, -1, -1]))) for Zn in NZS) < TOL,
       '200 random complex Z')
ncheck('nF3 E=A(Z0,Z3,iZ2,-iZ1)', max(nmaxabs(njof('E', Zn) - njof('A', np.array([Zn[0], Zn[3], 1j*Zn[2], -1j*Zn[1]]))) for Zn in NZS) < TOL,
       '200 random complex Z')
ng = [NS1, 1j*NS2, 1j*NS3]
nblades = [NONE] + ng + [ng[0] @ ng[1], ng[0] @ ng[2], ng[1] @ ng[2], ng[0] @ ng[1] @ ng[2]]
ncheck('nF5 rev=s1 dag s1 on Cl(1,2)', max(nmaxabs(nrev(bl) - sg*bl) for bl, sg in zip(nblades, sgn)) < TOL, 'signs (+,+,+,+,-,-,-,-) on 8 blades')
# -- group 1: closure = partial trace; Schmidt weights
for arm in 'ABDE':
    ncheck('nS1-%s tr_right|J>><<J|=c(J)' % arm, max(nmaxabs(nptrace_right(njof(arm, Zn)) - nclos(arm, njof(arm, Zn))) for Zn in NZS) < TOL,
           '200 random complex Z')
NJC = njof('C', nrand_pos())
ncheck('nS1-C closure != partial trace', nmaxabs(nptrace_right(NJC) - nclos('C', NJC)) > 1e-3,
       'random decay-branch Z')


@jaxtyped(typechecker=beartype)
def nschmidt_ok(Jn: C2) -> bool:
    """Schmidt weights p+- = eig(X)/tr X of X = J J^dag: sum 1, product |det J|^2/trX^2, C = 2 sqrt(p+ p-)."""
    Xn: C2 = Jn @ ndag(Jn)
    trX = float(np.trace(Xn).real)
    pw: Float64[np.ndarray, "2"] = np.linalg.eigvalsh(Xn)/trX
    dJ = float(abs(np.linalg.det(Jn)))
    return (abs(float(pw.sum()) - 1) < TOL and abs(float(pw[0]*pw[1]) - dJ**2/trX**2) < TOL
            and abs(2*float(np.sqrt(max(float(pw[0]*pw[1]), 0.0))) - nconc('A', Jn)) < 1e-7)


ncheck('nS2 p+ + p- = 1, p+p- = |detJ|^2/trX^2, C = 2sqrt(p+p-)', all(nschmidt_ok(Zn.reshape(2, 2)) for Zn in NZS),
       '200 random generic J, eigenvalues of X = JJ^dag')
evC: Complex128[np.ndarray, "2"] = np.linalg.eigvals(nclos('C', njof('C', np.ones(4, dtype=np.complex128))))
ncheck('nS3-C closure eigenvalues +-2i, tr=0', bool(np.allclose(np.sort_complex(evC), [-2j, 2j], atol=TOL))
       and abs(complex(np.trace(nclos('C', njof('C', np.ones(4, dtype=np.complex128)))))) < TOL, 'Z=(1,1,1,1)')
# -- group 2: concurrence, decay branch
NSIGNS: dict[str, Float64[np.ndarray, "4"]] = {'A': np.array([1.0, 1.0, 1.0, 1.0]), 'B': np.array([1.0, -1.0, 1.0, 1.0]),
                                               'D': np.array([1.0, -1.0, -1.0, -1.0]), 'E': np.array([1.0, -1.0, -1.0, 1.0])}
NZP = [nrand_pos() for _ in range(200)]


@jaxtyped(typechecker=beartype)
def nformula(arm: str, Zn: Complex128[np.ndarray, "4"]) -> complex:
    """det J on the decay branch: sum_a sign_a Z_a^2 (signs from Part 1's `formulas`)."""
    return complex(np.dot(NSIGNS[arm], Zn**2))


for arm in 'ABDE':
    ncheck('nC1-%s det J = formula, tr JJ^dag = 2 sum Z^2' % arm,
           all(abs(complex(np.linalg.det(njof(arm, Zn))) - nformula(arm, Zn)) < TOL
               and abs(complex(np.trace(nclos(arm, njof(arm, Zn)))) - 2*complex(np.sum(Zn**2))) < TOL for Zn in NZP),
           '200 random decay-branch Z')
ncheck('nC2-A decay => C=1', all(abs(nconc('A', njof('A', Zn)) - 1) < TOL for Zn in NZP), '200 random decay-branch Z')
for arm in 'BDE':
    ncheck('nC2-%s decay => C<1' % arm, all(nconc(arm, njof(arm, Zn)) < 1 for Zn in NZP), '200 random decay-branch Z')
for arm, Zl in (('B', [1, 3, 2, 2]), ('D', [3, 2, 2, 1]), ('E', [1, 1, 1, 1])):
    ncheck('nC3-%s decay reaches C=0' % arm, nconc(arm, njof(arm, np.array(Zl, dtype=np.complex128))) < TOL, 'Z=%s' % Zl)
ncheck('nC7-C "concurrence" = 5/3 > 1', abs(nconc('C', njof('C', np.array([2, 1, 1, 1], dtype=np.complex128))) - 5/3) < TOL, 'Z=(2,1,1,1)')
# -- group 3: gauge / covariance, Kronecker
NG: C2 = nrand_c(4).reshape(2, 2)
for arm in 'ABDE':
    ncheck('nG4-%s c(GJ)=G c(J) G^dag' % arm, max(nmaxabs(nclos(arm, NG @ njof(arm, Zn)) - NG @ nclos(arm, njof(arm, Zn)) @ ndag(NG))
                                                for Zn in NZS) < 1e-8, 'random complex G, 200 random complex Z')
NU: C2 = np.diag([2, 0.5]).astype(np.complex128)
ncheck('nG1-C J->J diag(2,1/2) fixes J rev J', max(nmaxabs(nclos('C', njof('C', Zn) @ NU) - nclos('C', njof('C', Zn))) for Zn in NZS) < 1e-8,
       '200 random complex Z')
NS11: C4 = np.kron(NS1, NS1)
NJa, NJb = njof('C', nrand_c(4)), njof('C', nrand_c(4))
ncheck('nK1-C rev on tensor', nmaxabs(np.kron(NJa, NJb) @ NS11 @ ndag(np.kron(NJa, NJb)) @ NS11 - np.kron(nclos('C', NJa), nclos('C', NJb))) < 1e-8,
       'random complex Z')
# -- group 4: Bell / CHSH
NEPS: Complex128[np.ndarray, "4"] = np.array([0, 1, -1, 0], dtype=np.complex128)
NPHIM: Complex128[np.ndarray, "4"] = np.array([1, 0, 0, -1], dtype=np.complex128)
ncheck('nB1-A box = 2|eps><eps|', nmaxabs(nbellbox('A') - 2*np.outer(NEPS, NEPS.conj())) < TOL, 'arm A')
ncheck('nB2-E box = 2|Phi-><Phi-|', nmaxabs(nbellbox('E') - 2*np.outer(NPHIM, NPHIM.conj())) < TOL, 'arm E')
NBOXEV = {'A': [0.0, 0.0, 0.0, 4.0], 'B': [-2.0, 2.0, 2.0, 2.0], 'D': [-2.0, 2.0, 2.0, 2.0], 'E': [0.0, 0.0, 0.0, 4.0]}
for arm in 'ABDE':
    bev: Float64[np.ndarray, "4"] = np.linalg.eigvalsh(nbellbox(arm))
    ncheck('nB2-%s Bell box eigenvalues %s' % (arm, NBOXEV[arm]), bool(np.allclose(bev, NBOXEV[arm], atol=TOL)), 'Hermitian box, eigvalsh')
NRM: dict[str, Float64[np.ndarray, "3 3"]] = {'A': -np.eye(3), 'B': np.diag([1.0, -1.0, -1.0]), 'D': np.eye(3), 'E': np.diag([-1.0, 1.0, 1.0])}
NAB = [(nunit3(), nunit3()) for _ in range(200)]
for arm in 'ABDE':
    ncheck('nB4-%s E(a,b) = a.R.b' % arm, all(abs(ncorr(nbellbox(arm), ua, vb) - float(ua @ NRM[arm] @ vb)) < TOL for ua, vb in NAB),
           '200 random unit a, b')
nr = 1/np.sqrt(2)
for arm in 'ABDE':
    nb: Float64[np.ndarray, "3"] = NRM[arm].T @ np.array([nr, 0.0, nr]); nbp: Float64[np.ndarray, "3"] = NRM[arm].T @ np.array([nr, 0.0, -nr])
    ncheck('nB5-%s |S| = 2sqrt2 attained' % arm,
           abs(abs(nchsh(nbellbox(arm), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), nb, nbp)) - 2*np.sqrt(2)) < TOL, 'Part 1 settings')


@jaxtyped(typechecker=beartype)
def nlandau(A_: C2, A2: C2, B_: C2, B2: C2) -> float:
    """Residual of S^2 = 4 - [A,A'](x)[B,B'] for +-1 observables."""
    S: C4 = np.kron(A_, B_) + np.kron(A_, B2) + np.kron(A2, B_) - np.kron(A2, B2)
    return nmaxabs(S @ S - 4*np.eye(4) + np.kron(A_ @ A2 - A2 @ A_, B_ @ B2 - B2 @ B_))


ncheck('nB6 S^2 = 4 - [A,A\'](x)[B,B\']', nlandau(NS3, NS1, (NS1+NS3)/np.sqrt(2), (NS1-NS3)/np.sqrt(2)) < TOL
       and max(nlandau(nsig(nunit3()), nsig(nunit3()), nsig(nunit3()), nsig(nunit3())) for _ in range(200)) < 1e-8,
       'Part 1 settings and 200 random unit settings')


@jaxtyped(typechecker=beartype)
def nind(T_: float) -> C2:
    out: C2 = np.array([[0, T_], [1/T_, 0]], dtype=np.complex128)
    return out


nphi: Complex128[np.ndarray, "2"] = np.array([1, 1], dtype=np.complex128)/np.sqrt(2)
npsi: Complex128[np.ndarray, "4"] = np.kron(nphi, nphi)
NETA2: C4 = np.kron(NS1, NS1)


@jaxtyped(typechecker=beartype)
def nEc(X1: C2, Y1: C2) -> complex:
    return complex(npsi.conj() @ NETA2 @ np.kron(X1, Y1) @ npsi)


NAIND = nind(2.0)
nSc = nEc(NAIND, NAIND) - nEc(NAIND, -NAIND) + nEc(NAIND, NAIND) + nEc(NAIND, -NAIND)
ncheck('nB8-C Aind sigma1-selfadjoint involution', nmaxabs(NS1 @ ndag(NAIND) @ NS1 - NAIND) < TOL and nmaxabs(NAIND @ NAIND - NONE) < TOL, 'T=2')
ncheck('nB10-C product vector, CHSH = 25/8 > 2sqrt2', abs(complex(npsi.conj() @ NETA2 @ npsi) - 1) < TOL and abs(nSc - 25/8) < TOL
       and nSc.real > 2*np.sqrt(2), 'sigma1 (x) sigma1 form, T=2')
ncheck('nB11-C <phi|s1 A_T|phi> = (T+1/T)/2', all(abs(complex(nphi.conj() @ NS1 @ nind(float(Tv)) @ nphi) - (Tv + 1/Tv)/2) < 1e-9*Tv
                                                  for Tv in np.geomspace(1e-3, 1e3, 61)), 'T in [1e-3, 1e3]')
# -- group 5: necessity chain
for arm, closed in (('A', True), ('B', False), ('D', False), ('E', True)):
    ncheck('nN1-%s real span closed = %s' % (arm, closed), (nspan_residual(arm) < TOL) == closed, 'least-squares residual of e_i e_j')
ncheck('nN1-A e_j^2 = -1', all(nmaxabs(e @ e + NONE) < TOL for e in NUNITS['A'][1:]), 'quaternion units')
for arm in 'ABCDE':
    ncheck('nN3-%s e_j traceless, C-rank 3' % arm, all(abs(complex(np.trace(e))) < TOL for e in NUNITS[arm][1:])
           and int(np.linalg.matrix_rank(NUNITS[arm][1:].reshape(3, 4))) == 3, 'basis-independent')

print('\nPart 2 (numeric, not counted in the exact total): %d PASS / %d FAIL' % (NUM.passed, NUM.failed))
print('\n%d PASS / %d FAIL' % (EXACT.passed, EXACT.failed))
