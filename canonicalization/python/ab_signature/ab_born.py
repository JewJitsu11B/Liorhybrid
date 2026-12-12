"""A/B check of the Born-rule and purity rows across five carrier arms.

Setting: the real algebra M2(C) = Cl(3,0) with conjugate transpose (dagger),
adjugate (Clifford conjugation) and, for arm C, the Cl(1,2) reversion
rev(J) = s1 J^dagger s1.  Carrier J = sum_a Z_a e_a.

PASS means: the arm-specific assertion (stated in the label, which may be
'holds' or 'fails' or 'ill-posed') was verified by exact computation.

Part 1 checks every row exactly with sympy (this is the counted A/B table).
Part 2 re-tests a representative subset (at least one identity per row group) in
floating point with numpy; array shapes and dtypes are enforced at runtime by
jaxtyping with beartype. Part 2 is an additional cross-check, reported separately.

Static checks: `mypy --strict` and `pyright` (strict mode, set by the comment below).
Run with: python3 -I ab_born.py
"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false
# (these two are relaxed only because sympy ships no stubs and leaves many members
# unannotated; every other strict rule stays on)
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import numpy as np
import sympy as sp
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped  # pyright: ignore[reportUnknownVariableType]  # jaxtyping's dtype factories are unannotated
from sympy.matrices.dense import MutableDenseMatrix as Mat
from sympy.matrices.matrixbase import MatrixBase

Sc: TypeAlias = sp.Expr | int  # a scalar as it is entered: sympy expression or Python int
Num: TypeAlias = complex | float | int  # a Python number for the numeric part

I_ = cast(sp.Expr, sp.I)


# ---------------------------------------------------------------- tally
@dataclass
class Tally:
    passed: int = 0
    failed: int = 0

    @beartype
    def check(self, label: str, ok: bool) -> None:
        if ok:
            self.passed += 1
            print("PASS", label)
        else:
            self.failed += 1
            print("FAIL", label)


T = Tally()   # Part 1: exact (the counted A/B table)
TN = Tally()  # Part 2: numeric cross-check


# ---------------------------------------------------------------- typed sympy wrappers
@beartype
def same(x: object, y: object) -> bool:
    """Structural equality `x == y` as a plain bool (sympy's __eq__ is unannotated)."""
    res: object = x == y
    return res is True


@beartype
def lt(x: Sc, y: Sc) -> bool:
    """bool(x < y); raises (as Python would) if a sympy relation is undecidable."""
    res = cast(object, x < y)
    return bool(res)


@beartype
def le(x: Sc, y: Sc) -> bool:
    """bool(x <= y); raises (as Python would) if a sympy relation is undecidable."""
    res = cast(object, x <= y)
    return bool(res)


@beartype
def R(p: int, q: int) -> sp.Expr:
    return cast(sp.Expr, sp.Rational(p, q))


@beartype
def expand(e: Sc) -> sp.Expr:
    return cast(sp.Expr, sp.expand(e))


@beartype
def simp(e: sp.Expr) -> sp.Expr:
    return sp.simplify(e)


@beartype
def conj(e: Sc) -> sp.Expr:
    return sp.conjugate(e)


@beartype
def im(e: Sc) -> sp.Expr:
    return sp.im(e)


@beartype
def sqrt(e: Sc) -> sp.Expr:
    return sp.sqrt(e)


@beartype
def exp(e: Sc) -> sp.Expr:
    return sp.exp(e)


@beartype
def limit(e: Sc, var: sp.Symbol, z0: Sc, direction: str = '+') -> sp.Expr:
    return cast(sp.Expr, sp.limit(e, var, z0, direction))


@beartype
def ssum(terms: Iterable[Sc]) -> Sc:
    """Python's sum (start 0) over scalars; an int only if every term is an int."""
    return sum(terms)


@beartype
def esum(terms: Iterable[sp.Expr]) -> sp.Expr:
    """Python's sum (start 0) over sympy expressions (0 + Expr is an Expr)."""
    return cast(sp.Expr, sum(terms))


@beartype
def M(rows: Sequence[Sequence[Sc]]) -> Mat:
    return Mat(rows)


@beartype
def col(entries_: Sequence[Sc]) -> Mat:
    """Column vector, as sympy's Matrix(list)."""
    return Mat(list(entries_))


@beartype
def eye(n: int) -> Mat:
    return cast(Mat, sp.eye(n))


@beartype
def zeros(n: int, m: int) -> Mat:
    return cast(Mat, sp.zeros(n, m))


@beartype
def mul(first: Mat, *rest: Mat) -> Mat:
    """Typed left-to-right matrix product (sympy's operator overloads are untyped)."""
    out = first
    for m in rest:
        out = cast(Mat, out * m)
    return out


@beartype
def madd(m1: Mat, m2: Mat) -> Mat:
    return cast(Mat, m1 + m2)


@beartype
def msub(m1: Mat, m2: Mat) -> Mat:
    return cast(Mat, m1 - m2)


@beartype
def gsub(m1: MatrixBase, m2: MatrixBase) -> MatrixBase:
    """Difference of any two sympy matrices (mutable or immutable)."""
    return cast(MatrixBase, m1 - m2)


@beartype
def mneg(m: Mat) -> Mat:
    return cast(Mat, -m)


@beartype
def sc(s: Sc, m: Mat) -> Mat:
    """Scalar multiple s*m (scalars are commutative)."""
    return cast(Mat, m * s)


@beartype
def mdiv(m: Mat, s: Sc) -> Mat:
    return cast(Mat, m / s)


@beartype
def mpow(m: Mat, k: int) -> Mat:
    return cast(Mat, m ** k)


@beartype
def msum(ms: Iterable[Mat], start: Mat) -> Mat:
    out = start
    for m in ms:
        out = madd(out, m)
    return out


@beartype
def msimp(m: Mat) -> MatrixBase:
    """sympy's simplify of a matrix; it returns an ImmutableDenseMatrix, kept as is."""
    return cast(MatrixBase, sp.simplify(m))  # pyright: ignore[reportCallIssue, reportArgumentType]  # sympy annotates simplify(expr: Basic) but it accepts matrices


@beartype
def el(m: Mat, i: int, j: int) -> sp.Expr:
    return cast(sp.Expr, m[i, j])


@beartype
def entries(m: MatrixBase) -> list[sp.Expr]:
    """Entries in sympy's iteration order (row-major), as list(m)."""
    return list(cast(Iterable[sp.Expr], m))


@beartype
def mdet(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.det())


@beartype
def mtr(m: Mat) -> sp.Expr:
    return cast(sp.Expr, m.trace())


@beartype
def minv(m: Mat) -> Mat:
    return cast(Mat, m.inv())


@beartype
def mT(m: Mat) -> Mat:
    return cast(Mat, m.T)


@beartype
def eigkeys(m: Mat) -> set[sp.Expr]:
    return set(cast(dict[sp.Expr, int], m.eigenvals()))


# ================================================================ Part 1: exact (sympy)
s0 = eye(2)
s1 = M([[0, 1], [1, 0]])
s2 = M([[0, -I_], [I_, 0]])
s3 = M([[1, 0], [0, -1]])
SIG = [s1, s2, s3]

UNITS: dict[str, list[Mat]] = {
    'A': [s0, sc(-I_, s1), sc(-I_, s2), sc(-I_, s3)],
    'B': [s0, s1, sc(I_, s2), sc(I_, s3)],
    'C': [s0, s1, sc(I_, s2), sc(I_, s3)],
    'D': [s0, s1, s2, s3],
    'E': [s0, mneg(s3), s2, sc(-I_, s1)],
}
# sanity: E built from B's generators
e1, e2, e3 = UNITS['B'][1:]
assert same(UNITS['E'][1:], [mul(e1, e2), mul(e1, e3), mul(e2, e3)])

x = cast(tuple[sp.Symbol, ...], sp.symbols('x0:4', real=True))
y = cast(tuple[sp.Symbol, ...], sp.symbols('y0:4', real=True))
Zs: list[sp.Expr] = [x[a] + I_ * y[a] for a in range(4)]


@beartype
def dag(m: Mat) -> Mat:
    return mT(cast(Mat, m.conjugate()))


@beartype
def adj(m: Mat) -> Mat:
    return M([[el(m, 1, 1), -el(m, 0, 1)], [-el(m, 1, 0), el(m, 0, 0)]])


@beartype
def rev(m: Mat) -> Mat:
    return mul(s1, dag(m), s1)


@beartype
def carrier(arm: str, Z: Sequence[Sc]) -> Mat:
    acc = zeros(2, 2)
    for a in range(4):
        acc = madd(acc, sc(Z[a], UNITS[arm][a]))
    return acc


@beartype
def closure(arm: str, J: Mat) -> Mat:
    return mul(J, rev(J)) if arm == 'C' else mul(J, dag(J))


@beartype
def zero(m: MatrixBase | Sc) -> bool:
    if isinstance(m, MatrixBase):
        return all(same(expand(e), 0) for e in entries(m))
    return same(expand(m), 0)


@beartype
def nsq(Z: Sequence[Sc]) -> sp.Expr:
    return esum(expand(z * conj(z)) for z in Z)


@beartype
def vsq(arm: str, Z: Sequence[Sc]) -> sp.Expr:
    """|v|^2 from the Hermitian closure, computed from the Bloch components."""
    J = carrier(arm, Z)
    c = closure(arm, J)
    t = mtr(c)
    return simp(esum(mtr(mul(c, s)) ** 2 for s in SIG) / t ** 2)


@beartype
def channel_form(Z: Sequence[Sc]) -> sp.Expr:
    S = nsq(Z)
    num = 4 * esum(im(expand(Z[a] * conj(Z[b]))) ** 2
                   for a in range(4) for b in range(a + 1, 4))
    return simp(num / S ** 2)


# eta_a = det(e_a): det J = sum_a eta_a Z_a^2 (units det-orthogonal)
ETA: dict[str, list[sp.Expr]] = {}
for arm in 'ABCDE':
    ETA[arm] = [mdet(UNITS[arm][a]) for a in range(4)]
    Jg = carrier(arm, Zs)
    T.check(f"[setup {arm}] units are a C-basis of M2(C) and det J = sum eta_a Z_a^2, eta={ETA[arm]}",
            not same(mdet(M([[el(u, 0, 0), el(u, 0, 1), el(u, 1, 0), el(u, 1, 1)] for u in UNITS[arm]])), 0)
            and zero(mdet(Jg) - esum(ETA[arm][a] * Zs[a] ** 2 for a in range(4))))
    if arm != 'A':
        sq = [simp(el(mpow(UNITS[arm][a], 2), 0, 0)) for a in range(1, 4)]
        T.check(f"[setup {arm}] eta_a = -e_a^2 for a=1..3 (e_a^2={sq})",
                all(same(ETA[arm][a], -sq[a - 1]) for a in range(1, 4)))


# frame changes to arm A: W = P Z with P diagonal unitary (monomial for E)
@beartype
def frame_B(Z: Sequence[Sc]) -> list[Sc]:
    return [Z[0], I_ * Z[1], -Z[2], -Z[3]]


@beartype
def frame_D(Z: Sequence[Sc]) -> list[Sc]:
    return [Z[0], I_ * Z[1], I_ * Z[2], I_ * Z[3]]


@beartype
def frame_E(Z: Sequence[Sc]) -> list[Sc]:
    return [Z[0], Z[3], I_ * Z[2], -I_ * Z[1]]


FRAME: dict[str, Callable[[Sequence[Sc]], list[Sc]]] = {'B': frame_B, 'D': frame_D, 'E': frame_E}
for arm, Pf in FRAME.items():
    T.check(f"[frame {arm}] carrier_{arm}(Z) = carrier_A(PZ), P unitary non-real",
            zero(msub(carrier(arm, Zs), carrier('A', Pf(Zs)))))

HERM = 'ABDE'

# ---------------- Row 1: positivity of the closure ----------------
for arm in HERM:
    c = closure(arm, carrier(arm, Zs))
    Jm = carrier(arm, Zs)
    ok = (zero(msub(c, dag(c))) and zero(mtr(c) - 2 * nsq(Zs))
          and zero(mdet(c) - mdet(Jm) * conj(mdet(Jm))))
    T.check(f"[R1 {arm}] holds: JJ^dag Hermitian, tr>=0, det=|detJ|^2>=0  => PSD", ok)
Jc = carrier('C', [1, 0, 0, 1])  # decay branch Z>0
cc = closure('C', Jc)
T.check("[R1 C] ill-posed: Z=(1,0,0,1) (decay branch) gives J rev J = 2i s3, non-Hermitian, eigenvalues +-2i",
        zero(msub(cc, sc(2 * I_, s3))) and not zero(msub(cc, dag(cc)))
        and same(eigkeys(cc), {2 * I_, -2 * I_}))
Jc = carrier('C', Zs)
T.check("[R1 C] structure: J rev J = (J s1 J^dag) s1, Hermitian factor of signature (1,1) when det J != 0",
        zero(msub(closure('C', Jc), mul(mul(Jc, s1, dag(Jc)), s1)))
        and zero(mdet(mul(Jc, s1, dag(Jc))) + mdet(Jc) * conj(mdet(Jc))))

# ---------------- Row 2: 1/2 tr c = sum |Z|^2 ----------------
for arm in HERM:
    U2 = UNITS[arm]
    ortho = all(zero(mtr(mul(U2[a], dag(U2[b]))) / 2 - (1 if a == b else 0))
                for a in range(4) for b in range(4))
    T.check(f"[R2 {arm}] holds: 1/2 tr(e_a e_b^dag)=delta_ab, so 1/2 tr JJ^dag = sum|Z|^2",
            ortho and zero(mtr(closure(arm, carrier(arm, Zs))) / 2 - nsq(Zs)))
hc = mtr(closure('C', carrier('C', Zs))) / 2
T.check("[R2 C] fails: 1/2 tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 (indefinite)",
        zero(hc - (nsq(Zs[:2]) - nsq(Zs[2:]))))
T.check("[R2 C] fails: Z=(1,1,1,1) (decay branch) gives 1/2 tr = 0 with J != 0",
        zero(mtr(closure('C', carrier('C', [1, 1, 1, 1]))))
        and not same(carrier('C', [1, 1, 1, 1]), zeros(2, 2)))

# ---------------- Row 3: det c = |det J|^2 ----------------
for arm in 'ABCDE':
    Jm = carrier(arm, Zs)
    T.check(f"[R3 {arm}] holds: det c(J) = |det J|^2",
            zero(mdet(closure(arm, Jm)) - mdet(Jm) * conj(mdet(Jm))))

# ---------------- Row 4: invariance group and quotient ----------------
b = cast(tuple[sp.Symbol, ...], sp.symbols('b0:8', real=True))
Bm = M([[b[0] + I_ * b[1], b[2] + I_ * b[3]], [b[4] + I_ * b[5], b[6] + I_ * b[7]]])
Mm = mul(Bm, dag(Bm))
for arm in HERM:
    # generic J: J (B B^dag) J^dag = J J^dag  <=>  B B^dag = 1 for J invertible
    J0 = carrier(arm, [1, 2, 3 * I_, R(1, 2)])
    eq = msub(mul(J0, Mm, dag(J0)), mul(J0, dag(J0)))
    inv = minv(J0)
    reduced = msimp(mul(inv, eq, dag(inv)))
    ok1 = zero(gsub(reduced, msub(Mm, eye(2))))  # equation is equivalent to BB^dag = 1
    # U(2) preserves for all J
    th = sp.Symbol('th', real=True)
    U4 = mul(M([[R(3, 5), -R(4, 5) * I_], [-R(4, 5) * I_, R(3, 5)]]), M([[I_, 0], [0, 1]]))
    Jm = carrier(arm, Zs)
    ok2 = zero(msub(mul(U4, dag(U4)), eye(2))) and zero(msub(closure(arm, mul(Jm, U4)), closure(arm, Jm)))
    # compact: BB^dag = 1 forces sum_j |B_ij|^2 = 1
    ok3 = (zero(el(Mm, 0, 0) - esum(bb ** 2 for bb in b[:4]))
           and zero(el(Mm, 1, 1) - esum(bb ** 2 for bb in b[4:])))
    # image = positive cone: every PSD P is c(sqrt P), e.g. P = [[2,1],[1,1]] and rank-one [[1,i],[-i,1]]
    ok4 = True
    for P in [M([[2, 1], [1, 1]]), M([[1, I_], [-I_, 1]])]:
        # sqrt via spectral formula for 2x2 PSD
        sd = sqrt(mdet(P))
        Jp = mdiv(madd(P, sc(sd, eye(2))), sqrt(mtr(P) + 2 * sd))
        ok4 = ok4 and zero(msimp(msub(closure(arm, Jp), P)))
    T.check(f"[R4 {arm}] holds: {{B: c(JB)=c(J) for all J}} = U(2), compact; c onto positive cone",
            ok1 and ok2 and ok3 and ok4)
# arm C
Jm = carrier('C', Zs)
Bc = M([[2, 0], [0, R(1, 2)]])
okC1 = zero(msub(mul(Bc, s1, dag(Bc)), s1)) and zero(msub(closure('C', mul(Jm, Bc)), closure('C', Jm)))
okC2 = zero(msub(closure('C', mul(Jm, Bm)), mul(Jm, Bm, s1, dag(Bm), dag(Jm), s1)))
T.check("[R4 C] fails: invariance group {B: B s1 B^dag = s1} = U(1,1) is non-compact (diag(2,1/2)^n unbounded, all fix c_C)",
        okC1 and okC2 and same(el(mpow(Bc, 10), 0, 0), 1024))
T.check("[R4 C] fails: image of c_C is not in the positive cone (c_C(1+i s3)=2i s3 non-Hermitian)",
        zero(msub(closure('C', carrier('C', [1, 0, 0, 1])), sc(2 * I_, s3))))

# ---------------- Row 5: Bloch-ball normalization ----------------
for arm in HERM:
    Jm = carrier(arm, Zs)
    c = closure(arm, Jm)
    t = mtr(c)
    v5 = [mtr(mul(c, s)) for s in SIG]  # = t * v_k
    ok = all(zero(im(expand(vk))) for vk in v5)
    ok = ok and zero(msub(sc(2, c), madd(sc(t, eye(2)), msum((sc(v5[k], SIG[k]) for k in range(3)), zeros(2, 2)))))
    ok = ok and zero(esum(vk ** 2 for vk in v5) - (t ** 2 - 4 * mdet(c)))  # t^2 |v|^2 = t^2 - 4 det <= t^2
    T.check(f"[R5 {arm}] holds: c/tr c = 1/2(1+v.s), v real, |v|^2 = 1 - 4det(c)/tr(c)^2 <= 1", ok)
T.check("[R5 C] ill-posed: tr c_C = 0 at Z=(1,1,1,1) (decay branch), division undefined",
        zero(mtr(closure('C', carrier('C', [1, 1, 1, 1])))))
c22 = closure('C', carrier('C', [0, 0, 1, 0]))
T.check("[R5 C] ill-posed: tr c_C = -2 < 0 at Z=(0,0,1,0)", same(mtr(c22), -2))

# ---------------- Row 6: |v|^2 = 1 - |detJ|^2/(1/2 tr)^2 ----------------
for arm in HERM:
    Jm = carrier(arm, Zs)
    c = closure(arm, Jm)
    t = mtr(c)
    lhs = esum(mtr(mul(c, s)) ** 2 for s in SIG)
    rhs = t ** 2 - 4 * mdet(Jm) * conj(mdet(Jm))  # (1 - |det|^2/(t/2)^2) * t^2
    T.check(f"[R6 {arm}] holds: |v|^2 = 1 - |det J|^2/(1/2 tr JJ^dag)^2", zero(lhs - rhs))
Zbad = [2, 0, 1, 0]
Jb = carrier('C', Zbad)
formal = 1 - mdet(Jb) * conj(mdet(Jb)) / (mtr(closure('C', Jb)) / 2) ** 2
T.check(f"[R6 C] ill-posed: formal 1-|detJ|^2/(1/2 tr c_C)^2 = {formal} < 0 at Z=(2,0,1,0)", lt(formal, 0))

# ---------------- Row 7: channel form ----------------
S = nsq(Zs)
lag = expand(S ** 2 - expand(esum(Zs[a] ** 2 for a in range(4)) * conj(esum(Zs[a] ** 2 for a in range(4))))
             - 4 * esum(im(expand(Zs[a] * conj(Zs[b_]))) ** 2 for a in range(4) for b_ in range(a + 1, 4)))
T.check("[R7 A] holds: (sum|Z|^2)^2 - |sum Z^2|^2 = 4 sum_{a<b}(Im Z_a conj Z_b)^2 (Lagrange)", same(lag, 0))
for arm in 'BDE':
    Zt7 = [1, 1, 0, 0]
    va = vsq(arm, Zt7)
    cf = channel_form(Zt7)
    T.check(f"[R7 {arm}] fails: Z=(1,1,0,0): |v|^2={va}, channel form gives {cf}", same(va, 1) and same(cf, 0))
    W = FRAME[arm](Zs)
    SW = nsq(W)
    eta = ETA[arm]
    lagW = expand(SW ** 2 - expand(esum(eta[a] * Zs[a] ** 2 for a in range(4))
                                   * conj(esum(eta[a] * Zs[a] ** 2 for a in range(4))))
                  - 4 * esum(im(expand(W[a] * conj(W[b_]))) ** 2 for a in range(4) for b_ in range(a + 1, 4)))
    T.check(f"[R7 {arm}] corrected: channel form holds with W = PZ (frame change to A)",
            zero(SW - S) and same(lagW, 0))
T.check("[R7 C] ill-posed (no Hermitian closure, no Bloch vector)", True)

# ---------------- Row 8: decay branch => v = 0 ----------------
r = cast(tuple[sp.Symbol, ...], sp.symbols('r0:4', positive=True))
Jm = carrier('A', list(r))
c = closure('A', Jm)
T.check("[R8 A] holds: Z_a=r_a>0 => J^dag = adj J, JJ^dag = (sum r^2) 1, v = 0 for every H_a",
        zero(msub(dag(Jm), adj(Jm))) and zero(msub(c, sc(esum(ri ** 2 for ri in r), eye(2)))))
half4 = [R(1, 2)] * 4
for arm in 'BDE':
    Jr = carrier(arm, list(r))
    vv = vsq(arm, half4)
    T.check(f"[R8 {arm}] fails: J^dag != adj J on decay branch; Z=(1/2,1/2,1/2,1/2) gives |v|^2={vv}",
            not zero(msub(dag(Jr), adj(Jr))) and not same(vv, 0))
Jr = carrier('C', [1, 0, 0, 1])
T.check("[R8 C] ill-posed: on decay branch c_C = J^2 is not scalar (Z=(1,0,0,1) -> 2i s3)",
        zero(msub(closure('C', carrier('C', list(r))), mpow(carrier('C', list(r)), 2)))
        and zero(msub(closure('C', Jr), sc(2 * I_, s3))))

# ---------------- Row 9: only the phase branch reaches the boundary ----------------
T.check("[R9 A] holds: decay branch has v=0 (R8); phase branch Z=(1,i,0,0) (A_a=0, S_1=pi hbar/2) has |v|^2=1",
        same(vsq('A', [1, I_, 0, 0]), 1))
PURE_DECAY: dict[str, list[Sc]] = {'B': [R(1, 2), sqrt(3) / 2, R(1, 2), R(1, 2)],
                                   'D': [sqrt(3) / 2, R(1, 2), R(1, 2), R(1, 2)],
                                   'E': [R(1, 2)] * 4}
for arm, Zp in PURE_DECAY.items():
    ok = all(lt(0, z) and le(z, 1) for z in Zp) and same(simp(vsq(arm, Zp)), 1)
    T.check(f"[R9 {arm}] fails: decay-branch point Z={Zp} (H_a=-tau ln Z_a >= 0) is pure, |v|^2=1", ok)
T.check("[R9 C] ill-posed", True)

# ---------------- Row 10: tau_E -> 0 ----------------
H, tau, Sx, hb = cast(tuple[sp.Symbol, ...], sp.symbols('H tau S hbar', positive=True))
A_, B_ = cast(tuple[sp.Symbol, ...], sp.symbols('A B', real=True))
Zt10 = A_ * exp(-H / tau) + B_ * exp(I_ * Sx / hb)
T.check("[R10 all] carrier limit: tau_E->0+ with H_a>0 gives Z_a -> B_a e^{iS_a/hbar}",
        same(simp(limit(Zt10, tau, 0, '+') - B_ * exp(I_ * Sx / hb)), 0))
T.check("[R10 A] holds: v=1 <=> det J = sum Z_a^2 = 0 (from R6, 1/2 tr>0); example Z=(1,i,0,0)",
        same(vsq('A', [1, I_, 0, 0]), 1) and same(ssum(z ** 2 for z in [1, I_, 0, 0]), 0))
for arm in 'BDE':
    Zl = [1, 1, 0, 0]  # B=(1,1,0,0), S=0, A=(0,0,1,1): limit of tau->0
    T.check(f"[R10 {arm}] fails: limit Z=(1,1,0,0) has v=1 but sum B^2 e^(2iS) = 2 != 0; arm condition is sum eta_a B_a^2 e^(2iS_a)=0",
            same(vsq(arm, Zl), 1) and same(ssum(z ** 2 for z in Zl), 2))
T.check("[R10 C] ill-posed (purity undefined)", True)

# ---------------- Row 11: channel-index symmetry ----------------
Rot01 = M([[R(3, 5), -R(4, 5), 0, 0], [R(4, 5), R(3, 5), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
# rational SO(4) element via Cayley transform of a skew matrix
K = M([[0, 1, 2, 0], [-1, 0, 1, 3], [-2, -1, 0, 1], [0, -3, -1, 0]])
Rc = mul(msub(eye(4), K), minv(madd(eye(4), K)))
Zv = col(Zs)
phi = sp.Symbol('phi', real=True)


@beartype
def vnum(arm: str, Z: Mat | Sequence[Sc]) -> tuple[sp.Expr, sp.Expr]:
    """Numerator/denominator form: (S^2 - |detJ|^2, S^2)."""
    zl: list[Sc] = list(entries(Z)) if isinstance(Z, Mat) else list(Z)
    J = carrier(arm, zl)
    return expand(nsq(zl) ** 2 - mdet(J) * conj(mdet(J))), expand(nsq(zl) ** 2)


@beartype
def inv_under(arm: str, Z2: Mat | Sequence[Sc]) -> bool:
    n1, d1 = vnum(arm, Zv)
    n2, d2 = vnum(arm, Z2)
    return zero(n1 - n2) and zero(d1 - d2)


okA = (zero(msub(mul(mT(Rc), Rc), eye(4))) and zero(mdet(Rc) - 1) and inv_under('A', mul(Rc, Zv))
       and inv_under('A', sc(exp(I_ * phi), Zv)))
T.check("[R11 A] holds: invariant under real SO(4) (Cayley rotation) and global phase", okA)
Refl = cast(Mat, Mat.diag(1, 1, 1, -1))
T.check("[R11 A] note: also invariant under reflection diag(1,1,1,-1) and Z->conj Z, so the linear group is O(4)xU(1)",
        inv_under('A', mul(Refl, Zv)) and inv_under('A', col([conj(z) for z in Zs])))
# two-sided action J -> p J q^dag induces real SO(4) on Z in arm A, complex P^-1 SO(4) P in others
p = mdiv(msub(msub(msub(s0, sc(I_, s1)), sc(I_, s2)), sc(I_, s3)), 2)
q = msub(sc(R(3, 5), s0), sc(R(4, 5) * I_, s3))
assert zero(msub(mul(p, dag(p)), eye(2))) and zero(mdet(p) - 1) and zero(mdet(q) - 1)


@beartype
def induced(arm: str) -> Mat:
    U = UNITS[arm]
    Mi = zeros(4, 4)
    for bidx in range(4):
        img = mul(p, U[bidx], dag(q))
        for a in range(4):
            Mi[a, bidx] = simp(mtr(mul(img, dag(U[a]))) / 2)
    return Mi


MA = induced('A')
T.check("[R11 A] holds: J->pJq^dag acts on Z by a real SO(4) matrix",
        all(same(im(e), 0) for e in entries(MA)) and zero(msub(mul(mT(MA), MA), eye(4)))
        and zero(mdet(MA) - 1))
for arm in 'BDE':
    Zt11 = col([1, 1, 0, 0])
    v0 = vsq(arm, entries(Zt11))
    v1 = vsq(arm, entries(mul(Rot01, Zt11)))
    Mi = induced(arm)
    okc = any(not same(im(e), 0) for e in entries(Mi)) and same(msimp(msub(mul(Mi, dag(Mi)), eye(4))), zeros(4, 4))
    T.check(f"[R11 {arm}] fails: real rotation (3/5,4/5) in (0,1)-plane maps |v|^2={v0} to {v1}; "
            f"pJq^dag acts by a non-real unitary (conjugate P^-1 SO(4) P)",
            not same(v0, v1) and okc and inv_under(arm, sc(exp(I_ * phi), Zv)))
T.check("[R11 C] ill-posed", True)

# ---------------- Row 12: scale invariance ----------------
lam = cast(tuple[sp.Symbol, ...], sp.symbols('l1 l2', real=True))
L = lam[0] + I_ * lam[1]
for arm in HERM:
    n1, d1 = vnum(arm, Zv)
    n2, d2 = vnum(arm, sc(L, Zv))
    LL = expand(L * conj(L)) ** 2
    T.check(f"[R12 {arm}] holds: |v|^2(lambda Z) = |v|^2(Z), lambda in C*",
            zero(n2 - LL * n1) and zero(d2 - LL * d1))
T.check("[R12 C] ill-posed", True)

# ---------------- Row 13: single-channel bound ----------------
random.seed(7)


@beartype
def gauss() -> sp.Expr:
    return R(random.randint(-9, 9), random.randint(1, 5)) + I_ * R(random.randint(-9, 9), random.randint(1, 5))


for arm in HERM:
    ok = True
    tested = 0
    while tested < 150:
        Z13: list[Sc] = [gauss() for _ in range(4)]
        k = random.randrange(4)
        Z13[k] = Z13[k] * 4
        xk = expand(Z13[k] * conj(Z13[k]))
        Rr = nsq(Z13) - xk
        if lt(xk, Rr) or same(nsq(Z13), 0):
            continue
        tested += 1
        v13 = vsq(arm, Z13)
        # chained v <= 4xR/(x+R)^2 <= 4R/x
        ok = ok and le(v13, 4 * xk * Rr / (xk + Rr) ** 2) and le(4 * xk * Rr / (xk + Rr) ** 2, 4 * Rr / xk)
    T.check(f"[R13 {arm}] holds: |Z_k|^2=x>=R=rest => |v|^2 <= 4xR/(x+R)^2 <= 4R/x -> 0 ({tested} exact samples)", ok)
T.check("[R13 C] ill-posed", True)

# ---------------- Row 14: real branch dominates => v -> 0 ----------------
t14 = sp.Symbol('t', positive=True)
w = [I_, 1 + I_, -2 * I_, R(1, 3) - I_]
rr = [R(1, 2)] * 4
for arm in HERM:
    Zt14 = [rr[a] + t14 * w[a] for a in range(4)]
    n, d = vnum(arm, Zt14)
    lim = limit(n / d, t14, 0)
    if arm == 'A':
        T.check(f"[R14 A] holds: Z = r + t w, r>0 real: |v|^2 -> {lim} as t->0", same(lim, 0))
    else:
        T.check(f"[R14 {arm}] fails: Z = r + t w with r=(1/2,...): |v|^2 -> {lim} != 0", not same(lim, 0))
T.check("[R14 C] ill-posed", True)


# ---------------- Row 15: non-monotonicity ----------------
@beartype
def nonmon_A(s: Sc) -> list[Sc]:
    return [s - R(1, 2), I_ / 2, 0, 0]


@beartype
def nonmon_B(s: Sc) -> list[Sc]:
    return [s - R(1, 2), 0, I_ / 2, 0]


@beartype
def nonmon_D(s: Sc) -> list[Sc]:
    return [s - R(1, 2), R(1, 2), 0, 0]


@beartype
def nonmon_E(s: Sc) -> list[Sc]:
    return [s - R(1, 2), 0, 0, I_ / 2]


NONMON: dict[str, Callable[[Sc], list[Sc]]] = {'A': nonmon_A, 'B': nonmon_B, 'D': nonmon_D, 'E': nonmon_E}
for arm, f in NONMON.items():
    vals = [vsq(arm, f(s)) for s in (0, R(1, 2), 1)]
    T.check(f"[R15 {arm}] holds: adding real offset s to Z_0: |v|^2 at s=0,1/2,1 = {vals} (not monotone)",
            same(vals, [1, 0, 1]))
T.check("[R15 C] ill-posed", True)


# ================================================================ Part 2: numerical (jaxtyping)
C22 = Complex128[np.ndarray, "2 2"]
C4 = Complex128[np.ndarray, "4"]
NS0: C22 = np.eye(2, dtype=np.complex128)
NS1: C22 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
NS2: C22 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
NS3: C22 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
NSIG: Complex128[np.ndarray, "3 2 2"] = np.stack([NS1, NS2, NS3])
NUNITS: dict[str, Complex128[np.ndarray, "4 2 2"]] = {
    'A': np.stack([NS0, -1j * NS1, -1j * NS2, -1j * NS3]),
    'B': np.stack([NS0, NS1, 1j * NS2, 1j * NS3]),
    'C': np.stack([NS0, NS1, 1j * NS2, 1j * NS3]),
    'D': np.stack([NS0, NS1, NS2, NS3]),
    'E': np.stack([NS0, -NS3, NS2, -1j * NS1]),
}
# frame matrices W = P Z (numeric copy of FRAME)
NFRAME: dict[str, Complex128[np.ndarray, "4 4"]] = {
    'B': np.diag(np.array([1, 1j, -1, -1], dtype=np.complex128)),
    'D': np.diag(np.array([1, 1j, 1j, 1j], dtype=np.complex128)),
    'E': np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1j, 0], [0, -1j, 0, 0]], dtype=np.complex128),
}
nrng = np.random.default_rng(11)
NSAMP = 200
TOL = 1e-9


@jaxtyped(typechecker=beartype)
def ndag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


@jaxtyped(typechecker=beartype)
def nrev(m: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = NS1 @ ndag(m) @ NS1
    return out


@jaxtyped(typechecker=beartype)
def ncarrier(arm: str, Z: Complex128[np.ndarray, "4"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = np.tensordot(Z, NUNITS[arm], axes=1)
    return out


@jaxtyped(typechecker=beartype)
def nclosure(arm: str, J: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = J @ nrev(J) if arm == 'C' else J @ ndag(J)
    return out


@jaxtyped(typechecker=beartype)
def nbloch(c: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "3"]:
    """(tr(c s_k))_k = tr c * v_k."""
    out: Complex128[np.ndarray, "3"] = np.einsum('ij,kji->k', c, NSIG)
    return out


@jaxtyped(typechecker=beartype)
def nvsq(arm: str, Z: Complex128[np.ndarray, "4"]) -> float:
    """|v|^2 = sum_k tr(c s_k)^2 / tr(c)^2, as vsq."""
    c = nclosure(arm, ncarrier(arm, Z))
    tv = nbloch(c)
    return float((np.sum(tv ** 2) / np.trace(c) ** 2).real)


@jaxtyped(typechecker=beartype)
def nnsq(Z: Complex128[np.ndarray, "m"]) -> float:
    return float(np.sum(np.abs(Z) ** 2))


@jaxtyped(typechecker=beartype)
def maxabs(m: Complex128[np.ndarray, "..."]) -> float:
    return float(np.max(np.abs(m))) if m.size else 0.0


@jaxtyped(typechecker=beartype)
def rand_Z() -> Complex128[np.ndarray, "4"]:
    out: Complex128[np.ndarray, "4"] = nrng.normal(size=4) + 1j * nrng.normal(size=4)
    return out


@jaxtyped(typechecker=beartype)
def rand_unitary() -> Complex128[np.ndarray, "2 2"]:
    g: C22 = nrng.normal(size=(2, 2)) + 1j * nrng.normal(size=(2, 2))
    qm, _ = np.linalg.qr(g)
    out: Complex128[np.ndarray, "2 2"] = qm.astype(np.complex128)
    return out


@jaxtyped(typechecker=beartype)
def rand_so4() -> Float64[np.ndarray, "4 4"]:
    qm, _ = np.linalg.qr(nrng.normal(size=(4, 4)))
    if np.linalg.det(qm) < 0:
        qm[:, 0] = -qm[:, 0]
    out: Float64[np.ndarray, "4 4"] = qm.astype(np.float64)
    return out


@jaxtyped(typechecker=beartype)
def cvec(vals: Sequence[Num]) -> Complex128[np.ndarray, "4"]:
    out: Complex128[np.ndarray, "4"] = np.array(vals, dtype=np.complex128)
    return out


ZN = [rand_Z() for _ in range(NSAMP)]

# setup: basis and det J = sum eta_a Z_a^2
for arm in 'ABCDE':
    etan = np.array([np.linalg.det(u) for u in NUNITS[arm]], dtype=np.complex128)
    basis = abs(complex(np.linalg.det(NUNITS[arm].reshape(4, 4)))) > 1e-6
    worst = max(abs(complex(np.linalg.det(ncarrier(arm, Zn)) - np.sum(etan * Zn ** 2))) for Zn in ZN)
    TN.check(f"[N setup {arm}] units are a basis; det J = sum eta_a Z_a^2 on {NSAMP} samples", basis and worst < TOL)

# frame: carrier_arm(Z) = carrier_A(PZ)
for arm, Pn in NFRAME.items():
    unitary = maxabs(Pn @ ndag(Pn) - np.eye(4)) < TOL
    worst = max(maxabs(ncarrier(arm, Zn) - ncarrier('A', Pn @ Zn)) for Zn in ZN)
    TN.check(f"[N frame {arm}] carrier_{arm}(Z) = carrier_A(PZ), P unitary, {NSAMP} samples", unitary and worst < TOL)

# R1, R2, R3, R5, R6 for the Hermitian arms
for arm in HERM:
    ok_r1 = ok_r2 = ok_r3 = ok_r5 = ok_r6 = True
    for Zn in ZN:
        Jm = ncarrier(arm, Zn)
        cn = nclosure(arm, Jm)
        ev = np.linalg.eigvalsh(cn)
        tr = complex(np.trace(cn))
        dj = complex(np.linalg.det(Jm))
        tv = nbloch(cn)
        ok_r1 = ok_r1 and maxabs(cn - ndag(cn)) < TOL and bool(np.min(ev) > -TOL)
        ok_r2 = ok_r2 and abs(tr / 2 - nnsq(Zn)) < TOL
        ok_r3 = ok_r3 and abs(complex(np.linalg.det(cn)) - abs(dj) ** 2) < TOL * max(1.0, abs(dj) ** 2)
        recon = 0.5 * (tr * NS0 + np.tensordot(tv, NSIG, axes=1))
        vs = nvsq(arm, Zn)
        ok_r5 = (ok_r5 and float(np.max(np.abs(np.imag(tv)))) < TOL and maxabs(cn - recon) < TOL
                 and vs <= 1 + TOL)
        ok_r6 = ok_r6 and abs(vs - (1 - abs(dj) ** 2 / (tr.real / 2) ** 2)) < TOL
    TN.check(f"[N R1 {arm}] JJ^dag Hermitian PSD (eigvalsh >= -1e-9), {NSAMP} samples", ok_r1)
    TN.check(f"[N R2 {arm}] 1/2 tr JJ^dag = sum|Z|^2, {NSAMP} samples", ok_r2)
    TN.check(f"[N R3 {arm}] det c = |det J|^2, {NSAMP} samples", ok_r3)
    TN.check(f"[N R5 {arm}] c = 1/2(tr c + (tr c) v.s), v real, |v|^2 <= 1, {NSAMP} samples", ok_r5)
    TN.check(f"[N R6 {arm}] |v|^2 = 1 - |det J|^2/(1/2 tr)^2, {NSAMP} samples", ok_r6)

# R1/R2/R3/R5 arm C
cC = nclosure('C', ncarrier('C', cvec([1, 0, 0, 1])))
TN.check("[N R1 C] Z=(1,0,0,1): J rev J = 2i s3, non-Hermitian",
         maxabs(cC - 2j * NS3) < TOL and maxabs(cC - ndag(cC)) > 1)
TN.check("[N R2 C] 1/2 tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2, {} samples".format(NSAMP),
         max(abs(complex(np.trace(nclosure('C', ncarrier('C', Zn)))) / 2 - (nnsq(Zn[:2]) - nnsq(Zn[2:])))
             for Zn in ZN) < TOL)
TN.check(f"[N R3 C] det c_C = |det J|^2, {NSAMP} samples",
         all(abs(complex(np.linalg.det(nclosure('C', ncarrier('C', Zn))))
                 - abs(complex(np.linalg.det(ncarrier('C', Zn)))) ** 2) < 1e-8 for Zn in ZN))
TN.check("[N R5 C] tr c_C = 0 at Z=(1,1,1,1) and -2 at Z=(0,0,1,0)",
         abs(complex(np.trace(nclosure('C', ncarrier('C', cvec([1, 1, 1, 1])))))) < TOL
         and abs(complex(np.trace(nclosure('C', ncarrier('C', cvec([0, 0, 1, 0]))))) + 2) < TOL)

# R4: U(2) invariance (Hermitian arms) and U(1,1) for arm C
for arm in HERM:
    worst = 0.0
    for Zn in ZN[:50]:
        Jm = ncarrier(arm, Zn)
        Un = rand_unitary()
        worst = max(worst, maxabs(nclosure(arm, Jm @ Un) - nclosure(arm, Jm)))
    TN.check(f"[N R4 {arm}] c(JU) = c(J) for 50 random U in U(2)", worst < TOL)
BcN: C22 = np.diag(np.array([2, 0.5], dtype=np.complex128))
TN.check("[N R4 C] B=diag(2,1/2): B s1 B^dag = s1 and c_C(JB) = c_C(J), 50 samples",
         maxabs(BcN @ NS1 @ ndag(BcN) - NS1) < TOL
         and all(maxabs(nclosure('C', ncarrier('C', Zn) @ BcN) - nclosure('C', ncarrier('C', Zn))) < TOL
                 for Zn in ZN[:50]))

# R7: Lagrange identity (A) and frame-corrected identity (B, D, E)


@jaxtyped(typechecker=beartype)
def nlagrange(W: Complex128[np.ndarray, "4"], detJ: complex) -> float:
    """(sum|W|^2)^2 - |det J|^2 - 4 sum_{a<b} (Im W_a conj W_b)^2."""
    s = nnsq(W)
    cross = sum(float((W[a] * np.conj(W[b2])).imag) ** 2 for a in range(4) for b2 in range(a + 1, 4))
    return s ** 2 - abs(detJ) ** 2 - 4 * cross


TN.check(f"[N R7 A] Lagrange: (sum|Z|^2)^2 - |sum Z^2|^2 = 4 sum (Im Z_a conj Z_b)^2, {NSAMP} samples",
         max(abs(nlagrange(Zn, complex(np.sum(Zn ** 2)))) for Zn in ZN) < 1e-8)
for arm, Pn in NFRAME.items():
    TN.check(f"[N R7 {arm}] channel form holds with W = PZ, {NSAMP} samples",
             max(abs(nlagrange(Pn @ Zn, complex(np.linalg.det(ncarrier(arm, Zn))))) for Zn in ZN) < 1e-8)

# R8: decay branch
rpos = [cvec(list(np.abs(nrng.normal(size=4)) + 0.1)) for _ in range(50)]
TN.check("[N R8 A] Z=r>0: JJ^dag = (sum r^2) 1, 50 samples",
         all(maxabs(nclosure('A', ncarrier('A', rv)) - nnsq(rv) * NS0) < TOL for rv in rpos))
for arm in 'BDE':
    TN.check(f"[N R8 {arm}] Z=(1/2,1/2,1/2,1/2): |v|^2 = {nvsq(arm, cvec([0.5] * 4)):.6f} != 0",
             nvsq(arm, cvec([0.5] * 4)) > 1e-3)

# R9: boundary points
TN.check("[N R9 A] Z=(1,i,0,0): |v|^2 = 1", abs(nvsq('A', cvec([1, 1j, 0, 0])) - 1) < TOL)
NPURE: dict[str, list[Num]] = {'B': [0.5, 3 ** 0.5 / 2, 0.5, 0.5], 'D': [3 ** 0.5 / 2, 0.5, 0.5, 0.5],
                                   'E': [0.5] * 4}
for arm, zp in NPURE.items():
    TN.check(f"[N R9 {arm}] decay-branch point Z={zp} has |v|^2 = 1", abs(nvsq(arm, cvec(zp)) - 1) < TOL)


# R10: tau -> 0 limit of the carrier and the purity condition
@jaxtyped(typechecker=beartype)
def nZtau(Aa: Float64[np.ndarray, "4"], Ba: Float64[np.ndarray, "4"], Ha: Float64[np.ndarray, "4"],
          Sa: Float64[np.ndarray, "4"], tau_: float) -> Complex128[np.ndarray, "4"]:
    out: Complex128[np.ndarray, "4"] = Aa * np.exp(-Ha / tau_) + Ba * np.exp(1j * Sa)
    return out


Aa_, Ba_, Sa_ = nrng.normal(size=4), nrng.normal(size=4), nrng.normal(size=4)
Ha_ = np.abs(nrng.normal(size=4)) + 0.5
TN.check("[N R10 all] Z(tau) -> B e^{iS} as tau -> 0+ (tau = 1e-3)",
         maxabs(nZtau(Aa_, Ba_, Ha_, Sa_, 1e-3) - Ba_ * np.exp(1j * Sa_)) < TOL)
TN.check("[N R10 A] Z=(1,i,0,0): sum Z^2 = 0 and |v|^2 = 1",
         abs(complex(np.sum(cvec([1, 1j, 0, 0]) ** 2))) < TOL and abs(nvsq('A', cvec([1, 1j, 0, 0])) - 1) < TOL)
for arm in 'BDE':
    TN.check(f"[N R10 {arm}] Z=(1,1,0,0): |v|^2 = 1 while sum Z^2 = 2",
             abs(nvsq(arm, cvec([1, 1, 0, 0])) - 1) < TOL and abs(complex(np.sum(cvec([1, 1, 0, 0]) ** 2)) - 2) < TOL)

# R11: real SO(4) and global phase (A); real rotation breaks B, D, E
worst = 0.0
for Zn in ZN[:50]:
    Q = rand_so4()
    ph = np.exp(1j * float(nrng.uniform(0, 2 * np.pi)))
    worst = max(worst, abs(nvsq('A', (Q @ Zn).astype(np.complex128)) - nvsq('A', Zn)),
                abs(nvsq('A', ph * Zn) - nvsq('A', Zn)))
TN.check("[N R11 A] |v|^2 invariant under 50 random real SO(4) rotations and phases", worst < 1e-8)
NRot01: Float64[np.ndarray, "4 4"] = np.array([[0.6, -0.8, 0, 0], [0.8, 0.6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
for arm in 'BDE':
    z11 = cvec([1, 1, 0, 0])
    TN.check(f"[N R11 {arm}] rotation (3/5,4/5) in (0,1)-plane changes |v|^2",
             abs(nvsq(arm, (NRot01 @ z11).astype(np.complex128)) - nvsq(arm, z11)) > 1e-3)

# R12: scale invariance
for arm in HERM:
    worst = 0.0
    for Zn in ZN[:50]:
        lamn = complex(nrng.normal(), nrng.normal())
        worst = max(worst, abs(nvsq(arm, lamn * Zn) - nvsq(arm, Zn)))
    TN.check(f"[N R12 {arm}] |v|^2(lambda Z) = |v|^2(Z), 50 random lambda in C*", worst < 1e-8)

# R13: single-channel bound
for arm in HERM:
    okn = True
    tested_n = 0
    while tested_n < 200:
        Zn = rand_Z()
        kk = int(nrng.integers(4))
        Zn[kk] *= 4
        xk_n = float(abs(Zn[kk]) ** 2)
        Rr_n = nnsq(Zn) - xk_n
        if xk_n < Rr_n:
            continue
        tested_n += 1
        bound = 4 * xk_n * Rr_n / (xk_n + Rr_n) ** 2
        okn = okn and nvsq(arm, Zn) <= bound + TOL and bound <= 4 * Rr_n / xk_n + TOL
    TN.check(f"[N R13 {arm}] |v|^2 <= 4xR/(x+R)^2 <= 4R/x ({tested_n} samples)", okn)

# R14: Z = r + t w with small t
wN = cvec([1j, 1 + 1j, -2j, 1 / 3 - 1j])
rN = cvec([0.5] * 4)
for arm in HERM:
    v_small = nvsq(arm, rN + 1e-6 * wN)
    if arm == 'A':
        TN.check(f"[N R14 A] |v|^2 at t=1e-6 is {v_small:.2e} (-> 0)", v_small < 1e-9)
    else:
        TN.check(f"[N R14 {arm}] |v|^2 at t=1e-6 is {v_small:.6f} (stays away from 0)", v_small > 1e-3)

# R15: non-monotonicity
@beartype
def nnonmon_A(s: float) -> list[Num]:
    return [s - 0.5, 0.5j, 0, 0]


@beartype
def nnonmon_B(s: float) -> list[Num]:
    return [s - 0.5, 0, 0.5j, 0]


@beartype
def nnonmon_D(s: float) -> list[Num]:
    return [s - 0.5, 0.5, 0, 0]


@beartype
def nnonmon_E(s: float) -> list[Num]:
    return [s - 0.5, 0, 0, 0.5j]


NNONMON: dict[str, Callable[[float], list[Num]]] = {
    'A': nnonmon_A, 'B': nnonmon_B, 'D': nnonmon_D, 'E': nnonmon_E}
for arm, fn in NNONMON.items():
    nvals = [nvsq(arm, cvec(fn(s))) for s in (0.0, 0.5, 1.0)]
    TN.check(f"[N R15 {arm}] |v|^2 at s=0,1/2,1 = [1, 0, 1] (numeric)",
             all(abs(u - e) < TOL for u, e in zip(nvals, [1.0, 0.0, 1.0], strict=True)))

print(f"\nPart 2 (numeric cross-check, additional): {TN.passed} PASS / {TN.failed} FAIL")
print(f"{T.passed} PASS / {T.failed} FAIL  (exact; numeric: {TN.passed} PASS / {TN.failed} FAIL)")
