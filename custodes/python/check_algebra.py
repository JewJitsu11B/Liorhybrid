#!/usr/bin/env python3
"""Independent sympy checks of the hard-coded claims in custodes/lean/Custodes/Algebra/*.lean.
Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import itertools
import random
import sys

import sympy as sp
from sympy.algebras.quaternion import Quaternion as SQ
from sympy.logic.boolalg import Boolean

Oct = tuple[SQ, SQ]   # an octonion as a Cayley-Dickson pair of quaternions

I = sp.I
npass = nfail = 0


def ok(name: str, cond: bool | Boolean) -> None:
    global npass, nfail
    if bool(cond):
        npass += 1
    else:
        nfail += 1
        print("FAIL", name)


def z(M: sp.Matrix) -> bool:
    return sp.simplify(M) == sp.zeros(*M.shape)


# ---------- Pauli.lean ----------
sx, sy, sz = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])
one = sp.eye(2)
e1, e2, e3 = -I * sx, -I * sy, -I * sz
def b2m(q: SQ) -> sp.Matrix: return q.a * one + q.b * e1 + q.c * e2 + q.d * e3

# ---------- Cl3.lean: γ_i ↦ σ_i, blades with masks ----------
gam = [sx, sy, sz]
def blade(mask: int) -> sp.Matrix:
    prod = one
    for i in range(3):
        if mask >> i & 1:
            prod = prod * gam[i]
    return prod
def sgn(a: int, b: int) -> int:  # reorder sign for product of blades a·b (canonical increasing order)
    s = 0
    for i in range(3):
        if b >> i & 1:
            s += bin(a >> (i + 1)).count("1")
    return -1 if s % 2 else 1

# ---------- Octonion.lean: Cayley–Dickson (a,b)(c,d) = (ac − d̄ b, d a + b c̄) ----------
def cd(x: Oct, y: Oct) -> Oct:
    (a, b), (c, d) = x, y
    return (a * c - d.conjugate() * b, d * a + b * c.conjugate())
def oc(k: int) -> Oct:
    v = [0] * 8
    v[k] = 1
    return (SQ(*v[:4]), SQ(*v[4:]))
def eq(x: Oct, y: Oct) -> bool: return all(sp.simplify(u - w) == 0 for u, w in zip(x[0].to_Matrix().col_join(x[1].to_Matrix()),
                                                                   y[0].to_Matrix().col_join(y[1].to_Matrix())))
def neg(x: Oct) -> Oct: return (-x[0], -x[1])

# ---------- Killing.lean: κ on gl(n) via explicit ad-matrices ----------
def ad(X: sp.Matrix) -> sp.Matrix:
    n = X.shape[0]
    basis: list[sp.Matrix] = []
    for i in range(n):
        for j in range(n):
            E = sp.zeros(n)
            E[i, j] = 1
            basis.append(E)
    cols: list[list[sp.Expr]] = []
    for B in basis:
        C = X * B - B * X
        cols.append([C[i, j] for i in range(n) for j in range(n)])
    return sp.Matrix(cols).T
def kill(X: sp.Matrix, Y: sp.Matrix) -> sp.Expr: return sp.simplify((ad(X) * ad(Y)).trace())
def kill_closed(X: sp.Matrix, Y: sp.Matrix) -> sp.Expr:
    n = X.shape[0]
    return sp.simplify(2 * n * (X * Y).trace() - 2 * X.trace() * Y.trace())
SIG = [one, sx, sy, sz]
def lor(M: sp.Matrix) -> sp.Matrix: return sp.Matrix(4, 4, lambda m, n: sp.simplify((SIG[m] * M * SIG[n] * M.H).trace() / 2))

# ---------- Kronecker.lean ----------
from sympy.physics.quantum import TensorProduct as TP
def ptrace2(rho: sp.Matrix, m: int, n: int) -> sp.Matrix: return sp.Matrix(m, m, lambda i, k: sum(rho[i * n + j, k * n + j] for j in range(n)))


def main() -> None:
    for n_, s in (("σx", sx), ("σy", sy), ("σz", sz)):
        ok(f"{n_}²=1", s * s == one)
        ok(f"{n_} Hermitian", s.H == s)
    ok("σxσy=iσz", sx * sy == I * sz)
    ok("σyσz=iσx", sy * sz == I * sx)
    ok("σzσx=iσy", sz * sx == I * sy)
    for n_, e in (("e1", e1), ("e2", e2), ("e3", e3)):
        ok(f"{n_}²=-1", e * e == -one)
    ok("e1e2=e3", e1 * e2 == e3)
    ok("e2e3=e1", e2 * e3 == e1)
    ok("e3e1=e2", e3 * e1 == e2)
    Z = sp.symbols("Z0:4", seq=True)
    car = Z[0] * one + Z[1] * e1 + Z[2] * e2 + Z[3] * e3
    ok("det carrier = ΣZ²", sp.expand(car.det() - sum(v**2 for v in Z)) == 0)
    # biquaternion hom: i,j,k ↦ e1,e2,e3 respects products (ℍ[ℂ] with complex coefficients)
    P = sp.symbols("p0:4", seq=True)
    Qs = sp.symbols("q0:4", seq=True)
    p, qq = SQ(*P), SQ(*Qs)
    ok("biquat→M2 multiplicative", z(sp.expand(b2m(p * qq) - b2m(p) * b2m(qq))))
    ok("det = normSq", sp.expand(b2m(p).det() - (P[0]**2 + P[1]**2 + P[2]**2 + P[3]**2)) == 0)
    for a in range(8):
        for b in range(8):
            ok(f"blade {a}·{b}", blade(a) * blade(b) == sgn(a, b) * blade(a ^ b))
    for i in range(3):
        ok(f"γ{i}²=1", gam[i] ** 2 == one)
        for j in range(i + 1, 3):
            ok(f"γ{i}γ{j}=-γ{j}γ{i}", gam[i] * gam[j] == -gam[j] * gam[i])
    ok("pseudoscalar²=-1", blade(7) ** 2 == -one)
    ok("blades independent (dim 8 over ℝ)",
       sp.Matrix([[c for M in [blade(m)] for v in M for c in (sp.re(v), sp.im(v))] for m in range(8)]).rank() == 8)
    for k in range(1, 8):
        ok(f"e{k}²=-1", eq(cd(oc(k), oc(k)), neg(oc(0))))
    ok("not associative", not eq(cd(cd(oc(1), oc(2)), oc(4)), cd(oc(1), cd(oc(2), oc(4)))))
    tr = list(itertools.combinations(range(1, 8), 3))
    ok("35 triples", len(tr) == 35)
    assoc = [t for t in tr if eq(cd(cd(oc(t[0]), oc(t[1])), oc(t[2])), cd(oc(t[0]), cd(oc(t[1]), oc(t[2]))))]
    ok("7 associative triples", len(assoc) == 7)
    ok("rest anti-associative", all(eq(cd(cd(oc(i), oc(j)), oc(k)), neg(cd(oc(i), cd(oc(j), oc(k)))))
                                     for (i, j, k) in tr if (i, j, k) not in assoc))
    ok("Fano: each pair in exactly one associative triple",
       all(sum(1 for t in assoc if a in t and b in t) == 1 for a, b in itertools.combinations(range(1, 8), 2)))
    random.seed(1)

    def R() -> sp.Expr:
        return sp.Rational(random.randint(-9, 9), random.randint(1, 5))

    def N(o: Oct) -> sp.Expr:
        return o[0].norm() ** 2 + o[1].norm() ** 2
    for t in range(5):
        x = (SQ(R(), R(), R(), R()), SQ(R(), R(), R(), R()))
        y = (SQ(R(), R(), R(), R()), SQ(R(), R(), R(), R()))
        ok(f"left alternative #{t}", eq(cd(cd(x, x), y), cd(x, cd(x, y))))
        ok(f"right alternative #{t}", eq(cd(cd(y, x), x), cd(y, cd(x, x))))
        ok(f"flexible #{t}", eq(cd(cd(x, y), x), cd(x, cd(y, x))))
        ok(f"N multiplicative #{t}", sp.simplify(N(cd(x, y)) - N(x) * N(y)) == 0)
    P3 = {"σx": sx, "σy": sy, "σz": sz}
    exp = {("σx", "σx"): 8, ("σy", "σy"): 8, ("σz", "σz"): 8, ("σx", "σy"): 0, ("σx", "σz"): 0, ("σy", "σz"): 0}
    for (pa, pb), want in exp.items():
        ok(f"κ({pa},{pb})={want}", kill(P3[pa], P3[pb]) == want)
        ok(f"κ({pa},{pb}) closed form", kill_closed(P3[pa], P3[pb]) == want)
    gm_rows: tuple[list[list[sp.Expr | int]], ...] = (
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, -I, 0], [I, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[0, 0, -I], [0, 0, 0], [I, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -I], [0, I, 0]], [[1, 0, 0], [0, 1, 0], [0, 0, -2]])
    gm = [sp.Matrix(m) for m in gm_rows]
    for a in range(8):
        ok(f"λ{a+1} Hermitian traceless", gm[a].H == gm[a] and gm[a].trace() == 0)
        for b in range(8):
            tv = (6 if a == 7 else 2) if a == b else 0
            kv = (36 if a == 7 else 12) if a == b else 0
            ok(f"tr λ{a+1}λ{b+1}", sp.simplify((gm[a] * gm[b]).trace()) == tv)
            ok(f"κ λ{a+1}λ{b+1}", kill(gm[a], gm[b]) == kv)
    # Lean's gm list matches (spot check against the Lean file text)
    src = open(__file__.replace("python/check_algebra.py", "lean/Custodes/Algebra/Killing.lean")).read()
    ok("λ8' = diag(1,1,-2) in Killing.lean", "!![1, 0, 0; 0, 1, 0; 0, 0, -2]" in src)

    # ---------- Lorentz.lean ----------
    tt, xx, yy, zz = sp.symbols("t x y z", seq=True)
    herm = tt * one + xx * sx + yy * sy + zz * sz
    ok("det herm = Minkowski", sp.expand(herm.det() - (tt**2 - xx**2 - yy**2 - zz**2)) == 0)
    ETA = sp.diag(1, -1, -1, -1)
    Xs = sp.Matrix(2, 2, sp.symbols("x00 x01 x10 x11", seq=True))
    ok("Pauli completeness", z(sp.expand(Xs - sum((((SIG[m] * Xs).trace() / 2) * SIG[m] for m in range(4)), sp.zeros(2)))))
    cases = {
        "boost": (sp.Matrix([[2, 0], [0, sp.Rational(1, 2)]]),
                  sp.Matrix([[sp.Rational(17, 8), 0, 0, sp.Rational(15, 8)], [0, 1, 0, 0], [0, 0, 1, 0],
                             [sp.Rational(15, 8), 0, 0, sp.Rational(17, 8)]])),
        "rotZ": (sp.Matrix([[I, 0], [0, -I]]), sp.diag(1, -1, -1, 1)),
        "rotY": (sp.Matrix([[sp.Rational(3, 5), -sp.Rational(4, 5)], [sp.Rational(4, 5), sp.Rational(3, 5)]]),
                 sp.Matrix([[1, 0, 0, 0], [0, -sp.Rational(7, 25), 0, sp.Rational(24, 25)], [0, 0, 1, 0],
                            [0, -sp.Rational(24, 25), 0, -sp.Rational(7, 25)]])),
    }
    vec = sp.Matrix([tt, xx, yy, zz])
    for name, (M, L) in cases.items():
        ok(f"{name}: Λ = lorentzOf M", lor(M) == L)
        ok(f"{name}: ΛᵀηΛ=η, Λ00>0, det=1", L.T * ETA * L == ETA and L[0, 0] > 0 and L.det() == 1)
        Lv = L * vec
        ok(f"{name}: M herm M† = herm(Λx)", z(sp.expand(M * herm * M.H - (Lv[0] * one + Lv[1] * sx + Lv[2] * sy + Lv[3] * sz))))
    ok("boost ≠ rotZ Λ", lor(cases["boost"][0]) != cases["rotZ"][1])
    for name in ("rotZ", "rotY"):
        Mrot = cases[name][0]
        ok(f"{name} ∈ SU(2)", z(Mrot * Mrot.H - one) and sp.simplify(Mrot.det()) == 1)
    ok("Tr₂(σx⊗σz) = 0", ptrace2(TP(sx, sz), 2, 2) == sp.zeros(2))
    J = sp.Matrix(2, 2, sp.symbols("j0:4", seq=True))
    vJ = sp.Matrix([J[i, j] for i in range(2) for j in range(2)])
    ok("Tr₂|J⟩⟩⟨⟨J| = JJ†", z(sp.expand(ptrace2(vJ * vJ.H, 2, 2) - J * J.H)))
    A2, B2 = sp.Matrix(2, 2, sp.symbols("a0:4", seq=True)), sp.Matrix(2, 2, sp.symbols("b0:4", seq=True))
    ok("Tr₂(A⊗B) = trB·A", z(sp.expand(ptrace2(TP(A2, B2), 2, 2) - B2.trace() * A2)))
    ok("(A⊗B)|J⟩⟩ = |AJBᵀ⟩⟩", z(sp.expand(TP(A2, B2) * vJ - sp.Matrix([(A2 * J * B2.T)[i, j] for i in range(2) for j in range(2)]))))
    ok("Bell: Tr₂ = 1", ptrace2(sp.Matrix([1, 0, 0, 1]) * sp.Matrix([[1, 0, 0, 1]]), 2, 2) == one)

    # ---------- Hodge.lean ----------
    d1 = sp.Matrix([[-1, -1, 0], [1, 0, -1], [0, 1, 1]])
    d2 = sp.Matrix([1, -1, 1])
    ok("∂₁∂₂ = 0", d1 * d2 == sp.zeros(3, 1))
    ok("b₁(hollow) = 1", len((d1.T * d1).nullspace()) == 1)
    ok("b₁(filled) = 0", len((d1.T * d1 + d2 * d2.T).nullspace()) == 0)

    # ---------- Monoid.lean ----------
    z4 = [[(a + b) % 4 for b in range(4)] for a in range(4)]
    ok("ℤ/4 monoid", all(z4[z4[a][b]][c] == z4[a][z4[b][c]] for a in range(4) for b in range(4) for c in range(4)))
    sub = [[(b - a) % 3 for b in range(3)] for a in range(3)]
    ok("b−a not associative", not all(sub[sub[a][b]][c] == sub[a][sub[b][c]] for a in range(3) for b in range(3) for c in range(3)))
    ok("semilattice: 2 idempotents", sum(max(a, a) == a for a in range(2)) == 2)

    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
