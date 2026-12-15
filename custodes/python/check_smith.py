#!/usr/bin/env python3
"""Independent check of the Smith normal form certificates (lean/Custodes/Matrix/Smith.lean).

1. The ℝP² example, matrices copied as data from the Lean file: δ¹δ⁰ = 0, U Uinv = Uinv U = 1,
   V Vinv = Vinv V = 1, U δ¹ V = diag(d), d_i > 0, d_i | d_{i+1}, sympy's smith_normal_form gives the
   same invariant factors, the rejected list [1, 1] really fails, and H¹ = 0 over ℤ (ker δ¹ over ℚ is
   spanned by one integer vector that is δ⁰ of an integer vector, and gcd of its entries is 1).
2. 200 seeded random integer matrices: custodes_cert.smith's (U, V, d) verified in sympy and d checked
   against sympy's smith_normal_form (up to sign; sympy may return negative units).
Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import random
import sys
from math import gcd
from pathlib import Path

import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.domains import ZZ

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert.smith import smith  # noqa: E402  (the producer under test)

PASS = FAIL = 0


def ok(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL {name}")


def M(rows, m=None, n=None):
    if not rows or not rows[0]:
        return sp.zeros(m if m is not None else len(rows), n or 0)
    return sp.Matrix(rows)


def diag(d, m, n):
    D = sp.zeros(m, n)
    for i, v in enumerate(d):
        D[i, i] = v
    return D


def sympy_factors(A):
    """Nonzero invariant factors (absolute values) from sympy's SNF."""
    m, n = A.shape
    if m == 0 or n == 0:
        return []
    S = smith_normal_form(A, domain=ZZ)
    return [abs(S[i, i]) for i in range(min(m, n)) if S[i, i] != 0]


def verify(tag, A, U, Ui, V, Vi, d):
    m, n = A.shape
    ok(f"{tag}: U Uinv = 1", U * Ui == sp.eye(m))
    ok(f"{tag}: Uinv U = 1", Ui * U == sp.eye(m))
    ok(f"{tag}: V Vinv = 1", V * Vi == sp.eye(n))
    ok(f"{tag}: Vinv V = 1", Vi * V == sp.eye(n))
    ok(f"{tag}: len d <= min(m,n)", len(d) <= min(m, n))
    ok(f"{tag}: U A V = diag d", U * A * V == diag(d, m, n))
    ok(f"{tag}: d_i > 0", all(x > 0 for x in d))
    ok(f"{tag}: d_i | d_i+1", all(d[i + 1] % d[i] == 0 for i in range(len(d) - 1)))
    ok(f"{tag}: d = sympy SNF", list(d) == sympy_factors(A))
    ok(f"{tag}: rank = len d", A.rank() == len(d))


# ---- 1. ℝP² (copied from Smith.lean) ----
d0 = sp.Matrix([[-1, 1], [-1, 1], [0, 0]])
d1 = sp.Matrix([[-1, 1, 1], [1, -1, 1]])
U = sp.Matrix([[-1, 0], [1, 1]])
Ui = sp.Matrix([[-1, 0], [1, 1]])
V = sp.Matrix([[1, 1, 1], [0, 0, 1], [0, 1, 0]])
Vi = sp.Matrix([[1, -1, -1], [0, 0, 1], [0, 1, 0]])
d = [1, 2]
# boundary maps recomputed from the Δ-complex: ∂a = ∂b = w - v, ∂c = 0; ∂U = -a+b+c, ∂L = a-b+c
bd1 = sp.Matrix([[-1, -1, 0], [1, 1, 0]])          # rows v,w ; cols a,b,c
bd2 = sp.Matrix([[-1, 1], [1, -1], [1, 1]])        # rows a,b,c ; cols U,L
ok("rp2: δ⁰ = ∂₁ᵀ", d0 == bd1.T)
ok("rp2: δ¹ = ∂₂ᵀ", d1 == bd2.T)
ok("rp2: ∂₁∂₂ = 0", bd1 * bd2 == sp.zeros(2, 2))
ok("rp2: δ¹δ⁰ = 0", d1 * d0 == sp.zeros(2, 2))
verify("rp2", d1, U, Ui, V, Vi, d)
ok("rp2: [1,1] rejected", U * d1 * V != diag([1, 1], 2, 3))
# H² = coker δ¹ = ⊕ ℤ/d_i ⊕ ℤ^(2-2) = ℤ/1 ⊕ ℤ/2
ok("rp2: H² torsion = [2]", [x for x in sympy_factors(d1) if x != 1] == [2] and d1.rank() == 2)
# H¹ = ker δ¹ / im δ⁰ = 0 over ℤ: ker δ¹ has rank 1, spanned by the primitive vector k, and k ∈ im δ⁰
ns = d1.nullspace()
ok("rp2: rank ker δ¹ = 1", len(ns) == 1)
k = ns[0] * sp.ilcm(*[x.q for x in ns[0]])
k = k / sp.igcd(*[int(x) for x in k])
ok("rp2: ker δ¹ = ℤ·(V e₂)", k == V[:, 2] or k == -V[:, 2])
ok("rp2: V e₂ = δ⁰ (0,1)", d0 * sp.Matrix([0, 1]) == V[:, 2])
# H¹ over ℤ from homology too: H₁ = ℤ/2 (UCT: H² ≅ Ext(H₁) ⊕ Hom(H₂) = ℤ/2)
ok("rp2: H₁ torsion = [2] (sympy SNF of ∂₂)", [x for x in sympy_factors(bd2) if x != 1] == [2])
# our producer reproduces a valid certificate for δ¹
Up, Uip, Vp, Vip, dp = smith(d1.tolist())
verify("rp2 producer", d1, M(Up), M(Uip), M(Vp), M(Vip), dp)

# ---- 2. random matrices ----
rng = random.Random(20261214)
for t in range(200):
    m, n = rng.randint(1, 6), rng.randint(1, 6)
    span = rng.choice([1, 3, 9, 40])
    rows = [[rng.randint(-span, span) for _ in range(n)] for _ in range(m)]
    if t % 5 == 0:   # force low rank / torsion: product of two random factors
        k_ = rng.randint(1, min(m, n))
        L = [[rng.randint(-3, 3) for _ in range(k_)] for _ in range(m)]
        R = [[rng.randint(-3, 3) * rng.choice([1, 2, 6]) for _ in range(n)] for _ in range(k_)]
        rows = (sp.Matrix(L) * sp.Matrix(R)).tolist()
    A = sp.Matrix(rows)
    Up, Uip, Vp, Vip, dp = smith([[int(x) for x in r] for r in rows])
    verify(f"rand{t} {m}x{n}", A, M(Up, m, m), M(Uip, m, m), M(Vp, n, n), M(Vip, n, n), dp)

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(0 if FAIL == 0 else 1)
