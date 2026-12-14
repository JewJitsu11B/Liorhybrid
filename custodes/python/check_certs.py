#!/usr/bin/env python3
"""Independent check of every certificate in examples/ (and any paths given), in sympy, sharing
no code with custodes_cert. Each spec's *claim* is re-derived by a different route:
  unique_solve  A x = b and rank A = #cols (sympy rank)
  inverse       A B = 1 and B = A.inv()
  det           d = A.det(method="bareiss") (pivoted certificates too: the claim is about A)
  singular      x != 0, A x = 0, and det A = 0 by Bareiss
  posdef        all leading principal minors > 0 (Sylvester), A symmetric/Hermitian
  nullity       len(A.nullspace()) = k and rank = r
  unitary       A A^H = 1
  spin          Λ recomputed from M via ½ tr(σμ M σν M†); ΛᵀηΛ = η; Λ00 > 0; det Λ = 1; det M = 1
  monoid        brute-force associativity and unit
Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import json
import sys
from pathlib import Path

import sympy as sp

I = sp.I
PASS = FAIL = 0


def q(s):
    assert isinstance(s, str) and "." not in s
    return sp.Rational(s)


def qi(v):
    return q(v[0]) + I * q(v[1])


def mat(rows, f, ncols=None):
    if not rows:
        return sp.zeros(0, ncols or 0)
    return sp.Matrix([[f(x) for x in r] for r in rows]) if rows[0] else sp.zeros(len(rows), 0)


def ok(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL {name}")


SIG = [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
ETA = sp.diag(1, -1, -1, -1)


def check(path):
    c = json.loads(Path(path).read_text())
    s, d, tag = c["spec_id"], c["data"], Path(path).stem
    if s == "Q.unique_solve":
        A, x, b = mat(d["A"], q), sp.Matrix([q(v) for v in d["x"]]), sp.Matrix([q(v) for v in d["b"]])
        ok(f"{tag}: Ax=b", A * x == b)
        ok(f"{tag}: unique (full column rank)", A.rank() == A.cols)
    elif s == "Q.inverse":
        A, B = mat(d["A"], q), mat(d["B"], q)
        ok(f"{tag}: AB=1", A * B == sp.eye(A.rows))
        ok(f"{tag}: B=A^-1", B == A.inv())
    elif s == "Q.singular":
        A, x = mat(d["A"], q), sp.Matrix([q(v) for v in d["x"]])
        ok(f"{tag}: x != 0", any(v != 0 for v in x))
        ok(f"{tag}: Ax = 0", A * x == sp.zeros(A.rows, 1))
        ok(f"{tag}: det A = 0 (Bareiss)", A.det(method="bareiss") == 0)
    elif s == "Q.det":
        ok(f"{tag}: det", mat(d["A"], q).det(method="bareiss") == q(d["d"]))
    elif s in ("Q.posdef", "QI.posdef"):
        A = mat(d["A"], q if s == "Q.posdef" else qi)
        ok(f"{tag}: Hermitian", A == A.H)
        minors = [sp.simplify(A[:k, :k].det()) for k in range(1, A.rows + 1)]
        ok(f"{tag}: Sylvester", all(m.is_real and m > 0 for m in minors))
    elif s == "Q.nullity":
        A = mat(d["A"], q)
        ok(f"{tag}: nullity", len(A.nullspace()) == d["k"])
        ok(f"{tag}: rank", A.rank() == d["r"])
    elif s == "QI.unitary":
        A = mat(d["A"], qi)
        ok(f"{tag}: unitary", sp.simplify(A * A.H - sp.eye(A.rows)) == sp.zeros(A.rows))
    elif s == "QI.spin":
        M, L = mat(d["M"], qi), mat(d["L"], q)
        ok(f"{tag}: det M = 1", sp.simplify(M.det()) == 1)
        Lr = sp.Matrix(4, 4, lambda m, n: sp.simplify((SIG[m] * M * SIG[n] * M.H).trace() / 2))
        ok(f"{tag}: Λ from M", Lr == L)
        ok(f"{tag}: Lorentz", L.T * ETA * L == ETA and L[0, 0] > 0 and L.det() == 1)
    elif s == "Fin.monoid":
        T, e = d["T"], d["e"]
        n = len(T)
        ok(f"{tag}: assoc", all(T[T[a][b]][c] == T[a][T[b][c]] for a in range(n) for b in range(n) for c in range(n)))
        ok(f"{tag}: unit", all(T[e][a] == a == T[a][e] for a in range(n)))
    else:
        ok(f"{tag}: known spec {s}", False)


paths = sys.argv[1:] or sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.json"))
for p in paths:
    check(p)
print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(0 if FAIL == 0 else 1)
