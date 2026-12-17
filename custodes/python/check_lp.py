#!/usr/bin/env python3
"""Independent re-check of the F1 linear-programming certificates, in sympy, sharing no code with
custodes_cert (neither the producer custodes_cert.lp nor the spec decoders) and none with the Lean checker.

The optimal and infeasible claims are re-derived WITHOUT reading the witness, by vertex enumeration (each vertex by Cramer's rule):
the feasible set {x >= 0 : A x <= b} is a pointed polyhedron (it lies in the orthant), so it is empty
exactly when it has no vertex, and a bounded maximum is attained at a vertex. Every choice of n tight
constraints among the m + n is solved; the feasible solutions are the vertices.

  Q.lp_optimal     the best vertex value equals v, no improving ray exists at the optimum (checked by
                   the dual: y >= 0, y^T A >= c, b.y = v), and the witness x is feasible with c.x = v
  Q.lp_infeasible  there is no vertex; and the Farkas vector satisfies y >= 0, y^T A >= 0, b.y < 0
  Q.lp_unbounded   x feasible, r >= 0, A r <= 0, c.r > 0 (read from the witness: unboundedness has no
                   vertex characterisation), and the vertex set is nonempty

Exponential in the size of the program, which is the point: it is a slow, obviously correct second route,
meant for the corpus, not for large programs. Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0.

    python python/check_lp.py [certificate.json ...]     (default: python/corpus/lp/*.json)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, cast

import sympy as sp

MAX_SUBSETS = 200_000   # refuse programs whose vertex enumeration would not finish in reasonable time
npass = nfail = 0


def ok(name: str, cond: object) -> None:
    """cond is a bool or a sympy relation between rationals, which always decides."""
    global npass, nfail
    if bool(cond):
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def rat(s: object) -> sp.Expr:
    if not isinstance(s, str):
        raise ValueError(f"not a rational string: {s!r}")
    return sp.Rational(s)


def vec(v: object) -> list[sp.Expr]:
    if not isinstance(v, list):
        raise ValueError("not a vector")
    return [rat(x) for x in cast("list[object]", v)]


def dot(u: list[sp.Expr], w: list[sp.Expr]) -> sp.Expr:
    return sum((a * b for a, b in zip(u, w, strict=True)), sp.Integer(0))


def vertices(A: list[list[sp.Expr]], b: list[sp.Expr]) -> list[list[sp.Expr]]:
    m, n = len(A), len(A[0])
    rows: list[list[sp.Expr]] = A + [[sp.Integer(-1) if j == i else sp.Integer(0) for j in range(n)] for i in range(n)]
    rhs: list[sp.Expr] = b + [sp.Integer(0)] * n
    if math.comb(m + n, n) > MAX_SUBSETS:
        raise ValueError(f"too large for vertex enumeration: C({m + n}, {n}) subsets")
    out: list[list[sp.Expr]] = []
    for S in itertools.combinations(range(m + n), n):
        M = sp.Matrix([rows[i] for i in S])
        D = M.det()
        if D == 0:
            continue
        x: list[sp.Expr] = []          # Cramer's rule: a different route from the producer's pivoting
        for j in range(n):
            Mj = M.copy()
            for k, i in enumerate(S):
                Mj[k, j] = rhs[i]
            x.append(Mj.det() / D)
        if all(v >= 0 for v in x) and all(dot(r, x) <= bi for r, bi in zip(A, b, strict=True)):
            out.append(x)
    return out


def check(path: Path) -> None:
    c: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    s, d, tag = c["spec_id"], c["data"], path.stem
    A = [vec(r) for r in d["A"]]
    b = vec(d["b"])
    m, n = len(A), len(A[0])
    ok(f"{tag}: A is {m} x {n}, b has {m} entries", all(len(r) == n for r in A) and len(b) == m)
    V = vertices(A, b)

    def feasible(x: list[sp.Expr]) -> bool:
        return len(x) == n and all(v >= 0 for v in x) and all(dot(r, x) <= bi for r, bi in zip(A, b, strict=True))

    if s == "Q.lp_optimal":
        cv, x, y, v = vec(d["c"]), vec(d["x"]), vec(d["y"]), rat(d["v"])
        yA = [dot(y, [r[j] for r in A]) for j in range(n)]
        ok(f"{tag}: the program has a vertex", bool(V))
        ok(f"{tag}: best vertex value = v (witness not read)", bool(V) and max(dot(cv, p) for p in V) == v)
        ok(f"{tag}: dual bounds the objective (no improving ray): y >= 0, y^T A >= c, b.y = v",
           len(y) == m and all(t >= 0 for t in y) and all(a >= cc for a, cc in zip(yA, cv, strict=True))
           and dot(b, y) == v)
        ok(f"{tag}: witness x feasible with c.x = v", feasible(x) and dot(cv, x) == v)
    elif s == "Q.lp_infeasible":
        y = vec(d["y"])
        yA = [dot(y, [r[j] for r in A]) for j in range(n)]
        ok(f"{tag}: no vertex, so no feasible point (witness not read)", not V)
        ok(f"{tag}: Farkas: y >= 0, y^T A >= 0, b.y < 0",
           len(y) == m and all(t >= 0 for t in y) and all(t >= 0 for t in yA) and dot(b, y) < 0)
    elif s == "Q.lp_unbounded":
        cv, x, r = vec(d["c"]), vec(d["x"]), vec(d["r"])
        ok(f"{tag}: the program has a vertex (it is feasible)", bool(V))
        ok(f"{tag}: x feasible", feasible(x))
        ok(f"{tag}: ray: r >= 0, A r <= 0, c.r > 0",
           len(r) == n and all(t >= 0 for t in r) and all(dot(row, r) <= 0 for row in A) and dot(cv, r) > 0)
    else:
        ok(f"{tag}: known LP spec {s}", False)


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((Path(__file__).parent / "corpus" / "lp").glob("*.json"))
    for p in paths:
        try:
            check(p)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            ok(f"{p.stem}: well-formed ({type(e).__name__}: {e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
