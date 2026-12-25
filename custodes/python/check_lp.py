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

IIS mode (minimal infeasibility, v0.1.8.1 step 10), for certificates with spec Q.lp_iis: the subsystem of the
listed rows (with the background x >= 0, never removed) is decided infeasible, and each subsystem with one
listed row removed is decided feasible, all from scratch by the same vertex enumeration and WITHOUT reading
the witness. Then the witness is checked: the rows are strictly increasing and in range, the Farkas vector
satisfies y >= 0, y = 0 outside the rows, y^T A >= 0, b.y < 0, and there is one point per row, each x >= 0
and satisfying every kept row.

With no arguments it also re-decides the kernel smoke examples of lean/Custodes/Optimization/LP.lean and
lean/Custodes/Optimization/IIS.lean, their numbers parsed from the Lean source: each `= true` example is
checked like a certificate, and each `= false` one must fail some condition here as well.

Exponential in the size of the program, which is the point: it is a slow, obviously correct second route,
meant for the corpus, not for large programs. Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0.

    python python/check_lp.py [certificate.json ...]
        (default: python/corpus/lp/*.json, python/corpus/iis/*.json, LP.lean and IIS.lean)
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, cast

import sympy as sp

# Under G6 the check runs from a copy of python/; the gate passes the target root (read-only).
_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Optimization/LP.lean"
LEAN_IIS = _ROOT / "lean/Custodes/Optimization/IIS.lean"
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


def vertices(A: list[list[sp.Expr]], b: list[sp.Expr], ncols: int | None = None) -> list[list[sp.Expr]]:
    """The vertices of {x >= 0 : A x <= b}; `ncols` gives n when A may have no rows (then x = 0 is the vertex)."""
    m, n = len(A), (len(A[0]) if ncols is None else ncols)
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


Results = list[tuple[str, bool]]


def decide_iis(A: list[list[sp.Expr]], b: list[sp.Expr], d: dict[str, Any], tag: str) -> Results:
    """Q.lp_iis: the claim decided from A, b and the row list alone, then every condition of the witness."""
    out: Results = []
    m, n = len(A), len(A[0])
    raw: object = d["rows"]
    items = cast("list[object]", raw) if isinstance(raw, list) else []
    good = bool(items) and all(isinstance(r, int) and not isinstance(r, bool) for r in items)
    out.append((f"{tag}: rows is a nonempty list of integers", good))
    if not good:
        return out
    rows = [r for r in items if isinstance(r, int)]
    out.append((f"{tag}: rows are integers in [0, {m})", all(0 <= r < m for r in rows)))
    out.append((f"{tag}: rows are strictly increasing (distinct)", all(p < q for p, q in zip(rows, rows[1:]))))
    R = sorted({r for r in rows if 0 <= r < m})

    def feasible_rows(keep: list[int]) -> bool:
        return bool(vertices([A[i] for i in keep], [b[i] for i in keep], n))

    out.append((f"{tag}: the listed rows are infeasible with x >= 0 (witness not read)", not feasible_rows(R)))
    for r in R:
        out.append((f"{tag}: removing row {r} leaves a feasible system (witness not read)",
                    feasible_rows([i for i in R if i != r])))
    y = vec(d["farkas"])
    out.append((f"{tag}: farkas has {m} entries", len(y) == m))
    if len(y) != m:
        return out
    yA = [dot(y, [row[j] for row in A]) for j in range(n)]
    out.append((f"{tag}: Farkas y >= 0", all(t >= 0 for t in y)))
    out.append((f"{tag}: Farkas y = 0 outside the listed rows", all(y[i] == 0 for i in range(m) if i not in R)))
    out.append((f"{tag}: Farkas y^T A >= 0", all(t >= 0 for t in yA)))
    out.append((f"{tag}: Farkas b.y < 0", bool(dot(b, y) < 0)))
    praw: object = d["points"]
    pts = cast("list[object]", praw) if isinstance(praw, list) else None
    out.append((f"{tag}: one point per listed row ({len(rows)})", pts is not None and len(pts) == len(rows)))
    if pts is None:
        return out
    for k, (r, p) in enumerate(zip(rows, pts)):
        x = vec(p)
        out.append((f"{tag}: point {k} (row {r} removed) has {n} entries, x >= 0",
                    len(x) == n and all(t >= 0 for t in x)))
        out.append((f"{tag}: point {k} (row {r} removed) satisfies every kept row",
                    len(x) == n and all(dot(A[i], x) <= b[i] for i in R if i != r)))
    return out


def decide(s: str, d: dict[str, Any], tag: str) -> Results:
    """Every condition of one certificate, labelled; the caller counts them."""
    out: Results = []
    A = [vec(r) for r in d["A"]]
    b = vec(d["b"])
    m, n = len(A), len(A[0])
    out.append((f"{tag}: A is {m} x {n}, b has {m} entries", all(len(r) == n for r in A) and len(b) == m))
    if s == "Q.lp_iis":
        return out + decide_iis(A, b, d, tag)
    V = vertices(A, b)

    def feasible(x: list[sp.Expr]) -> bool:
        return len(x) == n and all(v >= 0 for v in x) and all(dot(r, x) <= bi for r, bi in zip(A, b, strict=True))

    if s == "Q.lp_optimal":
        cv, x, y, v = vec(d["c"]), vec(d["x"]), vec(d["y"]), rat(d["v"])
        yA = [dot(y, [r[j] for r in A]) for j in range(n)]
        out.append((f"{tag}: the program has a vertex", bool(V)))
        out.append((f"{tag}: best vertex value = v (witness not read)", bool(V) and max(dot(cv, p) for p in V) == v))
        out.append((f"{tag}: dual bounds the objective (no improving ray): y >= 0, y^T A >= c, b.y = v",
                    len(y) == m and all(t >= 0 for t in y) and all(a >= cc for a, cc in zip(yA, cv, strict=True))
                    and bool(dot(b, y) == v)))
        out.append((f"{tag}: witness x feasible with c.x = v", feasible(x) and bool(dot(cv, x) == v)))
    elif s == "Q.lp_infeasible":
        y = vec(d["y"])
        yA = [dot(y, [r[j] for r in A]) for j in range(n)]
        out.append((f"{tag}: no vertex, so no feasible point (witness not read)", not V))
        out.append((f"{tag}: Farkas: y >= 0, y^T A >= 0, b.y < 0",
                    len(y) == m and all(t >= 0 for t in y) and all(t >= 0 for t in yA) and bool(dot(b, y) < 0)))
    elif s == "Q.lp_unbounded":
        cv, x, r = vec(d["c"]), vec(d["x"]), vec(d["r"])
        out.append((f"{tag}: the program has a vertex (it is feasible)", bool(V)))
        out.append((f"{tag}: x feasible", feasible(x)))
        out.append((f"{tag}: ray: r >= 0, A r <= 0, c.r > 0",
                    len(r) == n and all(t >= 0 for t in r) and all(dot(row, r) <= 0 for row in A)
                    and bool(dot(cv, r) > 0)))
    else:
        out.append((f"{tag}: known LP spec {s}", False))
    return out


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check(path: Path) -> None:
    c: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    for label, cond in decide(c["spec_id"], c["data"], path.stem):
        ok(label, cond)


# The kernel smoke examples of LP.lean: `example : checkOptimal A b c x y v = true` and the like. Their numbers
# are read from the Lean source, so a changed number there reaches this check. The corpus JSON stays the source
# of truth for the corpus certificates (their Lean checks are rendered from it by custodes_cert.specs).
LEAN_ARGS = {"checkOptimal": ("Q.lp_optimal", ("A", "b", "c", "x", "y", "v")),
             "checkInfeasible": ("Q.lp_infeasible", ("A", "b", "y")),
             "checkUnbounded": ("Q.lp_unbounded", ("A", "b", "c", "x", "r"))}
LEAN_EXAMPLE = re.compile(r"^example : (checkOptimal|checkInfeasible|checkUnbounded) (.*?) = (true|false) :=", re.M)
LEAN_TERM = re.compile(r"!!\[[^\]]*\]|!\[[^\]]*\]|\([^)]*\)|-?[\d/]+")


def lean_term(t: str) -> object:
    """`!![1, 2; 3, 1]` -> rows, `![4, 6]` -> vector, `(14/5)` or `3` -> scalar; entries as rational strings."""
    def q(x: str) -> str:
        return str(sp.Rational(x.strip().strip("()").replace(" ", "")))
    if t.startswith("!!["):
        return [[q(x) for x in row.split(",")] for row in t[3:-1].split(";")]
    if t.startswith("!["):
        return [q(x) for x in t[2:-1].split(",")]
    return q(t)


def lean_examples(path: Path) -> None:
    for k, m in enumerate(LEAN_EXAMPLE.finditer(path.read_text(encoding="utf-8"))):
        fn, args, want = m.group(1), m.group(2), m.group(3) == "true"
        spec, names = LEAN_ARGS[fn]
        tag = f"{path.name} example {k} ({fn}, expected {m.group(3)})"
        terms = LEAN_TERM.findall(args)
        if len(terms) != len(names):
            ok(f"{tag}: {len(names)} arguments parsed (got {len(terms)})", False)
            continue
        res = decide(spec, {nm: lean_term(t) for nm, t in zip(names, terms)}, tag)
        if want:
            for label, cond in res:
                ok(label, cond)
        else:   # an example the kernel must refuse: some condition fails here too
            ok(f"{tag}: refused (failing: {[label for label, cond in res if not cond]})",
               not all(cond for _, cond in res))


# The kernel smoke examples of IIS.lean: `example : checkIIS A b [rows] y\n    [points] = true`, the same way.
LEAN_IIS_EXAMPLE = re.compile(r"^example : checkIIS (!!\[[^\]]*\]) (!\[[^\]]*\]) \[([^\]]*)\] (!\[[^\]]*\])\s+"
                              r"\[(.*?)\] = (true|false) :=", re.M | re.S)


def lean_iis_examples(path: Path) -> None:
    found = 0
    for k, m in enumerate(LEAN_IIS_EXAMPLE.finditer(path.read_text(encoding="utf-8"))):
        found += 1
        want = m.group(6) == "true"
        tag = f"{path.name} example {k} (checkIIS, expected {m.group(6)})"
        data = {"A": lean_term(m.group(1)), "b": lean_term(m.group(2)),
                "rows": [int(r) for r in m.group(3).split(",")], "farkas": lean_term(m.group(4)),
                "points": [lean_term(t) for t in re.findall(r"!\[[^\]]*\]", m.group(5))]}
        res = decide("Q.lp_iis", data, tag)
        if want:
            for label, cond in res:
                ok(label, cond)
        else:   # an example the kernel must refuse: some condition fails here too
            ok(f"{tag}: refused (failing: {[label for label, cond in res if not cond]})",
               not all(cond for _, cond in res))
    ok(f"{path.name}: checkIIS smoke examples found ({found})", found > 0)


def main(argv: list[str]) -> int:
    here = Path(__file__).parent / "corpus"
    paths = [Path(p) for p in argv] or sorted(here.joinpath("lp").glob("*.json")) + sorted(here.joinpath("iis").glob("*.json"))
    for p in paths:
        try:
            check(p)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            ok(f"{p.stem}: well-formed ({type(e).__name__}: {e})", False)
    if not argv:
        try:
            lean_examples(LEAN)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as e:
            ok(f"{LEAN.name}: smoke examples well-formed ({type(e).__name__}: {e})", False)
        try:
            lean_iis_examples(LEAN_IIS)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as e:
            ok(f"{LEAN_IIS.name}: smoke examples well-formed ({type(e).__name__}: {e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
