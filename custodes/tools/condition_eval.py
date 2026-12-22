#!/usr/bin/env python3
"""Evaluate, per declared condition, which conditions a certificate breaks (v0.1.9 step 0c).

    python tools/condition_eval.py FILE...      prints `<file>: <spec_id>: broken [...]` per certificate

`broken(cert)` returns the names (as declared in python/faults/conditions.toml) of the math conditions of the
certificate's spec that fail on its data. It is written here, from the statements of the conditions, and
shares no code with the checkers (the Lean checkers, python/check_*.py); it is a third reading used to verify
that a planted fault breaks exactly the conditions its tag names. Covered: the F0 specs, the F1 linear
programs and the F1-marg marginal problems. Exact arithmetic throughout (Fractions).
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import exact, schema  # noqa: E402

GI = tuple[F, F]
SPECS = {"Q.inverse", "Q.det", "Q.nullity", "QI.unitary", "QI.spin", "Fin.monoid", "Q.singular", "Q.unique_solve",
         "Q.posdef", "QI.posdef", "Q.lp_optimal", "Q.lp_infeasible", "Q.lp_unbounded", "Q.marg_lower",
         "Q.marg_upper", "Q.marg_verdict", "Q.marg_nonidentified", "Q.marg_no_joint"}


def q(v: Any) -> F:
    return schema.dec_q(v)


def qm(M: list[list[Any]]) -> list[list[F]]:
    return [[q(v) for v in r] for r in M]


def qv(v: list[Any]) -> list[F]:
    return [q(x) for x in v]


def gm(M: list[list[Any]]) -> list[list[GI]]:
    return [[schema.dec_qi(v) for v in r] for r in M]


def gmul(a: GI, b: GI) -> GI:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def gadd(a: GI, b: GI) -> GI:
    return (a[0] + b[0], a[1] + b[1])


def conj(a: GI) -> GI:
    return (a[0], -a[1])


def qmul(A: list[list[F]], B: list[list[F]]) -> list[list[F]]:
    cols = len(B[0]) if B else 0
    return [[sum((r[k] * B[k][j] for k in range(len(r))), F(0)) for j in range(cols)] for r in A]


def gmulm(A: list[list[GI]], B: list[list[GI]]) -> list[list[GI]]:
    out: list[list[GI]] = []
    for r in A:
        row: list[GI] = []
        for j in range(len(B[0])):
            acc: GI = (F(0), F(0))
            for k, a in enumerate(r):
                acc = gadd(acc, gmul(a, B[k][j]))
            row.append(acc)
        out.append(row)
    return out


def ch(A: list[list[GI]]) -> list[list[GI]]:
    return [[conj(A[j][i]) for j in range(len(A))] for i in range(len(A[0]))]


def eye(n: int) -> list[list[F]]:
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


def dot(u: list[F], v: list[F]) -> F:
    return sum((a * b for a, b in zip(u, v)), F(0))


def mv(A: list[list[F]], x: list[F]) -> list[F]:
    return [dot(r, x) for r in A]


def det_q(M: list[list[F]]) -> F:
    n = len(M)
    A = [r[:] for r in M]
    d = F(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return F(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return d


def unit_lower(L: list[list[Any]], one: Any, zero: Any) -> bool:
    n = len(L)
    return all(L[i][j] == zero for i in range(n) for j in range(i + 1, n)) and all(L[i][i] == one for i in range(n))


def _f0(s: str, d: dict[str, Any], out: set[str]) -> None:
    if s == "Q.inverse":
        am, bm = qm(d["A"]), qm(d["B"])
        if qmul(am, bm) != eye(len(am)):
            out.add("product_identity")
    elif s == "Q.unique_solve":
        am, bm, x, b = qm(d["A"]), qm(d["B"]), qv(d["x"]), qv(d["b"])
        if mv(am, x) != b:
            out.add("solves")
        if qmul(bm, am) != eye(len(am[0]) if am else 0):
            out.add("left_inverse")
    elif s == "Q.det":
        am, lm, U, dd = qm(d["A"]), qm(d["L"]), qm(d["U"]), q(d["d"])
        n = len(am)
        PA = [r[:] for r in am]
        for i, j in d.get("swaps", []):
            PA[i], PA[j] = PA[j], PA[i]
        if not unit_lower(lm, F(1), F(0)):
            out.add("l_unit_lower")
        if any(U[i][j] != 0 for i in range(n) for j in range(i)):
            out.add("u_upper")
        if qmul(lm, U) != PA:
            out.add("lu_product")
        p = F((-1) ** len(d.get("swaps", [])))
        for i in range(n):
            p *= U[i][i]
        if p != dd:
            out.add("d_diag_product")
    elif s in ("Q.posdef", "QI.posdef"):
        if s == "Q.posdef":
            ga = [[(v, F(0)) for v in r] for r in qm(d["A"])]
            gl = [[(v, F(0)) for v in r] for r in qm(d["L"])]
            dv = [(v, F(0)) for v in qv(d["dv"])]
        else:
            ga, gl, dv = gm(d["A"]), gm(d["L"]), [schema.dec_qi(v) for v in d["dv"]]
        n = len(ga)
        D = [[dv[i] if i == j else (F(0), F(0)) for j in range(n)] for i in range(n)]
        if gmulm(gmulm(gl, D), ch(gl)) != ga:
            out.add("ldl_product")
        if not unit_lower(gl, (F(1), F(0)), (F(0), F(0))):
            out.add("l_unit_lower")
        if any(z[1] != 0 or z[0] <= 0 for z in dv):
            out.add("pivots_positive")
    elif s == "Q.nullity":
        am, N, P, Qm, R = qm(d["A"]), qm(d["N"]), qm(d["P"]), qm(d["Q"]), qm(d["R"])
        n, k, r = len(am), d["k"], d["r"]
        if k and any(v != 0 for row in qmul(am, N) for v in row):
            out.add("n_in_kernel")
        if k and qmul(P, N) != eye(k):
            out.add("n_independent")
        if r and qmul(R, qmul(am, Qm)) != eye(r):
            out.add("range_rank")
        if k + r != n:
            out.add("dims_sum")
    elif s == "QI.unitary":
        GU = gm(d["A"])
        GP = gmulm(GU, ch(GU))
        n = len(GU)
        if any(GP[i][i] != (F(1), F(0)) for i in range(n)):
            out.add("rows_unit_norm")
        if any(GP[i][j] != (F(0), F(0)) for i in range(n) for j in range(n) if i != j):
            out.add("rows_orthogonal")
    elif s == "QI.spin":
        M, lm = gm(d["M"]), qm(d["L"])
        if gadd(gmul(M[0][0], M[1][1]), gmul((F(-1), F(0)), gmul(M[0][1], M[1][0]))) != (F(1), F(0)):
            out.add("det_m_one")
        if exact.lorentz_of(M) != lm:
            out.add("lambda_from_m")
        eta = [[F(0)] * 4 for _ in range(4)]
        for i, v in enumerate((1, -1, -1, -1)):
            eta[i][i] = F(v)
        if qmul(qmul([list(c) for c in zip(*lm)], eta), lm) != eta:
            out.add("lorentz_metric")
        if not lm[0][0] > 0:
            out.add("orthochronous")
        if det_q(lm) != 1:
            out.add("proper")
    elif s == "Fin.monoid":
        T, e = d["T"], d["e"]
        n = len(T)
        if any(T[T[a][b]][c] != T[a][T[b][c]] for a in range(n) for b in range(n) for c in range(n)):
            out.add("associative")
        if any(T[e][a] != a for a in range(n)):
            out.add("left_identity")
        if any(T[a][e] != a for a in range(n)):
            out.add("right_identity")
    elif s == "Q.singular":
        am, x = qm(d["A"]), qv(d["x"])
        if all(v == 0 for v in x):
            out.add("x_nonzero")
        if any(v != 0 for v in mv(am, x)):
            out.add("kernel_vector")


def _lp(s: str, d: dict[str, Any], out: set[str]) -> None:
    A, b = qm(d["A"]), qv(d["b"])
    At = [list(c) for c in zip(*A)]
    if s == "Q.lp_infeasible":
        y = qv(d["y"])
        if any(v < 0 for v in y):
            out.add("y_nonneg")
        if any(v < 0 for v in mv(At, y)):
            out.add("ya_nonneg")
        if not dot(y, b) < 0:
            out.add("yb_negative")
        return
    c, x = qv(d["c"]), qv(d["x"])
    if any(v < 0 for v in x) or any(lhs > rhs for lhs, rhs in zip(mv(A, x), b)):
        out.add("x_feasible")
    if s == "Q.lp_optimal":
        y, v = qv(d["y"]), q(d["v"])
        if any(t < 0 for t in y) or any(lhs < rhs for lhs, rhs in zip(mv(At, y), c)):
            out.add("y_dual_feasible")
        if dot(c, x) != v:
            out.add("primal_value")
        if dot(b, y) != v:
            out.add("dual_value")
    else:
        r = qv(d["r"])
        if any(t < 0 for t in r):
            out.add("ray_nonneg")
        if any(t > 0 for t in mv(A, r)):
            out.add("ray_recession")
        if not dot(c, r) > 0:
            out.add("ray_improving")


def marg_rows(ar: list[int], sc: list[list[int]]) -> list[list[F]]:
    cells = [tuple(reversed(t)) for t in product(*[range(a) for a in reversed(ar)])]
    rows: list[list[F]] = []
    for S in sc:
        loc = [tuple(reversed(t)) for t in product(*[range(ar[v]) for v in reversed(S)])]
        for cell in loc:
            rows.append([F(int(all(g[v] == cell[i] for i, v in enumerate(S)))) for g in cells])
    return rows


def _attain(rows: list[list[F]], qq: list[F], p: list[F], pre: str, out: set[str]) -> None:
    if any(v < 0 for v in p):
        out.add(pre + "attain_nonneg")
    if mv(rows, p) != qq:
        out.add(pre + "attain_matches_tables")
    if sum(p, F(0)) != 1:
        out.add(pre + "attain_sums_to_one")


def _bound(rows: list[list[F]], qq: list[F], cf: list[F], val: F, y: list[F], p: list[F], side: str, pre: str,
           out: set[str], ar: list[int], sc: list[list[int]], tables: list[list[F]]) -> None:
    from custodes_cert import marginal
    cols = [dot(y, [r[j] for r in rows]) for j in range(len(cf))]
    if any((a > b) if side == "lower" else (a < b) for a, b in zip(cols, cf)):
        out.add(pre + "dual_feasible")
    if dot(y, qq) != val:
        out.add(pre + "dual_value")
    _attain(rows, qq, p, pre, out)
    if dot(cf, p) != val:
        out.add(pre + "attain_value")
    try:
        if marginal.bound(ar, sc, tables, cf, side)[0] != val:
            out.add(pre + "bound_value")
    except Exception:   # no joint law: no bound is a claim about one
        out.add(pre + "bound_value")


def _marg(s: str, d: dict[str, Any], out: set[str]) -> None:
    ar, sc = d["vars"], d["scopes"]
    tables = [qv(t) for t in d["tables"]]
    qq = [v for t in tables for v in t]
    rows = marg_rows(ar, sc)
    if s == "Q.marg_no_joint":
        y = qv(d["y"])
        if any(dot(y, [r[j] for r in rows]) < 0 for j in range(len(rows[0]))):
            out.add("farkas_ym_nonneg")
        if not dot(y, qq) < 0:
            out.add("farkas_yq_negative")
        return
    cf = qv(d["c"])
    if s == "Q.marg_nonidentified":
        p, p2 = qv(d["p"]), qv(d["p_prime"])
        _attain(rows, qq, p, "p_", out)
        _attain(rows, qq, p2, "p_prime_", out)
        if dot(cf, p) == dot(cf, p2):
            out.add("targets_differ")
        return
    if s == "Q.marg_lower":
        _bound(rows, qq, cf, q(d["l"]), qv(d["y"]), qv(d["p_star"]), "lower", "", out, ar, sc, tables)
    elif s == "Q.marg_upper":
        _bound(rows, qq, cf, q(d["u"]), qv(d["y"]), qv(d["p_star"]), "upper", "", out, ar, sc, tables)
    else:   # Q.marg_verdict
        lo_s: set[str] = set()
        up_s: set[str] = set()
        lo, up, tau = q(d["L"]), q(d["U"]), q(d["tau"])
        _bound(rows, qq, cf, lo, qv(d["y_lower"]), qv(d["p_lower"]), "lower", "", lo_s, ar, sc, tables)
        _bound(rows, qq, cf, up, qv(d["y_upper"]), qv(d["p_upper"]), "upper", "", up_s, ar, sc, tables)
        if lo_s - {"bound_value"}:
            out.add("lower_certificate")
        if up_s - {"bound_value"}:
            out.add("upper_certificate")
        want = "accept" if tau < lo else "reject" if up < tau else "abstain"
        if d.get("verdict") != want:
            out.add("verdict_matches")


def broken(cert: dict[str, Any]) -> set[str]:
    s, d = cert["spec_id"], cert["data"]
    if s not in SPECS:
        raise ValueError(f"no evaluator for {s}")
    out: set[str] = set()
    if s.startswith("Q.lp_"):
        _lp(s, d, out)
    elif s.startswith("Q.marg_"):
        _marg(s, d, out)
    else:
        _f0(s, d, out)
    return out


def main(argv: list[str]) -> int:
    for f in argv:
        c = json.loads(Path(f).read_text(encoding="utf-8"))
        print(f"{f}: {c.get('spec_id')}: broken {sorted(broken(c))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
