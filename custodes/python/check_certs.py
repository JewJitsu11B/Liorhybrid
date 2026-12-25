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
and, where the certificate carries a witness, the witness is re-checked as well, in exact arithmetic
(v0.1.9 step 0, D4), so a true claim with a wrong witness is refused here and not only by the kernel:
  unique_solve  B A = 1 (the left inverse)
  det           L unit lower triangular, U upper triangular, L U = P A (P from the swaps), d = (-1)^swaps prod U_ii
  posdef        L unit lower triangular, every pivot dv_i real and > 0, A = L diag(dv) L^H
  nullity       A N = 0, P N = 1, R A Q = 1, k + r = n
(singular's witness x is read by the claim checks above.)
Before any arithmetic the certificate's form is checked (v0.1.9 step 0, D2): every key the spec needs is present,
every matrix and vector has the shape the spec requires, every number is a canonical rational string. A malformed
certificate is refused with `FAIL <name>: malformed: <reason>`, never a traceback.
Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import json
import re
import sys
from collections.abc import Callable, Sequence
from math import gcd
from pathlib import Path
from typing import Any, TypeVar, cast

import sympy as sp
from sympy.logic.boolalg import Boolean

I = sp.I
T = TypeVar("T")   # a JSON matrix entry: "p/q" for Q, ["re", "im"] for QI
npass = nfail = 0


class Malformed(Exception):
    """The certificate does not have the form its spec requires; the message is the named reason."""


RAT = re.compile(r"(-?)(0|[1-9][0-9]*)(?:/([1-9][0-9]*))?")


def q(s: object) -> sp.Expr:
    m = RAT.fullmatch(s) if isinstance(s, str) else None
    if m is None:
        raise Malformed(f"not an exact rational string: {s!r}")
    num, den = int(m.group(2)), int(m.group(3) or 1)
    if (m.group(3) is not None and (den == 1 or gcd(num, den) != 1)) or (m.group(1) and num == 0):
        raise Malformed(f"not a canonical rational: {s!r}")
    return sp.Rational(m.group(0))


def qi(v: Sequence[str]) -> sp.Expr:
    if not isinstance(v, list) or len(v) != 2:
        raise Malformed(f"not a Gaussian rational [re, im]: {v!r}")
    return q(v[0]) + I * q(v[1])


def mat(rows: Sequence[Sequence[T]], f: Callable[[T], sp.Expr], ncols: int | None = None) -> sp.Matrix:
    if not rows:
        return sp.zeros(0, ncols or 0)
    if not rows[0]:
        return sp.zeros(len(rows), 0)
    entries: list[list[sp.Expr]] = [[f(x) for x in r] for r in rows]
    return sp.Matrix(entries)


def ok(name: str, cond: bool | Boolean) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


SIG = [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
ETA = sp.diag(1, -1, -1, -1)


# ---------------------------------------------------------------- form (D2): checked before any arithmetic
def as_list(v: object) -> list[Any] | None:
    """`v` as a JSON list, or None when it is not one."""
    return cast("list[Any]", v) if isinstance(v, list) else None  # type: ignore[redundant-cast]


def is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def need(d: dict[str, Any], key: str) -> Any:
    if key not in d:
        raise Malformed(f"missing key {key}")
    return d[key]


def shape(d: dict[str, Any], key: str, rows: int | None = None, cols: int | None = None,
          entry: Callable[[Any], sp.Expr] = q) -> tuple[int, int]:
    """Check that d[key] is a rows x cols matrix (None: any) whose entries `entry` reads; return its shape."""
    v = as_list(need(d, key))
    rws = [as_list(r) for r in v] if v is not None else []
    if v is None or any(r is None for r in rws):
        raise Malformed(f"{key} is not a list of rows")
    mrows = [r for r in rws if r is not None]
    if rows is not None and len(mrows) != rows:
        raise Malformed(f"{key} has {len(mrows)} rows, expected {rows}")
    widths = {len(r) for r in mrows}
    if len(widths) > 1:
        raise Malformed(f"{key} has rows of different lengths {sorted(widths)}")
    w = widths.pop() if widths else (cols or 0)
    if cols is not None and w != cols:
        raise Malformed(f"{key} has {w} columns, expected {cols}")
    for r in mrows:
        for x in r:
            entry(x)
    return len(mrows), w


def vector(d: dict[str, Any], key: str, n: int | None = None, entry: Callable[[Any], sp.Expr] = q) -> int:
    v = as_list(need(d, key))
    if v is None:
        raise Malformed(f"{key} is not a list")
    if n is not None and len(v) != n:
        raise Malformed(f"{key} has {len(v)} entries, expected {n}")
    for x in v:
        entry(x)
    return len(v)


def natural(d: dict[str, Any], key: str) -> int:
    v = need(d, key)
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise Malformed(f"{key} is not a non-negative integer: {v!r}")
    return v


def square(d: dict[str, Any], key: str, entry: Callable[[Any], sp.Expr] = q) -> int:
    m, n = shape(d, key, entry=entry)
    if m != n:
        raise Malformed(f"{key} is {m} x {n}, not square")
    return n


def form(s: str, d: dict[str, Any]) -> None:
    """Raise Malformed (a named reason) unless `d` has the form spec `s` requires."""
    if s == "Q.unique_solve":
        m, n = shape(d, "A")
        vector(d, "x", n)
        vector(d, "b", m)
        shape(d, "B", n, m)
    elif s == "Q.inverse":
        n = square(d, "A")
        shape(d, "B", n, n)
    elif s == "Q.singular":
        n = square(d, "A")
        vector(d, "x", n)
    elif s == "Q.det":
        n = square(d, "A")
        shape(d, "L", n, n)
        shape(d, "U", n, n)
        q(need(d, "d"))
        if "swaps" in d:
            sw = as_list(d["swaps"])
            if not sw:
                raise Malformed("swaps must be a nonempty list when present")
            for p in sw:
                pair = as_list(p)
                if pair is None or len(pair) != 2 or not all(is_int(i) for i in pair) \
                        or not 0 <= int(pair[0]) < int(pair[1]) < n:
                    raise Malformed(f"bad swap {p!r}: expected [i, j] with 0 <= i < j < {n}")
    elif s in ("Q.posdef", "QI.posdef"):
        f = q if s == "Q.posdef" else qi
        n = square(d, "A", f)
        shape(d, "L", n, n, f)
        vector(d, "dv", n, f)
    elif s == "Q.nullity":
        m, n = shape(d, "A")
        k, r = natural(d, "k"), natural(d, "r")
        shape(d, "N", n, k)
        shape(d, "P", k, n)
        shape(d, "Q", n, r)
        shape(d, "R", r, m)
    elif s == "QI.unitary":
        square(d, "A", qi)
    elif s == "QI.spin":
        shape(d, "M", 2, 2, qi)
        shape(d, "L", 4, 4)
    elif s == "Fin.monoid":
        tbl, e = as_list(need(d, "T")), need(d, "e")
        n = len(tbl) if tbl is not None else -1
        rws = [as_list(r) for r in tbl] if tbl is not None else []
        if n < 1 or not all(r is not None and len(r) == n and all(is_int(x) and 0 <= int(x) < n for x in r)
                            for r in rws):
            raise Malformed("T must be an n x n table of integers in [0, n)")
        if not is_int(e) or not 0 <= int(e) < n:
            raise Malformed(f"e must be an integer in [0, {n})")


# ---------------------------------------------------------------- witnesses (D4): exact arithmetic
def unit_lower(Lm: sp.Matrix) -> bool:
    n = Lm.rows
    return all(Lm[i, i] == 1 for i in range(n)) and all(Lm[i, j] == 0 for i in range(n) for j in range(i + 1, n))


def upper(Um: sp.Matrix) -> bool:
    return all(Um[i, j] == 0 for i in range(Um.rows) for j in range(i))


def witness(s: str, d: dict[str, Any], tag: str) -> None:
    if s == "Q.unique_solve":
        Am, Bm = mat(d["A"], q), mat(d["B"], q)
        ok(f"{tag}: witness: B A = 1", Bm * Am == sp.eye(Am.cols))
    elif s == "Q.det":
        a0, Lm, Um = mat(d["A"], q), mat(d["L"], q), mat(d["U"], q)
        n = a0.rows
        pi = list(range(n))
        sw: list[list[int]] = d.get("swaps", [])
        for i, j in sw:
            pi[i], pi[j] = pi[j], pi[i]
        PA = sp.Matrix([[a0[pi[r], c] for c in range(n)] for r in range(n)]) if n else a0
        ok(f"{tag}: witness: L unit lower", unit_lower(Lm))
        ok(f"{tag}: witness: U upper", upper(Um))
        ok(f"{tag}: witness: L U = P A", Lm * Um == PA)
        prod_u: sp.Expr = sp.Integer(1)
        for i in range(n):
            prod_u = prod_u * Um[i, i]
        ok(f"{tag}: witness: d = (-1)^swaps prod U_ii", (-1) ** len(sw) * prod_u == q(d["d"]))
    elif s in ("Q.posdef", "QI.posdef"):
        f = q if s == "Q.posdef" else qi
        a0, Lm = mat(d["A"], f), mat(d["L"], f)
        dv = [f(v) for v in d["dv"]]
        ok(f"{tag}: witness: L unit lower", unit_lower(Lm))
        ok(f"{tag}: witness: pivots > 0", all(sp.im(v) == 0 and sp.re(v) > 0 for v in dv))
        ok(f"{tag}: witness: A = L D L^H", sp.expand(Lm * sp.diag(*dv) * Lm.H - a0) == sp.zeros(a0.rows, a0.cols))
    elif s == "Q.nullity":
        a0 = mat(d["A"], q)
        m, n = a0.rows, a0.cols
        k, r = d["k"], d["r"]
        N, P = mat(d["N"], q, k), mat(d["P"], q, n)
        Qm, R = mat(d["Q"], q, r), mat(d["R"], q, m)
        ok(f"{tag}: witness: A N = 0", a0 * N == sp.zeros(m, k))
        ok(f"{tag}: witness: P N = 1", P * N == sp.eye(k))
        ok(f"{tag}: witness: R A Q = 1", R * a0 * Qm == sp.eye(r))
        ok(f"{tag}: witness: k + r = n", k + r == n)


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check(path: str) -> None:
    tag = Path(path).stem
    try:
        c = json.loads(Path(path).read_text(), object_pairs_hook=once)
    except (OSError, ValueError) as err:
        ok(f"{tag}: malformed: unreadable certificate ({type(err).__name__}: {err})", False)
        return
    obj = cast(dict[str, Any], c) if isinstance(c, dict) else {}
    if not isinstance(obj.get("spec_id"), str) or not isinstance(obj.get("data"), dict):
        ok(f"{tag}: malformed: not a certificate object with spec_id and data", False)
        return
    s: str = obj["spec_id"]
    d: dict[str, Any] = obj["data"]
    try:
        form(s, d)
    except Malformed as err:
        ok(f"{tag}: malformed: {err}", False)
        return
    if s == "Q.unique_solve":
        Am, x, b = mat(d["A"], q), sp.Matrix([q(v) for v in d["x"]]), sp.Matrix([q(v) for v in d["b"]])
        ok(f"{tag}: Ax=b", Am * x == b)
        ok(f"{tag}: unique (full column rank)", Am.rank() == Am.cols)
    elif s == "Q.inverse":
        Am, B = mat(d["A"], q), mat(d["B"], q)
        ok(f"{tag}: AB=1", Am * B == sp.eye(Am.rows))
        ok(f"{tag}: B=A^-1", Am.det() != 0 and B == Am.inv())
    elif s == "Q.singular":
        Am, x = mat(d["A"], q), sp.Matrix([q(v) for v in d["x"]])
        ok(f"{tag}: x != 0", any(v != 0 for v in x))
        ok(f"{tag}: Ax = 0", Am * x == sp.zeros(Am.rows, 1))
        ok(f"{tag}: det A = 0 (Bareiss)", Am.det(method="bareiss") == 0)
    elif s == "Q.det":
        ok(f"{tag}: det", mat(d["A"], q).det(method="bareiss") == q(d["d"]))
    elif s in ("Q.posdef", "QI.posdef"):
        Am = mat(d["A"], q if s == "Q.posdef" else qi)
        ok(f"{tag}: Hermitian", Am == Am.H)
        minors = [sp.simplify(Am[:k, :k].det()) for k in range(1, Am.rows + 1)]
        ok(f"{tag}: Sylvester", all(m.is_real and m > 0 for m in minors))
    elif s == "Q.nullity":
        Am = mat(d["A"], q)
        ok(f"{tag}: nullity", len(Am.nullspace()) == d["k"])
        ok(f"{tag}: rank", Am.rank() == d["r"])
    elif s == "QI.unitary":
        Am = mat(d["A"], qi)
        ok(f"{tag}: unitary", sp.simplify(Am * Am.H - sp.eye(Am.rows)) == sp.zeros(Am.rows))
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
        return
    witness(s, d, tag)


def main() -> None:
    paths = sys.argv[1:] or sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.json"))
    for p in paths:
        check(p)
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
