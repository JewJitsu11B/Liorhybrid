"""Independent check of `lean/Custodes/Algebra/Refine<Space>.lean` (exact arithmetic, sympy).

Reads the integer lists from the generated Lean files (not from the generator) and checks:
* the certificate equations: φ, ψ cochain maps; ψ1 φ1 = 1; φ1 ψ1 = 1 + e0 K0 + K1 e1;
* Euler characteristics of X and X' agree with the known value (subdivision preserves χ);
* dim Ȟ¹(X) = dim Ȟ¹(X') = known b1;
* the induced map is an isomorphism, computed directly: for a cocycle basis Z of X,
  rank [e0 | φ1 Z] − rank e0 = b1 (the images are independent classes, hence a basis);
* corruption: changing any single entry of K1 breaks the homotopy equation.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import os
import random
import re
import sys
from pathlib import Path

import sympy as sp

_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
DIR = _ROOT / "lean/Custodes/Algebra"
KNOWN = {"circle": (1, 0), "disk": (0, 1), "sphere": (0, 2), "torus": (2, 0)}   # b1, χ
ROW = re.compile(r"def (\w+)_(\d+) : List ℤ := \[(.*)\]$")
LIT = re.compile(r"\(\.ofNat (\d+)\)|\(\.negSucc (\d+)\)")

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


def parse(path: Path) -> dict[str, list[list[int]]]:
    rows: dict[str, dict[int, list[int]]] = {}
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if m:
            vals = [int(a) if a else -int(b) - 1 for a, b in LIT.findall(m.group(3))]
            rows.setdefault(m.group(1), {})[int(m.group(2))] = vals
        m2 = re.match(r"def (\w+) : List \(List ℤ\) := \[(.*)\]$", line)
        if m2:
            counts[m2.group(1)] = len([x for x in m2.group(2).split(",") if x.strip()])
    out: dict[str, list[list[int]]] = {}
    for name, n in counts.items():
        r = rows.get(name, {})
        out[name] = [r[i] for i in range(n)]
    return out


def rows_are(L: list[list[int]], r: int, c: int, what: str) -> None:
    """Shape check for a nested list (jaxtyping cannot check lists or sympy matrices): exactly r rows of
    exactly c entries. Without it, uneven rows holding r*c entries in total are silently reshaped."""
    if c == 0:
        if any(L):
            raise ValueError(f"{what}: expected {r}x0, got non-empty rows")
        return
    if len(L) != r or any(len(row) != c for row in L):
        raise ValueError(f"{what}: expected {r}x{c}, got {len(L)} rows of lengths {sorted({len(x) for x in L})}")


def mat(L: list[list[int]], r: int, c: int) -> sp.Matrix:
    rows_are(L, r, c, "boundary matrix")
    return sp.Matrix(r, c, [x for row in L for x in row]) if r and c else sp.zeros(r, c)


def rank(M: sp.Matrix) -> int:
    return M.rank() if M.rows and M.cols else 0


def main() -> int:
    rng = random.Random(5)
    for s, (b1, chi) in KNOWN.items():
        f = DIR / f"Refine{s.capitalize()}.lean"
        D = parse(f)
        p = f"{s}_sd"
        dims = re.search(r"X has (\d+)/(\d+)/(\d+) cells, X' has (\d+)/(\d+)/(\d+)", f.read_text())
        if dims is None:
            raise ValueError(f"{f}: cell counts not found")
        n0, n1, n2, m0, m1, m2 = map(int, dims.groups())

        def g(k: str, r: int, c: int) -> sp.Matrix:
            return mat(D[f"{p}_{k}"], r, c)
        d0, d1 = g("d0", n1, n0), g("d1", n2, n1)
        e0, e1 = g("e0", m1, m0), g("e1", m2, m1)
        φ0 = g("φ0t", n0, m0).T; φ1 = g("φ1", m1, n1); φ2 = g("φ2", m2, n2)
        ψ0 = g("ψ0t", m0, n0).T; ψ1 = g("ψ1", n1, m1); ψ2 = g("ψ2", n2, m2)
        K0 = g("K0t", m1, m0).T; K1 = g("K1", m1, m2)
        ok(f"{s}: transposes", g("d0t", n0, n1) == d0.T and g("e1t", m1, m2) == e1.T
           and g("φ1t", n1, m1) == φ1.T and g("ψ1t", m1, n1) == ψ1.T)
        ok(f"{s}: e0 φ0 = φ1 d0", e0 * φ0 == φ1 * d0)
        ok(f"{s}: e1 φ1 = φ2 d1", e1 * φ1 == φ2 * d1)
        ok(f"{s}: ψ1 e0 = d0 ψ0", ψ1 * e0 == d0 * ψ0)
        ok(f"{s}: d1 ψ1 = ψ2 e1", d1 * ψ1 == ψ2 * e1)
        ok(f"{s}: ψ1 φ1 = 1", ψ1 * φ1 == sp.eye(n1))
        ok(f"{s}: φ1 ψ1 = 1 + e0 K0 + K1 e1", φ1 * ψ1 == sp.eye(m1) + e0 * K0 + K1 * e1)
        ok(f"{s}: χ(X) = {chi}", n0 - n1 + n2 == chi)
        ok(f"{s}: χ(X') = {chi}", m0 - m1 + m2 == chi)
        bX = (n1 - rank(d1)) - rank(d0)
        bY = (m1 - rank(e1)) - rank(e0)
        ok(f"{s}: dim H1(X) = {b1}", bX == b1)
        ok(f"{s}: dim H1(X') = {b1}", bY == b1)
        Z = d1.nullspace() if n2 else [sp.eye(n1)[:, i] for i in range(n1)]
        img = sp.Matrix.hstack(e0, *[φ1 * z for z in Z]) if Z else e0
        ok(f"{s}: φ* is an isomorphism (rank [e0 | φ1 Z] - rank e0 = {b1})", rank(img) - rank(e0) == b1)
        if m2:
            for _ in range(20):
                i, j = rng.randrange(m1), rng.randrange(m2)
                K = K1.copy(); K[i, j] += 1
                ok(f"{s}: corrupt K1[{i},{j}] rejected", φ1 * ψ1 != sp.eye(m1) + e0 * K0 + K * e1)
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
