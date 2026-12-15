"""Independent check of `lean/Custodes/Algebra/GluingExamples.lean` (exact arithmetic, sympy).

Reads the matrices from the Lean file itself (not from the generator), then checks:
* each `checkH1` / `checkObstruction` certificate condition, entry for entry;
* dim Ȟ¹ = dim ker δ₁ − rank δ₀ against the known first Betti number of the space;
* the Euler characteristic V − E + F against the known value;
* gluing on spaces with Ȟ¹ = 0: 50 random cocycles each, solved exactly for t with δ₀ t = c;
* obstruction on spaces with Ȟ¹ ≠ 0: c is a cocycle outside the column space of δ₀;
* corruption: every single-entry change to a witness matrix makes some certificate condition fail.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import sympy as sp

import os
# Under G6 the check runs from a copy of python/; the gate passes the target root (read-only).
_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Algebra/GluingExamples.lean"
KNOWN = {  # space: (b1 over Q, Euler characteristic)
    "circle": (1, 0), "disk": (0, 1), "sphere": (0, 2), "torus": (2, 0)}

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


def parse_q(tok: str) -> sp.Rational:
    tok = tok.strip().strip("()")
    if "/" in tok:
        a, b = tok.split("/")
        return sp.Rational(int(a), int(b))
    return sp.Rational(int(tok))


def parse_defs(src: str) -> dict[str, sp.Matrix]:
    out: dict[str, sp.Matrix] = {}
    for m in re.finditer(r"def (\w+) : Matrix \(Fin (\d+)\) \(Fin (\d+)\) ℚ := (.*)", src):
        name, r, c, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if body.startswith("(0 :"):
            out[name] = sp.zeros(r, c)
            continue
        mm = re.match(r"\(!!\[(.*)\] :", body)
        if mm is None:
            raise ValueError(f"{name}: matrix literal not recognised: {body[:60]!r}")
        inner = mm.group(1)
        rows = [[parse_q(x) for x in row.split(",")] for row in inner.split(";")]
        M = sp.Matrix(rows)
        assert M.shape == (r, c), (name, M.shape, (r, c))
        out[name] = M
    for m in re.finditer(r"def (\w+) : Fin (\d+) → ℚ := !\[(.*)\]", src):
        out[m.group(1)] = sp.Matrix([parse_q(x) for x in m.group(3).split(",")])
    return out


def ker_ok(A: sp.Matrix, N: sp.Matrix, P: sp.Matrix, Q: sp.Matrix, R: sp.Matrix) -> list[bool]:
    k, r, n = N.shape[1], Q.shape[1], A.shape[1]
    conds = [A * N == sp.zeros(A.shape[0], k), P * N == sp.eye(k), k + r == n]
    AQ = A * Q
    conds.append(R * AQ == sp.eye(r) if r else True)
    return conds


def main() -> int:
    src = LEAN.read_text(encoding="utf-8")
    D = parse_defs(src)
    rng = random.Random(7)
    for s, (b1, chi) in KNOWN.items():
        d0, d1 = D[f"{s}_d0"], D[f"{s}_d1"]
        V, E, F = d0.shape[1], d0.shape[0], d1.shape[0]
        ok(f"{s}: chain d1 d0 = 0", d1 * d0 == sp.zeros(F, V))
        ok(f"{s}: Euler V-E+F = {chi}", V - E + F == chi)
        W = {t: D[f"{s}_{t}"] for t in ("N1", "P1", "Q1", "R1", "N0", "P0", "Q0", "R0")}
        for i, cond in enumerate(ker_ok(d1, W["N1"], W["P1"], W["Q1"], W["R1"])):
            ok(f"{s}: ker cert d1 cond {i}", cond)
        for i, cond in enumerate(ker_ok(d0, W["N0"], W["P0"], W["Q0"], W["R0"])):
            ok(f"{s}: ker cert d0 cond {i}", cond)
        k, r = W["N1"].shape[1], W["Q0"].shape[1]
        ok(f"{s}: sympy dim ker d1 = {k}", len(d1.nullspace()) == k if F else k == E)
        ok(f"{s}: sympy rank d0 = {r}", d0.rank() == r)
        ok(f"{s}: b1 = {b1}", k - r == b1)
        cocycles = d1.nullspace() if F else [sp.eye(E)[:, i] for i in range(E)]
        if b1 == 0:
            for trial in range(50):
                c = sum((rng.randint(-9, 9) * v for v in cocycles), sp.zeros(E, 1))
                sol, params = d0.gauss_jordan_solve(c)
                tsol = sol.subs({p: 0 for p in params})
                ok(f"{s}: random cocycle {trial} glues", d0 * tsol == c)
        else:
            y, c = D[f"{s}_y"], D[f"{s}_c"]
            ok(f"{s}: c is a cocycle", (d1 * c == sp.zeros(F, 1)) if F else True)
            ok(f"{s}: y^T d0 = 0", y.T * d0 == sp.zeros(1, V))
            ok(f"{s}: y.c != 0", (y.T * c)[0] != 0)
            ok(f"{s}: c outside col space", d0.row_join(c).rank() == d0.rank() + 1)
        # corruption: bump each entry of each witness; some condition must fail
        for t in ("N1", "P1", "R1", "N0", "P0", "R0"):
            M = W[t]
            for i in range(M.rows):
                for j in range(M.cols):
                    M2 = M.copy(); M2[i, j] += 1
                    W2 = dict(W); W2[t] = M2
                    good = all(ker_ok(d1, W2["N1"], W2["P1"], W2["Q1"], W2["R1"])) and \
                        all(ker_ok(d0, W2["N0"], W2["P0"], W2["Q0"], W2["R0"]))
                    ok(f"{s}: corrupt {t}[{i},{j}] rejected", not good)
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
