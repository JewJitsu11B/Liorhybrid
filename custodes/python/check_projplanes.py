"""Independent check of the ℂP² and ℍP² cohomology-ring certificates.

ℂP²: parses the list literals in lean/Custodes/Topology/CP2{,/*}.lean and re-checks every claim the kernel
checks there, with its own code: face lists, coboundaries, the splitting identities
R·A = 1 + B·L (+ r zᵀ), cocycle/cycle conditions, the pairings and the cup square.

ℍP²: reads python/data/hp2_cert.json (Brehm–Kühnel 15-vertex triangulation) and checks the facets and
the ring certificate: x4 a cocycle, z4 and F cycles, ⟨x4, z4⟩ = 1, F the fundamental cycle (±1 on
every facet), and ⟨x4 ⌣ x4, F⟩ = ±1.

For both, integral homology is computed by a method the producer does not use: each boundary matrix
is eliminated over ℤ with ±1 pivots only. If every matrix reduces completely, every elementary
divisor is 1, so the homology is free and the Betti numbers follow from the ranks. Pseudomanifold
and connectivity conditions are checked as well. Prints PASS/FAIL counts.
"""
import itertools
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("CUSTODES_TARGET_ROOT", Path(__file__).resolve().parent.parent))
npass = nfail = 0

Simplex = tuple[int, ...]           # sorted vertex tuple
SparseRow = dict[int, int]          # {column: entry}
IntMat = list[list[int]]


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


# ---------- simplicial machinery (own implementation) ----------
def all_faces(facets: Sequence[Simplex], k: int) -> list[Simplex]:
    return sorted({c for f in facets for c in itertools.combinations(sorted(f), k + 1)})


def boundary_sparse(hi: list[Simplex], lo_index: dict[Simplex, int]) -> list[SparseRow]:
    """∂: rows = hi simplices, entries {lo index: sign}."""
    rows: list[SparseRow] = []
    for t in hi:
        rows.append({lo_index[t[:i] + t[i + 1:]]: (-1) ** i for i in range(len(t))})
    return rows


def unit_eliminate(rows: list[SparseRow], ncols: int) -> tuple[int, bool]:
    """Eliminate a sparse integer matrix (list of dict rows) with ±1 pivots.
    Returns (rank, complete) where complete means the matrix was reduced to zero."""
    rows = [dict(r) for r in rows if r]
    cols: dict[int, set[int]] = {}
    for i, r in enumerate(rows):
        for c in r:
            cols.setdefault(c, set()).add(i)
    alive = set(range(len(rows)))
    rank = 0
    while True:
        best: tuple[int, int] | None = None
        for i in sorted(alive, key=lambda i: len(rows[i])):
            for c, v in rows[i].items():
                if abs(v) == 1:
                    best = (i, c)
                    break
            if best:
                break
        if best is None:
            break
        i, c = best
        v = rows[i][c]
        piv = rows[i]
        for j in list(cols.get(c, ())):
            if j == i:
                continue
            m = rows[j][c] * v
            rj = rows[j]
            for cc, vv in piv.items():
                nv = rj.get(cc, 0) - m * vv
                if nv:
                    if cc not in rj:
                        cols.setdefault(cc, set()).add(j)
                    rj[cc] = nv
                else:
                    if cc in rj:
                        del rj[cc]
                        cols[cc].discard(j)
            if not rj:
                alive.discard(j)
        for cc in piv:
            cols[cc].discard(i)
        alive.discard(i)
        rank += 1
    complete = all(not rows[i] for i in alive)
    return rank, complete


def integral_homology(facets: Sequence[Simplex], dim: int) \
        -> tuple[list[list[Simplex]], list[dict[Simplex, int]], list[int], bool]:
    S = [all_faces(facets, k) for k in range(dim + 1)]
    idx = [{s: i for i, s in enumerate(Sk)} for Sk in S]
    ranks = [0] * (dim + 2)
    free = True
    for k in range(1, dim + 1):
        r, c = unit_eliminate(boundary_sparse(S[k], idx[k - 1]), len(S[k - 1]))
        ranks[k] = r
        free &= c
    betti = [len(S[k]) - ranks[k] - ranks[k + 1] for k in range(dim + 1)]
    return S, idx, betti, free


def link(facets: Sequence[Simplex], v: int) -> list[Simplex]:
    return [tuple(u for u in f if u != v) for f in facets if v in f]


def is_pseudomanifold(facets: Sequence[Simplex], dim: int) -> bool:
    cnt: dict[Simplex, int] = {}
    for f in facets:
        for r in itertools.combinations(sorted(f), dim):
            cnt[r] = cnt.get(r, 0) + 1
    return all(c == 2 for c in cnt.values())


def connected(facets: Sequence[Simplex]) -> bool:
    verts = sorted({v for f in facets for v in f})
    parent = {v: v for v in verts}

    def find(v: int) -> int:
        while parent[v] != v:
            v = parent[v]
        return v
    for f in facets:
        for u in f[1:]:
            parent[find(u)] = find(f[0])
    return len({find(v) for v in verts}) == 1


def cup_pair(x: dict[Simplex, int], idxk: dict[Simplex, int] | None, F: list[int], top: list[Simplex],
             k: int) -> int:
    """⟨x ⌣ x, F⟩, Alexander–Whitney front k-face times back k-face, F on vertex-ordered top simplices."""
    return sum(c * x.get(top[i][:k + 1], 0) * x.get(top[i][k:], 0) for i, c in enumerate(F) if c)


# ---------- ℂP² from the Lean file ----------
def parse_lean(paths: list[Path]) -> tuple[dict[str, list[int]], dict[str, IntMat], dict[str, list[Simplex]]]:
    text = "\n".join(p.read_text() for p in paths)

    def lit(s: str) -> list[int]:
        return [int(m.group(2)) if m.group(1) == "ofNat" else -int(m.group(2)) - 1
                for m in re.finditer(r"\(\.(ofNat|negSucc) (\d+)\)", s)]
    zrows: dict[str, list[int]] = {}
    zmats: dict[str, IntMat] = {}
    nats: dict[str, list[Simplex]] = {}
    for m in re.finditer(r"^def (\w+) : List ℤ := (\[.*\])$", text, re.M):
        zrows[m.group(1)] = lit(m.group(2))
    for m in re.finditer(r"^def (\w+) : List \(List ℤ\) := \[(.*)\]$", text, re.M):
        names = [s.strip() for s in m.group(2).split(",") if s.strip()]
        zmats[m.group(1)] = [zrows[n] for n in names]
    for m in re.finditer(r"^def (\w+) : List \(List ℕ\) := (\[.*\])$", text, re.M):
        nats[m.group(1)] = [tuple(t) for t in json.loads(m.group(2))]
    return zrows, zmats, nats


def mat(rows: IntMat, nrows: int, ncols: int) -> IntMat:
    M = [list(r) for r in rows]
    assert len(M) == nrows and all(len(r) == ncols for r in M), (len(M), nrows, ncols)
    return M


def mm(A: IntMat, B: IntMat, n: int, k: int, m: int) -> IntMat:
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            a = Ai[t]
            if a:
                Bt = B[t]
                for j in range(m):
                    if Bt[j]:
                        oi[j] += a * Bt[j]
    return out


def T(M: IntMat, nrows: int, ncols: int) -> IntMat:
    return [[M[i][j] for i in range(nrows)] for j in range(ncols)]


def check_cp2() -> None:
    base = ROOT / "lean/Custodes/Topology"
    zrows, zmats, nats = parse_lean([base / "CP2.lean"] + sorted((base / "CP2").glob("*.lean")))
    facets = nats["facets"]
    ok(len(facets) == 36, "CP2: 36 facets")
    S = [all_faces(facets, k) for k in range(5)]
    n = [len(s) for s in S]
    ok(n == [9, 36, 84, 90, 36], f"CP2 f-vector {n}")
    for k in range(5):
        ok(nats[f"S{k}"] == S[k], f"CP2 S{k} equals the face list")
    ok(is_pseudomanifold(facets, 4) and connected(facets), "CP2 connected pseudomanifold")
    # vertex links are integral homology 3-spheres (so the complex is a homology 4-manifold)
    for v in range(9):
        _, _, b, free = integral_homology(link(facets, v), 3)
        ok(b == [1, 0, 0, 1] and free, f"CP2 link({v}) is a homology 3-sphere: {b}")
    # coboundaries δ_k : C^k → C^{k+1}, rows (k+1)-simplices
    d: list[IntMat] = []
    for k in range(4):
        idx = {s: i for i, s in enumerate(S[k])}
        D = [[0] * n[k] for _ in range(n[k + 1])]
        for r, t in enumerate(S[k + 1]):
            for i in range(len(t)):
                D[r][idx[t[:i] + t[i + 1:]]] = (-1) ** i
        d.append(D)
        ok(zmats[f"d{k}"] == D, f"CP2 d{k} is the coboundary")
        ok(zmats[f"d{k}t"] == T(D, n[k + 1], n[k]), f"CP2 d{k}t is its transpose")
    for k in range(3):
        ok(all(v == 0 for row in mm(d[k + 1], d[k], n[k + 2], n[k + 1], n[k]) for v in row), f"CP2 δδ=0 at {k}")
    # splitting identities
    for k in range(5):
        m = n[k + 1] if k < 4 else 0
        p = n[k - 1] if k > 0 else 0
        A: IntMat = d[k] if k < 4 else []
        B: IntMat = d[k - 1] if k > 0 else [[] for _ in range(n[k])]
        R = mat(zmats[f"R{k}"], n[k], m)
        L = T(mat(zmats[f"L{k}t"], n[k], p), n[k], p)  # p × n
        RA = mm(R, A, n[k], m, n[k]) if m else [[0] * n[k] for _ in range(n[k])]
        BL = mm(B, L, n[k], p, n[k]) if p else [[0] * n[k] for _ in range(n[k])]
        if k in (0, 2, 4):
            rk, z, x = zrows[f"r{k}"], zrows[f"z{k}"], zrows[f"x{k}"]
            lhs_ok = all(RA[i][j] == (i == j) + BL[i][j] + rk[i] * z[j] for i in range(n[k]) for j in range(n[k]))
            ok(lhs_ok, f"CP2 H{k}: R·A = 1 + B·L + r zᵀ")
            ok(all(sum(z[i] * B[i][j] for i in range(n[k])) == 0 for j in range(p)), f"CP2 z{k} is a cycle")
            ok(all(sum(A[i][j] * x[j] for j in range(n[k])) == 0 for i in range(m)), f"CP2 x{k} is a cocycle")
            ok(sum(a * b for a, b in zip(z, x)) == 1, f"CP2 ⟨x{k}, z{k}⟩ = 1")
        else:
            ok(all(RA[i][j] == (i == j) + BL[i][j] for i in range(n[k]) for j in range(n[k])),
               f"CP2 H{k}: R·A = 1 + B·L")
    # ring
    x2 = {s: v for s, v in zip(S[2], zrows["x2"])}
    z4 = zrows["z4"]
    ok(all(abs(c) == 1 for c in z4), "CP2 z4 is ±1 on every facet (fundamental cycle)")
    cup = cup_pair(x2, None, z4, S[4], 2)
    ok(abs(cup) == 1, f"CP2 ⟨x2 ⌣ x2, z4⟩ = {cup}")
    ok(cup == -1, "CP2 cup value matches the Lean statement cp2_cup (-1)")
    _, _, b, free = integral_homology(facets, 4)
    ok(b == [1, 0, 1, 0, 1] and free, f"CP2 integral homology free with Betti {b}")


def check_hp2() -> None:
    data: dict[str, Any] = json.loads((ROOT / "python/data/hp2_cert.json").read_text())  # JSON: untyped
    facets: list[Simplex] = [tuple(sorted(f)) for f in data["facets"]]
    ok(len(facets) == 490 and len(set(facets)) == 490, "HP2: 490 distinct facets")
    S, _, betti, free = integral_homology(facets, 8)
    fv = [len(s) for s in S]
    ok(fv == [15, 105, 455, 1365, 3003, 4515, 4230, 2205, 490] == data["f_vector"], f"HP2 f-vector {fv}")
    ok(sum((-1) ** k * v for k, v in enumerate(fv)) == 3, "HP2 Euler characteristic 3")
    ok(is_pseudomanifold(facets, 8) and connected(facets), "HP2 connected pseudomanifold")
    ok(betti == [1, 0, 0, 0, 1, 0, 0, 0, 1] and free, f"HP2 integral homology free with Betti {betti}")
    x4: dict[Simplex, int] = {tuple(s): v for s, v in data["x4"]}
    z4: dict[Simplex, int] = {tuple(s): v for s, v in data["z4"]}
    F: dict[Simplex, int] = {tuple(s): v for s, v in data["F"]}
    # x4 cocycle: (δx)(t) = Σ_i (-1)^i x(t \ t_i) = 0 on every 5-simplex
    ok(all(sum((-1) ** i * x4.get(t[:i] + t[i + 1:], 0) for i in range(6)) == 0 for t in S[5]), "HP2 δx4 = 0")
    # z4 and F cycles
    def boundary_zero(c: dict[Simplex, int], k: int) -> bool:
        acc: dict[Simplex, int] = {}
        for t, v in c.items():
            for i in range(k + 1):
                f = t[:i] + t[i + 1:]
                acc[f] = acc.get(f, 0) + (-1) ** i * v
        return all(v == 0 for v in acc.values())
    ok(boundary_zero(z4, 4), "HP2 ∂z4 = 0")
    ok(len(z4) == 6 and len({v for t in z4 for v in t}) == 6, "HP2 z4 is the boundary of a 5-simplex (S⁴ on 6 vertices)")
    ok(boundary_zero(F, 8), "HP2 ∂F = 0")
    ok(set(F) == set(facets) and all(abs(v) == 1 for v in F.values()), "HP2 F is ±1 on every facet (fundamental cycle)")
    ok(sum(v * x4.get(t, 0) for t, v in z4.items()) == 1, "HP2 ⟨x4, z4⟩ = 1")
    cup = sum(v * x4.get(t[:5], 0) * x4.get(t[4:], 0) for t, v in F.items())
    ok(abs(cup) == 1, f"HP2 ⟨x4 ⌣ x4, F⟩ = {cup}")
    ok(cup == data["cup"], "HP2 cup value matches the certificate")
    for v in range(15):
        _, _, b, fr = integral_homology(link(facets, v), 7)
        ok(b == [1, 0, 0, 0, 0, 0, 0, 1] and fr, f"HP2 link({v}) is a homology 7-sphere: {b}")


def main() -> None:
    check_cp2()
    check_hp2()
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
