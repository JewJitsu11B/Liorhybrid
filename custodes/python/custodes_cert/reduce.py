"""Integer reduction of a based (co)chain complex by unit pivots, tracking representatives.

Untrusted producer. Each step removes a pair (a, b) with d(a)_b = ±1 (algebraic Morse /
Gaussian elimination over ℤ), which is a chain homotopy equivalence; rep[c] records the image of a
surviving cell in the original basis. If no unit entries remain and the residual differential is
zero, the (co)homology is free on the surviving cells. Nothing here is trusted: the certificates it
helps produce are re-checked by the Lean kernel and by independent scripts."""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

Simplex = tuple[int, ...]
Cell = tuple[int, Simplex]              # (dimension, simplex)
Diff = dict[Cell, dict[Cell, int]]      # differential: cell -> {cell: coefficient}


def faces(facets: Sequence[Sequence[int]]) -> list[list[Simplex]]:
    """All faces, by dimension, as sorted tuples."""
    d = len(facets[0]) - 1
    S: list[set[Simplex]] = [set() for _ in range(d + 1)]
    for facet in facets:
        f = tuple(sorted(facet))
        for k in range(1, d + 2):
            for c in itertools.combinations(f, k):
                S[k - 1].add(c)
    return [sorted(s) for s in S]

def coboundary(fs: Sequence[Sequence[Simplex]]) -> Diff:
    """cob[(k, σ)] = {(k+1, τ): sign}: δσ* = Σ_τ [σ:τ] τ*, with [σ:τ] = (-1)^i, σ = τ minus τ[i]."""
    out: Diff = {}
    for k, S in enumerate(fs):
        for s in S:
            out[(k, s)] = {}
    for k in range(1, len(fs)):
        for t in fs[k]:
            for i in range(len(t)):
                s = t[:i] + t[i+1:]
                out[(k-1, s)][(k, t)] = (-1) ** i
    return out

def transpose(out: Mapping[Cell, Mapping[Cell, int]]) -> Diff:
    inn: Diff = {c: {} for c in out}
    for c, row in out.items():
        for d, v in row.items():
            inn[d][c] = v
    return inn

def reduce_complex(diff: Mapping[Cell, Mapping[Cell, int]]) -> tuple[set[Cell], Diff, Diff]:
    """out[c] = {d: coef} is the differential (any direction). Returns surviving cells, their
    remaining differential, and rep[c] = representative in the original basis (sparse dict)."""
    out: Diff = {c: dict(r) for c, r in diff.items()}
    inn = transpose(out)
    rep: Diff = {c: {c: 1} for c in out}
    alive = set(out)
    changed = True
    while changed:
        changed = False
        for a in sorted(alive, key=lambda c: (len(out[c]), c)):
            if a not in alive:
                continue
            cands = [b for b, v in out[a].items() if v in (1, -1)]
            if not cands:
                continue
            b = min(cands, key=lambda bb: len(inn[bb]))
            eps = out[a][b]
            arow = {d: v for d, v in out[a].items() if d != b}
            for c, cb in list(inn[b].items()):
                if c == a:
                    continue
                f = eps * cb
                for d, v in arow.items():
                    nv = out[c].get(d, 0) - f * v
                    if nv:
                        out[c][d] = nv; inn[d][c] = nv
                    else:
                        out[c].pop(d, None); inn[d].pop(c, None)
                ra = rep[a]
                rc = rep[c]
                for e, v in ra.items():
                    nv = rc.get(e, 0) - f * v
                    if nv: rc[e] = nv
                    else: rc.pop(e, None)
            # remove a and b
            for x in (a, b):
                for d in list(out[x]):
                    inn[d].pop(x, None)
                for y in list(inn[x]):
                    out[y].pop(x, None)
                out[x] = {}; inn[x] = {}
                alive.discard(x)
            changed = True
    return alive, {c: out[c] for c in alive}, rep

def cup_on(x: Mapping[Simplex, int], F: Mapping[Simplex, int], k: int) -> int:
    """⟨x ∪ x, F⟩ for a k-cochain x (dict on k-simplices) and a 2k-chain F (dict on 2k-simplices)."""
    return sum(cf * x.get(f[:k+1], 0) * x.get(f[k:], 0) for f, cf in F.items())

