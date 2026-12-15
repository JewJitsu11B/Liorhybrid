"""Goodness and resolution checks on the custodes complexes (exact, combinatorial). PASS/FAIL counts.

Backs lean/Custodes/Topology/OpenStar.lean on the concrete complexes: each complex is a genuine
simplicial complex, so its vertex open stars form a good cover with nerve K (the Lean proposition);
the barycentric subdivision is simplicial, and b_σ ↦ min σ is a simplicial refinement map.
Planted non-simplicial / non-closed cases must be rejected. Exit 0 iff FAIL=0."""
import itertools, re, sys
from collections.abc import Sequence
from pathlib import Path
import os
_HERE = Path(__file__).resolve().parent
# Under G6 the check runs from a copy of python/; the gate passes the target root (read-only).
_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ else _HERE.parent
sys.path.insert(0, str(_HERE))
from gen_gluing import SPACES, complex_

Simp = Sequence[int]                    # a simplex as its vertex list (tuple or list)
Case = tuple[int, Sequence[Simp], Sequence[Simp]]   # vertices, edges, triangles

npass = nfail = 0
def ck(name: str, ok: bool) -> None:
    global npass, nfail
    if ok: npass += 1
    else: nfail += 1; print("FAIL", name)

def simplicial(tris: Sequence[Simp], edges: Sequence[Simp], nv: int) -> bool:
    """Every triangle has 3 distinct vertices, no two triangles share a vertex set, all faces present."""
    ts = [tuple(sorted(t)) for t in tris]
    es = {tuple(sorted(e)) for e in edges}
    return (all(len(set(t)) == 3 for t in tris) and len(set(ts)) == len(ts)
            and all(len(set(e)) == 2 for e in edges)
            and all(tuple(sorted(f)) in es for t in ts for f in itertools.combinations(t, 2))
            and {v for e in es for v in e} <= set(range(nv)))

def link_cycles(v: int, tris: Sequence[Simp]) -> list[tuple[int, int, bool]]:
    """Link of v: graph on the opposite edges; return list of component (#verts, #edges)."""
    L = [tuple(x for x in t if x != v) for t in tris if v in t]
    adj: dict[int, set[int]] = {}
    for a, b in L:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    seen: set[int] = set()
    comps: list[tuple[int, int, bool]] = []
    for s in adj:
        if s in seen: continue
        st: list[int] = [s]
        cv: set[int] = set()
        while st:
            x = st.pop()
            if x in cv: continue
            cv.add(x); st += adj[x]
        seen |= cv
        comps.append((len(cv), sum(len(adj[x]) for x in cv) // 2, all(len(adj[x]) == 2 for x in cv)))
    return comps

def closed_surface(nv: int, tris: Sequence[Simp]) -> bool:
    """Each vertex link is one cycle (=> each edge in exactly 2 triangles; |K| a closed surface)."""
    def one_cycle(c: list[tuple[int, int, bool]]) -> bool: return len(c) == 1 and c[0][2] and c[0][0] >= 3
    return all(one_cycle(link_cycles(v, tris)) for v in range(nv))

def orientable(tris: Sequence[Simp]) -> bool:
    ts = [tuple(sorted(t)) for t in tris]
    ori = {ts[0]: ts[0]}; todo = [ts[0]]
    def dedges(o: Simp) -> set[tuple[int, int]]: return {(o[0], o[1]), (o[1], o[2]), (o[2], o[0])}
    while todo:
        t = todo.pop(); de = dedges(ori[t])
        for u in ts:
            if u in ori or len(set(t) & set(u)) != 2: continue
            a, b = sorted(set(t) & set(u)); c = (set(u) - {a, b}).pop()
            # neighbour must traverse the shared edge in the opposite direction
            o = (b, a, c) if (a, b) in de else (a, b, c)
            ori[u] = o; todo.append(u)
    return all(not (dedges(ori[t]) & dedges(ori[u])) for t, u in itertools.combinations(ts, 2))

def connected(nv: int, edges: Sequence[Simp]) -> bool:
    adj: dict[int, set[int]] = {v: set() for v in range(nv)}
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    st: list[int] = [0]
    seen: set[int] = set()
    while st:
        x = st.pop()
        if x not in seen: seen.add(x); st += adj[x]
    return len(seen) == nv

def open_star_good_nerve(nv: int, tris: Sequence[Simp], edges: Sequence[Simp]) -> bool:
    """Combinatorial content of goodness for open stars: a vertex set has nonempty common open star
    iff it spans a simplex. Open stars are realised as sets of (open) simplices; check equality."""
    simp = [frozenset([v]) for v in range(nv)] + [frozenset(e) for e in edges] + [frozenset(t) for t in tris]
    star = {v: {s for s in simp if v in s} for v in range(nv)}
    ok = True
    for k in (2, 3, 4):
        for vs in itertools.combinations(range(nv), k):
            stars = [star[v] for v in vs]
            inter = stars[0].intersection(*stars[1:])
            ok &= (bool(inter) == (frozenset(vs) in simp))
            if inter: ok &= inter == {s for s in simp if frozenset(vs) <= s}   # = st(sigma)
    return ok


def main() -> None:
    # the 3x3 torus of the nonabelian section, read from Lean
    src = (_ROOT / "lean/Custodes/Algebra/NonAbelianExamples.lean").read_text()
    m = re.search(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩", src)
    if m is None:
        raise ValueError("def torus : Nerve 9 not found in NonAbelianExamples.lean")
    t9 = [tuple(map(int, x)) for x in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(2))]
    e9 = [tuple(map(int, x)) for x in re.findall(r"\((\d+), (\d+)\)", m.group(1))]

    cases: dict[str, Case] = {k: (nv, *complex_(nv, tr, ex)[:2]) for k, (nv, tr, ex, _) in SPACES.items()}
    cases = {k: (nv, es, ts) for k, (nv, es, ts) in cases.items()}
    cases["torus3x3"] = (9, e9, t9)
    expect = {"sphere": (2, True), "torus": (0, True), "torus3x3": (0, True)}
    for k, (nv, es, ts) in cases.items():
        ck(f"{k}: simplicial complex", simplicial(ts, es, nv))
        ck(f"{k}: connected", connected(nv, es))
        ck(f"{k}: open-star cover good, nerve = K", open_star_good_nerve(nv, ts, es))
        if k in expect:
            chi = nv - len(es) + len(ts)
            ck(f"{k}: closed surface (vertex links are cycles)", closed_surface(nv, ts))
            ck(f"{k}: chi={expect[k][0]}, orientable", chi == expect[k][0] and orientable(ts) == expect[k][1])
        if k == "disk":
            ck("disk: one triangle, boundary 3-cycle", len(ts) == 1 and len(es) == 3)
        if k == "circle":
            ck("circle: 3-cycle graph", len(es) == 3 and all(sum(v in e for e in es) == 2 for v in range(3)))

    # resolution: barycentric subdivision and the refinement map b_sigma -> min sigma
    for k in ("circle", "disk", "sphere", "torus"):
        nv, es, ts = cases[k]
        S = [(v,) for v in range(nv)] + [tuple(e) for e in es] + [tuple(t) for t in ts]
        flags = [c for r in (1, 2, 3) for c in itertools.combinations(S, r)
                 if all(set(c[i]) < set(c[i + 1]) for i in range(len(c) - 1))]
        sd_t = [c for c in flags if len(c) == 3]; sd_e = [c for c in flags if len(c) == 2]
        idx = {s: i for i, s in enumerate(S)}
        T2 = [tuple(idx[s] for s in c) for c in sd_t]; E2 = [tuple(idx[s] for s in c) for c in sd_e]
        ck(f"{k}: sd K simplicial", simplicial(T2, E2, len(S)))
        ck(f"{k}: sd K open-star cover good", open_star_good_nerve(len(S), T2, E2))
        def lam(c: Sequence[Simp]) -> frozenset[int]: return frozenset(min(s) for s in c)
        K = {frozenset(s) for s in S}
        ck(f"{k}: b_sigma -> min sigma is simplicial sd K -> K (refinement map)", all(lam(c) in K for c in flags))
        ck(f"{k}: st(b_sigma) in st(min sigma) (carriers contain sigma)", all(min(c[0]) in c[-1] for c in flags))
        if k == "torus": ck("torus: sd is 42/126/84", (len(S), len(sd_e), len(sd_t)) == (42, 126, 84))
        if k == "sphere": ck("sphere: sd is 26/72/48", (len(S), len(sd_e), len(sd_t)) == (26, 72, 48))

    # planted: complexes that are not simplicial, or not good
    ck("planted: 2-triangle Delta-sphere (same vertex set twice) is not simplicial",
       not simplicial([(0, 1, 2), (0, 1, 2)], [(0, 1), (1, 2), (0, 2)], 3))
    ck("planted: 1-vertex Delta-torus (repeated vertex) is not simplicial", not simplicial([(0, 0, 0)], [(0, 0)], 1))
    ck("planted: hollow 4-cycle with a missing edge face list fails", not simplicial([(0, 1, 2)], [(0, 1), (1, 2)], 3))
    ck("planted: 3x3 torus minus one triangle is not a closed surface", not closed_surface(9, t9[1:]))
    rp2 = [(0,1,2),(0,2,3),(0,3,4),(0,4,5),(0,1,5),(1,2,4),(2,3,5),(1,3,4),(2,4,5),(1,3,5)]
    rp2e = sorted({tuple(sorted(f)) for t in rp2 for f in itertools.combinations(t, 2)})
    ck("planted: 6-vertex RP^2 is a closed simplicial surface, chi=1", simplicial(rp2, rp2e, 6) and closed_surface(6, rp2) and 6 - len(rp2e) + len(rp2) == 1)
    ck("planted: 6-vertex RP^2 is NOT orientable (orientability test can fail)", not orientable(rp2))
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
