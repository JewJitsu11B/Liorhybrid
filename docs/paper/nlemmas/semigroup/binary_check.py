"""Brute-force recomputation of the binary trilemma monoids (independent of Lean).
State s = (S,D,H,g). Action is left-to-right: word a1 a2 ... applies a1 first.
Run: python3 -I binary_check.py
"""
import itertools, os, sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Literal, TypedDict, overload

State = tuple[int, ...]                # (S, D, H, g), each 0 or 1
Regime = tuple[bool, bool]             # (one-state budget, guard enforced)
Map = tuple[int | None, ...]           # map on state indices; None = undefined (partial)


class Info(TypedDict):
    size: int
    idempotents: int
    units: int
    Jclasses: int
    minimal_count: int
    minimal_size: int
    minimal_ranks: list[int]
    minimal_images: list[tuple[State, ...]]
    Jsizes: list[int]


ALL: list[State] = [tuple(b) for b in itertools.product((0, 1), repeat=4)]
GENS: list[str] = ["clr0", "clr1", "clr2", "set0", "set1", "set2", "P", "t01", "t12"]
REGIMES: list[Regime] = [(one, guard) for one in (True, False) for guard in (False, True)]
PASS: int = 0
FAIL: int = 0

def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond: PASS += 1
    else:
        FAIL += 1; print("FAIL:", msg)

def feasible(s: State, one: bool) -> bool:  # one-state budget
    return (not one) or (s[0] + s[1] + s[2] <= 2)

@overload
def step(regime: Regime, a: str, s: State, partial: Literal[False] = False) -> State: ...
@overload
def step(regime: Regime, a: str, s: State, partial: bool) -> State | None: ...
def step(regime: Regime, a: str, s: State, partial: bool = False) -> State | None:
    one, guard = regime
    x = list(s)
    if a.startswith("clr"):
        x[int(a[3])] = 0; return tuple(x)
    if a.startswith("set"):
        i = int(a[3]); x[i] = 1; y = tuple(x)
        ok = (not guard or s[3] == 0) and feasible(y, one)
        return y if ok else (None if partial else s)
    if a == "P":
        x[3] = 0; return tuple(x)
    if a == "t01": x[0], x[1] = x[1], x[0]; return tuple(x)
    if a == "t12": x[1], x[2] = x[2], x[1]; return tuple(x)
    raise ValueError(a)

def states(regime: Regime) -> list[State]:
    return [s for s in ALL if feasible(s, regime[0])]

def gen_maps(regime: Regime, partial: bool = False, gens: Sequence[str] = GENS) -> tuple[list[State], dict[str, Map]]:
    St = states(regime); idx = {s: k for k, s in enumerate(St)}
    out: dict[str, Map] = {}
    for a in gens:
        out[a] = tuple(None if (t := step(regime, a, s, partial)) is None else idx[t] for s in St)
    return St, out

def compose(f: Map, h: Map) -> Map:  # apply f then h
    return tuple(None if x is None else h[x] for x in f)

def monoid(regime: Regime, partial: bool = False, gens: Sequence[str] = GENS) -> tuple[list[State], dict[str, Map], set[Map]]:
    St, G = gen_maps(regime, partial, gens)
    e: Map = tuple(range(len(St)))
    M: set[Map] = {e}; frontier: list[Map] = [e]
    while frontier:
        nf: list[Map] = []
        for f in frontier:
            for a in gens:
                h = compose(f, G[a])
                if h not in M: M.add(h); nf.append(h)
        frontier = nf
    return St, G, M

def scc(nodes: list[Map], succ: Callable[[Map], list[Map]]) -> list[frozenset[Map]]:
    idx: dict[Map, int] = {}; low: dict[Map, int] = {}; on: set[Map] = set(); st: list[Map] = []
    comps: list[frozenset[Map]] = []; c: list[int] = [0]
    sys.setrecursionlimit(100000)
    def dfs(v: Map) -> None:
        idx[v] = low[v] = c[0]; c[0] += 1; st.append(v); on.add(v)
        for w in succ(v):
            if w not in idx: dfs(w); low[v] = min(low[v], low[w])
            elif w in on: low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp: list[Map] = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            comps.append(frozenset(comp))
    for v in nodes:
        if v not in idx: dfs(v)
    return comps

def analyse(regime: Regime, partial: bool = False, gens: Sequence[str] = GENS, verbose: bool = True) -> tuple[list[State], dict[str, Map], set[Map], Info]:
    St, G, M = monoid(regime, partial, gens)
    idem = [f for f in M if compose(f, f) == f]
    units = [f for f in M if None not in f and len(set(f)) == len(f)]
    def succ(f: Map) -> list[Map]:
        return [compose(f, G[a]) for a in gens] + [compose(G[a], f) for a in gens]
    J = scc(list(M), succ)
    jof = {f: k for k, comp in enumerate(J) for f in comp}
    # minimal ideal = J-class from which no other J-class is reachable
    minimal = [k for k, comp in enumerate(J)
               if all(jof[g] == k for f in comp for g in succ(f))]
    ranks: defaultdict[int, int] = defaultdict(int)
    for comp in J:
        ranks[len({x for x in next(iter(comp)) if x is not None})] += 1
    mi = J[minimal[0]]
    info = Info(size=len(M), idempotents=len(idem), units=len(units), Jclasses=len(J),
                minimal_count=len(minimal), minimal_size=len(mi),
                minimal_ranks=sorted({len({x for x in f if x is not None}) for f in mi}),
                minimal_images=sorted({tuple(sorted({St[x] for x in f if x is not None})) for f in mi}),
                Jsizes=sorted(len(c) for c in J))
    return St, G, M, info

def reach(regime: Regime, start: State) -> set[State]:
    seen = {start}; fr = [start]
    while fr:
        nf: list[State] = []
        for s in fr:
            for a in GENS:
                t = step(regime, a, s)
                if t not in seen: seen.add(t); nf.append(t)
        fr = nf
    return seen

def main() -> None:
    names = {(True, False): "one-state/guard-ignored", (True, True): "one-state/guard-enforced",
             (False, False): "two-state/guard-ignored", (False, True): "two-state/guard-enforced"}
    results: dict[Regime, dict[tuple[str, str], bool]] = {}
    for r in REGIMES:
        St, G, M, info = analyse(r)
        _, _, _, infop = analyse(r, partial=True)
        _, _, _, info_noperm = analyse(r, gens=GENS[:7])
        print(f"== {names[r]}  |states|={len(St)}")
        print("  total maps   :", {k: v for k, v in info.items() if k not in ('Jsizes', 'minimal_images')})
        print("  minimal ideal images:", info['minimal_images'])
        print("  J-class sizes:", info['Jsizes'])
        print("  partial maps :", {k: v for k, v in infop.items() if k not in ('Jsizes', 'minimal_images')})
        print("  no S3 gens   :", {k: v for k, v in info_noperm.items() if k not in ('Jsizes', 'minimal_images')})
        # units are exactly S3 (6 permutations), and without perm generators units are trivial
        check(info['units'] == 6, f"units S3 {r}")
        check(infop['units'] == 6, f"partial units {r}")
        check(info_noperm['units'] == 1, f"no-perm units trivial {r}")
        # Table 2 (|M_r|, idempotents, J-classes, |minimal ideal|, |M_r^partial|) and |Omega_s| (Definition 5.1)
        TABLE2 = {(True, False): (1106, 202, 10, 7, 381), (True, True): (17063, 1480, 59, 7, 391),
                  (False, False): (172, 54, 8, 8, 172), (False, True): (725, 91, 30, 8, 200)}
        check((info['size'], info['idempotents'], info['Jclasses'], info['minimal_size'], infop['size']) == TABLE2[r], f"Table 2 row {r}")
        check(info['minimal_count'] == 1 and info['minimal_ranks'] == [1], f"minimal ideal = one J-class of constants {r}")
        check(info['minimal_images'] == [(s_,) for s_ in St if s_[3] == 0], f"minimal ideal = constants onto the g = 0 states {r}")
        check(len(St) == (14 if r[0] else 16), f"|Omega_s| {r}")
        # reachability of (1,1,1,*)
        def tgt(s: State) -> bool:
            return s[:3] == (1, 1, 1)
        any_reach = any(any(tgt(t) for t in reach(r, s)) for s in St if not tgt(s))
        check(any_reach == (not r[0]), f"reachability {r}")
        if not r[0]:
            # from every state, (1,1,1) reachable
            check(all(any(tgt(t) for t in reach(r, s)) for s in St), f"global reach {r}")
        # commutation table
        tab: dict[tuple[str, str], bool] = {}
        for a in GENS:
            for b in GENS:
                tab[(a, b)] = all(step(r, b, step(r, a, s)) == step(r, a, step(r, b, s)) for s in St)
        results[r] = tab
        nc = sorted({tuple(sorted((a, b))) for (a, b), v in tab.items() if not v and a != b})
        print("  non-commuting unordered pairs:", nc)
        # partial-map commutation agrees?
        tabp: dict[tuple[str, str], bool] = {}
        for a in GENS:
            for b in GENS:
                def run(w: list[str], s: State | None) -> State | None:
                    for c in w:
                        if s is None: return None
                        s = step(r, c, s, partial=True)
                    return s
                tabp[(a, b)] = all(run([a, b], s) == run([b, a], s) for s in St)
        diff = sorted({tuple(sorted(k)) for k in tab if tab[k] != tabp[k]})
        print("  pairs whose commutation changes under partial-map encoding:", diff)
        # Proposition 5.6: (a) pre and set_i commute iff the guard is ignored; (b) one-state total maps:
        # set_i, set_j (i != j) do not commute, but as partial maps they do
        sets = ["set0", "set1", "set2"]
        check(all(tab[("P", s_)] == (not r[1]) for s_ in sets), f"Prop 5.6(a) {r}")
        check(all(tab[(a_, b_)] == (not r[0]) and tabp[(a_, b_)] for a_ in sets for b_ in sets if a_ != b_), f"Prop 5.6(b) {r}")
        check(diff == ([("set0", "set1"), ("set0", "set2"), ("set1", "set2")] if r[0] else []), f"partial/total commutation differ exactly on set pairs {r}")
    check(sorted(results) == [(False, False), (False, True), (True, False), (True, True)], "all four regimes (s, guard) analysed")
    # P-before-resolve in two-state+guard, bounded exhaustive word check
    r = (False, True)
    nreach = 0
    starts = [s for s in ALL if s[3] == 1 and s[:3] != (1, 1, 1)]
    bad = 0; total = 0
    for L in range(0, 7):
        for w in itertools.product(GENS, repeat=L):
            for s in starts:
                t = s; firstP: int | None = None; firstEff: int | None = None
                for k, a in enumerate(w):
                    t2 = step(r, a, t)
                    if a == "P" and firstP is None: firstP = k
                    if a.startswith("set") and t2 != t and firstEff is None: firstEff = k
                    t = t2
                total += 1
                if t[:3] == (1, 1, 1):
                    nreach += 1
                    if firstP is None or firstEff is None or firstP > firstEff: bad += 1
    check(bad == 0, "P-before-effective-set")
    check(total == 4185097, "4,185,097 (word, start) pairs (Proposition 5.5 tag)")
    check(nreach > 0, "reaching pairs counted (positive control for the P-first check)")
    print(f"P-first check: {total} (word,start) pairs up to length 6, violations={bad}")
    # minimal reaching word length in two-state+guard from (0,0,0,1)
    s0: State = (0, 0, 0, 1); best: tuple[int, tuple[str, ...]] | None = None
    for L in range(0, 6):
        for w in itertools.product(GENS, repeat=L):
            t = s0
            for a in w: t = step(r, a, t)
            if t[:3] == (1, 1, 1): best = (L, w); break
        if best: break
    print("shortest word (0,0,0,1)->(1,1,1,*):", best)
    check(best == (4, ("P", "set0", "set1", "set2")), "Prop 5.5(a): pre;set1;set2;set3 is a shortest reaching word")
    # emit commutation table for Lean cross-check
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "comm_table.txt"), "w") as fh:
        for rr in REGIMES:
            fh.write(f"{rr}: " + " ".join(f"{a}/{b}" for a in GENS for b in GENS
                                          if a < b and not results[rr][(a, b)]) + "\n")
    print(f"PASS={PASS} FAIL={FAIL}")

if __name__ == "__main__":
    main()
