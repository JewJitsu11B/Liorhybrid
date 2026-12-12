"""Sage/GAP second implementation: the transformation monoids of Section 5 (Table 2) and the categories of
Section 6 (Theorem 6.2, Theorem 6.3, Proposition 6.4(c), Proposition 6.5, Table 3).

Paper locations checked (docs/paper/nlemmas/src/paper.py):
  Definitions 5.1-5.3  states, moves, regimes, M_r (total, blocked set_i = identity), M_r^bot (partial).
  Table 2              |M_r| = 1106, 17063, 172, 725; idempotents 202, 1480, 54, 91; J-classes 10, 59, 8, 30;
                       minimal ideal = 7 (one-state) / 8 (two-state) constants onto g = 0 states;
                       |M_r^bot| = 381, 391, 172, 200; M~_r^bot on all 16 states has the same order.
  Theorem 5.4 / 6.2    units = S3 (total and partial), acting faithfully.
  Proposition 6.4(c)   clr1;set1 = set1.
  Proposition 6.5      clr1;set1;set2 = set1;set2;clr3 in M~_(1,g)^bot but not in M~_(2,g)^bot;
                       |Pair_g| - |M~_(1,g)^bot| = 87 (so 468 and 478), 15 over the empty map, 72 over nonempty maps.
  Theorem 6.3, Table 3 reachability preorders: inclusion fully faithful, left adjoints, right adjoint / essential
                       surjectivity iff guard ignored; iso-class counts 2, 5, 4, 6 and the table rows.
GAP (core library; the Semigroups package is not installed in this environment) computes sizes, idempotents and
Green's J-classes of the transformation monoids; J-classes are recomputed independently as strongly connected
components of the two-sided Cayley digraph with Sage's DiGraph. Partial maps use a sink point (fixed by every map).
GAP multiplies transformations left to right, as the paper composes words.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_monoids.py
"""
import itertools
import sys
from typing import Any

from sage.all import DiGraph, libgap  # pyright: ignore[reportMissingImports]  # sage ships no stubs

State = tuple[int, int, int, int]   # (v1, v2, v3, g)
Regime = tuple[int, bool]           # (s in {1, 2}, guard enforced)
Img = tuple[int, ...]               # image list on point indices (0-based); sink = len(states) for partial maps
PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


OMEGA: list[State] = [(a, b, c, g) for a in (0, 1) for b in (0, 1) for c in (0, 1) for g in (0, 1)]
GENS: list[str] = ["clr1", "clr2", "clr3", "pre", "t12", "t23", "set1", "set2", "set3"]
REGIMES: list[Regime] = [(1, False), (1, True), (2, False), (2, True)]
NAME: dict[Regime, str] = {(1, False): "one-state, ignored", (1, True): "one-state, enforced",
                           (2, False): "two-state, ignored", (2, True): "two-state, enforced"}


def in_omega(s: int, x: State) -> bool:
    return s == 2 or (x[0] + x[1] + x[2]) <= 2   # Omega_1: N(v) >= 1


def move(r: Regime, a: str, x: State) -> State | None:
    """Definition 5.2; None = blocked."""
    s, enforced = r
    v = list(x)
    if a.startswith("clr"):
        v[int(a[3]) - 1] = 0
        return (v[0], v[1], v[2], v[3])
    if a == "pre":
        return (v[0], v[1], v[2], 0)
    if a == "t12":
        return (v[1], v[0], v[2], v[3])
    if a == "t23":
        return (v[0], v[2], v[1], v[3])
    if a.startswith("set"):
        v[int(a[3]) - 1] = 1
        y = (v[0], v[1], v[2], v[3])
        if ((not enforced) or x[3] == 0) and in_omega(s, y):
            return y
        return None
    raise ValueError(a)


def gen_images(r: Regime, dom: list[State], partial: bool) -> dict[str, Img]:
    idx = {x: k for k, x in enumerate(dom)}
    sink = len(dom)
    out: dict[str, Img] = {}
    for a in GENS:
        imgs: list[int] = []
        for x in dom:
            y = move(r, a, x)
            if y is None:
                imgs.append(sink if partial else idx[x])
            else:
                imgs.append(idx[y])
        if partial:
            imgs.append(sink)
        out[a] = tuple(imgs)
    return out


def to_gap(img: Img) -> Any:
    return libgap.Transformation([i + 1 for i in img])


def from_gap(t: Any, n: int) -> Img:
    return tuple(int(i) - 1 for i in libgap.ListTransformation(t, n))


def compose(f: Img, h: Img) -> Img:
    """f then h."""
    return tuple(h[i] for i in f)


def j_classes_by_scc(elems: list[Img], gens: list[Img]) -> int:
    """J-classes of a finite monoid = SCCs of the digraph x -> x g, x -> g x over generators g."""
    idx = {e: k for k, e in enumerate(elems)}
    D = DiGraph(len(elems), loops=True, multiedges=False)
    for e in elems:
        for g in gens:
            D.add_edge(idx[e], idx[compose(e, g)])
            D.add_edge(idx[e], idx[compose(g, e)])
    return len(D.strongly_connected_components())


def monoid_invariants(r: Regime, partial: bool, dom: list[State]) -> dict[str, Any]:
    G = gen_images(r, dom, partial)
    n = len(dom) + (1 if partial else 0)
    M = libgap.Monoid([to_gap(G[a]) for a in GENS])
    size = int(M.Size())
    elems = [from_gap(t, n) for t in M.AsList()]
    idem = int(libgap.Length(libgap.Idempotents(M)))
    idem_py = sum(1 for e in elems if compose(e, e) == e)
    jc = -1 if partial else int(libgap.Length(libgap.GreensJClasses(M)))
    jscc = j_classes_by_scc(elems, [G[a] for a in GENS])
    return {"M": M, "size": size, "elems": elems, "idem": idem, "idem_py": idem_py, "J": jc, "Jscc": jscc, "gens": G, "n": n}


TABLE2: dict[Regime, tuple[int, int, int, int, int]] = {
    (1, False): (1106, 202, 10, 7, 381), (1, True): (17063, 1480, 59, 7, 391),
    (2, False): (172, 54, 8, 8, 172), (2, True): (725, 91, 30, 8, 200)}


def table2() -> None:
    for r in REGIMES:
        s = r[0]
        dom = [x for x in OMEGA if in_omega(s, x)]
        check(len(dom) == (14 if s == 1 else 16), f"|Omega_{s}|")
        size, idem, J, kmin, psize = TABLE2[r]
        T = monoid_invariants(r, False, dom)
        check(T["size"] == size, f"{NAME[r]}: |M_r| = {size} (GAP: {T['size']})")
        check(T["idem"] == idem and T["idem_py"] == idem, f"{NAME[r]}: idempotents {idem} (GAP {T['idem']}, direct {T['idem_py']})")
        check(T["J"] == J, f"{NAME[r]}: J-classes {J} (GAP GreensJClasses: {T['J']})")
        check(T["Jscc"] == J, f"{NAME[r]}: J-classes {J} (Cayley-digraph SCCs: {T['Jscc']})")
        elems: list[Img] = T["elems"]
        n = len(dom)
        # units: total injective maps are exactly the permutations of coordinates (Theorem 5.4)
        units = [e for e in elems if len(set(e)) == n]
        perms = set()
        for p in itertools.permutations(range(3)):
            perms.add(tuple(dom.index((x[p[0]], x[p[1]], x[p[2]], x[3])) for x in dom))
        check(set(units) == perms and len(units) == 6, f"{NAME[r]}: units = the 6 coordinate permutations, faithful")
        check(libgap.IdGroup(libgap.Group([to_gap(u) for u in units])) == libgap.IdGroup(libgap.SymmetricGroup(3)),
              f"{NAME[r]}: group of units is S3")
        # minimal ideal: constants onto feasible g = 0 states, a single J-class and a two-sided ideal
        consts = [e for e in elems if len(set(e)) == 1]
        targets = sorted(dom[e[0]] for e in consts)
        expect = sorted(x for x in dom if x[3] == 0)
        check(targets == expect and len(consts) == kmin, f"{NAME[r]}: constants = {kmin} onto g = 0 states")
        minrank = min(len(set(e)) for e in elems)
        check(minrank == 1, f"{NAME[r]}: minimal rank 1")
        cs = set(consts)
        ideal = all(compose(c, e) in cs and compose(e, c) in cs for c in consts for e in elems)
        check(ideal, f"{NAME[r]}: constants form a two-sided ideal")
        # c in M c0 M for all constants c, c0 (c0 then b is the constant onto b(target of c0))
        single = all(any(compose(c0, b) == c for b in elems) for c0 in consts for c in consts)
        check(single, f"{NAME[r]}: constants lie in one J-class (so they are the minimal ideal)")
        if s == 2:
            check((1, 1, 1, 0) in targets, f"{NAME[r]}: minimal ideal includes the constant onto (1,1,1,0)")
        # partial maps on Omega_s and on all of Omega
        P = monoid_invariants(r, True, dom)
        check(P["size"] == psize, f"{NAME[r]}: |M_r^bot| = {psize} (GAP: {P['size']})")
        Pt = monoid_invariants(r, True, OMEGA)
        check(Pt["size"] == psize, f"{NAME[r]}: |M~_r^bot| on all 16 states = {psize} (GAP: {Pt['size']})")
        # restriction M~ -> M^bot is a bijection (equal orders + surjective restriction)
        sub = [OMEGA.index(x) for x in dom]
        pos = {OMEGA.index(x): k for k, x in enumerate(dom)}
        def restrict(e: Img) -> Img:
            return tuple(pos.get(e[i], len(dom)) for i in sub) + (len(dom),)
        check(len({restrict(e) for e in Pt["elems"]}) == psize and {restrict(e) for e in Pt["elems"]} == set(P["elems"]),
              f"{NAME[r]}: restriction to Omega_s is a bijection M~^bot -> M^bot")
        sink = len(OMEGA)
        punits = [e for e in Pt["elems"] if sink not in e[:sink] and len(set(e[:sink])) == sink]
        check(len(punits) == 6, f"{NAME[r]}: invertible elements of M~^bot = 6 (Theorem 6.2)")
        # Proposition 6.4(c): clr1;set1 = set1 in M~^bot
        g = Pt["gens"]
        check(compose(g["clr1"], g["set1"]) == g["set1"], f"{NAME[r]}: clr1;set1 = set1")


def word(g: dict[str, Img], w: list[str]) -> Img:
    e = g[w[0]]
    for a in w[1:]:
        e = compose(e, g[a])
    return e


def clash() -> None:
    sink = len(OMEGA)
    for enforced in (False, True):
        g1 = gen_images((1, enforced), OMEGA, True)
        g2 = gen_images((2, enforced), OMEGA, True)
        lhs, rhs = ["clr1", "set1", "set2"], ["set1", "set2", "clr3"]
        check(word(g1, lhs) == word(g1, rhs), f"guard {enforced}: clr1;set1;set2 = set1;set2;clr3 one-state")
        check(word(g2, lhs) != word(g2, rhs), f"guard {enforced}: clr1;set1;set2 != set1;set2;clr3 two-state")
        n1 = sink + 1
        pair_gens = []
        for a in GENS:
            img = list(g1[a]) + [n1 + i for i in g2[a]]
            pair_gens.append(to_gap(tuple(img)))
        Pm = libgap.Monoid(pair_gens)
        M1 = libgap.Monoid([to_gap(g1[a]) for a in GENS])
        size_pair, size1 = int(Pm.Size()), int(M1.Size())
        expect1 = 391 if enforced else 381
        check(size1 == expect1, f"guard {enforced}: |M~_(1)^bot| = {expect1} (got {size1})")
        check(size_pair - size1 == 87, f"guard {enforced}: |Pair| - |M~_1| = 87 (got {size_pair} - {size1})")
        check(size_pair == expect1 + 87, f"guard {enforced}: |Pair| = {expect1 + 87} (got {size_pair})")
        elems = [tuple(int(i) - 1 for i in libgap.ListTransformation(t, 2 * n1)) for t in Pm.AsList()]
        fib: dict[Img, int] = {}
        for e in elems:
            k = e[:n1]
            fib[k] = fib.get(k, 0) + 1
        check(len(fib) == size1, f"guard {enforced}: Pair projects onto M~_1^bot")
        empty = tuple([sink] * n1)
        over_empty = fib.get(empty, 1) - 1
        over_nonempty = sum(v - 1 for k, v in fib.items() if k != empty)
        check(over_empty == 15 and over_nonempty == 72, f"guard {enforced}: 87 = 15 over the empty map + 72 (got {over_empty} + {over_nonempty})")


def reach(r: Regime) -> Any:
    """Reach_r on the 16 states: o -> o' iff some path of defined moves (Definition 6.1)."""
    D = DiGraph(loops=True)
    D.add_vertices(OMEGA)
    for x in OMEGA:
        for a in GENS:
            y = move(r, a, x)
            if y is not None:
                D.add_edge(x, y)
    for x in OMEGA:
        for p in itertools.permutations(range(3)):   # all six tau, as in Definition 6.1(a)
            D.add_edge(x, (x[p[0]], x[p[1]], x[p[2]], x[3]))
    return D


def categories() -> None:
    ROWS = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    iso_expect = {(2, False): 2, (2, True): 5, (1, False): 4, (1, True): 6}
    R: dict[Regime, Any] = {}
    le: dict[Regime, set[tuple[State, State]]] = {}
    for r in REGIMES:
        D = reach(r)
        R[r] = D
        le[r] = {(x, y) for x in OMEGA for y in D.breadth_first_search(x)}
        n_iso = len(D.strongly_connected_components())
        check(n_iso == iso_expect[r], f"{NAME[r]}: iso classes of Reach = {iso_expect[r]} (got {n_iso})")
    T0, T1 = (1, 1, 1, 0), (1, 1, 1, 1)
    for r in REGIMES:
        rows = [(v[0], v[1], v[2], g) for v in ROWS for g in (0, 1)]
        to0 = [(x, T0) in le[r] for x in rows]
        to1 = {x: (x, T1) in le[r] for x in rows}
        if r[0] == 2:
            check(all(to0), f"{NAME[r]}: every row reaches (1,1,1,0)")
        else:
            check(not any(to0), f"{NAME[r]}: no row reaches (1,1,1,0)")
        if r == (2, False):
            check(all(to1[x] == (x[3] == 1) for x in rows), f"{NAME[r]}: (1,1,1,1) reached only from g = 1 rows")
        else:
            check(not any(to1.values()), f"{NAME[r]}: no row reaches (1,1,1,1)")
        iso = {g: ((1, 1, 1, g), (1, 1, 0, g)) in le[r] and ((1, 1, 0, g), (1, 1, 1, g)) in le[r] for g in (0, 1)}
        exp = {(2, False): {0: True, 1: True}, (2, True): {0: True, 1: False},
               (1, False): {0: False, 1: False}, (1, True): {0: False, 1: False}}[r]
        check(iso == exp, f"{NAME[r]}: (1,1,1,g) iso (1,1,0,g): {iso}")
    # Theorem 6.3
    om1 = [x for x in OMEGA if in_omega(1, x)]
    for enforced in (False, True):
        l1, l2 = le[(1, enforced)], le[(2, enforced)]
        check(all(((x, y) in l1) == ((x, y) in l2) for x in om1 for y in om1), f"guard {enforced}: iota fully faithful")
        left_ok = True
        for x in OMEGA:
            cands = [l for l in om1 if all(((l, y) in l1) == ((x, y) in l2) for y in om1)]
            if not cands:
                left_ok = False
            if x[:3] == (1, 1, 1):
                if not all(((c, (1, 1, 0, x[3])) in l1 and ((1, 1, 0, x[3]), c) in l1) for c in cands):
                    left_ok = False
        check(left_ok, f"guard {enforced}: left adjoint exists, sending (1,1,1,g) to (1,1,0,g) up to iso")
        right = all(any(all(((y, rr) in l1) == ((y, x) in l2) for y in om1) for rr in om1) for x in OMEGA)
        check(right == (not enforced), f"guard {enforced}: right adjoint exists iff guard ignored (got {right})")
        ess = all(any((x, y) in l2 and (y, x) in l2 for y in om1) for x in OMEGA)
        check(ess == (not enforced), f"guard {enforced}: essentially surjective iff guard ignored (got {ess})")
        if enforced:
            bad = [x for x in OMEGA if not any((x, y) in l2 and (y, x) in l2 for y in om1)]
            check(bad == [T1] and not any((y, T1) in l2 for y in om1), "enforced: obstruction is (1,1,1,1), reached by no one-state object")


def main() -> None:
    table2()
    clash()
    categories()
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
