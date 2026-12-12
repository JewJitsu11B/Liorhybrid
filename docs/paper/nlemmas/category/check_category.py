"""Independent brute-force check of the binary category results (run: python3 -I)."""
import itertools
from collections import deque
from collections.abc import Callable
from typing import Optional

State = tuple[int, ...]  # (S, D, H, g), each 0/1
Regime = tuple[int, int]  # (one-state?, guard enforced?)
Move = tuple[str, object, Callable[[State], State], Callable[[State], bool]]  # (name, arg, apply, defined?)
PMap = tuple[Optional[int], ...]  # partial map on the 16 state indices (None = undefined)

PASS = 0
FAIL = 0


SEEN: set[tuple[str, str]] = set()  # (check family, its parameters), for the loop-coverage checks at the end


def check(name: str, cond: bool, params: str = "") -> None:
    global PASS, FAIL
    SEEN.add((name, params))
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name, params)


STATES: list[State] = [tuple(t) for t in itertools.product((0, 1), repeat=4)]  # (S,D,H,g)
PERMS: list[tuple[int, ...]] = list(itertools.permutations(range(3)))


def s3(x: State) -> int:
    return x[0] + x[1] + x[2]


REGIMES: list[Regime] = [(one, grd) for one in (0, 1) for grd in (0, 1)]  # one-state?, guard enforced?


def act(p: tuple[int, ...], x: State) -> State:  # new coord j = old coord p^{-1}(j); any faithful convention works
    c: list[Optional[int]] = [None] * 3
    for i in range(3):
        c[p[i]] = x[i]
    c0, c1, c2 = c
    assert c0 is not None and c1 is not None and c2 is not None  # p is a permutation of range(3)
    return (c0, c1, c2, x[3])


def always(x: State) -> bool:
    return True


def moves(r: Regime) -> list[Move]:
    one, grd = r
    ms: list[Move] = []
    for i in range(3):
        def clr(x: State, i: int = i) -> State:
            return tuple(0 if j == i else x[j] for j in range(3)) + (x[3],)
        ms.append(("clr", i, clr, always))
    for i in range(3):
        def app(x: State, i: int = i) -> State:
            return tuple(1 if j == i else x[j] for j in range(3)) + (x[3],)
        def ok(x: State, i: int = i, app: Callable[[State], State] = app) -> bool:
            y = app(x)
            return (not grd or x[3] == 0) and (not one or s3(y) <= 2)
        ms.append(("set", i, app, ok))
    def proj(x: State) -> State:
        return x[:3] + (0,)
    ms.append(("P", None, proj, always))
    for p in PERMS:
        def perm(x: State, p: tuple[int, ...] = p) -> State:
            return act(p, x)
        ms.append(("perm", p, perm, always))
    return ms


def reach_sets(r: Regime) -> dict[State, set[State]]:
    ms = moves(r)
    R: dict[State, set[State]] = {}
    for x in STATES:
        seen = {x}
        dq = deque([x])
        while dq:
            u = dq.popleft()
            for (_, _, app, ok) in ms:
                if ok(u):
                    v = app(u)
                    if v not in seen:
                        seen.add(v)
                        dq.append(v)
        R[x] = seen
    return R


def spec(r: Regime, x: State, y: State) -> bool:  # identical formula to the Lean `spec`
    one, grd = r
    if grd:
        base = (y[3] == 0) or (x[3] == 1 and y[3] == 1 and s3(y) <= s3(x))
    else:
        base = (y[3] == 0) or (x[3] == 1)
    return x == y or (base and ((not one) or s3(y) <= 2 or s3(x) == 3))


REACH: dict[Regime, dict[State, set[State]]] = {r: reach_sets(r) for r in REGIMES}


def le(r: Regime, x: State, y: State) -> bool:
    assert r in REACH and x in REACH[r] and y in REACH[r], f"le: unknown regime or state {r} {x} {y}"
    return y in REACH[r][x]


# 1. reachability = spec (cross-check of Lean reach_iff)
for r in REGIMES:
    for x in STATES:
        for y in STATES:
            check(f"spec {r} {x} {y}", le(r, x, y) == spec(r, x, y))



def rows(g: int) -> list[State]:
    return [(0, 1, 1, g), (1, 0, 1, g), (1, 1, 0, g)]


def top(g: int) -> State:
    return (1, 1, 1, g)


# 2a
for grd in (0, 1):
    for g in (0, 1):
        for x in rows(g):
            for gp in (0, 1):
                check("one-state empty", not le((1, grd), x, top(gp)), f"grd={grd} x={x} top={top(gp)}")
            check("two-state nonempty", le((0, grd), x, top(0)), f"grd={grd} x={x}")
            check("guarded top1 unreachable", not le((0, 1), x, top(1)), f"grd={grd} x={x}")
for x in rows(1):
    check("unguarded top1 reachable from active rows", le((0, 0), x, top(1)), f"x={x}")


# thin core
def iso(r: Regime, x: State, y: State) -> bool:
    return le(r, x, y) and le(r, y, x)


def classes(r: Regime) -> list[list[State]]:
    cl: list[list[State]] = []
    for x in STATES:
        for c in cl:
            if iso(r, x, c[0]):
                c.append(x)
                break
        else:
            cl.append([x])
    return cl


THIN_CLASSES: dict[Regime, int] = {r: len(classes(r)) for r in REGIMES}
for x in STATES:
    for y in STATES:
        check("thin core two unguarded", iso((0, 0), x, y) == (x[3] == y[3]))
        check("thin core two guarded", iso((0, 1), x, y) == (x[3] == y[3] and (x[3] == 0 or s3(x) == s3(y))))
        for grd in (0, 1):
            exp = x == y or (s3(x) <= 2 and s3(y) <= 2 and x[3] == y[3] and (grd == 0 or x[3] == 0 or s3(x) == s3(y)))
            check("thin core one", iso((1, grd), x, y) == exp, f"grd={grd} x={x} y={y}")
for g in (0, 1):
    check("top iso row unguarded", iso((0, 0), top(g), (1, 1, 0, g)))

# action category: monoid of partial maps generated by the moves
IDX: dict[State, int] = {x: k for k, x in enumerate(STATES)}


def gen_monoid(r: Regime) -> tuple[set[PMap], list[PMap], list[tuple[str, object]],
                                   Callable[[PMap, PMap], PMap], PMap]:
    gens: list[PMap] = []
    names: list[tuple[str, object]] = []
    for (n, a, app, ok) in moves(r):
        gens.append(tuple(IDX[app(x)] if ok(x) else None for x in STATES))
        names.append((n, a))
    ident: PMap = tuple(range(16))

    def comp(f: PMap, g: PMap) -> PMap:  # f then g
        return tuple(None if fk is None else g[fk] for fk in f)
    M: set[PMap] = {ident}
    dq: deque[PMap] = deque([ident])
    while dq:
        f = dq.popleft()
        for g in gens:
            h = comp(f, g)
            if h not in M:
                M.add(h)
                dq.append(h)
    return M, gens, names, comp, ident


MON: dict[Regime, tuple[set[PMap], list[PMap], list[tuple[str, object]], Callable[[PMap, PMap], PMap], PMap]] = {}
for r in REGIMES:
    M, gens, names, comp, ident = gen_monoid(r)
    MON[r] = (M, gens, names, comp, ident)
    units = [f for f in M if any(comp(f, g) == ident and comp(g, f) == ident for g in M)]
    permmaps: set[PMap] = {tuple(IDX[act(p, x)] for x in STATES) for p in PERMS}
    check("units are S3", set(units) == permmaps and len(units) == 6, f"r={r}")
    # number of invertible morphisms in the action category = sum_x #units = 96
    check("core size", sum(1 for x in range(16) for f in units if f[x] is not None) == 96, f"r={r}")
    # Hom(row, top0) in action category
    for g in (0, 1):
        for x in rows(g):
            n = sum(1 for f in M if f[IDX[x]] == IDX[top(0)])
            check("action hom row->top", (n == 0) == (r[0] == 1), f"r={r} x={x}")
    # sacrifice not invariant: clr0;set0 == set0
    clr0 = gens[names.index(("clr", 0))]
    set0 = gens[names.index(("set", 0))]
    check("clr0;set0 = set0", comp(clr0, set0) == set0, f"r={r}")
    Pg = gens[names.index(("P", None))]
    check("P idempotent, not id", comp(Pg, Pg) == Pg and Pg != ident, f"r={r}")
    # factorisation of P_x through P_x not unique (for x with g=1)
    x_idx = IDX[(0, 0, 0, 1)]
    px = Pg[x_idx]
    assert px is not None  # P is total
    hs = [h for h in M if h[px] is not None and comp(Pg, h) == comp(Pg, Pg) and h[px] == px]
    # Prop 6.6: exactly the two distinct elements id and pre satisfy pre_x;h = pre_x (with h fixing P(x))
    check("non-unique factorisation through P: the factorisations are exactly {id, pre}",
          STATES[x_idx][3] == 1 and px != x_idx and len(hs) == 2 and set(hs) == {ident, Pg} and ident != Pg, f"r={r}")
    print(f"regime one={r[0]} grd={r[1]}: |M|={len(M)}, thin iso classes={THIN_CLASSES[r]}, "
          f"#P-factorisations of P_x={len(hs)}")

# is One->Two inclusion a functor on action categories? (generator-preserving monoid hom M1->M2)
for grd in (0, 1):
    _, g1, n1, c1, id1 = MON[(1, grd)]
    _, g2, n2, c2, id2 = MON[(0, grd)]
    pairs = {(id1, id2)}
    dq = deque(pairs)
    while dq:
        f1, f2 = dq.popleft()
        for a, b in zip(g1, g2):
            h = (c1(f1, a), c2(f2, b))
            if h not in pairs:
                pairs.add(h)
                dq.append(h)
    firsts: dict[PMap, PMap] = {}
    clash = 0
    for f1, f2 in pairs:
        if f1 in firsts and firsts[f1] != f2:
            clash += 1
        firsts.setdefault(f1, f2)
    print(f"grd={grd}: generator-preserving M_one -> M_two well defined? {clash == 0} (clashes={clash})")
    check("inclusion not a monoid hom", clash > 0, f"grd={grd}")
    # clash counts pairs (f1, f2) whose first component was already seen with another f2; since distinct pairs
    # with equal f1 differ in f2, this is |Pair| - |{f1}|, the excess |Pair_gamma| - |M~(1,gamma)| = 87 of Prop 6.5
    check("Pair_gamma projects onto M~(1,gamma)",
          {f1 for f1, _ in pairs} == MON[(1, grd)][0], f"grd={grd}")
    check("clash count = |Pair| - |M_one| = 87 (Prop 6.5)",
          clash == len(pairs) - len({f1 for f1, _ in pairs}) and clash == 87, f"grd={grd}")

# N functoriality on edges / reachability


def N(x: State) -> int:
    return 3 - s3(x)


for r in REGIMES:
    for (mn, ma, app, ok) in moves(r):
        for x in STATES:
            if ok(x):
                y = app(x)
                if mn == "set":
                    check("N set", N(y) <= N(x))
                if mn == "clr":
                    check("N clr", N(y) >= N(x))
                if mn in ("P", "perm"):
                    check("N P/perm", N(y) == N(x))
    mono = all(N(x) <= N(y) for x in STATES for y in REACH[r][x])
    anti = all(N(x) >= N(y) for x in STATES for y in REACH[r][x])
    # explicit witnesses: set_0 lowers N, clr_0 raises it, both available in every regime at g = 0
    lo, hi = (1, 0, 0, 0), (0, 0, 0, 0)
    check("N not monotone", not mono and le(r, hi, lo) and N(lo) < N(hi), f"r={r}")
    check("N not antitone", not anti and le(r, lo, hi) and N(hi) > N(lo), f"r={r}")

# inclusion One -> Two (thin), adjoints by the universal-property criterion
FEAS: list[State] = [x for x in STATES if s3(x) <= 2]
for grd in (0, 1):
    one_r, two_r = (1, grd), (0, grd)
    full = all(le(one_r, x, y) == le(two_r, x, y) for x in FEAS for y in FEAS)
    check("incl full+faithful (order embedding)", full, f"grd={grd}")
    # left adjoint exists iff for every x in Two, {y in One : x <=2 y} has a least element
    left = all(any(le(two_r, x, l) and all(le(one_r, l, y) for y in FEAS if le(two_r, x, y)) for l in FEAS) for x in STATES)
    right = all(any(le(two_r, rr, x) and all(le(one_r, y, rr) for y in FEAS if le(two_r, y, x)) for rr in FEAS) for x in STATES)
    ess = all(any(iso(two_r, z, x) for z in FEAS) for x in STATES)
    print(f"grd={grd}: incl full={full}, left adjoint={left}, right adjoint={right}, ess.surj={ess}")
    check("left adjoint exists", left, f"grd={grd}")
    check("right adjoint iff unguarded", right == (grd == 0), f"grd={grd}")
    check("equivalence iff unguarded", ess == (grd == 0), f"grd={grd}")
    # Lean's explicit projF satisfies the Galois connection
    def projF(x: State) -> State:
        return x if s3(x) <= 2 else (1, 1, 0, x[3])
    check("projF gc", all(le(one_r, projF(x), y) == le(two_r, x, y) for x in STATES for y in FEAS), f"grd={grd}")
    # Theorem 6.3: projF lands in One (the 14 states of Omega_1), is the identity there, and sends (1,1,1,g) to (1,1,0,g)
    check("projF maps into One, is the identity on FEAS, (1,1,1,g) -> (1,1,0,g)",
          len(FEAS) == 14 and all(projF(x) in FEAS for x in STATES) and all(projF(x) == x for x in FEAS)
          and all(projF(top(g)) == (1, 1, 0, g) for g in (0, 1)), f"grd={grd}")
    # right adjoint: x has one iff some rr in One has (y <=_2 x iff y <=_1 rr for all y in One)
    no_right = [x for x in STATES
                if not any(all(le(two_r, y, x) == le(one_r, y, rr) for y in FEAS) for rr in FEAS)]
    if grd == 0:
        # explicit right adjoint: projF itself (Reach(2,ignored) has (1,1,1,g) = (1,1,0,g) up to iso)
        check("unguarded: projF is also an explicit right adjoint (y <=_2 x iff y <=_1 projF(x))",
              no_right == [] and all(le(two_r, y, x) == le(one_r, y, projF(x)) for x in STATES for y in FEAS), f"grd={grd}")
    else:
        # the obstruction is exactly (1,1,1,1): no one-state object reaches it, and it is the only object without a
        # right-adjoint value and the only object not isomorphic to a one-state object
        check("guarded: the right adjoint fails exactly at (1,1,1,1), which no one-state object reaches",
              no_right == [top(1)] and not any(le(two_r, y, top(1)) for y in FEAS)
              and [x for x in STATES if not any(iso(two_r, z, x) for z in FEAS)] == [top(1)], f"grd={grd}")

# P as reflector onto g=0, all regimes; cosieve
for r in REGIMES:
    C0 = [y for y in STATES if y[3] == 0]
    check("P reflector", all(le(r, x[:3] + (0,), y) == le(r, x, y) for x in STATES for y in C0), f"r={r}")
    check("g=0 up-closed", all(y[3] == 0 for x in STATES if x[3] == 0 for y in REACH[r][x]), f"r={r}")

# guarded: every path from g=1 to g=0 has its set-steps after the unique P (enumerate paths up to length 6)
for one in (0, 1):
    r = (one, 1)
    ms = moves(r)
    bad = 0
    count = 0
    frontier: list[tuple[tuple[State, ...], tuple[str, ...]]] = [((x,), ()) for x in STATES if x[3] == 1]
    for _round in range(5):
        new: list[tuple[tuple[State, ...], tuple[str, ...]]] = []
        for (path, labels) in frontier:
            u = path[-1]
            for (mn, ma, app, ok) in ms:
                if mn == "perm" and ma != (1, 0, 2):  # restrict perms to one transposition to bound size
                    continue
                if ok(u):
                    v = app(u)
                    np_, nl = path + (v,), labels + (mn,)
                    new.append((np_, nl))
                    if v[3] == 0:
                        count += 1
                        k = [i for i, t in enumerate(nl) if t == "P" and np_[i][3] == 1]
                        if len(k) != 1 or any(t == "set" for t in nl[:k[0]]):
                            bad += 1
        frontier = new
    check("factor through P (paths)", bad == 0 and count > 0, f"one={one}")
    print(f"one={one} guarded: {count} paths g=1 -> g=0 enumerated, violations={bad}")

# free category: every object has a non-identity loop -> infinite hom-sets
for r in REGIMES:
    ms = moves(r)
    check("loops everywhere", all(any(ok(x) and app(x) == x for (_, _, app, ok) in ms) for x in STATES), f"r={r}")

# loop coverage: every family ran on exactly its full parameter set (a dropped or duplicated loop value fails here)
ALL_ROWS: list[State] = rows(0) + rows(1)
EXPECTED_COVER: dict[str, set[str]] = {
    "one-state empty": {f"grd={grd} x={x} top={top(gp)}" for grd in (0, 1) for x in ALL_ROWS for gp in (0, 1)},
    "two-state nonempty": {f"grd={grd} x={x}" for grd in (0, 1) for x in ALL_ROWS},
    "guarded top1 unreachable": {f"grd={grd} x={x}" for grd in (0, 1) for x in ALL_ROWS},
    "unguarded top1 reachable from active rows": {f"x={x}" for x in rows(1)},
    "thin core one": {f"grd={grd} x={x} y={y}" for grd in (0, 1) for x in STATES for y in STATES},
    "units are S3": {f"r={r}" for r in [(o, g) for o in (0, 1) for g in (0, 1)]},
    "non-unique factorisation through P: the factorisations are exactly {id, pre}": {f"r={(o, g)}" for o in (0, 1) for g in (0, 1)},
    "N not monotone": {f"r={(o, g)}" for o in (0, 1) for g in (0, 1)},
    "N not antitone": {f"r={(o, g)}" for o in (0, 1) for g in (0, 1)},
    "P reflector": {f"r={(o, g)}" for o in (0, 1) for g in (0, 1)},
    "loops everywhere": {f"r={(o, g)}" for o in (0, 1) for g in (0, 1)},
    "inclusion not a monoid hom": {"grd=0", "grd=1"},
    "Pair_gamma projects onto M~(1,gamma)": {"grd=0", "grd=1"},
    "clash count = |Pair| - |M_one| = 87 (Prop 6.5)": {"grd=0", "grd=1"},
    "incl full+faithful (order embedding)": {"grd=0", "grd=1"},
    "left adjoint exists": {"grd=0", "grd=1"},
    "right adjoint iff unguarded": {"grd=0", "grd=1"},
    "projF gc": {"grd=0", "grd=1"},
    "projF maps into One, is the identity on FEAS, (1,1,1,g) -> (1,1,0,g)": {"grd=0", "grd=1"},
    "unguarded: projF is also an explicit right adjoint (y <=_2 x iff y <=_1 projF(x))": {"grd=0"},
    "guarded: the right adjoint fails exactly at (1,1,1,1), which no one-state object reaches": {"grd=1"},
    "factor through P (paths)": {"one=0", "one=1"},
}
for fam, want in EXPECTED_COVER.items():
    check("loop coverage", {pp for (nn, pp) in SEEN if nn == fam} == want, fam)

print(f"PASS={PASS} FAIL={FAIL}")
raise SystemExit(1 if FAIL else 0)
