"""Independent checks for Appendix Oy (the Minyan Game). Exact enumeration in parts 1 and 3; random sampling in part 2. Prints PASS/FAIL counts.

1. Proposition Oy.5: with realisable sets those of at least ten members, (K, R) is critically
   collectively feasible iff |K| = 10 (all K with |K| <= 14, by enumerating subsets).
2. Proposition Oy.2 and Corollary Oy.3: 4000 random runs of length <= 6 of a nondeterministic deliberation
   obeying a restricted generation axiom (objections 0..9; each step may add at most 2 objections, must add a new
   unconsidered one after a consensus, may consider any objections on record, and may set the flag
   freely; considered sets only grow, so (a) holds by construction) satisfies (a) consensus at t => not exhaustive at t+1, (b) |Obj_t| >= |Obj_0| + #consensus
   before t; and consensus with exhaustiveness is attained at some time of some run (so the pair is
   achievable at isolated times).
   The generation axiom is enforced, not assumed: on all 54 states with Obj ⊆ {0,1,2} the option filter is checked to
   return exactly the restricted successors satisfying the axiom of Definition Oy.1, and to remove some at Con states.
3. Example Oy.4: the static record with unanimous verdicts, no dependence and every objection
   considered satisfies Con, Ind and Exh, so {Con, Ind, Exh} is achievable.
"""
import itertools, random

Delib = tuple[frozenset[int], frozenset[int], bool]  # (objections on record, considered, consensus flag)
ok = bad = 0
def chk(name: str, c: bool) -> None:
    global ok, bad
    ok += bool(c); bad += not c
    if not c: print("FAIL", name)

# 1. minyan
def crit(k: int) -> bool:
    full = k >= 10
    proper = any(1 <= r < k and r >= 10 for r in range(k + 1))  # a proper nonempty subset of size r exists for 1 <= r < k
    return full and not proper
for k in range(0, 15):
    # brute force over actual subsets for k <= 14
    U = frozenset(range(k))
    def R(J: frozenset[int]) -> bool:
        return len(J) >= 10
    cf = R(U) and not any(R(frozenset(J)) for r in range(1, k) for J in itertools.combinations(range(k), r))
    chk(f"minyan k={k}", cf == (k == 10) and cf == crit(k))

# 2. deliberation runs
rng = random.Random(1)  # private stream (same sequence as random.seed(1)); runtime type checkers may draw from the global one
n_attained = 0  # number of (run, time) pairs with Con_t and Exh_t
N_ATTAINED_SEED1 = 1998  # exact count for rng = random.Random(1) and the 4000 runs below (printed by this script)
def step_options(obj: frozenset[int], res: frozenset[int], con: bool) -> list[Delib]:
    """All successor states allowed by the generation axiom (bounded universe 0..9, add at most 2)."""
    universe = range(10)
    free = [o for o in universe if o not in obj]
    adds: list[tuple[int, ...]] = [()] + [(o,) for o in free] + list(itertools.combinations(free, 2))
    out: list[Delib] = []
    for a in adds:
        if con and not a: continue
        nobj = obj | frozenset(a)
        for newcon in (False, True):
            # considered set: any superset of res inside nobj, but after a consensus at least one new objection stays unconsidered
            cand = sorted(nobj - res)
            for r in range(len(cand) + 1):
                for extra in itertools.combinations(cand, r):
                    nres = res | frozenset(extra)
                    if con and all(o in nres for o in a): continue
                    out.append((nobj, nres, newcon))
    return out
runs = 0
for trial in range(4000):
    obj = frozenset(rng.sample(range(10), rng.randint(0, 3)))
    res = frozenset(o for o in obj if rng.random() < 0.5)
    con = rng.random() < 0.5
    hist: list[Delib] = [(obj, res, con)]
    for t in range(6):
        opts = step_options(*hist[-1])
        if not opts: break
        hist.append(rng.choice(opts))
    runs += 1
    for t in range(len(hist) - 1):
        o0, r0, c0 = hist[t]; o1, r1, c1 = hist[t + 1]
        if c0: chk("(a) consensus => not exhaustive next", not (o1 <= r1))
        chk("record grows", o0 <= o1)
    for t in range(len(hist)):
        cnt = sum(1 for u in range(t) if hist[u][2])
        chk("(b) count bound", len(hist[t][0]) >= len(hist[0][0]) + cnt)
        if hist[t][2] and hist[t][0] <= hist[t][1]: n_attained += 1
    for t in range(len(hist) - 1):
        def both(x: Delib) -> bool:
            return x[2] and x[0] <= x[1]
        chk("Cor: no two consecutive Con&Exh", not (both(hist[t]) and both(hist[t + 1])))
print(f"Con & Exh attained at {n_attained} (run, time) pairs")
chk("Con & Exh attained at an isolated time (count > 0)", n_attained > 0)
chk("Con & Exh attainment count pinned for seed 1", n_attained == N_ATTAINED_SEED1)

# 2'. the generator enforces the axiom (it is not assumed): on every state with Obj ⊆ {0,1,2}, Res ⊆ Obj, both flags,
# step_options is exactly the set of restricted successors (Obj grows by <= 2 inside 0..9, Res ⊆ Res' ⊆ Obj', any flag)
# that satisfy the generation axiom of Definition Oy.1, and for Con states the axiom removes some successors
def axiom(s0: Delib, s1: Delib) -> bool:
    (o0, r0, c0), (o1, r1, _) = s0, s1
    return o0 <= o1 and (not c0 or any(o not in r1 for o in o1 - o0))
def restricted(s0: Delib) -> set[Delib]:
    o0, r0, _ = s0
    out: set[Delib] = set()
    for k in range(3):
        for a in itertools.combinations([o for o in range(10) if o not in o0], k):
            o1 = o0 | frozenset(a)
            rest = sorted(o1 - r0)
            for m in range(len(rest) + 1):
                for e in itertools.combinations(rest, m):
                    for f in (False, True):
                        out.add((o1, r0 | frozenset(e), f))
    return out
n_states = n_removed = 0
for k in range(4):
    for ob in itertools.combinations(range(3), k):
        for m in range(k + 1):
            for rs in itertools.combinations(ob, m):
                for cf in (False, True):
                    st: Delib = (frozenset(ob), frozenset(rs), cf)
                    allr = restricted(st); allowed = {x for x in allr if axiom(st, x)}
                    opts_set = set(step_options(*st))
                    chk(f"generator = axiom-filtered successors at {st}", opts_set == allowed)
                    if cf:
                        chk(f"axiom removes successors at Con state {st}", len(allr - allowed) > 0 and not (opts_set & (allr - allowed)))
                        n_removed += len(allr - allowed)
                    n_states += 1
chk("generator/axiom check ran on all 54 small states", n_states == 54 and n_removed > 0)

# 3. static example
agents = range(10)
v: dict[int, int] = {a: 1 for a in agents}; dep: set[tuple[int, int]] = set(); obj_ex: set[int] = {0, 1}; res_ex: set[int] = {0, 1}
chk("Example Oy.4: Con", len(set(v.values())) == 1)
chk("Example Oy.4: Ind", not dep)
chk("Example Oy.4: Exh", obj_ex <= res_ex)
print(f"PASS {ok} / FAIL {bad}")
raise SystemExit(1 if bad else 0)
