"""Independent exact check of the diagnosis layer of Custodes/Inference/KanBounds.lean.

Covers exists_admissible_iff, narrow, determined_at_observed, diagnose_*_iff, dissonance_two_local,
certBetter_sound, certBetter_persists and dilemma, on random finite Lawvere spaces with exact
rational arithmetic (values in [0, inf], truncated subtraction). Data are sometimes consistent and
sometimes not. As a contrast it also checks Specker's three-variable example, where every pair of
contexts is satisfiable and the whole is not: there the obstruction is not two-local. Prints
PASS/FAIL counts.
"""
import itertools
import random
from fractions import Fraction as Fr

INF = float("inf")
PASS = FAIL = 0
COUNT = {"inconsistent": 0, "ambiguous": 0, "accept": 0, "reject": 0, "dissonant pair": 0, "dilemma": 0}


def ok(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


def add(a, b):
    return INF if INF in (a, b) else a + b


def sub(a, b):
    if a == INF:
        return INF if b != INF else 0
    if b == INF:
        return 0
    return max(a - b, 0)


def lawvere(n, rng):
    d = [[0 if i == j else (INF if rng.random() < 0.1 else Fr(rng.randint(1, 10), rng.choice([1, 2])))
          for j in range(n)] for i in range(n)]
    for k, i, j in itertools.product(range(n), repeat=3):
        if add(d[i][k], d[k][j]) < d[i][j]:
            d[i][j] = add(d[i][k], d[k][j])
    return d


def U(d, obs, x):
    return min(add(v, d[p][x]) for p, v in obs)


def L(d, obs, x):
    return max(sub(v, d[x][p]) for p, v in obs)


def consistent(d, obs):
    return all(va <= add(vb, d[pb][pa]) for pa, va in obs for pb, vb in obs)


def violating_pair(d, obs):
    return next(((a, b) for a, b in itertools.product(obs, repeat=2) if a[1] > add(b[1], d[b[0]][a[0]])), None)


def admissible(d, obs, g):
    n = len(g)
    return (all(g[u] <= add(g[v], d[v][u]) for u in range(n) for v in range(n))
            and all(g[p] == v for p, v in obs))


def samples(d, obs, n, rng, k=4):
    """Admissible worlds for consistent data: both extremes, plus left Kan extensions of data
    extended by one more point inside its interval."""
    Uf = [U(d, obs, x) for x in range(n)]
    Lf = [L(d, obs, x) for x in range(n)]
    gs = [Uf, Lf]
    for _ in range(k):
        q = rng.randrange(n)
        lo, hi = Lf[q], Uf[q]
        if hi == INF:
            hi = add(lo, 10)
        v = lo + (hi - lo) * Fr(rng.randint(0, 4), 4) if lo != INF else INF
        gs.append([U(d, obs + [(q, v)], x) for x in range(n)])
    return gs


def diagnose(d, obs, x, tau):
    if not consistent(d, obs):
        return "inconsistent"
    lo, hi = L(d, obs, x), U(d, obs, x)
    return "accept" if tau < lo else "reject" if hi < tau else "ambiguous"


def rand_val(rng):
    return Fr(rng.randint(0, 30), 2)


def nonexp_random(d, n, rng):
    h = [rand_val(rng) for _ in range(n)]
    return [min(add(h[a], d[a][x]) for a in range(n)) for x in range(n)]


def run(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 7)
    d = lawvere(n, rng)
    G = nonexp_random(d, n, rng)
    pts = rng.sample(range(n), rng.randint(1, n - 1))
    # half the instances: restriction of a nonexpansive G (consistent); else arbitrary values
    obs = [(p, G[p]) for p in pts] if seed % 2 == 0 else [(p, rand_val(rng)) for p in pts]
    cons = consistent(d, obs)
    Uf = [U(d, obs, x) for x in range(n)]
    Lf = [L(d, obs, x) for x in range(n)]

    # exists_admissible_iff: consistent -> U admissible; inconsistent -> a violating pair, which rules out
    # every admissible g (g(ia) <= g(ib) + d(ib, ia) would contradict it), and U, L are then not admissible.
    if cons:
        ok(admissible(d, obs, Uf) and admissible(d, obs, Lf), "exists_admissible_iff (->)")
        ok(violating_pair(d, obs) is None, "no violating pair")
    else:
        COUNT["inconsistent"] += 1
        vp = violating_pair(d, obs)
        ok(vp is not None, "exists_admissible_iff: violating pair found")
        ok(not admissible(d, obs, Uf) and not admissible(d, obs, Lf), "no extreme world")
        for g in [nonexp_random(d, n, rng) for _ in range(5)]:
            ok(not admissible(d, obs, g), "random nonexpansive g not admissible")

    # determined_at_observed
    if cons:
        for p, v in obs:
            ok(Lf[p] == v == Uf[p], "determined_at_observed")

    # narrow: extra observations, arbitrary (consistency not required)
    extra = [(rng.randrange(n), rand_val(rng)) for _ in range(rng.randint(1, 3))]
    obs2 = obs + extra
    for x in range(n):
        ok(Lf[x] <= L(d, obs2, x) and U(d, obs2, x) <= Uf[x], "narrow")

    # diagnose_*_iff
    gs = samples(d, obs, n, rng) if cons else []
    for x in range(n):
        for tau in [Fr(k, 2) for k in range(0, 40, 3)]:
            v = diagnose(d, obs, x, tau)
            COUNT[v] += 1 if v != "inconsistent" else 0
            ok((v == "inconsistent") == (not cons), "diagnose_inconsistent_iff")
            if v == "accept":
                ok(all(tau < g[x] for g in gs) and len(gs) > 0, "diagnose_accept_iff (->)")
            if v == "reject":
                ok(all(g[x] < tau for g in gs) and len(gs) > 0, "diagnose_reject_iff (->)")
            if v == "ambiguous":
                # witnesses: L and U themselves are admissible and lie on the two sides
                ok(admissible(d, obs, Lf) and Lf[x] <= tau and admissible(d, obs, Uf) and tau <= Uf[x],
                   "diagnose_ambiguous_iff (->)")
            if cons and v != "accept":
                # converse of accept: some admissible world (L) has g x <= tau
                ok(Lf[x] <= tau, "diagnose_accept_iff (<-)")
            if cons and v != "reject":
                ok(tau <= Uf[x], "diagnose_reject_iff (<-)")

    # dissonance_two_local: split the observation points among sources
    K = rng.randint(2, 4)
    src = {k: [] for k in range(K)}
    for p in range(n):
        if rng.random() < 0.7:
            src[rng.randrange(K)].append((p, G[p] if rng.random() < 0.6 else rand_val(rng)))
    allobs = [o for k in src for o in src[k]]
    pair_ok = all(consistent(d, src[k] + src[l]) for k in range(K) for l in range(K))
    cross = all(va <= add(vb, d[pb][pa]) for k in range(K) for l in range(K) for pa, va in src[k] for pb, vb in src[l])
    ok(consistent(d, allobs) == pair_ok == cross, "dissonance_two_local")
    if all(consistent(d, src[k]) for k in range(K)) and not consistent(d, allobs):
        COUNT["dissonant pair"] += 1
        ok(any(not consistent(d, src[k] + src[l]) for k in range(K) for l in range(K) if k < l),
           "dissonance located at a pair of sources")

    # dilemma: two objectives on the same points with opposite preferences, observed at p and q
    p, q = rng.sample(range(n), 2)
    N = lawvere(n, rng)
    for _ in range(10):
        G1, G2 = nonexp_random(d, n, rng), nonexp_random(N, n, rng)
        o1 = [(p, G1[p]), (q, G1[q])] + [(r, G1[r]) for r in rng.sample(range(n), rng.randint(0, 2))]
        o2 = [(p, G2[p]), (q, G2[q])] + [(r, G2[r]) for r in rng.sample(range(n), rng.randint(0, 2))]
        better1 = U(d, o1, q) < L(d, o1, p)
        better2 = U(N, o2, p) < L(N, o2, q)
        if not (better1 and better2):
            continue
        COUNT["dilemma"] += 1
        for g1 in samples(d, o1, n, rng, 3):
            ok(g1[q] < g1[p], "certBetter_sound (objective 1)")
            for g2 in samples(N, o2, n, rng, 3):
                ok(g2[p] < g2[q], "dilemma: opposite in every pair of worlds")
        # persistence: further consistent observations of both objectives
        m1 = o1 + [(r, G1[r]) for r in range(n) if rng.random() < .5]
        m2 = o2 + [(r, G2[r]) for r in range(n) if rng.random() < .5]
        ok(U(d, m1, q) < L(d, m1, p) and U(N, m2, p) < L(N, m2, q), "certBetter_persists / dilemma")
        # persistence holds for arbitrary further observations too (narrow needs no consistency)
        a1 = o1 + [(rng.randrange(n), rand_val(rng))]
        ok(U(d, a1, q) < L(d, a1, p), "certBetter_persists (arbitrary data)")


for s in range(400):
    run(s)

# Contrast: Specker's triangle as in the explainer. Boolean X, Y, Z; contexts XY, YZ, XZ demanding
# X = Y, Y = Z and X != Z. Every context, and every pair of contexts, has a joint assignment; the three
# together have none. The obstruction is a cycle, not located at a pair of sources.
ctx = [(0, 1, True), (1, 2, True), (0, 2, False)]
sat = lambda cs: any(all((z[i] == z[j]) == eq for i, j, eq in cs) for z in itertools.product([0, 1], repeat=3))
ok(all(sat([c]) for c in ctx), "Specker: each context satisfiable")
ok(all(sat([c, e]) for c, e in itertools.combinations(ctx, 2)), "Specker: every pair satisfiable")
ok(not sat(ctx), "Specker: no global assignment")

print("instances:", COUNT)
for k, v in COUNT.items():
    ok(v > 0, f"case '{k}' occurs in the sample")
print(f"PASS={PASS} FAIL={FAIL}")
raise SystemExit(1 if FAIL else 0)
