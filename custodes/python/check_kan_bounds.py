"""Independent exact check of Custodes/Inference/KanBounds.lean on random finite Lawvere spaces.

Values in [0, inf] are Fractions or INF; a - b is truncated subtraction. For each random instance:
an asymmetric metric (shortest-path closure of random weights, some infinite), consistent data
(restriction of a random nonexpansive function), and admissible extensions sampled by extending to
extra points and taking the left Kan extension. Checks every theorem in the Lean file, plus the
claims of the Kan-extension poster that can be checked. Prints PASS/FAIL counts.
"""
import itertools
import random
from collections.abc import Callable, Sequence
from fractions import Fraction as Fr

# A value in [0, inf]: an exact Fraction (or int), or INF. float covers both int and the float INF.
Val = Fr | float
Metric = list[list[Val]]

INF = float("inf")
npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


def add(a: Val, b: Val) -> Val:
    """Addition on [0, inf], INF absorbing. Contract: commutative, an upper bound of both arguments,
    INF exactly when an argument is INF, and exact (subtracting b back gives a) when finite.

    pre: a == INF or (isinstance(a, (Fr, int)) and a >= 0)
    pre: b == INF or (isinstance(b, (Fr, int)) and b >= 0)
    post: __return__ == add(b, a)
    post: a <= __return__ and b <= __return__
    post: (__return__ == INF) == (a == INF or b == INF)
    post: __return__ == INF or __return__ - b == a
    """
    return INF if INF in (a, b) else a + b


def sub(a: Val, b: Val) -> Val:  # truncated subtraction on [0, inf]
    """Truncated subtraction on [0, inf]. Contract: it lies in [0, a]; it is the least c with
    a <= c + b (the adjunction of the Lawvere quantale); it is 0 exactly when a <= b.

    pre: a == INF or (isinstance(a, (Fr, int)) and a >= 0)
    pre: b == INF or (isinstance(b, (Fr, int)) and b >= 0)
    post: 0 <= __return__ <= a
    post: a <= add(__return__, b)
    post: __return__ == 0 or add(__return__, b) == a
    post: (__return__ == 0) == (a <= b)
    """
    if a == INF:
        return INF if b != INF else 0
    if b == INF:
        return 0
    return max(a - b, 0)


def lawvere(n: int, rng: random.Random) -> Metric:
    d: Metric = [[0 if i == j else (INF if rng.random() < 0.15 else Fr(rng.randint(1, 12), rng.choice([1, 2, 3])))
          for j in range(n)] for i in range(n)]
    for k, i, j in itertools.product(range(n), repeat=3):  # Floyd–Warshall, k outermost
        if add(d[i][k], d[k][j]) < d[i][j]:
            d[i][j] = add(d[i][k], d[k][j])
    return d


def U(d: Metric, pts: Sequence[int], f: Sequence[Val], x: int) -> Val:
    """Upper Kan bound at x: the least f(p) + d(p, x). Its contracts (L <= U on consistent data,
    U = f at observed points) are searched by CrossHair through tools/crosshair_step.py (harness)."""
    return min(add(f[a], d[p][x]) for a, p in enumerate(pts))


def L(d: Metric, pts: Sequence[int], f: Sequence[Val], x: int) -> Val:
    """Lower Kan bound at x: the greatest f(p) - d(x, p). Its contracts (L <= U on consistent data,
    L = f at observed points) are searched by CrossHair through tools/crosshair_step.py (harness)."""
    return max(sub(f[a], d[x][p]) for a, p in enumerate(pts))


def admissible(d: Metric, pts: Sequence[int], f: Sequence[Val], g: Sequence[Val], n: int) -> bool:
    """Is g a nonexpansive extension of the data? Its contract (enclosure: L(x) <= g(x) <= U(x)) is
    searched by CrossHair through tools/crosshair_step.py (harness)."""
    return (all(g[u] <= add(g[v], d[v][u]) for u in range(n) for v in range(n))
            and all(g[p] == f[a] for a, p in enumerate(pts)))


def nonexpansive_random(d: Metric, n: int, rng: random.Random) -> list[Val]:
    # left Kan extension of random values at all points: nonexpansive by construction
    h = [Fr(rng.randint(0, 30), rng.choice([1, 2])) for _ in range(n)]
    return [min(add(h[a], d[a][x]) for a in range(n)) for x in range(n)]


def run(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(3, 7)
    d = lawvere(n, rng)
    ok(all(d[x][x] == 0 for x in range(n)), "reflexive")
    ok(all(d[x][z] <= add(d[x][y], d[y][z]) for x, y, z in itertools.product(range(n), repeat=3)), "triangle")
    G = nonexpansive_random(d, n, rng)
    pts = rng.sample(range(n), rng.randint(1, n - 1))
    f = [G[p] for p in pts]
    ok(all(f[a] <= add(f[b], d[pts[b]][pts[a]]) for a in range(len(pts)) for b in range(len(pts))), "consistent")
    Uf = [U(d, pts, f, x) for x in range(n)]
    Lf = [L(d, pts, f, x) for x in range(n)]
    ok(admissible(d, pts, f, Uf, n), "upper_admissible")
    ok(admissible(d, pts, f, Lf, n), "lower_admissible")
    # sample admissible extensions: extend to one more point within its bounds, then left Kan extend
    gs = [G, Uf, Lf]
    for _ in range(4):
        q = rng.randrange(n)
        lo, hi = Lf[q], Uf[q]
        if hi == INF:
            hi = add(lo, 10)
        v = lo + (hi - lo) * Fr(rng.randint(0, 4), 4) if lo != INF else INF
        pts2, f2 = pts + [q], f + [v]
        gs.append([U(d, pts2, f2, x) for x in range(n)])
    for g in gs:
        ok(admissible(d, pts, f, g, n), "sampled extension admissible")
        ok(all(Lf[x] <= g[x] <= Uf[x] for x in range(n)), "ext_bounds")
    # stability and noise
    eps = Fr(rng.randint(0, 6), 2)
    f2 = [add(v, Fr(rng.randint(0, 6), 2)) if rng.random() < .5 else sub(v, Fr(rng.randint(0, 6), 2)) for v in f]
    if all(a <= add(b, eps) and b <= add(a, eps) for a, b in zip(f, f2)):
        for x in range(n):
            ok(Uf[x] <= add(U(d, pts, f2, x), eps) and U(d, pts, f2, x) <= add(Uf[x], eps), "upper_stable")
            ok(Lf[x] <= add(L(d, pts, f2, x), eps) and L(d, pts, f2, x) <= add(Lf[x], eps), "lower_stable")
    y = [add(v, Fr(rng.randint(0, 2 * int(eps) + 1), 2)) if rng.random() < .5 else sub(v, eps) for v in f]
    if all(a <= add(b, eps) and b <= add(a, eps) for a, b in zip(f, y)):
        for g in gs:
            for x in range(n):
                le = max(sub(sub(y[a], eps), d[x][p]) for a, p in enumerate(pts))
                ue = min(add(add(y[a], eps), d[p][x]) for a, p in enumerate(pts))
                ok(le <= g[x] <= ue, "noisy_bounds")
    # universal properties (lan_universal, ran_universal) and nonexpansiveness for arbitrary data
    fr = [Fr(rng.randint(0, 30), 2) for _ in pts]  # arbitrary, possibly inconsistent data
    Ur = [U(d, pts, fr, x) for x in range(n)]
    Lr = [L(d, pts, fr, x) for x in range(n)]
    def nonexp(g: Sequence[Val]) -> bool:
        return all(g[u] <= add(g[v], d[v][u]) for u in range(n) for v in range(n))
    ok(nonexp(Ur) and nonexp(Lr), "lan_nonexp / ran_nonexp")
    for _ in range(6):
        Gr = nonexpansive_random(d, n, rng)
        ok(all(Gr[x] <= Ur[x] for x in range(n)) == all(Gr[q] <= fr[a] for a, q in enumerate(pts)), "lan_universal")
        ok(all(Lr[x] <= Gr[x] for x in range(n)) == all(fr[a] <= Gr[q] for a, q in enumerate(pts)), "ran_universal")
    # decision
    for x in range(n):
        for tau in [Fr(k, 2) for k in range(0, 70, 3)]:
            verdict = "accept" if tau < Lf[x] else "reject" if Uf[x] < tau else "abstain"
            for g in gs:
                if verdict == "accept":
                    ok(tau < g[x], "decide_sound accept")
                if verdict == "reject":
                    ok(g[x] < tau, "decide_sound reject")
            if verdict == "abstain":
                ok(Lf[x] <= tau <= Uf[x], "abstain_complete")


def main() -> None:
    for s in range(300):
        run(s)

    # Poster checks.
    # Panel 1: d(x,y)=3, d(y,z)=4, d(x,z)=6, d(z,x)=9. Triangle constraint visible: d(x,z) <= d(x,y)+d(y,z).
    panel1: dict[tuple[str, str], int] = {("x", "y"): 3, ("y", "z"): 4, ("x", "z"): 6, ("z", "x"): 9}
    ok(panel1["x", "z"] <= panel1["x", "y"] + panel1["y", "z"], "poster panel 1: d(x,z) <= d(x,y) + d(y,z)")
    ok(panel1["z", "x"] != panel1["x", "z"], "poster panel 1: asymmetry d(z,x) != d(x,z)")
    # Panel 3 as drawn: data (0,1) and (6,3) with the upper envelope rising to 5 at x = 3. Under d = |s - t| every
    # admissible extension is 1-Lipschitz, so g(3) <= f(0) + 3 = 4, and the drawn 1 <= g(3) <= 5 cannot hold.
    d1: Callable[[int, int], int] = lambda s, t: abs(s - t)
    U3 = min(1 + d1(0, 3), 3 + d1(6, 3))
    L3 = max(sub(1, d1(3, 0)), sub(3, d1(3, 6)))
    print(f"poster panel 3 under |s-t| with data f(0)=1, f(6)=3: L(3) = {L3}, U(3) = {U3} (poster draws 1 and 5)")
    POSTER_PANEL3_CONSISTENT = (L3, U3) == (1, 5)
    # Panel 4: the stated bound ||Lan f - Lan g|| <= eps is the stability theorem; L_eps/U_eps match noisy_bounds.

    print(f"PASS={npass} FAIL={nfail}")
    print("POSTER NOTE: panel 3 drawn values reproduced" if POSTER_PANEL3_CONSISTENT else
          "POSTER NOTE: panel 3 as drawn is not reproducible with d = |s - t| (its envelopes have slope 4/3)")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
