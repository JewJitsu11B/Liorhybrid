"""Independent exact check of Custodes/Inference/KanBounds.lean on random finite Lawvere spaces.

Values in [0, inf] are Fractions or INF; a - b is truncated subtraction. For each random instance:
an asymmetric metric (shortest-path closure of random weights, some infinite), consistent data
(restriction of a random nonexpansive function), and admissible extensions sampled by extending to
extra points and taking the left Kan extension. Checks every theorem in the Lean file, plus the
claims of the Kan-extension poster that can be checked. Prints PASS/FAIL counts.

Moderation (Custodes/Inference/Moderation.lean, family F4): the contrast theorems on random pairs of
strata, and an exact re-check of every certificate in python/corpus/moderation that shares no code with
custodes_cert: the claim is re-decided from the data (metric, consistency, both bands, the verdict with
equality at the threshold abstaining), then the reported bounds and verdict are compared. Planted faults
derived from the corpus (verdict flipped, a bound off by one unit, strata swapped, a broken triangle,
inconsistent data) must each be refused for their named reason.

    python python/check_kan_bounds.py                 (everything)
    python python/check_kan_bounds.py cert.json ...   (re-check only these moderation certificates)
"""
import itertools
import json
import random
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as Fr
from pathlib import Path
from typing import cast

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


def contrast(l1: Val, u1: Val, l2: Val, u2: Val, tau: Val) -> str:
    """Moderation.lean's contrast for 'g1(x) exceeds g2(x) by more than tau': accept iff U2 + tau < L1,
    reject iff U1 < L2 + tau, abstain otherwise (equality at the threshold abstains)."""
    if add(u2, tau) < l1:
        return "accept"
    if u1 < add(l2, tau):
        return "reject"
    return "abstain"


def run_contrast(seed: int) -> None:
    """Two strata, each its own Lawvere space on the same points and its own consistent data. Checks
    contrast_accept_sound, contrast_reject_sound and both directions of contrast_abstain_iff on sampled
    admissible pairs, with exact rationals."""
    rng = random.Random(10_000 + seed)
    n = rng.randint(3, 6)
    strata: list[tuple[Metric, list[int], list[Val], list[list[Val]]]] = []
    for _ in range(2):
        d = lawvere(n, rng)
        G = nonexpansive_random(d, n, rng)
        pts = rng.sample(range(n), rng.randint(1, n - 1))
        f = [G[p] for p in pts]
        gs = [G, [U(d, pts, f, x) for x in range(n)], [L(d, pts, f, x) for x in range(n)]]
        strata.append((d, pts, f, gs))
    (d1, p1, f1, gs1), (d2, p2, f2, gs2) = strata
    for x in range(n):
        l1, u1, l2, u2 = L(d1, p1, f1, x), U(d1, p1, f1, x), L(d2, p2, f2, x), U(d2, p2, f2, x)
        for tau in [Fr(k, 2) for k in range(0, 40, 3)] + [sub(l1, u2) if u2 != INF else Fr(0)]:
            v = contrast(l1, u1, l2, u2, tau)
            for g1 in gs1:
                for g2 in gs2:
                    if v == "accept":
                        ok(add(g2[x], tau) < g1[x], "contrast_accept_sound")
                    if v == "reject":
                        ok(g1[x] < add(g2[x], tau), "contrast_reject_sound")
            if v == "abstain":
                # contrast_abstain_iff (->): the pairs (L1, U2) and (U1, L2) are admissible, one on each side
                ok(admissible(d1, p1, f1, gs1[2], n) and admissible(d2, p2, f2, gs2[1], n)
                   and l1 <= add(u2, tau), "contrast_abstain_iff: a pair at or below")
                ok(admissible(d1, p1, f1, gs1[1], n) and admissible(d2, p2, f2, gs2[2], n)
                   and add(l2, tau) <= u1, "contrast_abstain_iff: a pair at or above")
            else:
                # contrast_accept_iff / reject_iff (<-): an invariant answer is decided, never abstained
                ok(not (l1 <= add(u2, tau) and add(l2, tau) <= u1), "contrast verdict iff")


# ---- re-check of the F4 moderation certificates (python/corpus/moderation), sharing no code with
# ---- custodes_cert: every claim is re-decided from the data, then the reported bounds and verdict compared

MOD_SPECS = ("Q.mod_conditional", "Q.mod_contrast")


def as_obj(v: object) -> dict[str, object] | None:
    """v as a JSON object (values unchecked), or None."""
    if not isinstance(v, dict):
        return None
    out: dict[str, object] = {}
    for k, x in cast("dict[object, object]", v).items():
        if not isinstance(k, str):
            return None
        out[k] = x
    return out


def as_arr(v: object) -> list[object] | None:
    """v as a JSON array (elements unchecked), or None."""
    return cast("list[object]", v) if isinstance(v, list) else None


def ext_val(v: object) -> Val:
    """A certificate scalar: "inf" or a canonical rational string."""
    if v == "inf":
        return INF
    if not isinstance(v, str):
        raise ValueError(f"malformed: scalar {v!r} is not a string")
    q = Fr(v)
    if str(q) != v:
        raise ValueError(f"malformed: rational {v!r} not canonical")
    return q


def stratum_of(v: object, n: int) -> tuple[Metric, list[int], list[Val]]:
    obj = as_obj(v)
    if obj is None:
        raise ValueError("malformed: stratum is not an object")
    rows, pts, vals = as_arr(obj.get("d")), as_arr(obj.get("pts")), as_arr(obj.get("vals"))
    if rows is None or len(rows) != n:
        raise ValueError("malformed: d is not n x n")
    d: Metric = []
    for r in rows:
        row = as_arr(r)
        if row is None or len(row) != n:
            raise ValueError("malformed: d is not n x n")
        d.append([ext_val(e) for e in row])
    if pts is None or vals is None or not 1 <= len(pts) == len(vals):
        raise ValueError("malformed: pts and vals")
    ip: list[int] = []
    for x in pts:
        if not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < n:
            raise ValueError("malformed: a point out of range")
        ip.append(x)
    fv = [ext_val(x) for x in vals]
    if any(x == INF or x < 0 for x in fv):
        raise ValueError("malformed: observed values must be finite and nonnegative")
    return d, ip, fv


def metric_reason(d: Metric) -> str | None:
    n = len(d)
    if any(d[x][x] != 0 for x in range(n)) or any(e < 0 for r in d for e in r):
        return "not_a_metric: diagonal or sign"
    for x, y, z in itertools.product(range(n), repeat=3):
        if d[x][z] > add(d[x][y], d[y][z]):
            return f"not_a_metric: d({x},{z}) > d({x},{y}) + d({y},{z})"
    return None


def consistent_reason(d: Metric, pts: Sequence[int], f: Sequence[Val]) -> str | None:
    for a, b in itertools.product(range(len(pts)), repeat=2):
        if f[a] > add(f[b], d[pts[b]][pts[a]]):
            return f"inconsistent: observation {a} exceeds observation {b} plus their distance"
    return None


def recheck(cert: object) -> str | None:
    """None if the certificate's claim holds, else the named reason it is refused."""
    c = as_obj(cert)
    spec = c.get("spec_id") if c is not None else None
    if c is None or spec not in MOD_SPECS:
        return "out_of_scope: not a moderation certificate"
    data = as_obj(c.get("data"))
    if data is None:
        return "malformed: data"
    cond = spec == "Q.mod_conditional"
    try:
        n, x = data.get("n"), data.get("x")
        if not (isinstance(n, int) and isinstance(x, int) and 0 <= x < n):
            return "malformed: n or x"
        tau = ext_val(data.get("tau"))
        if tau == INF or tau < 0:
            return "malformed: tau"
        raw = [data.get("stratum")] if cond else as_arr(data.get("strata"))
        if raw is None or len(raw) != (1 if cond else 2):
            return "malformed: strata"
        strata = [stratum_of(s, n) for s in raw]
        keys = ("L", "U") if cond else ("L1", "U1", "L2", "U2")
        reported = {k: ext_val(data.get(k)) for k in keys}
    except (ValueError, ZeroDivisionError) as e:
        return str(e) if str(e).startswith("malformed") else f"malformed: {e}"
    for d, pts, f in strata:
        why = metric_reason(d) or consistent_reason(d, pts, f)
        if why:
            return why
    # decided from the data alone; the reported numbers are only compared afterwards
    bands = [(L(d, pts, f, x), U(d, pts, f, x)) for d, pts, f in strata]
    if cond:
        lo, hi = bands[0]
        verdict = "accept" if tau < lo else "reject" if hi < tau else "abstain"
        names: dict[str, Val] = {"L": lo, "U": hi}
    else:
        (l1, u1), (l2, u2) = bands
        verdict = contrast(l1, u1, l2, u2, tau)
        names = {"L1": l1, "U1": u1, "L2": l2, "U2": u2}
    for k, v in names.items():
        if reported[k] != v:
            return f"bound_mismatch: {k} reported {data.get(k)}, recomputed {v}"
    if data.get("verdict") != verdict:
        return f"verdict_mismatch: reported {data.get('verdict')!r}, decided {verdict!r}"
    return None


def corrupt(cert: dict[str, object], how: str) -> dict[str, object]:
    """A planted fault: a deep copy of `cert` with one corruption."""
    c = as_obj(json.loads(json.dumps(cert)))
    data = as_obj(c.get("data")) if c is not None else None
    assert c is not None and data is not None
    strata = as_arr(data.get("strata"))
    first = as_obj(strata[0] if strata else data.get("stratum"))
    assert first is not None
    if how == "verdict_to_accept":
        data["verdict"] = "accept"
    elif how == "bound_off_by_one":     # one unit of the denominator on the last reported upper bound
        k = "U2" if "U2" in data else "U"
        q = Fr(str(data[k]))
        data[k] = str(q + Fr(1, q.denominator))
    elif how == "strata_swapped" and strata is not None:
        data["strata"] = list(reversed(strata))
    elif how == "triangle_broken":
        rows = as_arr(first["d"])
        row = as_arr(rows[0]) if rows else None
        assert rows is not None and row is not None
        row[len(rows) - 1] = str(Fr(str(row[len(rows) - 1])) + 1)
    elif how == "inconsistent_value":
        vals = as_arr(first["vals"])
        assert vals is not None
        vals[0] = str(Fr(str(vals[0])) + 100)
    c["data"] = data
    return c


# planted faults: (corpus file, corruption, the named reason the re-check must give)
PLANTED = [("dose_contrast_tie", "verdict_to_accept", "verdict_mismatch"),
           ("dose_cond_tie", "verdict_to_accept", "verdict_mismatch"),
           ("dose_contrast_accept", "bound_off_by_one", "bound_mismatch"),
           ("dose_cond_reject", "bound_off_by_one", "bound_mismatch"),
           ("dose_contrast_accept", "strata_swapped", "bound_mismatch"),
           ("dose_contrast_accept", "triangle_broken", "not_a_metric"),
           ("dose_cond_accept", "inconsistent_value", "inconsistent")]


def check_moderation(paths: Sequence[Path]) -> None:
    for p in paths:
        why = recheck(json.loads(p.read_text()))
        ok(why is None, f"moderation certificate {p.name}: {why}")
    for name, how, want in PLANTED:
        base = CORPUS / f"{name}.json"
        if not base.is_file():
            ok(False, f"planted fault base {name} missing")
            continue
        why = recheck(corrupt(json.loads(base.read_text()), how))
        ok(why is not None and why.startswith(want), f"planted fault {name}/{how}: expected {want}, got {why}")


CORPUS = Path(__file__).resolve().parent / "corpus" / "moderation"


def main() -> None:
    if len(sys.argv) > 1:       # re-check only the given moderation certificates
        check_moderation([Path(a) for a in sys.argv[1:]])
        print(f"PASS={npass} FAIL={nfail}")
        raise SystemExit(1 if nfail else 0)
    for s in range(300):
        run(s)
    for s in range(150):
        run_contrast(s)
    check_moderation(sorted(CORPUS.glob("*.json")))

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
