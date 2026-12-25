"""Independent exact check of Custodes/Inference/Moderation.lean (family F4).

The contrast theorems on random pairs of strata, and an exact re-check of every certificate in
python/corpus/moderation that shares no code with custodes_cert: the claim is re-decided from the data
(metric, consistency, both bands, the verdict with equality at the threshold abstaining), then the reported
bounds and verdict are compared. Planted faults derived from the corpus (verdict flipped, a bound off by one
unit, strata swapped, a broken triangle, inconsistent data) must each be refused for their named reason.
Prints PASS/FAIL counts.

Split from python/check_kan_bounds.py (v0.1.8.1, 18 December 2026), so each re-check script counts one
family: the explainer's Kan figure (255,831 checks) is check_kan_bounds.py alone. The Kan helpers below (ok,
add, sub, lawvere, U, L, admissible, nonexpansive_random) are verbatim copies of check_kan_bounds.py's;
tests/test_moderation.py fails if they drift.

    python python/check_moderation.py                 (everything)
    python python/check_moderation.py cert.json ...   (re-check only these moderation certificates)
"""
import itertools
import json
import random
import sys
from collections.abc import Sequence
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


def once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check_moderation(paths: Sequence[Path]) -> None:
    for p in paths:
        why = recheck(json.loads(p.read_text(), object_pairs_hook=once))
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
    for s in range(150):
        run_contrast(s)
    check_moderation(sorted(CORPUS.glob("*.json")))
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
