"""Independent exact checks of every numbered result. Coded from the statements in the text; Lean is not consulted."""

from __future__ import annotations

import operator
import sys
from collections.abc import Callable, Iterator
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
from random import Random
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sympy as sp

import causal_core as cc
import legal as lg

PASS = FAIL = 0
B: tuple[int, ...] = (0, 1)
rng = Random(20261222)


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + int(ok), FAIL + int(not ok)
    if not ok:
        print("FAIL", name)


def row(n: int, zeros: bool = False) -> tuple[Fr, ...]:
    while True:
        w = [rng.randint(0 if zeros else 1, 6) for _ in range(n)]
        if sum(w):
            return tuple(Fr(v, sum(w)) for v in w)


def kernel(m: int, n: int, zeros: bool = False) -> cc.Kernel:
    return tuple(row(n, zeros) for _ in range(m))


def point(i: int, n: int) -> tuple[Fr, ...]:
    return tuple(Fr(int(i == j)) for j in range(n))


def kernels() -> None:
    for _ in range(60):
        f, g, h = kernel(3, 2, True), kernel(2, 4, True), kernel(4, 3, True)
        check("composite stochastic", cc.is_stochastic(cc.compose(f, g)))
        check("associative", cc.compose(cc.compose(f, g), h) == cc.compose(f, cc.compose(g, h)))
        check("identity", cc.compose(f, (point(0, 2), point(1, 2))) == f)
    grid = [Fr(k, 4) for k in range(5)]
    for i, j in product(grid, repeat=2):
        r = (i, j, 1 - i - j)
        if min(r) >= 0:
            check("deterministic iff commutes with copy", cc.commutes_with_copy((r,)) == (max(r) == 1))
            check("replay agreement", (sum(v * v for v in r) == 1) == (max(r) == 1))


def interventions() -> None:
    sizes = (2, 3, 2)
    for _ in range(12):
        t0 = row(2)
        t1 = {a: row(3) for a in range(2)}
        t2 = {(a, b): row(2) for a in range(2) for b in range(3)}
        ks: list[cc.Mechanism] = [lambda _, v: t0[v], lambda w, v: t1[w[0]][v], lambda w, v: t2[w[0], w[1]][v]]
        p = cc.joint(ks, sizes)
        check("joint total", sum(p.values()) == 1)
        for i, a in ((i, a) for i in range(3) for a in range(sizes[i])):
            q = cc.joint(cc.do(ks, i, a), sizes)
            check("do total", sum(q.values()) == 1)
            for w in p:
                rest = Fr(int(w[i] == a))
                for j in range(3):
                    rest *= ks[j](w[:j], w[j]) if j != i else 1
                check("truncated product", q[w] == rest)
                if w[i] == a:
                    check("weighting", ks[i](w[:i], a) * q[w] == p[w])
            if i:
                check("past unchanged", cc.marginal(q, range(i)) == cc.marginal(p, range(i)))
        for x, y in product(range(3), range(2)):
            truth = cc.prob(cc.joint(cc.do(ks, 1, x), sizes), lambda w: w[2] == y)
            check("back-door", cc.backdoor(p, x, y) == truth)
    for _ in range(12):
        u, f, h = row(3), kernel(3, 2), kernel(2, 2)
        g = {(m, t): row(2) for m in B for t in range(3)}
        ks = [lambda _, v: u[v], lambda w, v: f[w[0]][v], lambda w, v: h[w[1]][v], lambda w, v: g[w[2], w[0]][v]]
        p = cc.joint(ks, (3, 2, 2, 2))
        seen = cc.marginal(p, (1, 2, 3))
        for x, y in product(B, B):
            truth = cc.prob(cc.joint(cc.do(ks, 1, x), (3, 2, 2, 2)), lambda w: w[3] == y)
            check("front-door", cc.frontdoor(seen, x, y) == truth)
    # a zero-probability stratum of Z is harmless; an X value never taken in some stratum is not
    fair: cc.Mechanism = lambda _, v: Fr(1, 2)
    same: Callable[[int], cc.Mechanism] = lambda i: lambda w, v: Fr(int(v == w[i]))
    one = [fair, same(0), same(1)]   # U fair, X = U, Y = X
    two = [fair, same(0), same(0)]   # U fair, X = U, Y = U
    s = (2, 2, 2)
    check("bow: same data", cc.marginal(cc.joint(one, s), (1, 2)) == cc.marginal(cc.joint(two, s), (1, 2)))
    eff = [cc.prob(cc.joint(cc.do(m, 1, 1), s), lambda w: w[2] == 1) for m in (one, two)]
    check("bow: different effects", eff == [Fr(1), Fr(1, 2)])


def bow() -> None:
    """Hidden common cause and no mediator: two strictly positive models, one observed law, two effects."""
    f = lambda w, v: Fr(3 if v == w[0] else 1, 4)
    fair = lambda _, v: Fr(1, 2)
    listens: list[cc.Mechanism] = [fair, f, lambda w, v: bern(Fr(5 if w[1] else 3, 8), v)]
    ignores: list[cc.Mechanism] = [fair, f, lambda w, v: bern(Fr(3 if w[0] else 1, 4), v)]
    laws = [cc.joint(ks, (2, 2, 2)) for ks in (listens, ignores)]
    check("bow: positive", all(p > 0 for law in laws for p in law.values()))
    check("bow: same data", cc.marginal(laws[0], (1, 2)) == cc.marginal(laws[1], (1, 2)))
    effects = [cc.prob(cc.joint(cc.do(ks, 1, 1), (2, 2, 2)), lambda w: w[2] == 1) for ks in (listens, ignores)]
    check("bow: different effects", effects == [Fr(5, 8), Fr(1, 2)])


def kidney() -> None:
    ok = {("A", "s"): (81, 87), ("A", "l"): (192, 263), ("B", "s"): (234, 270), ("B", "l"): (55, 80)}
    n = sum(v[1] for v in ok.values())
    crude = {t: Fr(ok[t, "s"][0] + ok[t, "l"][0], ok[t, "s"][1] + ok[t, "l"][1]) for t in "AB"}
    share = {z: Fr(ok["A", z][1] + ok["B", z][1], n) for z in "sl"}
    adj = {t: sum(share[z] * Fr(*ok[t, z]) for z in "sl") for t in "AB"}
    check("kidney totals", n == 700 and share == {"s": Fr(357, 700), "l": Fr(343, 700)})
    check("kidney crude", crude == {"A": Fr(39, 50), "B": Fr(289, 350)})
    check("kidney strata favor A", all(Fr(*ok["A", z]) > Fr(*ok["B", z]) for z in "sl"))
    check("kidney adjusted", adj == {"A": Fr(634983, 762700), "B": Fr(6231, 8000)})
    check("kidney printed", [round(float(v), 3) for v in (*crude.values(), *adj.values())] == [0.78, 0.826, 0.833, 0.779])
    check("kidney differences", crude["B"] - crude["A"] == Fr(8, 175) and round(float(adj["A"] - adj["B"]), 3) == 0.054)


def smoking() -> None:
    """Front-door benchmark: the observed table printed by Jacobs, Kissinger and Zanasi (Sec. 7), in hundredths."""
    table = dict(zip(product(B, repeat=3), (50, 10, 1, 2, 10, 5, 2, 20)))
    w: cc.Law = {k: Fr(v, 100) for k, v in table.items()}
    check("table total", sum(w.values()) == 1)
    crude = [cc.conditional(w, {2: 1}, {0: x}) for x in B]
    effect = [cc.frontdoor(w, x, 1) for x in B]
    check("smoking crude", crude == [Fr(4, 21), Fr(25, 37)])
    check("smoking effect", effect == [Fr(8783, 34650), Fr(4013, 7400)])
    # back-door twice: S -> T needs no adjustment; T -> C is adjusted for S; then compose
    s_to_t = tuple(tuple(cc.conditional(w, {1: m}, {0: x}) for m in B) for x in B)
    t_to_c = tuple(tuple(cc.backdoor(w, m, y) for y in B) for m in B)
    check("first arrow", s_to_t == ((Fr(20, 21), Fr(1, 21)), (Fr(15, 37), Fr(22, 37))))
    check("second arrow", [r[1] for r in t_to_c] == [Fr(137, 600), Fr(208, 275)])
    chained = cc.compose(s_to_t, t_to_c)
    check("back-door twice", [r[1] for r in chained] == effect)
    # a full model with a hidden cause that reproduces the table; the wire is cut directly
    ps = cc.marginal(w, (0,))
    ks: list[cc.Mechanism] = [
        lambda _, v: ps[(v,)],
        lambda p, v: Fr(int(v == p[0])),
        lambda p, v: s_to_t[p[1]][v],
        lambda p, v: cc.conditional(w, {2: v}, {0: p[0], 1: p[2]}),
    ]
    full = cc.joint(ks, (2, 2, 2, 2))
    check("hidden model reproduces the table", cc.marginal(full, (1, 2, 3)) == w)
    cut = [cc.prob(cc.joint(cc.do(ks, 1, x), (2,) * 4), lambda o: o[3] == 1) for x in B]
    check("surgery agrees", cut == effect)
    # comparison with the printed decimals of the source
    check("source: crude 0.19, 0.68", [round(float(v), 2) for v in crude] == [0.19, 0.68])
    check("source: effect 0.25, 0.54", [round(float(v), 2) for v in effect] == [0.25, 0.54])
    cut_law = [Fr(1, 2) * s_to_t[x][m] * sum(ps[(t,)] * cc.conditional(w, {2: y}, {0: t, 1: m}) for t in B) for x, m, y in product(B, repeat=3)]
    printed = [0.38, 0.11, 0.01, 0.02, 0.16, 0.05, 0.07, 0.22]
    check("source: law after the cut, all but the first entry", [round(float(v), 2) for v in cut_law[1:]] == printed[1:])

    def hundredths(v: Fr) -> int:
        return int(100 * v + Fr(1, 2))  # nearest hundredth, ties up, in exact arithmetic

    check("source: complementary probabilities", [hundredths(1 - v) for v in (*crude, *effect)] == [81, 32, 75, 46])
    check("source: matrix g", [[hundredths(s_to_t[x][m]) for x in B] for m in B] == [[95, 41], [5, 59]])
    comb = [[ps[(t,)] * cc.conditional(w, {2: y}, {0: t, 1: m}) for m in B] for t, y in product(B, repeat=2)]
    check("source: matrix f", [[hundredths(v) for v in row] for row in comb] == [[53, 21], [11, 42], [25, 3], [12, 34]])
    check("source: exactly two ties", [v for row in comb for v in row if (200 * v).denominator == 1 and (100 * v).denominator == 2] == [Fr(21, 40), Fr(21, 200)])
    check("source: last entry 208/925", cut_law[7] == Fr(208, 925))
    check("source: the printed entries sum to 1.02", sum(hundredths(Fr(str(v))) for v in printed) == 102)
    check("source: rounded entries sum to 1.01", sum(hundredths(v) for v in cut_law) == 101)
    check("table 3: difference", Fr(37, 175) - Fr(11, 45) == Fr(-52, 1575))
    check("source: about twice", effect[1] / effect[0] == Fr(2781009, 1299884))
    # the source prints 0.38; the exact value rounds to 0.37, so the printed entry is not a rounding of it
    check("source: first entry", cut_law[0] == Fr(463, 1260) and sum(cut_law) == 1 and round(float(cut_law[0]), 2) == 0.37)
    # the authors' other two tables, from the code their paper links to
    others = {
        (14, 5, 16, 5, 10, 21, 10, 19): ([Fr(1, 4), Fr(2, 3)], [Fr(449, 899), Fr(599, 1197)]),
        (30, 5, 20, 5, 5, 5, 25, 5): ([Fr(1, 6), Fr(1, 4)], [Fr(11, 45), Fr(37, 175)]),
    }
    for cells, (raw, true) in others.items():
        law: cc.Law = {k: Fr(v, 100) for k, v in zip(product(B, repeat=3), cells)}
        check("other tables: crude", [cc.conditional(law, {2: 1}, {0: x}) for x in B] == raw)
        check("other tables: effect", [cc.frontdoor(law, x, 1) for x in B] == true)
    # what the source prints for table 1, entry by entry, against the exact values
    check("source: ratio", Fr(25, 37) / Fr(4, 21) == Fr(525, 148) and round(float(Fr(525, 148)), 1) == 3.5)
    f_exact = [[Fr(21, 40), Fr(21, 100)], [Fr(21, 200), Fr(21, 50)], [Fr(37, 150), Fr(37, 1100)], [Fr(37, 300), Fr(37, 110)]]
    f_print = [[0.53, 0.21], [0.11, 0.42], [0.25, 0.03], [0.12, 0.34]]
    table1: cc.Law = {k: Fr(v, 100) for k, v in zip(product(B, repeat=3), (50, 10, 1, 2, 10, 5, 2, 20))}
    for r, (s, c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        for t in B:
            v = cc.marginal(table1, [0])[(s,)] * cc.conditional(table1, {2: c}, {0: s, 1: t})
            check("source: comb f", v == f_exact[r][t] and abs(float(v) - f_print[r][t]) <= 0.005 + 1e-12)
    check("source: 0.38 is not the recombination of the printed factors", hundredths(Fr("0.95") * (Fr("0.53") + Fr("0.25")) / 2) == 37)
    halves = [hundredths(Fr(g) * sum(Fr(hundredths(Fr(v) / 2), 100) for v in f)) for g, *f in (("0.95", "0.53", "0.25"), ("0.59", "0.21", "0.03"))]
    check("source: with the halves rounded as well, 0.38 for 000 but 0.08 for 110", halves == [38, 8])
    check("table 2: effect small, not zero", Fr(599, 1197) - Fr(449, 899) == Fr(1048, 1076103))
    # a table with a strong association and an effect of exactly zero: Y copies the hidden cause
    zks: list[cc.Mechanism] = [lambda _, v: Fr(1, 2), lambda w, v: Fr(3 if v == w[0] else 1, 4),
                              lambda w, v: Fr(3 if v == w[1] else 1, 4), lambda w, v: Fr(v == w[0])]
    zero = cc.marginal(cc.joint(zks, (2,) * 4), (1, 2, 3))
    check("exact zero", [zero[k] * 32 for k in product(B, repeat=3)] == [9, 3, 3, 1, 1, 3, 3, 9])
    check("exact zero: crude", [cc.conditional(zero, {2: 1}, {0: x}) for x in B] == [Fr(1, 4), Fr(3, 4)])
    check("exact zero: effect", [cc.frontdoor(zero, x, 1) for x in B] == [Fr(1, 2), Fr(1, 2)])


def identification() -> None:
    for _ in range(300):
        obs = [rng.randrange(3) for _ in range(5)]
        tgt = [rng.randrange(3) for _ in range(5)]
        fib = cc.fibers(range(5), lambda m: obs[m], lambda m: tgt[m])
        constant = all(tgt[a] == tgt[b] for a in range(5) for b in range(5) if obs[a] == obs[b])
        rules = any(all(r[obs[m]] == tgt[m] for m in range(5)) for r in product(range(3), repeat=3))
        check("identified iff constant on fibers", rules == constant == all(len(v) == 1 for v in fib.values()))
        coarse = cc.fibers(range(5), lambda m: obs[m] // 2, lambda m: tgt[m])
        check("coarser data, wider set", all(fib[obs[m]] <= coarse[obs[m] // 2] for m in range(5)))
    grid = [Fr(k, 10) for k in range(11)]
    for p, q, s in product(grid, repeat=3):
        cells = (s, p - s, q - s, 1 - p - q + s)
        lo, hi = cc.frechet(p, q)
        check("Frechet range", (min(cells) >= 0) == (lo <= s <= hi))
        check("net effect constant", cells[1] - cells[2] == p - q)
    check("Frechet example", cc.frechet(Fr(7, 10), Fr(4, 10)) == (Fr(1, 10), Fr(4, 10)))
    check("triangle vertices", max((a != b) + (b != c) + (a != c) for a, b, c in product(B, repeat=3)) == 2)


def pick(q: Fr, v: int) -> Fr:
    return q if v else 1 - q


def frontdoor_interval(p: cc.Law) -> tuple[Fr, Fr]:
    """The interval claimed for P(Y=1 | do(X=1)) when the mediator kernel may have zeros."""
    def mass(**fixed: int) -> Fr:
        return cc.prob(p, lambda w: all(w["xmy".index(k)] == v for k, v in fixed.items()))

    def q(x: int, m: int) -> Fr:
        return cc.conditional(p, {2: 1}, {0: x, 1: m})

    if mass(x=1) > 0:
        h = [mass(x=1, m=m) / mass(x=1) for m in B]
        low = sum((h[m] * mass(x=x) * q(x, m) for m in B for x in B), Fr(0))
        return low, low + mass(x=0) * sum((h[m] for m in B if mass(x=0, m=m) == 0), Fr(0))
    if mass(m=0) > 0 and mass(m=1) > 0:
        return min(q(0, 0), q(0, 1)), max(q(0, 0), q(0, 1))
    return Fr(0), Fr(1)


def without_positivity() -> None:
    def rate() -> Fr:
        return rng.choice([Fr(0), Fr(1), Fr(1, 2), Fr(rng.randint(0, 6), 6)])

    seen_wide = seen_point = 0
    for _ in range(400):
        n = rng.randint(1, 3)
        raw = [rng.randint(0, 3) for _ in range(n)]
        raw[0] += 1
        pu = [Fr(v, sum(raw)) for v in raw]
        f, h = [rate() for _ in range(n)], [rate() for _ in B]
        g = {(m, u): rate() for m in B for u in range(n)}
        law: cc.Law = {(x, m, y): sum((pu[u] * pick(f[u], x) * pick(h[x], m) * pick(g[m, u], y) for u in range(n)), Fr(0))
                       for x, m, y in product(B, repeat=3)}
        true = sum((pu[u] * pick(h[1], m) * g[m, u] for u in range(n) for m in B), Fr(0))
        low, high = frontdoor_interval(law)
        check("no positivity: the effect lies in the interval", 0 <= low <= true <= high <= 1)
        seen_wide, seen_point = seen_wide + (low < high), seen_point + (low == high)
        # sharpness: hidden cause equal to X, free entries set to 0 or 1, same observed law, both ends reached
        px = [sum((v for w, v in law.items() if w[0] == x), Fr(0)) for x in B]
        values = set()
        for free in product(B, repeat=5):
            hh = [cc.conditional(law, {1: 1}, {0: x}) if px[x] > 0 else Fr(free[4]) for x in B]
            gg = {(m, x): cc.conditional(law, {2: 1}, {0: x, 1: m}) if px[x] * pick(hh[x], m) > 0 else Fr(free[2 * m + x]) for m in B for x in B}
            again = {(x, m, y): px[x] * pick(hh[x], m) * pick(gg[m, x], y) for x, m, y in product(B, repeat=3)}
            assert again == law
            values.add(sum((px[x] * pick(hh[1], m) * gg[m, x] for x in B for m in B), Fr(0)))
        check("no positivity: both ends are reached", min(values) == low and max(values) == high)
    check("no positivity: both kinds of interval occur", seen_wide > 20 and seen_point > 20)


def differences() -> None:
    def mixed(m: Callable[[Any, Any], Any], a: Any, b: Any, c: Any, d: Any) -> Any:
        return m(b, d) - m(b, c) - m(a, d) + m(a, c)

    x, y = sp.symbols("x y")

    def at(expr: Any, first: Any, second: Any) -> Any:
        return sp.sympify(expr).subs({x: first, y: second}, simultaneous=True)

    for _ in range(12):
        poly: Any = sum(rng.randint(-4, 4) * x**i * y**j for i in range(4) for j in range(4))
        a, b, c, d = (sp.Rational(rng.randint(-6, 6), rng.randint(1, 5)) for _ in range(4))
        whole = sp.integrate(sp.integrate(sp.diff(poly, x, y), (y, c, d)), (x, a, b))
        check("double difference is the double integral", whole == mixed(lambda s, t: at(poly, s, t), a, b, c, d))
        wrong = mixed(lambda s, t: at(poly, s, t), a, b, c, d) - 2 * at(poly, a, c)
        check("the sign of the last corner matters", (wrong == whole) == (at(poly, a, c) == 0))
        q = [Fr(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(5)]
        y0 = {(0, 0): q[0], (0, 1): q[1], (1, 0): q[2], (1, 1): q[3]}
        seen = {**y0, (1, 1): q[4]}
        did = mixed(lambda g, t: seen[g, t], 0, 1, 0, 1)
        check("DiD = effect + untreated mixed difference", did == (q[4] - q[3]) + mixed(lambda g, t: y0[g, t], 0, 1, 0, 1))
        ug, rt = [Fr(rng.randint(1, 9)) for _ in B], [Fr(rng.randint(1, 9)) for _ in B]
        check("product surface", mixed(lambda g, t: ug[g] * rt[t], 0, 1, 0, 1) == (ug[1] - ug[0]) * (rt[1] - rt[0]))
        check("DiD = effect iff parallel trends", (did == q[4] - q[3]) == (q[3] - q[2] == q[1] - q[0]))
        y0[1, 1] = q[2] + q[1] - q[0]
        check("parallel trends suffice", did == q[4] - y0[1, 1])
        cells = {(i, j): Fr(rng.randint(0, 9)) for i in range(5) for j in range(5)}
        cdf = lambda s, t: sum(v for (i, j), v in cells.items() if i <= s and j <= t)
        (i0, i1), (j0, j1) = sorted(rng.sample(range(5), 2)), sorted(rng.sample(range(5), 2))
        inside = sum(v for (i, j), v in cells.items() if i0 < i <= i1 and j0 < j <= j1)
        check("rectangle probability", mixed(cdf, i0, i1, j0, j1) == inside)
    # Card and Krueger (1994), Table 3: columns PA, NJ and the three wage groups; differences as printed, in hundredths
    before = {"pa": 2333, "nj": 2044, "low": 1956, "mid": 2008, "high": 2225}
    after = {"pa": 2117, "nj": 2103, "low": 2088, "mid": 2096, "high": 2021}
    change = {"pa": -216, "nj": 59, "low": 132, "mid": 87, "high": -204}
    gaps = {("nj", "pa"): (-289, -14, 276), ("low", "high"): (-269, 67, 336), ("mid", "high"): (-217, 75, 291)}
    balanced = {"pa": -228, "nj": 47, "low": 121, "mid": 71, "high": -216}
    closed = {"pa": -228, "nj": 23, "low": 90, "mid": 49, "high": -239}
    later = {("nj", "pa"): (275, 251), ("low", "high"): (336, 329), ("mid", "high"): (287, 288)}
    off: list[tuple[str, int, int]] = [("change " + g, change[g], after[g] - before[g]) for g in before]
    off += [(f"before {g}-{h}", v[0], before[g] - before[h]) for (g, h), v in gaps.items()]
    off += [(f"after {g}-{h}", v[1], after[g] - after[h]) for (g, h), v in gaps.items()]
    off += [(f"double {g}-{h}", v[2], after[g] - after[h] - before[g] + before[h]) for (g, h), v in gaps.items()]
    off += [(f"balanced {g}-{h}", v[0], balanced[g] - balanced[h]) for (g, h), v in later.items()]
    off += [(f"closed {g}-{h}", v[1], closed[g] - closed[h]) for (g, h), v in later.items()]
    wrong_cells = {name: (printed, exact) for name, printed, exact in off if printed != exact}
    check("wage table: exactly four cells differ", wrong_cells == {
        "change mid": (87, 88), "double nj-pa": (276, 275), "double mid-high": (291, 292), "balanced low-high": (336, 337)})
    unrounded = {"pa": (23332, 21168), "nj": (20438, 21032), "low": (19560, 20880), "mid": (20084, 20956), "high": (22250, 20210)}

    def rounds_to(value: int, printed: int) -> bool:
        return abs(value - 10 * printed) < 5

    check("wage table: one set of means explains rows 1-3", all(
        rounds_to(u0, before[g]) and rounds_to(u1, after[g]) and rounds_to(u1 - u0, change[g]) for g, (u0, u1) in unrounded.items()) and all(
        rounds_to(unrounded[g][0] - unrounded[h][0], v[0]) and rounds_to(unrounded[g][1] - unrounded[h][1], v[1])
        and rounds_to(unrounded[g][1] - unrounded[h][1] - unrounded[g][0] + unrounded[h][0], v[2]) for (g, h), v in gaps.items()))
    row4 = {"pa": -2280, "nj": 470, "low": 1207, "mid": 710, "high": -2157}
    check("wage table: one set of changes explains row 4", all(rounds_to(row4[g], balanced[g]) for g in row4)
          and all(rounds_to(row4[g] - row4[h], v[0]) for (g, h), v in later.items()))
    check("wage table: double difference", Fr(275, 100) == Fr(11, 4))
    h, k = sp.symbols("h k")
    for _ in range(6):
        poly = sum(rng.randint(-4, 4) * x**i * y**j for i in range(4) for j in range(4))
        ratio = sp.cancel(sp.expand(at(poly, x + h, y + k) - at(poly, x + h, y) - at(poly, x, y + k) + at(poly, x, y)) / (h * k))
        check("quotient tends to the mixed derivative", sp.expand(ratio.subs({h: 0, k: 0}) - sp.diff(poly, x, y)) == 0)
    check("scale", mixed(lambda g, t: 2**g * 3**t, 0, 1, 0, 1) == 2 and sp.expand_log(mixed(lambda g, t: sp.log(2**g * 3**t), 0, 1, 0, 1), force=True).equals(0))


def paths() -> None:
    add: Callable[[Any, Any], Any] = lambda a, b: a + b
    mul: Callable[[Any, Any], Any] = lambda a, b: a * b
    inf = 10**9
    for _ in range(25):
        mats = [[[Fr(rng.randint(0, 3)) for _ in range(3)] for _ in range(3)] for _ in range(4)]
        prod_ = cc.chain_product(mats, add, mul, Fr(0))
        signs = [[[v != 0 for v in r] for r in m] for m in mats]
        reach = cc.chain_product(signs, lambda a, b: a or b, lambda a, b: a and b, False)
        dist = [[[rng.randint(0, 9) for _ in range(3)] for _ in range(3)] for _ in range(4)]
        short = cc.chain_product(dist, min, add, inf)
        for x, y in product(range(3), repeat=2):
            check("sum over routes", prod_[x][y] == cc.path_sum(mats, x, y, add, mul, Fr(0), Fr(1)))
            check("nonzero iff a route exists", (prod_[x][y] != 0) == reach[x][y])
            check("shortest route", short[x][y] == cc.path_sum(dist, x, y, min, add, inf, 0))
    a, b, c = sp.symbols("a b c")
    n = 5
    A: Any = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"w{i}{j}") if j < i else 0)
    total: Any = sum((A**k for k in range(n)), sp.zeros(n))
    check("nilpotent", (A**n).is_zero_matrix is True)
    check("inverse", ((sp.eye(n) - A) * total).expand() == sp.eye(n) and (total * (sp.eye(n) - A)).expand() == sp.eye(n))

    def routes(i: int, j: int) -> Any:
        return sp.Integer(1) if i == j else sum((A[k, i] * routes(k, j) for k in range(i + 1, j + 1)), sp.Integer(0))

    for i, j in product(range(n), repeat=2):
        check("Wright", sp.expand(total[j, i] - (routes(i, j) if i <= j else 0)) == 0)
        cut = A.copy()
        cut[i, :] = sp.zeros(1, n)
        after: Any = sum((cut**k for k in range(n)), sp.zeros(n))
        check("cutting keeps the effect", sp.expand(after[j, i] - total[j, i]) == 0)
    M = sp.Matrix([[0, 0, 0], [b, 0, 0], [a, c, 0]])   # X -> M (b), M -> Y (c), X -> Y (a)
    eff = (sp.eye(3) - M).inv()[2, 0]
    check("direct plus indirect", sp.expand(eff - (a + b * c)) == 0)
    check("cancellation", eff.subs({a: -1, b: 1, c: 1}) == 0)
    g, f = {(x, m): Fr(x * m) for x in B for m in B}, {(x, m): Fr(int(m == x)) for x in B for m in B}
    E = {(x, t): sum(g[x, m] * f[t, m] for m in B) for x in B for t in B}
    check("mediation telescopes", E[1, 1] - E[0, 0] == (E[1, 0] - E[0, 0]) + (E[1, 1] - E[1, 0]))
    check("two indirect effects differ", (E[0, 1] - E[0, 0], E[1, 1] - E[1, 0]) == (0, 1))
    # every entry positive and each step informative, yet the end does not depend on the start
    f3 = ((Fr(1, 2), Fr(1, 4), Fr(1, 4)), (Fr(1, 4), Fr(3, 8), Fr(3, 8)))
    g3 = tuple((1 - q, q) for q in (Fr(1, 2), Fr(1, 4), Fr(3, 4)))
    weights: list[list[list[Any]]] = [[[2, 1]], [[3], [6]]]
    questions: list[tuple[Callable[[Any, Any], Any], Callable[[Any, Any], Any], int, int]] = [
        (operator.add, operator.mul, 0, 12), (min, operator.add, 10**9, 5), (max, min, 0, 2)]
    for plus_, times_, zero_, value in questions:
        check("one graph, four questions", cc.chain_product(weights, plus_, times_, zero_) == [[value]])
    check("positive chain without dependence", cc.compose(f3, g3) == ((Fr(1, 2), Fr(1, 2)),) * 2)


def memory() -> None:
    flip = {t: {h: row(2) for h in product(B, repeat=t)} for t in range(4)}
    law: cc.Law = {(): Fr(1)}
    for t in range(4):
        law = {(*h, v): p * flip[t][h][v] for h, p in law.items() for v in B}
        check("history chain total", sum(law.values()) == 1)
    direct = cc.joint([lambda w, v: flip[len(w)][w][v]] * 4, (2, 2, 2, 2))
    check("history chain is the process", law == direct)
    xor: cc.Law = {(a, b, a ^ b): Fr(1, 4) for a, b in product(B, B)}
    pair = {(i, j): cc.marginal(xor, (i, j)) for i, j in ((0, 1), (1, 2), (0, 2))}
    check("xor pairs independent", all(v == Fr(1, 4) for m in pair.values() for v in m.values()) and all(len(m) == 4 for m in pair.values()))
    half = ((Fr(1, 2),) * 2,) * 2
    check("xor two-step rule holds", cc.compose(half, half) == half)
    check("xor has memory", (cc.conditional(xor, {2: 1}, {0: 1, 1: 1}), cc.conditional(xor, {2: 1}, {1: 1})) == (Fr(0), Fr(1, 2)))
    bias = (Fr(3, 4), Fr(1, 4))
    coins = {w: sum(Fr(1, 2) * sp.prod([b if v else 1 - b for v in w]) for b in bias) for w in product(B, repeat=3)}
    coins = {w: Fr(int(sp.numer(p)), int(sp.denom(p))) if not isinstance(p, Fr) else p for w, p in coins.items()}
    got = (cc.conditional(coins, {2: 1}, {1: 1}), cc.conditional(coins, {2: 1}, {0: 1, 1: 1}), cc.conditional(coins, {2: 1}, {0: 0, 1: 1}))
    check("two coins", got == (Fr(5, 8), Fr(7, 10), Fr(1, 2)))
    for _ in range(20):
        mk: Callable[[int, int], Any] = lambda m, n: sp.Matrix(m, n, lambda i, j: rng.randint(-3, 3))
        A, Bm, C, D, x, h0 = mk(2, 2), mk(2, 3), mk(3, 2), mk(3, 3), mk(2, 1), mk(3, 1)
        xs, h = [x], h0
        for t in range(6):
            predicted = A * xs[t] + sum((Bm * D**k * C * xs[t - 1 - k] for k in range(t)), sp.zeros(2, 1)) + Bm * D**t * h0
            x, h = A * xs[t] + Bm * h, C * xs[t] + D * h
            check("memory kernel", x == predicted)
            xs.append(x)
        # three hidden variables: every later kernel is a combination of the first three (Cayley-Hamilton)
        ker = [Bm * D**k * C for k in range(7)]
        lam = sp.symbols("lam")
        c = sp.Poly(D.charpoly(lam).as_expr(), lam).all_coeffs()
        check("memory determined by first kernels", all(
            ker[k + 3] == -sum((c[3 - r] * ker[k + r] for r in range(3)), sp.zeros(2, 2)) for k in range(4)))
    late = [sp.Matrix([[0, 0, 1]]) * sp.Matrix([[0, 0, 0], [1, 0, 0], [0, 1, 0]]) ** k * sp.Matrix([1, 0, 0]) for k in range(5)]
    check("three kernels are needed", [int(m[0]) for m in late] == [0, 0, 1, 0, 0])


def bern(p: Fr, v: int) -> Fr:
    return p if v else 1 - p


def treatment_over_time() -> None:
    # nodes U, A0, L, A1, Y; no arrow from A0, L or A1 to Y
    ell = {(a, u): Fr(1 + 2 * a + 4 * u, 8) for a in B for u in B}
    ks: list[cc.Mechanism] = [
        lambda _, v: Fr(1, 2),
        lambda _, v: Fr(1, 2),
        lambda w, v: bern(ell[w[1], w[0]], v),
        lambda w, v: bern(Fr(1 + 2 * w[2], 4), v),
        lambda w, v: bern(Fr(1 + 2 * w[0], 4), v),
    ]
    p = cc.joint(ks, (2,) * 5)
    seen = cc.marginal(p, (1, 2, 3, 4))
    crude = {(a, b): cc.conditional(seen, {3: 1}, {0: a, 2: b}) for a in B for b in B}
    check("crude", crude == {(0, 0): Fr(4, 9), (0, 1): Fr(4, 7), (1, 0): Fr(3, 7), (1, 1): Fr(5, 9)})
    strata = {(a, l): cc.conditional(seen, {3: 1}, {0: a, 1: l, 2: 1}) for a in B for l in B}
    check("within strata", strata == {(0, 0): Fr(2, 5), (0, 1): Fr(2, 3), (1, 0): Fr(1, 3), (1, 1): Fr(3, 5)})
    check("strata same for both A1", all(cc.conditional(seen, {3: 1}, {0: a, 1: l, 2: 0}) == v for (a, l), v in strata.items()))
    check("g-formula null", all(cc.g_formula(seen, a, b, 1) == Fr(1, 2) for a in B for b in B))
    for _ in range(10):
        t = {k: Fr(rng.randint(1, 7), 8) for k in product("uela", B, B, B, B)}
        full: list[cc.Mechanism] = [
            lambda _, v: bern(t["u", 0, 0, 0, 0], v),
            lambda _, v: bern(t["e", 0, 0, 0, 0], v),
            lambda w, v: bern(t["l", w[1], w[0], 0, 0], v),
            lambda w, v: bern(t["a", w[1], w[2], 0, 0], v),
            lambda w, v: bern(t["u", w[0], w[1], w[2], w[3]], v),
        ]
        obs = cc.marginal(cc.joint(full, (2,) * 5), (1, 2, 3, 4))
        for a, b in product(B, B):
            truth = cc.prob(cc.joint(cc.do(cc.do(full, 1, a), 3, b), (2,) * 5), lambda w: w[4] == 1)
            check("g-formula", cc.g_formula(obs, a, b, 1) == truth)


def gates() -> None:
    claims, true = range(4), {0, 1}
    for passed in product((False, True), repeat=4):
        sound = all(c in true for c in claims if passed[c])
        leaks = [sum(pi[c] for c in claims if passed[c] and c not in true) for pi in [point(i, 4) for i in claims] + [row(4) for _ in range(5)]]
        check("no prior opens a sound gate", (max(leaks) == 0) == sound)
    grid = [Fr(k, 20) for k in range(1, 21)]
    for al, be in product((Fr(1, 100), Fr(1, 20), Fr(1, 2)), (Fr(1, 2), Fr(4, 5), Fr(1))):
        vals = [cc.false_share(al, be, r) for r in grid]
        check("false share falls with the base rate", all(u > v for u, v in zip(vals, vals[1:])))
        check("false share near one", cc.false_share(al, be, Fr(1, 10**9)) > Fr(999, 1000))
    check("printed example", cc.false_share(Fr(1, 20), Fr(4, 5), Fr(1, 100)) == Fr(99, 115))
    for _ in range(20):
        a, pi, g = row(3), kernel(3, 4), kernel(4, 3)
        p: cc.Law = {(i, c, v): a[i] * pi[i][c] * g[c][v] for i in range(3) for c in range(4) for v in range(3)}
        pc, pac, pcv = cc.marginal(p, (1,)), cc.marginal(p, (0, 1)), cc.marginal(p, (1, 2))
        check("verdict screened off", all(q * pc[(w[1],)] == pac[w[:2]] * pcv[w[1:]] for w, q in p.items()))


def stokes() -> None:
    """Boundary integrals from the coordinate definition; forms of degree r-1 are lists of r coefficient polynomials."""
    def poly(xs: list[Any]) -> Any:
        return sum(rng.randint(-3, 3) * sp.prod([v ** rng.randint(0, 2) for v in xs]) for _ in range(4)) + rng.randint(-3, 3)

    def over(expr: Any, xs: list[Any], a: list[Any], b: list[Any]) -> Any:
        for v, lo, hi in zip(xs, a, b):
            expr = sp.integrate(sp.expand(expr), (v, lo, hi))
        return sp.expand(expr)

    def boundary(w: list[Any], xs: list[Any], a: list[Any], b: list[Any]) -> Any:
        total: Any = sp.Integer(0)
        for i, v in enumerate(xs):
            rest = [xs[:i] + xs[i + 1:], a[:i] + a[i + 1:], b[:i] + b[i + 1:]]
            face = [over(sp.sympify(w[i]).subs(v, end), *rest) for end in (b[i], a[i])]
            total += (-1) ** i * (face[0] - face[1])
        return sp.expand(total)

    def corner_sum(f: Any, xs: list[Any], a: list[Any], b: list[Any]) -> Any:
        return sum((-1) ** (len(xs) - sum(s)) * sp.sympify(f).subs({v: (b if up else a)[i] for i, (v, up) in enumerate(zip(xs, s))}, simultaneous=True)
                   for s in product(B, repeat=len(xs)))

    def walk(p: Any, q: Any, xs: list[Any], a: list[Any], b: list[Any], arrows: tuple[int, int, int, int]) -> Any:
        """Integral of p du + q dv along the bottom, right, top and left edge; +1 is rightward or upward."""
        across = [over(p.subs(xs[1], end), xs[:1], a[:1], b[:1]) for end in (a[1], b[1])]
        upward = [over(q.subs(xs[0], end), xs[1:], a[1:], b[1:]) for end in (b[0], a[0])]
        return sp.expand(arrows[0] * across[0] + arrows[1] * upward[0] + arrows[2] * across[1] + arrows[3] * upward[1])

    for r in (1, 2, 3, 4):
        # the boundary of a boundary: a cube of dimension r+1 is a tuple of free coordinates (None) and fixed ends
        chain: dict[tuple[int | None, ...], int] = {(None,) * (r + 1): 1}
        for _ in range(2):
            faces: dict[tuple[int | None, ...], int] = {}
            for cube, count in chain.items():
                free = [k for k, value in enumerate(cube) if value is None]
                for i, k in enumerate(free):
                    for end in B:
                        key = cube[:k] + (end,) + cube[k + 1:]
                        faces[key] = faces.get(key, 0) + count * (-1) ** i * (2 * end - 1)
            check("faces of a cube", len(faces) == (2 * (r + 1) if len(chain) == 1 else 2 * r * (r + 1)))
            chain = faces
        check("the boundary of a boundary vanishes", not any(chain.values()))
        xs = list(sp.symbols(f"x1:{r + 1}"))
        for _ in range(12 if r < 4 else 4):
            a = [sp.Rational(rng.randint(-4, 2), rng.randint(1, 3)) for _ in xs]
            b = [lo + sp.Rational(rng.randint(1, 5), rng.randint(1, 3)) for lo in a]
            w = [poly(xs) for _ in xs]
            d = sum((-1) ** i * sp.diff(w[i], v) for i, v in enumerate(xs))
            check("Stokes on a box", over(d, xs, a, b) == boundary(w, xs, a, b))
            f = poly(xs) + sp.prod(xs) * rng.randint(1, 4)
            pot = [sp.diff(f, *xs[1:]) if r > 1 else f] + [0] * (r - 1)
            corner = sp.expand(corner_sum(f, xs, a, b))
            step: Any = f
            order = list(range(r))
            rng.shuffle(order)
            for i in order:
                step = sp.expand(step.subs(xs[i], xs[i] + b[i] - a[i]) - step)
            check("iterated differences in any order", sp.expand(step.subs(dict(zip(xs, a)), simultaneous=True)) == corner)
            check("corner sum is the boundary integral", corner == boundary(pot, xs, a, b))
            check("corner sum is the integral of the mixed partial", corner == over(sp.diff(f, *xs), xs, a, b))
            if r == 2:
                # a one-form P du + Q dv has value Q on the vector of coordinate 2 and P on that of coordinate 1
                exact = [sp.diff(f, xs[1]), sp.diff(f, xs[0])]
                check("exact forms integrate to zero", boundary(exact, xs, a, b) == 0)
                check("the other potential", boundary([0, -exact[1]], xs, a, b) == corner)
                check("counterclockwise", walk(w[1], w[0], xs, a, b, (1, 1, -1, -1)) == boundary(w, xs, a, b))
                check("clockwise changes the sign", walk(sp.Integer(0), exact[0], xs, a, b, (-1, -1, 1, 1)) == -corner)
                check("arrows that are not a loop", walk(exact[1], exact[0], xs, a, b, (-1, 1, 1, -1)) == 2 * corner)
            if r == 3:
                eta = [poly(xs) for _ in xs]
                curl = [sp.diff(eta[2], xs[1]) - sp.diff(eta[1], xs[2]), sp.diff(eta[2], xs[0]) - sp.diff(eta[0], xs[2]),
                        sp.diff(eta[1], xs[0]) - sp.diff(eta[0], xs[1])]
                check("exact forms integrate to zero, r = 3", boundary(curl, xs, a, b) == 0)
    u, v, angle = sp.symbols("u v angle", real=True)
    p, q = -v / (u**2 + v**2), u / (u**2 + v**2)
    check("closed", sp.simplify(sp.diff(q, u) - sp.diff(p, v)) == 0)
    circle = {u: sp.cos(angle), v: sp.sin(angle)}
    pulled = sp.simplify(p.subs(circle) * sp.diff(sp.cos(angle), angle) + q.subs(circle) * sp.diff(sp.sin(angle), angle))
    check("not exact: the integral around the circle is 2 pi", sp.integrate(pulled, (angle, 0, 2 * sp.pi)) == 2 * sp.pi)
    square = [sp.Integer(0), sp.Integer(1)]
    step = sp.expand((u + 1) * (v + 1) - (u + 1) * v - u * (v + 1) + u * v)
    check("the drawn square: 1 along one path", over(step, [u, v], square[:1] * 2, square[1:] * 2) == 1)
    check("the drawn square: 0 along the other", sp.diff(u * v, u, v) - sp.diff(u * v, v, u) == 0)
    for _ in range(20):
        f = poly([u, v])
        one = [sp.diff(f, u), sp.diff(f, v)]
        ray = sp.symbols("ray")
        radial = sum(sp.expand(z * g.subs({u: ray * u, v: ray * v}, simultaneous=True)) for z, g in zip((u, v), one))
        potential = sp.integrate(sp.expand(radial), (ray, 0, 1))
        check("closed one-forms on the plane are exact", [sp.expand(sp.diff(potential, z) - g) for z, g in zip((u, v), one)] == [0, 0])
    for _ in range(60):
        n = rng.randint(2, 6)
        weight = [Fr(rng.randint(1, 9)) for _ in range(n)]
        group = [0, 1] + [rng.choice(B) for _ in range(n - 2)]
        y0, y1 = ({(i, t): Fr(rng.randint(-9, 9), rng.randint(1, 4)) for i in range(n) for t in B} for _ in B)
        if rng.random() < 0.4:
            for i in range(n):
                y0[i, 1] = y0[i, 0] + 2

        def mean(g: int, z: Callable[[int], Fr]) -> Fr:
            inside = [i for i in range(n) if group[i] == g]
            return sum((weight[i] * z(i) for i in inside), Fr(0)) / sum((weight[i] for i in inside), Fr(0))

        def double(z: Callable[[int, int], Fr]) -> Fr:
            cell = {(g, t): mean(g, lambda i, t=t: z(i, t)) for g in B for t in B}  # type: ignore[misc]
            return cell[1, 1] - cell[1, 0] - cell[0, 1] + cell[0, 0]

        did, tau = double(lambda i, t: y1[i, t] if group[i] and t else y0[i, t]), mean(1, lambda i: y1[i, 1] - y0[i, 1])
        drift = [mean(g, lambda i: y0[i, 1] - y0[i, 0]) for g in B]
        check("random outcomes: DiD = effect + drift gap", did == tau + double(lambda i, t: y0[i, t]))
        check("random outcomes: equivalence", (did == tau) == (drift[0] == drift[1]) == (double(lambda i, t: y0[i, t]) == 0))


def fit(columns: list[list[Fr]], y: list[Fr]) -> list[Fr]:
    """Exact least squares of y on the columns, from the normal equations."""
    m = sp.Matrix(len(columns), len(columns), lambda i, j: sum(sp.Rational(a * b) for a, b in zip(columns[i], columns[j])))
    v = sp.Matrix([sum(sp.Rational(a * b) for a, b in zip(col, y)) for col in columns])
    return [Fr(int(q.p), int(q.q)) for q in m.LUsolve(v)]


def mediation() -> None:
    for _ in range(40):
        n = rng.randint(4, 7)
        x = [Fr(i * i) for i in range(n)]
        m, y = ([Fr(rng.randint(-9, 9), rng.randint(1, 3)) for _ in range(n)] for _ in B)
        one = [Fr(1)] * n
        a = fit([one, x], m)[1]
        if len({mi - a * xi for mi, xi in zip(m, x)}) == 1:
            continue
        _, direct, b = fit([one, x, m], y)
        check("least squares: total = direct + product", fit([one, x], y)[1] == direct + a * b)
    # fixed x, disturbances symmetric about zero and independent: the two estimates are uncorrelated and unbiased
    x, one, truth = [Fr(0), Fr(1), Fr(2), Fr(4)], [Fr(1)] * 4, (Fr(2, 3), Fr(-1, 2), Fr(3, 5))
    runs = []
    for signs in product((-1, 1), repeat=8):
        m = [truth[0] * xi + s * k for xi, s, k in zip(x, signs[:4], (1, 2, 4, 9))]
        y = [truth[1] * xi + truth[2] * mi + s * k for xi, mi, s, k in zip(x, m, signs[4:], (3, 1, 2, 5))]
        runs.append((fit([one, x], m)[1], fit([one, x, m], y)[2]))
    mean_a, mean_b = (sum((r[k] for r in runs), Fr(0)) / len(runs) for k in B)
    check("both estimates unbiased", (mean_a, mean_b) == (truth[0], truth[2]))
    check("the two estimates are uncorrelated", sum(((p - mean_a) * (q - mean_b) for p, q in runs), Fr(0)) == 0)
    for _ in range(40):
        a, b, direct, q, x0, e, u = (Fr(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(7))
        a = a or Fr(1)
        other = q / a
        same = (direct + a * b - q) * x0 + other * (a * x0 + e) + (u - (other - b) * e)
        check("same outcome, another split", same == direct * x0 + b * (a * x0 + e) + u)
        size = rng.randint(2, 4)
        f = kernel(2, size, True)
        g = [[Fr(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(size)] for _ in B]
        mean = [[sum((gi * fi for gi, fi in zip(g[i], f[j])), Fr(0)) for j in B] for i in B]
        gap = sum(((g[1][k] - g[0][k]) * (f[1][k] - f[0][k]) for k in range(size)), Fr(0))
        check("indirect effects differ by a mixed difference", (mean[1][1] - mean[1][0]) - (mean[0][1] - mean[0][0]) == gap)
        check("direct effects differ by the same", (mean[1][1] - mean[0][1]) - (mean[1][0] - mean[0][0]) == gap)
        v = [Fr(rng.randint(-4, 4)) for _ in range(size)]
        h = Fr(rng.randint(-3, 3))
        shift = sum((vk * (f[1][k] - f[0][k]) for k, vk in enumerate(v)), Fr(0))
        for i in B:
            line = [direct * i + b * vk + h * i * vk for vk in v]
            check("indirect effect with interaction", sum((line[k] * (f[1][k] - f[0][k]) for k in range(size)), Fr(0)) == shift * (b + h * i))


def sobel() -> None:
    def moments(values: list[Fr], p: tuple[Fr, ...]) -> tuple[Fr, Fr]:
        m = sum((v * w for v, w in zip(values, p)), Fr(0))
        return m, sum((v * v * w for v, w in zip(values, p)), Fr(0)) - m * m

    for _ in range(60):
        p, q = row(3), row(4)
        left, right = ([Fr(rng.randint(-6, 6), rng.randint(1, 4)) for _ in r] for r in (p, q))
        (ma, va), (mb, vb) = moments(left, p), moments(right, q)
        products = [s * t for s, t in product(left, right)]
        _, vp = moments(products, tuple(s * t for s, t in product(p, q)))
        check("exact variance of a product", vp == ma**2 * vb + mb**2 * va + va * vb)
        a, b, s, r = (Fr(rng.choice((-1, 1)) * rng.randint(1, 9), rng.randint(1, 4)) for _ in range(4))
        square = a**2 * b**2 / (a**2 * r**2 + b**2 * s**2)
        check("Sobel: reciprocal squares add", 1 / square == 1 / (a / s) ** 2 + 1 / (b / r) ** 2)
        check("Sobel below both ratios", square < min((a / s) ** 2, (b / r) ** 2))
    both = Fr(9, 4)
    check("Sobel misses what both ratios pass", both > 2 and both**4 / (2 * both**2) < 4)
    # moments of S for two independent standard normal ratios, in polar coordinates, against those of N(0, 1/4)
    t, size = sp.symbols("t", real=True), sp.symbols("size", positive=True)
    first: Any = size * sp.cos(t)
    second: Any = size * sp.sin(t)
    for k in range(1, 5):
        length: Any = sp.trigsimp(first**2 + second**2)
        power = sp.simplify((first * second) ** (2 * k) / length**k / size ** (2 * k))
        radial = sp.integrate(size ** (2 * k + 1) * sp.exp(-size**2 / 2), (size, 0, sp.oo))
        check("Sobel at the crossing: moments of N(0, 1/4)", sp.simplify(
            sp.integrate(sp.expand(power), (t, 0, 2 * sp.pi)) / (2 * sp.pi) * radial - sp.factorial2(2 * k - 1) / sp.Integer(4) ** k) == 0)


def designs() -> None:
    for _ in range(40):
        b0, b1, b2, b3, w0, x, w = (Fr(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(7))
        check("centering", b0 + b1 * x + b2 * w + b3 * x * w == b0 + b2 * w0 + (b1 + b3 * w0) * x + b2 * (w - w0) + b3 * x * (w - w0))
        n = rng.randint(2, 6)
        p = row(n)
        taken = [rng.choice(((0, 0), (0, 1), (1, 1))) for _ in range(n)]
        out = [(Fr(rng.randint(-5, 5)), Fr(rng.randint(-5, 5))) for _ in range(n)]
        movers = [i for i in range(n) if taken[i] == (0, 1)]
        if movers:
            top = sum((p[i] * (out[i][taken[i][1]] - out[i][taken[i][0]]) for i in range(n)), Fr(0))
            bottom = sum((p[i] * (taken[i][1] - taken[i][0]) for i in range(n)), Fr(0))
            check("offer ratio = effect on compliers", top / bottom == sum((p[i] * (out[i][1] - out[i][0]) for i in movers), Fr(0)) / sum((p[i] for i in movers), Fr(0)))
    crowd = [(Fr(3, 5), (0, 1), (0, 1)), (Fr(2, 5), (1, 0), (0, 2))]  # weight, treatment by offer, outcome by treatment
    offered = [(sum(w * out_[took[z]] for w, took, out_ in crowd), sum(w * took[z] for w, took, _ in crowd)) for z in B]
    check("defiers can flip the sign", all(out_[1] > out_[0] for _, _, out_ in crowd)
          and (offered[1][0] - offered[0][0]) / (offered[1][1] - offered[0][1]) == -1)
    r, s, budget = sp.symbols("r s budget", real=True)

    def some(*xs: Any) -> Any:
        return sum(rng.randint(-4, 4) * sp.prod([z ** rng.randint(0, 3) for z in xs]) for _ in range(4)) + rng.randint(-4, 4)

    for _ in range(30):
        c = sp.Rational(rng.randint(-3, 3), rng.randint(1, 3))
        m, tau, below, above = (some(r) for _ in range(4))
        y = [sp.expand(m + tau * d) for d in (below, above)]
        jump = [(q[1] - q[0]).subs(r, c) for q in (y, (below, above))]
        check("jump of the outcome", jump[0] == tau.subs(r, c) * jump[1])
        shift = some(r)
        moved = sp.expand(y[1] + shift - y[0]).subs(r, c)
        check("jump with a jump in the untreated mean", moved == tau.subs(r, c) * jump[1] + shift.subs(r, c))
        base = some(r)
        policy: list[Any] = [sp.expand(base + k * (r - c)) for k in (rng.randint(-4, 0), rng.randint(1, 4))]
        surface = some(budget, r)
        slopes: list[Any] = [sp.diff(sp.expand(surface.subs(budget, side)), r).subs(r, c) for side in policy]
        partial = sp.diff(surface, budget).subs({budget: base.subs(r, c), r: c}, simultaneous=True)
        kink = sp.diff(policy[1] - policy[0], r).subs(r, c)
        check("ratio of kinks", sp.simplify((slopes[1] - slopes[0]) / kink - partial) == 0)
        check("a kink has no jump", sp.simplify(surface.subs(budget, policy[1]).subs(r, c) - surface.subs(budget, policy[0]).subs(r, c)) == 0)
        test = sp.expand((1 - r**2) ** 2 * some(r))
        cut = sp.Rational(rng.randint(-9, 9), 10)
        slope = sp.diff(test, r)
        check("weak derivative of the step", -sp.integrate(slope, (r, cut, 1)) == test.subs(r, cut))
        check("weak derivative of the ramp", sp.expand(-sp.integrate(sp.expand((r - cut) * slope), (r, cut, 1)) - sp.integrate(test, (r, cut, 1))) == 0)
        path = some(r)
        level, tilt = rng.randint(-4, 4), rng.randint(-4, 4)

        def side(sign: int, remove: int) -> Any:
            """The branch right (+1) or left (-1) of c, rebuilt from values of the segmented model on that side only."""
            times = [c + sign * sp.Rational(k, 2) for k in range(1, 6)]
            values = [path.subs(r, t) + (level - remove if t > c else 0) + tilt * max(sp.Integer(0), t - c) for t in times]
            return sp.interpolate(list(zip(times, values)), r)

        check("interrupted series: jump = level", (side(1, 0) - side(-1, 0)).subs(r, c) == level)
        check("interrupted series: kink = slope", sp.diff(side(1, level) - side(-1, level), r).subs(r, c) == tilt)
        u = [Fr(rng.randint(-9, 9)) for _ in range(3)]
        if rng.random() < 0.4:
            u[2] = 2 * u[1] - u[0]
        start_, slope_ = fit([[Fr(1)] * 2, [Fr(0), Fr(1)]], u[:2])
        gap = u[2] + level - (start_ + 2 * slope_)
        check("interrupted series, three times", gap == level + (u[2] - u[1]) - (u[1] - u[0]))
        check("three times: right iff the untreated path is a line", (gap == level) == (u[2] - u[1] == u[1] - u[0]))
        # kink in take-up with a varying effect; an untreated mean that agrees left of c and at c but not beyond
        take: list[Any] = [sp.expand(some(r) * (r - c) + 2), sp.expand(some(r) * (r - c) + 2)]
        bends = [sp.diff(f[1] - f[0], r).subs(r, c) for f in ([m + tau * d for d in take], take)]
        check("kink in take-up", bends[0] == tau.subs(r, c) * bends[1])
        far, q_ = c + rng.randint(1, 4), sp.Rational(rng.randint(-9, 9), 2)
        other: Callable[[Any], Any] = lambda v: m.subs(r, v) + (tau.subs(r, far) - q_) / (far - c) * max(sp.Integer(0), v - c)
        check("same data and effect at c, any effect beyond", other(far - 2 * (far - c)) == m.subs(r, 2 * c - far)
              and other(c) == m.subs(r, c) and (m + tau).subs(r, far) - other(far) == q_)


def series() -> None:
    for _ in range(25):
        n, horizon, at = rng.randint(1, 3), 7, rng.randint(0, 3)
        a = sp.Matrix(n, n, lambda i, j: sp.Rational(rng.randint(-3, 3), 7))
        shocks = [sp.Matrix(n, 1, lambda i, j: sp.Rational(rng.randint(-5, 5), 2)) for _ in range(horizon)]
        start, extra = (sp.Matrix(n, 1, lambda i, j: sp.Rational(rng.randint(-5, 5), 3)) for _ in B)
        runs = []
        for bump in B:
            state = [start]
            for t in range(horizon):
                state.append(a * state[-1] + shocks[t] + (extra if bump and t == at else sp.zeros(n, 1)))
            runs.append(state)
        check("state = start + carried shocks", runs[0][horizon] == a**horizon * start + sum((a ** (horizon - 1 - t) * shocks[t] for t in range(horizon)), sp.zeros(n, 1)))
        check("impulse response", all(runs[1][at + 1 + h] - runs[0][at + 1 + h] == a**h * extra for h in range(horizon - at)))
        # row sums of |a| are at most 9/7, so check the finite identity, and the limit for a/2 where they are below 1
        half = a / 2
        partial = sum((half**k for k in range(6)), sp.zeros(n, n))
        check("partial sums of the responses", partial == (sp.eye(n) - half).inv() * (sp.eye(n) - half**6))
        phi, noise, v = (sp.Rational(rng.randint(-6, 6), 7), sp.Rational(rng.randint(0, 9)), sp.Rational(rng.randint(0, 9)))
        limit, gap0 = noise / (1 - phi**2), v - noise / (1 - phi**2)
        for _ in range(5):
            v = phi**2 * v + noise
        check("variance settles", v - limit == phi**10 * gap0)
    leader: list[cc.Mechanism] = [  # Z0, Z1, Y now, X now, Y next
        lambda _, v: Fr(1, 2), lambda _, v: Fr(1, 2),
        lambda w, v: Fr(int(v == w[0])), lambda w, v: Fr(int(v == w[1])), lambda w, v: Fr(int(v == w[1]))]
    law5 = cc.joint(leader, (2,) * 5)
    for y_now, y_next in product(B, repeat=2):
        check("y alone predicts nothing", cc.conditional(law5, {4: y_next}, {2: y_now}) == Fr(1, 2))
        for x_now in B:
            check("x predicts y exactly", cc.conditional(law5, {4: y_next}, {2: y_now, 3: x_now}) == int(y_next == x_now))
            forced = cc.joint(cc.do(leader, 3, x_now), (2,) * 5)
            check("setting x does nothing", cc.marginal(forced, (4,))[(y_next,)] == Fr(1, 2))
    lever: list[cc.Mechanism] = [  # W, X, Y with values -3..3 coded as 0..6 and Y = X + W coded as 0..12
        lambda _, v: Fr(int(v in (2, 4)), 2), lambda w, v: Fr(int(v == 6 - w[0])), lambda w, v: Fr(int(v == w[0] + w[1]))]
    check("thermostat: constant outcome", cc.prob(cc.joint(lever, (7, 7, 13)), lambda w: w[2] == 6) == 1)
    for a_ in range(7):
        moved = cc.marginal(cc.joint(cc.do(lever, 1, a_), (7, 7, 13)), (2,))
        check("thermostat: the lever works", sum((p * (v - 6) for (v,), p in moved.items()), Fr(0)) == a_ - 3)
    for _ in range(40):
        size = rng.randint(2, 3)
        pu, e0 = row(2), row(2)
        ell = [kernel(2, size, True) for _ in B]
        g = [[[row(2, True) for _ in B] for _ in range(size)] for _ in product(B, B)]
        rule = [rng.choice(B) for _ in range(size)]
        # positivity only where the rule needs it: the other treatment, or everything at an unreached z, may have probability 0
        reached = [[any(ell[a][u][z] for u in B) for z in range(size)] for a in B]
        e1 = [[rng.choice((point(rule[z], 2), row(2))) if reached[a][z] else point(1 - rule[z], 2) for z in range(size)] for a in B]
        law = {(a, z, d, y): sum((pu[u] * e0[a] * ell[a][u][z] * e1[a][z][d] * g[2 * a + d][z][u][y] for u in B), Fr(0))
               for a in B for z in range(size) for d in B for y in B}
        for a in B:
            truth = sum((pu[u] * ell[a][u][z] * g[2 * a + rule[z]][z][u][1] for u in B for z in range(size)), Fr(0))
            total = sum((q for key, q in law.items() if key[0] == a), Fr(0))
            read = Fr(0)
            for z in range(size):
                mass = sum((law[a, z, d, y] for d in B for y in B), Fr(0))
                cell = sum((law[a, z, rule[z], y] for y in B), Fr(0))
                read += mass / total * (law[a, z, rule[z], 1] / cell if cell else Fr(0))
            check("a rule that reads the past", read == truth)


def compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    """All ways to write `total` as an ordered sum of `parts` nonnegative integers."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first, *rest)


def monotone_harms(n: int) -> list[frozenset[lg.Acts]]:
    """Every harm on n acts in which no act protects, as the family of the sets of acts that bring it about."""
    order = lg.subsets(range(n))
    out: list[frozenset[lg.Acts]] = []

    def extend(i: int, chosen: frozenset[lg.Acts]) -> None:
        if i == len(order):
            out.append(chosen)
            return
        if not any(order[i] - {x} in chosen for x in order[i]):
            extend(i + 1, chosen)
        extend(i + 1, chosen | {order[i]})

    extend(0, frozenset())
    return out


def one_case() -> None:
    """All laws of (outcome with the conduct, outcome without it) in twelfths, grouped by their two risks."""
    d = 12
    groups: dict[tuple[Fr, Fr], list[tuple[Fr, int, int]]] = {}
    for both, only_with, only_without, _ in compositions(d, 4):
        if both + only_with:
            risks = (Fr(both + only_with, d), Fr(both + only_without, d))
            groups.setdefault(risks, []).append((Fr(only_with, both + only_with), only_with, only_without))
    standards = [Fr(0), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(9, 10)]
    for (p1, p0), laws in groups.items():
        shares = [s for s, _, _ in laws]
        check("sharp range of a but-for cause", (min(shares), max(shares)) == lg.necessity_range(p1, p0))
        check("upper end 1 iff risks add to at most 1", (max(shares) == 1) == (p1 + p0 <= 1))
        check("two risks fix it only at the edges", (len(set(shares)) == 1) == (p0 in (0, 1) or p1 == 1))
        check("some case depends iff risk is raised", all(w for _, w, _ in laws) == (p1 > p0))
        check("no case depends iff at an edge", (not any(w for _, w, _ in laws)) == (p0 == 1))
        for t in standards:
            v = lg.verdict(p1, p0, t)
            check("shown", (v == "shown") == all(s > t for s in shares))
            check("refuted", (v == "refuted") == all(s <= t for s in shares))
            check("nobody protected", all((s > t) == (p0 < (1 - t) * p1) for s, _, w in laws if not w))
        check("nobody protected, value", all(s == 1 - p0 / p1 for s, _, w in laws if not w))
    # every kernel between small sets has the product law on responses
    for _ in range(40):
        f = kernel(3, 3, True)
        law = {r: f[0][r[0]] * f[1][r[1]] * f[2][r[2]] for r in product(range(3), repeat=3)}
        check("product law on responses", sum(law.values()) == 1 and all(
            sum((p for r, p in law.items() if r[x] == y), Fr(0)) == f[x][y] for x in range(3) for y in range(3)))
    # conduct assigned by a coin of any bias, independently of the response
    for _ in range(40):
        e, j = row(2), row(4)
        world = {(x, r): e[x] * j[r] for x in B for r in range(4)}  # r: both, only with, only without, neither
        check("random assignment", world[1, 1] / (world[1, 0] + world[1, 1]) == j[1] / (j[0] + j[1]))


def person_and_time() -> None:
    for _ in range(200):
        groups = [row(4, True) for _ in range(rng.randint(1, 4))]  # both, only with, only without, neither
        weight = row(len(groups))
        mixed = [sum((w * g[k] for w, g in zip(weight, groups)), Fr(0)) for k in range(4)]
        harmed = [w * (g[0] + g[1]) for w, g in zip(weight, groups)]
        if sum(harmed):
            inside = [g[1] / (g[0] + g[1]) if g[0] + g[1] else Fr(0) for g in groups]
            check("evidence splits the share", mixed[1] / (mixed[0] + mixed[1]) == sum((h * s for h, s in zip(harmed, inside)), Fr(0)) / sum(harmed))
        days = {(a, b): p for (a, b), p in zip(product(range(4), repeat=2), row(16, True))}  # dates with and without the act
        for t in range(4):
            found = sum((p for (a, b), p in days.items() if a <= t < b), Fr(0))
            moved = sum((p for (a, b), p in days.items() if a <= t and a != b), Fr(0))
            check("counting up to a date finds at most the moved ones", found <= moved)
    half = Fr(1, 2)
    idle, active = (Fr(1, 10), Fr(0), Fr(0), Fr(9, 10)), (Fr(1, 10), Fr(4, 10), Fr(0), Fr(5, 10))
    whole = [half * a + half * b for a, b in zip(idle, active)]
    check("ratio three, half untouched", (whole[0] + whole[1], whole[0] + whole[2], whole[1] / (whole[0] + whole[1]))
          == (Fr(3, 10), Fr(1, 10), Fr(2, 3)) and active[1] / (active[0] + active[1]) == Fr(4, 5) and idle[1] == 0)


def trial_and_records() -> None:
    """All laws of (conduct, outcome with it, outcome without it) in eighths."""
    d = 8
    cells = list(product(B, repeat=3))
    seen: dict[tuple[int, ...], set[Fr]] = {}
    alone: dict[tuple[int, ...], set[Fr]] = {}
    for w in compositions(d, 8):
        m = dict(zip(cells, w))
        records = tuple(sum(m[x, a, b] for a in B for b in B if (a if x else b) == y) for x, y in ((1, 1), (1, 0), (0, 1), (0, 0)))
        trial = tuple(sum(v for (_, a, b), v in m.items() if (a if arm else b)) for arm in (1, 0))
        if records[0]:
            seen.setdefault(records + trial, set()).add(Fr(m[1, 1, 0], records[0]))
            alone.setdefault(trial, set()).add(Fr(m[1, 1, 0], records[0]))
    for (_, q0), shares in alone.items():
        ends = (Fr(1), Fr(1)) if q0 == 0 else (Fr(0), Fr(0)) if q0 == d else (Fr(0), Fr(1))
        check("the trial alone, about those who chose", (min(shares), max(shares)) == ends)
    for p1, p0, c in product([Fr(k, 6) for k in range(1, 7)], [Fr(k, 6) for k in range(1, 6)], [Fr(k, 10) for k in range(11)]):
        j = {(1, 1): p1 * p0, (1, 0): p1 * (1 - p0), (0, 1): (1 - p1) * p0, (0, 0): (1 - p1) * (1 - p0)}  # independent outcomes
        few = min(j[1, 1], j[1, 0])
        chose = {(1, 1): few * (1 - c), (1, 0): few * c, (0, 1): Fr(0), (0, 0): Fr(0)}  # who comes to the act, by response
        check("every value is possible for those who chose", few > 0 and all(0 <= chose[r] <= j[r] for r in j)
              and sum(j.values()) == 1 and (j[1, 1] + j[1, 0], j[1, 1] + j[0, 1]) == (p1, p0) and chose[1, 0] == c * sum(chose.values()))
    for key, shares in seen.items():
        a11, a10, a01, a00, q1, q0 = key
        want = lg.records_range(Fr(a11, d), Fr(a10, d), Fr(a01, d), Fr(a00, d), Fr(q0, d))
        check("records and trial", (min(shares), max(shares)) == want and a11 <= q1 <= d - a10)
    for rec in compositions(d, 4):
        for q1, q0 in product(range(d + 1), repeat=2):
            if rec[0]:
                possible = rec[0] <= q1 <= d - rec[1] and rec[2] <= q0 <= d - rec[3]
                check("which trials fit which records", possible == ((*rec, q1, q0) in seen))
    lawsuit = lg.records_range(Fr(2, 2000), Fr(998, 2000), Fr(28, 2000), Fr(972, 2000), Fr(14, 1000))
    check("published lawsuit example", lawsuit == (Fr(1), Fr(1)))
    check("the same trial without the records", lg.necessity_range(Fr(16, 1000), Fr(14, 1000)) == (Fr(1, 8), Fr(1)))


def several_acts() -> None:
    """Every way up to four acts can combine, for every set of acts done."""
    for n, count in ((1, 3), (2, 6), (3, 20), (4, 168)):
        families = monotone_harms(n)
        check("number of monotone harms", len(families) == count)
        for family in families:
            harm: lg.Harm = family.__contains__
            for done in lg.subsets(range(n)):
                if not harm(done):
                    continue
                branches = lg.minimal_sufficient(harm, done)
                each, some = lg.but_for(harm, done), lg.ness(harm, done)
                check("harm is an or of ands", all(harm(s) == any(m <= s for m in branches) for s in lg.subsets(done)))
                check("but-for: in every branch", each == frozenset(i for i in done if all(i in m for m in branches)))
                check("necessary element: in some branch", some == frozenset(i for i in done if any(i in m for m in branches)))
                check("but-for implies the other test", each <= some)
                check("some act is a necessary element", bool(some) == (not harm(frozenset())))
                check("tests agree iff one branch", (each == some) == (len(branches) == 1))
                check("enough alone", all(i in some for i in done if harm(frozenset({i})) and not harm(frozenset())))
    two, three = frozenset({0, 1}), frozenset({0, 1, 2})
    check("two fires", lg.but_for(bool, two) == frozenset() and lg.ness(bool, two) == two)
    majority: lg.Harm = lambda s: len(s) >= 2
    check("any two of three", lg.but_for(majority, three) == frozenset() and lg.ness(majority, three) == three)
    together: dict[lg.Acts, int] = {s: int(bool(s)) for s in lg.subsets(two)}
    race: dict[lg.Acts, int] = {s: 1 if 0 in s else 2 * int(1 in s) for s in lg.subsets(two)}
    check("same house, same ruin", all(bool(together[s]) == bool(race[s]) for s in together))
    check("at time 1, arriving together", lg.ness(lambda s: together[s] == 1, two) == two)
    check("at time 1, the second late", lg.ness(lambda s: race[s] == 1, two) == frozenset({0}))
    for v in product(range(4), repeat=3):
        for s in lg.subsets(range(3)):
            part = sum(v[r] for r in s)
            check("scope is part of the whole", part <= sum(v) and (part == sum(v)) == all(v[r] == 0 for r in range(3) if r not in s))
    for n in (2, 3):
        for s in lg.subsets(range(n)):
            if 0 < len(s) < n:
                parts = {c: {sum(v[r] for r in s) for v in compositions(c, n)} for c in range(9)}
                check("a given total leaves every part open", all(found == set(range(c + 1)) for c, found in parts.items()))
                by_risks: dict[tuple[int, int], set[int]] = {}
                for both, only_with, only_without, _ in compositions(8, 4):
                    by_risks.setdefault((both + only_with, both + only_without), set()).update(parts[only_with])
                check("two risks bound the part from above only", all(
                    found == set(range(min(q1, 8 - q0) + 1)) for (q1, q0), found in by_risks.items()))
    for n in (2, 3, 4):
        for v in compositions(12, n + 1):  # v[i]: person i alone did it; the last entry: none of them
            check("at most one is more probable than one half", sum(2 * k > 12 for k in v[:n]) <= 1)
    check("one of two for certain, and neither probable", [v for v in compositions(12, 2) if all(2 * k <= 12 for k in v)] == [(6, 6)])


def law_of_claim(q: list[Fr], c: Fr) -> dict[tuple[int, ...], Fr]:
    """A law on patterns with P(element i) = q[i] and P(all) = c, built by moving mass, one element at a time.

    Start from c on "all hold" and spread the doubts of each element over [0, 1 - c], wrapping around: cut the interval at the
    ends of the arcs on which some element fails; the arcs must cover it, which is possible exactly when the doubts add up to
    at least 1 - c and none is larger.
    """
    n, rest = len(q), 1 - c
    law: dict[tuple[int, ...], Fr] = {(1,) * n: c}
    if rest == 0:
        return law
    arcs, start = [], Fr(0)
    for x in q:
        arcs.append((start, 1 - x))
        start = (start + 1 - x) % rest
    cuts = sorted({Fr(0), rest} | {a for a, _ in arcs} | {(a + d) % rest for a, d in arcs})
    for left, right in zip(cuts, cuts[1:]):
        mid = (left + right) / 2
        holds = tuple(int(not (mid - a) % rest < d) for a, d in arcs)
        law[holds] = law.get(holds, Fr(0)) + right - left
    return law


def readings() -> None:
    """"Each element is more probable than the standard": nested, step by step, separately."""
    for n, d in ((2, 12), (3, 8), (4, 6)):
        for w in compositions(d, n + 1):  # w[k]: the first k elements hold and the next one fails
            nested = [sum(w[k:]) for k in range(1, n + 1)]
            for t in (Fr(1, 4), Fr(1, 2), Fr(3, 4)):
                check("nested elements: each meets the standard iff the claim does",
                      all(Fr(q, d) > t for q in nested) == (Fr(nested[-1], d) > t) and nested[-1] == min(nested))
    grid = [Fr(k, 10) for k in range(11)]
    for n in (1, 2, 3):
        for given in product(grid, repeat=n):
            law: dict[tuple[int, ...], Fr] = {}
            for a in product(B, repeat=n):  # element i holds with probability given[i] if the earlier ones do, else surely
                p = Fr(1)
                for i, hold in enumerate(a):
                    q = given[i] if all(a[:i]) else Fr(1)
                    p *= q if hold else 1 - q
                law[a] = p
            for t in (Fr(0), Fr(1, 2), Fr(4, 5)):
                if min(given) > t:
                    check("step by step", sum(law.values()) == 1 and law[(1,) * n] > lg.guaranteed(n, t)[1])
    for n in range(1, 7):
        for t in (Fr(0), Fr(1, 2), Fr(2, 3), Fr(9, 10)):
            near = t + (1 - t) / 10**6
            nest, step, alone = lg.guaranteed(n, t)
            check("no guarantee is too small", nest < near < nest + Fr(1, 10**5) and step < near**n < step + Fr(1, 10**4)
                  and alone <= lg.claim_range([near] * n)[0] < alone + Fr(1, 10**4))
    for n in range(1, 6):
        for t in (Fr(0), Fr(1, 2), Fr(2, 3), Fr(9, 10)):
            q = t + (1 - t) / 10**6
            coins = {a: q ** sum(a) * (1 - q) ** (n - sum(a)) for a in product(B, repeat=n)}  # independent, each with probability q
            first = [sum((p for a, p in coins.items() if all(a[:k])), Fr(0)) for k in range(n + 1)]
            check("independent elements meet the condition and reach the bound", first == [q**k for k in range(n + 1)]
                  and all(first[k + 1] > t * first[k] for k in range(n)) and t**n < first[n] < t**n + Fr(1, 10**4))
    check("more likely than not, twice and five times",
          [lg.guaranteed(n, Fr(1, 2)) for n in (2, 5)] == [(Fr(1, 2), Fr(1, 4), Fr(0)), (Fr(1, 2), Fr(1, 32), Fr(0))])


def elements() -> None:
    """All joint laws of up to three yes/no elements, on a grid."""
    for n, d in ((1, 6), (2, 6), (3, 5)):
        atoms = list(product(B, repeat=n))
        joint: dict[tuple[int, ...], set[int]] = {}
        for w in compositions(d, len(atoms)):
            each = tuple(sum(v for v, a in zip(w, atoms) if a[i]) for i in range(n))
            joint.setdefault(each, set()).add(sum(v for v, a in zip(w, atoms) if all(a)))
        for each, whole in joint.items():
            lo, hi = lg.claim_range([Fr(q, d) for q in each])
            check("sharp range of a claim", (Fr(min(whole)), Fr(max(whole))) == (lo * d, hi * d))
    for n in range(1, 9):
        for t in (Fr(0), Fr(1, 2), Fr(2, 3), Fr(9, 10), Fr(1)):
            q = lg.enough_each(n, t)
            check("the standard each element needs", lg.claim_range([q] * n)[0] == t)
            check("and no less", q == 0 or lg.claim_range([q - Fr(1, 1000)] * n)[0] < t or t == 0)
    # unequal elements: build a law for values from one end of the range to the other
    for n in (2, 3, 4, 5):
        for _ in range(12):
            odds = [Fr(rng.randint(0, 12), 12) for _ in range(n)]
            least, most = lg.claim_range(odds)
            for k in range(5):
                c = least + (most - least) * Fr(k, 4)
                found = law_of_claim(odds, c)
                check("a law for each value in the range", sum(found.values()) == 1 and min(found.values()) >= 0
                      and all(sum((p for a, p in found.items() if a[i]), Fr(0)) == odds[i] for i in range(n))
                      and found.get((1,) * n, Fr(0)) == c)
    for n in (2, 3, 5):
        for k in range(1, 21):
            t = Fr(k, 20)
            check("certainty is the only standard that passes on", (lg.claim_range([t] * n)[0] >= t) == (t == 1))
    for k in range(1, 101):
        q = Fr(k, 100)
        check("five equally probable elements", (lg.claim_range([q] * 5)[0] > Fr(1, 2)) == (q > Fr(9, 10)))
    check("one of five may stay below", lg.claim_range([Fr(1)] * 4 + [Fr(3, 5)])[0] == Fr(3, 5))
    check("two elements", lg.enough_each(2, Fr(1, 2)) == Fr(3, 4) and lg.claim_range([Fr(3, 5)] * 2) == (Fr(1, 5), Fr(3, 5)))
    readings()
    for _ in range(400):
        n = rng.randint(1, 5)
        yes = [set(rng.sample(range(12), rng.randint(9, 12))) for _ in range(n)]
        check("nine of twelve on each question", len(set(range(12)).intersection(*yes)) >= 12 - 3 * n)
    blocks = [{k for k in range(12) if k % 4 != i} for i in range(4)]
    check("three or none", [len(set.intersection(*blocks[:n])) for n in (1, 2, 3, 4)] == [9, 6, 3, 0])
    check("five elements", (lg.enough_each(5, Fr(1, 2)), lg.enough_each(5, Fr(0))) == (Fr(9, 10), Fr(4, 5)))
    check("five independent at 3/5", Fr(3, 5) ** 5 == Fr(243, 3125) and Fr(243, 3125) < Fr(1, 12))
    check("five at 3/5, any dependence", lg.claim_range([Fr(3, 5)] * 5) == (Fr(0), Fr(3, 5)))


for section in (kernels, interventions, bow, kidney, smoking, identification, without_positivity, differences, stokes, paths, memory, treatment_over_time, mediation, sobel, designs, series, gates, one_case, person_and_time, trial_and_records, several_acts, elements):
    section()
print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(int(FAIL > 0))
