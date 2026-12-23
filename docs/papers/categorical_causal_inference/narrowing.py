"""Six cases, four causes: the invented example of the section on rounds, in exact counts.

A world gives each case one cause: the well (W), the stand (S), an unlisted source (O), or another case it caught the
illness from. Chains of infection have no cycles. The answer is the number of cases whose chain starts at the well.
A1, A2, A3 drank from the well and ate at the stand; B1, B2 drank and did not eat there; C did neither.

Two programs that share no code: `worlds` lists every world, `count` counts the worlds of each answer by adding cases to
chains in layers. `python3 narrowing.py` prints the table, compares every number the text quotes, and tries the
statements of the section on random finite cases.
"""
from __future__ import annotations

import itertools
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction

CASES = ("A1", "A2", "A3", "B1", "B2", "C")
SOURCES = ("W", "S", "O")
World = tuple[str, ...]
Finding = Callable[[World], bool]
TOLD = {"list": (177147, 0, 6), "meals": (89424, 0, 6), "dates": (10692, 0, 6), "no other source": (1408, 2, 6),
        "household": (320, 3, 6), "stand clean": (196, 6, 6)}
WITHDRAWN = {"meals": (392, 0, 0), "dates": (882, 0, 0), "no other source": (640, 0, 0), "household": (0, -1, -1),
             "well clean": (320, 3, 6)}
results: Counter[bool] = Counter()


def origin(w: World, i: int) -> str:
    """The source at the start of the chain of case i, or '' when the chain runs in a circle."""
    for _ in range(len(CASES) + 1):
        if w[i] in SOURCES:
            return w[i]
        i = CASES.index(w[i])
    return ""


def worlds() -> list[World]:
    options = [SOURCES + tuple(c for c in CASES if c != x) for x in CASES]
    return [w for w in itertools.product(*options) if all(origin(w, i) for i in range(len(CASES)))]


def answer(w: World) -> int:
    return sum(origin(w, i) == "W" for i in range(len(CASES)))


def cause(w: World, x: str) -> str:
    return w[CASES.index(x)]


FINDINGS: dict[str, Finding] = {
    "meals": lambda w: all(cause(w, x) != "S" for x in ("B1", "B2", "C")) and cause(w, "C") != "W",
    "dates": lambda w: all(cause(w, x) in SOURCES for x in ("B1", "B2")),
    "no other source": lambda w: "O" not in w,
    "household": lambda w: cause(w, "C") not in ("A1", "A2", "A3", "B2"),
    "stand clean": lambda w: "S" not in w,
}


def well_clean(w: World) -> bool:
    return "W" not in w


def check(ok: bool, what: str) -> None:
    results[ok] += 1
    if not ok:
        print("FAIL", what)


def told(ws: list[World]) -> tuple[int, int, int]:
    """How many worlds, the lowest and the highest answer; -1 when no world is left."""
    a = [answer(w) for w in ws] or [-1]
    return len(ws), min(a), max(a)


def count(allowed: dict[str, set[str]]) -> Counter[int]:
    """Worlds per answer, from the allowed causes alone: a world is a source for each root plus a parent for each other
    case, built up from the roots in layers (each layer catches from the layer directly before it)."""
    out: Counter[int] = Counter()

    def grow(placed: dict[str, str], last: tuple[str, ...], rest: tuple[str, ...]) -> None:
        if not rest:
            out[sum(v == "W" for v in placed.values())] += 1
            return
        for n in range(1, len(rest) + 1):
            for layer in itertools.combinations(rest, n):
                for parents in itertools.product(last, repeat=n):
                    if all(p in allowed[x] for x, p in zip(layer, parents, strict=True)):
                        new = placed | {x: placed[p] for x, p in zip(layer, parents, strict=True)}
                        grow(new, layer, tuple(x for x in rest if x not in layer))

    for n in range(1, len(CASES) + 1):
        for roots in itertools.combinations(CASES, n):
            for src in itertools.product(SOURCES, repeat=n):
                if all(s in allowed[x] for x, s in zip(roots, src, strict=True)):
                    grow(dict(zip(roots, src, strict=True)), roots, tuple(x for x in CASES if x not in roots))
    return out


def allowed_after(k: int) -> dict[str, set[str]]:
    al = {x: set(SOURCES) | {c for c in CASES if c != x} for x in CASES}
    if k >= 1:
        al["B1"].discard("S")
        al["B2"].discard("S")
        al["C"] -= {"S", "W"}
    if k >= 2:
        al["B1"] &= set(SOURCES)
        al["B2"] &= set(SOURCES)
    if k >= 3:
        for x in CASES:
            al[x].discard("O")
    if k >= 4:
        al["C"] -= {"A1", "A2", "A3", "B2"}
    if k >= 5:
        for x in CASES:
            al[x].discard("S")
    return al


def cores(ws: list[World], inputs: dict[str, Finding]) -> list[tuple[str, ...]]:
    """All smallest sets of inputs that no world meets."""
    bad: list[tuple[str, ...]] = []
    for n in range(1, len(inputs) + 1):
        for s in itertools.combinations(inputs, n):
            if not any(set(b) <= set(s) for b in bad) and not any(all(inputs[i](w) for i in s) for w in ws):
                bad.append(s)
    return bad


def example() -> None:
    all_w = worlds()
    ws = all_w
    check(told(ws) == TOLD["list"] and count(allowed_after(0)) == Counter(map(answer, ws)), "list")
    print(f"{'list':18s}", *told(ws))
    for k, (name, f) in enumerate(FINDINGS.items(), 1):
        ws = [w for w in ws if f(w)]
        check(told(ws) == TOLD[name], name)
        check(count(allowed_after(k)) == Counter(map(answer, ws)), f"second count after {name}")
        print(f"{name:18s}", *told(ws))
    four = dict(list(FINDINGS.items())[:4])
    left = [w for w in all_w if all(f(w) for f in four.values())]
    check(told([w for w in left if "S" in w]) == (124, 3, 5), "the stand made someone ill")
    one = [w for w in all_w if sum(not f(w) for f in four.values()) <= 1]
    check(told(one) == (13104, 0, 6), "one finding wrong")
    for names in (("no other source",), ("meals", "no other source"), ("dates", "no other source")):
        some = [w for w in all_w if all(FINDINGS[n](w) for n in names)]
        check(told(some)[1:] == (0, 6), "the third round alone, or with one of the first two")
    for least, needs in ((2, {"meals", "dates", "no other source"}), (3, set(four))):
        for name in four:  # "at least 2" or "at least 3" illnesses go back to the well, one finding withdrawn
            seen = {answer(w) >= least for w in all_w if all(f(w) for n, f in four.items() if n != name)}
            check(seen == ({True, False} if name in needs else {True}), f"at least {least}, withdraw {name}")
    five = four | {"well clean": well_clean}
    found = cores(all_w, five)
    check(found == [("meals", "dates", "no other source", "well clean")], "smallest conflict")
    for name in five:
        rest = [w for w in all_w if all(f(w) for n, f in five.items() if n != name)]
        check(told(rest) == WITHDRAWN[name] and bool(rest) == all(name in c for c in found), f"withdraw {name}")
        print(f"withdraw {name:18s}", *told(rest))
    helped = [Fraction(7, 10) - s for s in (max(Fraction(0), Fraction(7, 10) + Fraction(2, 5) - 1), Fraction(2, 5))]
    check(helped == [Fraction(3, 5), Fraction(3, 10)], "helped, 7/10 against 2/5")


def sign0(g: random.Random, n: int) -> set[int]:
    return {w for w in range(n) if g.random() < 0.6}


def instance(g: random.Random) -> None:
    """One random case: at most 7 worlds, at most 5 findings, a list, an answer and a record."""
    n, k = g.randint(1, 7), g.randint(1, 5)
    world = range(n)
    pick = [g.choice((0.3, 0.6, 0.85)) for _ in range(k)]
    finding = [{w for w in world if g.random() < q} for q in pick]
    first = {w for w in world if g.random() < 0.8}
    theta, record = [g.randint(0, 3) for _ in world], [g.randint(0, 2) for _ in world]
    left = [first]
    for c in finding:
        left.append(left[-1] & c)
    for a, b in itertools.pairwise(left):
        if b:
            lo, hi = [min(theta[w] for w in s) for s in (a, b)], [max(theta[w] for w in s) for s in (a, b)]
            check(lo[0] <= lo[1] <= hi[1] <= hi[0], "bounds")
        check(({theta[w] for w in b} == {theta[w] for w in a}) == all(any(theta[v] == theta[w] for v in b) for w in a), "range")
    order = g.sample(finding, k)
    check(first.intersection(*order, finding[0]) == left[-1], "order, and one finding twice")
    longer = first | {w for w in world if g.random() < 0.5}
    check(left[-1] <= longer.intersection(*finding), "a longer list")
    check(all(theta[w] in {theta[v] for v in left[-1]} for w in first if all(w in c for c in finding)), "the truth survives")
    check((not left[-1]) == all(any(w not in c for c in finding) for w in first), "nothing left")

    def fits(s: frozenset[int]) -> bool:
        return any(all(w in finding[i] for i in s) for w in world)

    def subsets(s: frozenset[int]) -> list[frozenset[int]]:
        return [frozenset(c) for r in range(len(s) + 1) for c in itertools.combinations(sorted(s), r)]

    every = subsets(frozenset(range(k)))
    smallest = [s for s in every if not fits(s) and all(fits(u) for u in subsets(s) if u != s)]
    for d in every:
        check(fits(frozenset(range(k)) - d) == all(s & d for s in smallest), "withdrawal")
    q = {w for w in world if g.random() < 0.5}

    def shows(s: frozenset[int], what: set[int]) -> bool:
        return fits(s) and all(w in what for w in world if all(w in finding[i] for i in s))

    full, no = frozenset(range(k)), set(world) - q
    for d in every:
        rest = full - d
        if fits(rest):
            check(shows(rest, q) == any(shows(s, q) for s in every if not s & d), "support without the withdrawn")
            both = len({w in q for w in world if all(w in finding[i] for i in rest)}) == 2
            check([shows(rest, q), shows(rest, no), both].count(True) == 1, "three states")
        check(not (shows(full, q) and shows(rest, no)), "a withdrawal refutes nothing")
    k1, k2, r1, r2 = g.choice(every), g.choice(every), q | sign0(g, n), q | sign0(g, n)
    if shows(k1, r1) and shows(k2, r2) and fits(k1 | k2):
        check(shows(k1 | k2, r1 & r2), "dependencies add up")
    wrong = {w: sum(w not in c for c in finding) for w in world}
    for r in range(k + 1):
        tolerant = {w for w in first if wrong[w] <= r}
        union = {w for d in every if len(d) <= r for w in first if all(w in finding[i] for i in range(k) if i not in d)}
        check(tolerant == union, "tolerance is a union of withdrawals")
        check({theta[w] for w in first if wrong[w] <= r} <= {theta[w] for w in union}, "the truth survives r errors")
        more = {w for w in first if wrong[w] <= r + 1}
        fewer = {w for w in first if sum(w not in c for c in finding[:-1]) <= r}
        check(tolerant <= more and tolerant <= fewer and (r < k or tolerant == first), "tolerance, order of the sets")
    if first:
        levels = [bool({w for d in every if len(d) <= r for w in first if all(w in finding[i] for i in full - d)}) for r in range(k + 1)]
        check(levels[k] and levels.index(True) == min(wrong[w] for w in first), "the least tolerance")
    check({w for w in first if wrong[w] == 0} == left[-1], "no tolerance")
    h = left[g.randint(0, k)]
    seen = {v: {w for w in h if record[w] == v} for v in range(3)}
    check(all(not s or s == h for s in seen.values()) == (len({record[w] for w in h}) <= 1), "silent record")
    check(sum(map(len, seen.values())) == len(h), "partition")
    check(all(len({theta[w] for w in s}) <= 1 for s in seen.values())
          == all(theta[v] == theta[w] for v in h for w in h if record[v] == record[w]), "settling record")
    claim = {w for w in world if g.random() < 0.5}
    sign = {w for w in world if record[w] == 1}
    check((not (h - sign) & claim) == (h & claim <= sign), "needed sign")
    check((h & sign <= claim) == all(w not in sign for w in h - claim), "telling sign")
    weight = [Fraction(g.randint(0, 5)) for _ in world]
    e, f = claim | sign, claim | {w for w in world if g.random() < 0.5}

    def total(s: set[int]) -> Fraction:
        return sum((weight[w] for w in s), Fraction(0))

    if total(e & f) > 0:
        before, after = total(claim) / total(e), total(claim) / total(e & f)
        check(before <= after, "support")
        check((before < after) == (total(claim) > 0 and total(e & f) < total(e)), "support, strict")
        rival = {w for w in e & f if g.random() < 0.5}
        check(after * total(rival & e) / total(e) == total(rival & e & f) / total(e & f) * before, "a shared element leaves the ratio")
    cells = [Fraction(g.randint(0, 5)) for _ in range(4)]
    if sum(cells) > 0:
        both_, gain, harm, _ = (c / sum(cells) for c in cells)
        p, q0, most = both_ + gain, both_ + harm, harm + Fraction(g.randint(0, 3), 10)
        check(p - q0 <= gain <= p - q0 + most and (harm > 0 or gain == p - q0), "at most a share harmed")


def score(weights: Callable[[int], Fraction], misfits: list[Fraction]) -> Fraction:
    """The newest misfit first; the one of n rounds ago has weight weights(n)."""
    return sum((weights(n) * a for n, a in enumerate(misfits)), Fraction(0))


def memory(g: random.Random) -> None:
    """The statements on files, carried findings and fading."""
    two = [frozenset(s) for s in ((), (0,), (1,), (0, 1))]
    pairs: dict[tuple[frozenset[int], frozenset[int]], set[frozenset[int]]] = {}
    for a, b in itertools.product(two, two):
        pairs.setdefault((a & b, a), set()).add(b)
    check(any(len(v) > 1 for v in pairs.values()), "the worlds left forget")
    same, other = {(p, p) for p in (0, 1)}, {(p, 1 - p) for p in (0, 1)}
    present = [{q for _, q in s} for s in (same, other)]
    late = [{q for p, q in s if p == 1} for s in (same, other)]
    check(present[0] == present[1] and late == [{1}, {0}], "late finding")

    def said(before: tuple[int, ...], _: int) -> set[int]:
        return {w for w in (0, 1) if all(w == q for q in before)}

    check(said((), 1) & said((1,), 0) == {1} and said((), 0) & said((0,), 1) == {0}, "order")
    short, claim = {0}, {1}  # nothing left: in world 1 only the list is wrong, in world 0 only the finding
    check(not short & claim and 1 in claim - short and 0 in short - claim, "an empty list does not say which")
    for m in range(1, 7):  # m inputs: input i leaves out world i
        check(not any(all(w != i for i in range(m)) for w in range(m)), "together a conflict")
        check(all(any(all(w != i for i in range(m) if i != j) for w in range(m)) for j in range(m)), "each smaller group fits")
    files = [({1}, {1}), ({1}, {0, 1})]  # the same first input, the same world left, the same conclusion {1}
    check([a & b for a, b in files] == [{1}, {1}] and [b <= {1} for _, b in files] == [True, False] and bool(files[1][1] & {1}),
          "the result does not say what it rests on")
    half, slow = Fraction(1, 2), lambda n: Fraction(1, n + 1)
    one, two_ = [Fraction(0), Fraction(1)], [half, Fraction(0)]
    check([score(slow, one), score(slow, two_)] == [half, half], "equal now")
    check([score(slow, [Fraction(0), *m]) for m in (one, two_)] == [Fraction(1, 3), Fraction(1, 4)], "different next")
    for _ in range(3000):
        n, k = g.randint(1, 6), g.randint(1, 4)
        h = {w for w in range(n) if g.random() < 0.8}
        f1 = [{w for w in range(n) if g.random() < 0.6} for _ in range(k)]
        f2 = [c if g.random() < 0.6 else {w for w in range(n) if w in c or w not in h} if g.random() < 0.5
              else {w for w in range(n) if g.random() < 0.6} for c in f1]
        drops = [d for m in range(k + 1) for d in itertools.combinations(range(k), m)]
        alike = all(h.intersection(*(c for i, c in enumerate(f1) if i not in d))
                    == h.intersection(*(c for i, c in enumerate(f2) if i not in d)) for d in drops)
        check(alike == all(h & a == h & b for a, b in zip(f1, f2, strict=True)), "file")
        to = [g.randint(0, n) for _ in range(n)] if g.random() < 0.7 else g.sample(range(n), n)
        subsets = [{w for w in range(n) if m >> w & 1} for m in range(1 << n)]
        if n <= 4:
            equal = True
            for s, u in itertools.product(subsets, subsets):
                joined, apart = {to[w] for w in s & u}, {to[w] for w in s} & {to[w] for w in u}
                equal = equal and joined == apart
                if not joined <= apart:
                    check(False, "carry")
            check(equal == (len(set(to)) == n), "carrying loses nothing")
        q, r = Fraction(g.randint(0, 6), 5), Fraction(g.randint(0, 5), 5)
        misfits = [Fraction(g.randint(0, 5), 5) for _ in range(g.randint(0, 6))]
        check(score(lambda m: q**m, [r, *misfits]) == r + q * score(lambda m: q**m, misfits), "geometric fading")
        fade = [Fraction(1)] + [Fraction(g.randint(0, 4), 4) for _ in range(4)]
        off = [m for m in range(4) if fade[m + 1] != fade[1] * fade[m]]
        check((not off) == all(fade[m] == fade[1]**m for m in range(5)), "geometric or not")
        if off:  # two files with the same score and, after a finding that both fit, different ones
            old, new = [Fraction(0)] * off[0] + [Fraction(1)], [fade[off[0]]]
            check(score(lambda m: fade[m], old) == score(lambda m: fade[m], new), "same score")
            check(score(lambda m: fade[m], [Fraction(0), *old]) != score(lambda m: fade[m], [Fraction(0), *new]), "next score")
        zero_one = [Fraction(g.randint(0, 1)) for _ in range(6)]
        check(score(lambda _: Fraction(1), zero_one) == zero_one.count(Fraction(1)), "no fading counts misfits")


def compose(steps: Sequence[Sequence[int]], n: int) -> list[int]:
    """Where each world ends if the steps are taken from left to right."""
    out = list(range(n))
    for s in steps:
        out = [s[w] for w in out]
    return out


def routes(g: random.Random) -> None:
    """The statements on routes, loops and carried memory."""
    first, second, apart = [1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]
    one, two = compose([first, second], 4), compose([second, first], 4)
    check((one[0] + 1, two[0] + 1) == (3, 2), "two reforms")
    check(all(two.index(one[c]) != c for c in range(3)), "no code returns")
    check(compose([first, apart], 4) == compose([apart, first], 4), "reforms that commute")
    fixed = [{w for w in range(3) if m >> w & 1} for m in range(8)]
    both = [a for a in fixed if all({s[w] for w in a} == a for s in (first, second))]
    check(both == [set(), {0, 1, 2}], "together they spare nothing")
    check(first[2] == 2 and second[0] == 0, "each spares one code")
    for _ in range(3000):
        n = g.randint(1, 5)
        f, h, k = (g.sample(range(n), n) for _ in range(3))
        loop = [h.index(f[w]) for w in range(n)]
        a = {w for w in range(n) if g.random() < 0.5}
        by_f, by_h, back = {f[w] for w in a}, {h[w] for w in a}, {loop[w] for w in a}
        check((by_f == by_h) == (back == a) and (not by_f & by_h) == (not back & a), "route")
        commute = compose([f, h], n) == compose([h, f], n) and compose([f, k], n) == compose([k, f], n) \
            and compose([h, k], n) == compose([k, h], n)
        word = [g.choice((f, h, k)) for _ in range(5)]
        if commute:
            check(compose(word, n) == compose(g.sample(word, 5), n), "counting is enough")
        else:
            check(any(compose([s, t], n) != compose([t, s], n) for s in (f, h, k) for t in (f, h, k)), "order needed")
        if all({s[w] for w in a} == a for s in (f, h)):
            undo = [f.index(w) for w in range(n)]
            check({w2 for w2 in (compose([f, h, undo, h], n)[w] for w in a)} == a, "products and inverses spare it too")
        alike = all({f[w] for w in range(n) if m >> w & 1} == {h[w] for w in range(n) if m >> w & 1} for m in range(1 << n))
        check(alike == (f == h), "routes that always agree")
        fade, state = Fraction(g.randint(0, 6), 5), (Fraction(0), Fraction(0))
        news = [(Fraction(g.randint(-3, 3)), Fraction(g.randint(-3, 3))) for _ in range(4)]
        maps = [[g.randint(-2, 2) for _ in range(4)] for _ in range(4)]

        def move(m: list[int], v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
            return m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]

        for m, v in zip(maps, news, strict=True):
            old = move(m, state)
            state = v[0] + fade * old[0], v[1] + fade * old[1]
        total = [Fraction(0), Fraction(0)]
        for j, v in enumerate(news):
            for m in maps[j + 1:]:
                v = move(m, v)
            total = [total[0] + fade ** (3 - j) * v[0], total[1] + fade ** (3 - j) * v[1]]
        check(tuple(total) == state, "carried memory")


def main() -> int:
    example()
    g = random.Random(20261223)
    for _ in range(4000):
        instance(g)
    memory(g)
    routes(g)
    print(f"PASS {results[True]}  FAIL {results[False]}")
    return int(results[False] > 0)


if __name__ == "__main__":
    sys.exit(main())
