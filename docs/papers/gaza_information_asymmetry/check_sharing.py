"""Independent checks of prop:sharing, prop:game and prop:dependence: exact rational arithmetic, exhaustive small games, SymPy, Z3 and Hypothesis.

The market and game functions are independent re-implementations of the definitions in the paper; Lean is not consulted.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable
from fractions import Fraction as Fr
from typing import Any

import sympy as sp
import z3
from beartype import beartype
from hypothesis import given, settings
from hypothesis import strategies as st

PASS = FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + int(ok), FAIL + int(not ok)
    if not ok:
        print("FAIL", name)


@beartype
def credibility(a: Fr, m: Callable[[Fr], Fr], c: Fr) -> Fr:
    return a * c / (a * c + m(c))


def market() -> None:
    grid = [Fr(k, 4) for k in range(0, 9)]
    for a in (Fr(1, 2), Fr(1), Fr(7, 3)):
        for m0, m1 in itertools.product(grid, grid):
            def m(c: Fr, m0: Fr = m0, m1: Fr = m1) -> Fr:
                return m0 + m1 * c

            star = (a - m0) / (a + m1)
            inside = 0 < star <= 1
            check("S1 exists iff m(0) < a", inside == (m0 < a))
            if inside:
                check("S4 fixed", credibility(a, m, star) == star)
            for k in range(1, 13):             # no other fixed point: the sign of F(c) - c is the sign of star - c
                c = Fr(k, 12)
                d = credibility(a, m, c) - c
                check("S1 unique", (d > 0) == (c < star) and (d == 0) == (c == star))
            for start in (Fr(1, 10), Fr(1)):   # closed form of 1/c_t: x -> (a + m1)/a + (m0/a) x
                c, x = start, 1 / start
                for t in range(1, 9):
                    c = credibility(a, m, c)
                    x = (a + m1) / a + (m0 / a) * x
                    check("closed form", c * x == 1)
                    if m0 >= a:
                        check("S2 rate", 1 / c >= 1 / start + t)
                    else:
                        check("S3 bound", c >= min(start, star, a * star / (a * star + m0 + m1)))
            if m0 > 0:
                psi = [Fr(k, 6) for k in range(7)]
                v = [(a - (1 - p) * m0) / (a + m1 + p * m0) for p in psi]
                for p, x in zip(psi, v):
                    vol_x = (1 - p) * m0 + (m1 + p * m0) * x
                    check("S5 fixed", (1 - p) * m0 >= a or a * x / (a * x + vol_x) == x)
                check("S5 increasing", all(s < t for s, t in zip(v, v[1:])))
                check("S5 same volume at c = 1", all((1 - p) * m0 + (m1 + p * m0) == m0 + m1 for p in psi))
    # a nonlinear, nondecreasing volume: thresholds with a jump-free quadratic
    for m0 in (Fr(0), Fr(1, 2), Fr(9, 10), Fr(1), Fr(3, 2)):
        roots = [k for k in range(1, 2001) if (1 - Fr(k - 1, 2000)) > m0 + 2 * Fr(k - 1, 2000) ** 2
                 and (1 - Fr(k, 2000)) <= m0 + 2 * Fr(k, 2000) ** 2]
        check("S1 nonlinear", len(roots) == int(m0 < 1))
    # the third term of the lower bound can bind: a = 1, m = 2 c^2 has fixed point 1/2 and sends 1 to 1/3
    def quad(c: Fr) -> Fr:
        return 2 * c * c

    check("S3 overshoot", credibility(Fr(1), quad, Fr(1, 2)) == Fr(1, 2) and credibility(Fr(1), quad, Fr(1)) == Fr(1, 3))
    # survival without convergence: a continuous nondecreasing m with m(0) = 1/4 < a = 1 and the 2-cycle 1/4, 1/2
    def steep(c: Fr) -> Fr:
        return Fr(1, 4) + 5 * (min(max(c, Fr(1, 4)), Fr(1, 2)) - Fr(1, 4))

    check("S3 two-cycle", credibility(Fr(1), steep, Fr(1, 4)) == Fr(1, 2) and credibility(Fr(1), steep, Fr(1, 2)) == Fr(1, 4))
    for a in (Fr(2), Fr(5)):
        for vol, e in itertools.product((Fr(1, 2), Fr(1)), (Fr(0), Fr(1, 3), Fr(4, 5))):
            x = 1 - (vol + e) / a
            check("S6 added clips", a * (1 - vol / a) - a * x == e and a * x / (a * x + vol + e) == x)
    a_, m_, p_, m1_ = sp.symbols("a m psi m1", positive=True)
    check("S6 supply", sp.simplify(a_ * (1 - m_ / a_) - (a_ - m_)) == 0)
    d5 = sp.factor(sp.diff((a_ - (1 - p_) * m_) / (a_ + m1_ + p_ * m_), p_))
    check("S5 derivative", sp.simplify(d5 - m_ * (m_ + m1_) / (a_ + m1_ + p_ * m_) ** 2) == 0)


@beartype
def payoff(a: Fr, m: Fr, b: Fr, w: Fr, d: Fr, s: tuple[int, ...], i: int) -> Fr:
    return b * s[i] + w * (1 - (m + d * sum(s)) / a)


def game() -> None:
    a, m, d, w = Fr(10), Fr(2), Fr(1, 2), Fr(4)
    own = w * d / a
    for n in range(1, 7):
        for b in (own / 2, own * Fr(3, 2), own * 3, own * 7):
            nash = []
            for s in itertools.product((0, 1), repeat=n):
                dev = [payoff(a, m, b, w, d, s[:i] + (1 - s[i],) + s[i + 1:], i) - payoff(a, m, b, w, d, s, i) for i in range(n)]
                check("G1", all(v == (b - own) * (1 - 2 * s[i]) for i, v in enumerate(dev)))
                if all(v <= 0 for v in dev):
                    nash.append(s)
            check("G3 unique equilibrium", nash == [(1,) * n if b > own else (0,) * n])
            gap = payoff(a, m, b, w, d, (1,) * n, 0) - payoff(a, m, b, w, d, (0,) * n, 0)
            check("G2", gap == b - n * own)
            check("G4", (own < b < n * own) == (nash == [(1,) * n] and gap < 0))
            r = b - own + Fr(1, 100)
            check("G5", all(payoff(a, m, b - r, w, d, s[:i] + (1,) + s[i + 1:], i)
                            < payoff(a, m, b - r, w, d, s[:i] + (0,) + s[i + 1:], i)
                            for s in itertools.product((0, 1), repeat=n) for i in range(n)))


def reals(names: str) -> list[Any]:
    return [z3.Real(n) for n in names.split()]


def both_amplified() -> None:
    """rem:amplify: the same sharers s multiply genuine clips (a c s) and false ones (q s), and p clips are planted."""
    def f(a: Fr, q: Fr, p: Fr, s: Fr, c: Fr) -> Fr:
        return a * c * s / (a * c * s + q * s + p)

    vals = [Fr(1, 10), Fr(1, 2), Fr(1), Fr(3)]
    for a, q, p, c in itertools.product(vals, vals, [Fr(0), Fr(1, 20), Fr(1)], [Fr(1, 5), Fr(1)]):
        out = [f(a, q, p, s, c) for s in vals]
        check("amplify: form", all(v == a * c / (a * c + q + p / s) for v, s in zip(out, vals)))
        check("amplify: sign", len(set(out)) == 1 if p == 0 else all(x < y for x, y in zip(out, out[1:])))
    def g(c: Fr) -> Fr:
        return f(Fr(1), Fr(1, 10), Fr(1, 20), c, c) - c

    signs = [g(Fr(k, 100)) > 0 for k in range(1, 101)]
    check("amplify: two fixed points", sum(x != y for x, y in zip(signs, signs[1:])) == 2)


def dependence() -> None:
    """prop:dependence: pairing, overlap, selection, interference."""
    for n in range(1, 7):
        counts = {sum(i >= s[i] for i in range(n)) for s in itertools.permutations(range(n))}
        check("D1 range", counts == set(range(1, n + 1)))
        check("D1 shift", all(sum(i >= (i + j) % n for i in range(n)) == j for j in range(1, n + 1)))
    grid = [Fr(k, 10) for k in range(11)]
    for p, q in itertools.product(grid, grid):
        both = [x for x in grid if min(x, p - x, q - x, 1 - p - q + x) >= 0]
        check("D2 overlap", (min(both), max(both)) == (max(Fr(0), p + q - 1), min(p, q)))
    vals = [Fr(1, 10), Fr(3, 5), Fr(9, 10)]
    for p, q in itertools.product((Fr(3, 10), Fr(1, 2), Fr(4, 5)), repeat=2):
        for s11, s10, s01, s00 in itertools.product(vals, repeat=4):
            w = {(1, 1): p * q * s11, (1, 0): p * (1 - q) * s10, (0, 1): (1 - p) * q * s01, (0, 0): (1 - p) * (1 - q) * s00}
            odds = w[1, 1] * w[0, 0] / (w[1, 0] * w[0, 1])
            check("D3 selection", odds == s11 * s00 / (s10 * s01))
            given1, given0 = w[1, 1] / (w[1, 1] + w[1, 0]), w[0, 1] / (w[0, 1] + w[0, 0])
            check("D3 sign", (given1 < given0) == (s11 * s00 < s10 * s01))
    # the example in the text and the figure
    p, q, s11, one, s00 = Fr(3, 10), Fr(3, 10), Fr(9, 10), Fr(3, 5), Fr(1, 10)
    check("D3 example", s11 * s00 / one**2 == Fr(1, 4)
          and q * s11 / (q * s11 + (1 - q) * one) == Fr(9, 23) and q * one / (q * one + (1 - q) * s00) == Fr(18, 25))
    # Z3: pairwise studies that agree on every shared trait but have no common population; a chain of two glues
    def glue(pairs: list[tuple[int, int]]) -> Any:
        cell: dict[tuple[int, ...], Any] = {w: z3.Real("w%d%d%d" % w) for w in itertools.product((0, 1), repeat=3)}
        z = z3.Solver()
        z.add([v >= 0 for v in cell.values()])
        for i, j in pairs:
            for x, y in itertools.product((0, 1), repeat=2):
                z.add(z3.Sum([v for w, v in cell.items() if w[i] == x and w[j] == y]) == z3.Q(int(x != y), 2))
        return z.check()

    check("gluing: loop fails", glue([(0, 1), (1, 2), (0, 2)]) == z3.unsat)
    check("gluing: chain holds", glue([(0, 1), (1, 2)]) == z3.sat)


def refuted(name: str, *claims: Any) -> None:
    """The hypotheses together with the negated conclusion must be unsatisfiable."""
    s = z3.Solver()
    s.set("timeout", 20000)
    s.add(*claims)
    check("Z3 " + name, s.check() == z3.unsat)


def logic() -> None:
    a, m0, m1, mc, c, e, me, mt, p, q = reals("a m0 m1 mc c e me mt p q")
    root = [a > 0, m0 >= 0, c > 0, c <= 1, mc >= m0, mc == a * (1 - c)]
    refuted("S1 no fixed point when m(0) >= a", *root, m0 >= a)
    refuted("S1 no second fixed point", *root, e > c, e <= 1, me >= mc, me == a * (1 - e))
    # S2: one step gives 1/F(c) >= 1 + 1/c, i.e. (a c + m) c >= a c (1 + c)
    refuted("S2 step", a > 0, c > 0, c <= 1, mc >= a, (a * c + mc) * c < a * c * (1 + c))
    # S3: below the fixed point e the map does not fall; above it F(c) >= a e / (a e + m(1))
    refuted("S3 below", a > 0, c > 0, c <= e, e <= 1, mc >= 0, mc <= me, me == a * (1 - e), a * c < c * (a * c + mc))
    refuted("S3 above", a > 0, e > 0, c >= e, mc >= 0, mc <= mt, a * c * (a * e + mt) < a * e * (a * c + mc))
    refuted("S5", a > 0, m0 > 0, m1 >= 0, p >= 0, q > p, q <= 1,
            (a - (1 - p) * m0) * (a + m1 + q * m0) >= (a - (1 - q) * m0) * (a + m1 + p * m0))
    b, w, d, n, r, u = reals("b w d n r u")       # u stands for W delta / a
    pos = [a > 0, w > 0, d > 0, n >= 1, u * a == w * d]
    gain = b - u
    refuted("G2 and G3 dominance", *pos, b * a > w * d, gain <= 0)
    refuted("G4 worse off", *pos, b * a < n * w * d, b - n * u >= 0)
    refuted("G5 penalty", *pos, r > gain, gain - r >= 0)


pos_fr = st.fractions(min_value=Fr(1, 50), max_value=Fr(50), max_denominator=50)
unit = st.fractions(min_value=Fr(1, 50), max_value=Fr(1), max_denominator=50)


@settings(max_examples=300, deadline=None)
@given(pos_fr, st.lists(st.tuples(pos_fr, pos_fr, pos_fr), min_size=1, max_size=8), pos_fr, unit)
def prop_rule(a: Fr, people: list[tuple[Fr, Fr, Fr]], scale: Fr, start: Fr) -> None:
    """The sharing rule itself: phi + c h >= k gives a nondecreasing volume; collapse and survival follow m(0)."""
    def m(c: Fr) -> Fr:
        return scale * sum(1 for phi, h, k in people if phi + c * h >= k)

    cs = [Fr(k, 20) for k in range(21)]
    assert all(m(x) <= m(y) for x, y in zip(cs, cs[1:]))
    fixed = [c for c in cs[1:] if credibility(a, m, c) == c]
    assert len(fixed) <= 1
    if m(Fr(0)) >= a:
        assert not fixed
        c = start
        for t in range(1, 5):
            c = credibility(a, m, c)
            assert 1 / c >= 1 / start + t


@settings(max_examples=300, deadline=None)
@given(pos_fr, pos_fr, pos_fr, pos_fr, st.lists(st.integers(0, 1), min_size=1, max_size=7), st.data())
def prop_game(b: Fr, w: Fr, d: Fr, m: Fr, prof: list[int], data: st.DataObject) -> None:
    n = len(prof)
    a = m + n * d + 1                                   # the definition's condition m + N delta < a
    i = data.draw(st.integers(0, n - 1))
    on, off = tuple(prof[:i] + [1] + prof[i + 1:]), tuple(prof[:i] + [0] + prof[i + 1:])
    assert payoff(a, m, b, w, d, on, i) - payoff(a, m, b, w, d, off, i) == b - w * d / a
    assert payoff(a, m, b, w, d, (1,) * n, i) - payoff(a, m, b, w, d, (0,) * n, i) == b - n * w * d / a


def random_cases() -> None:
    for name, prop in (("Hypothesis rule", prop_rule), ("Hypothesis game", prop_game)):
        try:
            prop()
            check(name, True)
        except AssertionError:
            check(name, False)
    # planted errors must be caught: a wrong threshold (survival iff m(0) < 2a) and a wrong displacement
    a, bad = Fr(1), Fr(3, 2)
    survives = any(credibility(a, lambda c: bad, Fr(k, 100)) == Fr(k, 100) for k in range(1, 101))
    check("control: the false threshold 2a is rejected", (bad < 2 * a) != survives)
    s = z3.Solver()
    x, y = reals("x y")
    s.add(x > 0, y > 0, y < x, x * (1 - y / x) != x - 2 * y)
    check("control: Z3 rejects a false displacement claim", s.check() == z3.sat)


def main() -> int:
    market()
    game()
    both_amplified()
    dependence()
    logic()
    random_cases()
    print(f"PASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
