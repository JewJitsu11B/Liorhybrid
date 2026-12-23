"""Independent checks of the two toy-model propositions: the ranking round (label prop:feedback)
and the lemons model (label prop:lemons). Clause numbers (i)-(iv) are those of the paper.

Nothing here reads the Lean file CalChecks/FeedbackLoop.lean: the formulas are typed again from the
statements, so that a transcription error on either side shows up as a disagreement.

Fractions    every clause on exact rational grids, including the closed forms that drive the limits
SymPy        the identities and derivatives, symbolically
Z3           the negation of each universally quantified polynomial statement is refuted
Hypothesis   the closed form and the fixed-point clauses on random rationals
beartype     runtime types of the three maps

Limits (p_t -> 1, c_n -> 0, c_n -> c*) are proved in Lean. Here they are only spot-checked: for a
few tolerances an explicit N is found and the next 26 terms are checked to stay within tolerance.

Prints PASS/FAIL counts.
"""
from __future__ import annotations

import itertools
from fractions import Fraction as Fr
from typing import Any

import sympy as sp
import z3
from beartype import beartype
from hypothesis import given, settings
from hypothesis import strategies as st

PASS = 0
FAIL = 0
CAP = 3000  # longest exact run used to locate an explicit N in the convergence spot-checks
SKIPPED: list[str] = []
BY_CLAUSE: dict[str, list[int]] = {}


def record(ok: bool, clause: str, name: str) -> None:
    global PASS, FAIL
    cnt = BY_CLAUSE.setdefault(clause, [0, 0])
    if ok:
        PASS += 1
        cnt[0] += 1
    else:
        FAIL += 1
        cnt[1] += 1
        print("FAIL:", clause, name)


@beartype
def S(wa: Fr, wb: Fr, p: Fr) -> Fr:
    """Ranking round: the share after one reweighting by the engagement weights."""
    return p * wa / (p * wa + (1 - p) * wb)


@beartype
def odds(p: Fr) -> Fr:
    return p / (1 - p)


@beartype
def F(a: Fr, m: Fr, c: Fr) -> Fr:
    """Lemons model: the credibility map."""
    return a * c / (a * c + m)


def unsat(*constraints: Any) -> bool:
    s = z3.Solver()
    s.set("timeout", 60000)
    s.add(*constraints)
    return bool(s.check() == z3.unsat)


# ---------------------------------------------------------------- ranking round (prop:feedback)
W = [Fr(1, 3), Fr(1, 2), Fr(1), Fr(6, 5), Fr(2), Fr(7, 2)]
P0 = [Fr(1, 100), Fr(1, 20), Fr(1, 3), Fr(1, 2), Fr(2, 3), Fr(99, 100)]
T = 30
EPS = [Fr(1, 10**3), Fr(1, 10**6), Fr(1, 10**9)]

for wa, wb, p0 in itertools.product(W, W, P0):
    rho = wa / wb
    seq = [p0]
    for _ in range(T + 1):
        seq.append(S(wa, wb, seq[-1]))
    for t in range(T + 1):
        p, q = seq[t], seq[t + 1]
        record(0 < p < 1, "feedback (i)", "p_t in (0,1)")
        record(0 < S(wa, wb, p) < 1, "feedback (i)", "S maps (0,1) into (0,1)")
        record(odds(S(wa, wb, p)) == rho * odds(p), "feedback (ii)", "o(S(p)) = rho o(p)")
        record(odds(p) == rho**t * odds(p0), "feedback (iii)", "o(p_t) = rho^t o(p_0)")
        record(p == p0 * rho**t / (p0 * rho**t + 1 - p0), "feedback (iii)", "closed form of p_t")
        if rho > 1:
            record(odds(p) < odds(q), "feedback (iv)", "o(p_t) < o(p_{t+1})")
            record(p < q, "feedback (iv)", "p_t < p_{t+1}")
    record((rho > 1) == (wb < wa), "feedback (iv)", "rho > 1 iff wB < wA")
    if rho > 1:
        # 1 - p_t = (1 - p0) / (p0 rho^t + 1 - p0) exactly; for each eps an explicit N is found
        # with 1 - p_t < eps for N <= t <= N + 25 (the sequence is increasing).
        for eps in EPS:
            p, n = p0, 0
            while 1 - p >= eps and n <= CAP:
                p, n = S(wa, wb, p), n + 1
            if n > CAP:
                record(False, "feedback (iv)", "no N found below CAP")
                continue
            record(1 - p == (1 - p0) / (p0 * rho**n + 1 - p0), "feedback (iv)", "1 - p_N from the closed form")
            ok = True
            for _ in range(26):
                ok = ok and (0 < 1 - p < eps)
                p = S(wa, wb, p)
            record(ok, "feedback (iv)", "p_t within eps of 1 from an explicit N on")

# SymPy, symbolic in wA, wB, p
wA, wB, ps = sp.symbols("w_A w_B p", positive=True)
Sp = ps * wA / (ps * wA + (1 - ps) * wB)
record(sp.simplify(Sp / (1 - Sp) - (wA / wB) * (ps / (1 - ps))) == 0, "feedback (ii)", "sympy odds step")
x, p0s = sp.symbols("x p_0", positive=True)  # x stands for rho^t
closed = p0s * x / (p0s * x + 1 - p0s)
rho_s = wA / wB
record(sp.simplify(Sp.subs(ps, closed) - closed.subs(x, rho_s * x)) == 0, "feedback (iii)",
       "sympy: S(closed form at rho^t) = closed form at rho^(t+1)")
record(sp.simplify(closed.subs(x, 1) - p0s) == 0, "feedback (iii)", "sympy: closed form at t = 0 is p_0")
record(sp.simplify(closed / (1 - closed) - x * p0s / (1 - p0s)) == 0, "feedback (iii)", "sympy: odds of closed form")
record(sp.limit(closed, x, sp.oo) == 1, "feedback (iv)", "sympy: closed form -> 1 as rho^t -> oo")
tt = sp.symbols("t", positive=True)
record(sp.limit(sp.Rational(6, 5) ** tt, tt, sp.oo) == sp.oo, "feedback (iv)", "sympy: rho^t -> oo (rho = 6/5)")

# Z3: refute the negations (S(p) is the unique y with y * D = p wA, D > 0).
# The solver's operator overloads are typed too loosely for the static checkers, hence Any.
zwA: Any = z3.Real("wA")
zwB: Any = z3.Real("wB")
zp: Any = z3.Real("p")
zy: Any = z3.Real("y")
D = zp * zwA + (1 - zp) * zwB
hyp = [zwA > 0, zwB > 0, zp > 0, zp < 1, zy * D == zp * zwA]
record(unsat(*hyp, z3.Not(z3.And(zy > 0, zy < 1))), "feedback (i)", "z3: S maps (0,1) into (0,1)")
record(unsat(*hyp, zy * (1 - zp) * zwB != zwA * zp * (1 - zy)), "feedback (ii)", "z3: odds step, cross-multiplied")
record(unsat(*hyp, zwB < zwA, z3.Not(zp < zy)), "feedback (iv)", "z3: wB < wA implies p < S(p)")

# ---------------------------------------------------------------- lemons model (prop:lemons)
AV = [Fr(1, 2), Fr(1), Fr(3, 2), Fr(4)]
MV = [Fr(1, 4), Fr(1, 2), Fr(1), Fr(3, 2), Fr(4), Fr(9)]
CV = [Fr(1, 1000), Fr(1, 10), Fr(1, 3), Fr(1, 2), Fr(3, 4), Fr(1), Fr(5, 2), Fr(40)]
N = 40

for a, m in itertools.product(AV, MV):
    record(F(a, m, Fr(0)) == 0, "lemons (i)", "F(0) = 0")
    cstar = 1 - m / a
    cands = list(CV) + ([cstar] if cstar > 0 else [])
    for c in cands:
        record((F(a, m, c) == c) == (c == cstar), "lemons (ii)", "F(c) = c iff c = 1 - m/a (c > 0)")
    # a positive fixed point exists iff m < a: by the iff above the only candidate is c*
    record((cstar > 0 and F(a, m, cstar) == cstar) == (m < a), "lemons (ii)", "positive fixed point exists iff m < a")
    if m < a:
        record(0 < cstar < 1 and F(a, m, cstar) == cstar, "lemons (ii)", "0 < c* < 1 and F(c*) = c*")
        record(a / m > 1 and m / a < 1, "lemons (iv)", "a/m > 1 and m/a < 1")
        record(a * m / (a * 0 + m) ** 2 == a / m, "lemons (iv)", "a m/(a 0 + m)^2 = a/m")
        record(a * m / (a * cstar + m) ** 2 == m / a, "lemons (iv)", "a m/(a c* + m)^2 = m/a")
        for c in CV:
            if c < cstar:
                record(F(a, m, c) > c, "lemons (iv)", "F(c) > c on (0, c*)")
            if c > cstar:
                record(F(a, m, c) < c, "lemons (iv)", "F(c) < c for c > c*")
    else:
        for c in CV:
            record(F(a, m, c) < c, "lemons (iii)", "a <= m implies F(c) < c")
    for c0 in CV:
        r = m / a
        c = c0
        seq_ok = True
        for n in range(N + 1):
            seq_ok = seq_ok and c > 0
            if m < a:
                k = 1 / (1 - r)
                record(1 / c == k + r**n * (1 / c0 - k), "lemons (iv)", "1/c_n closed form")
            else:
                record(1 / c >= 1 / c0 + n, "lemons (iii)", "1/c_n >= 1/c_0 + n")
                if a == m:
                    record(1 / c == 1 / c0 + n, "lemons (iii)", "a = m: 1/c_n = 1/c_0 + n exactly")
            record(1 / F(a, m, c) == 1 + r / c, "lemons (iii)-(iv)", "1/F(c) = 1 + (m/a)/c")
            c = F(a, m, c)
        record(seq_ok, "lemons (iii)-(iv)", "c_n > 0")
        # Convergence: explicit N with |c_n - limit| < eps on N..N+25
        lim = cstar if m < a else Fr(0)
        for eps in EPS[:2]:
            c, n0 = c0, 0
            while abs(c - lim) >= eps and n0 <= CAP:
                c, n0 = F(a, m, c), n0 + 1
            if n0 > CAP:
                if a == m and 1 / eps > CAP:  # the rate is exactly 1/n here: N ~ 1/eps is out of reach
                    SKIPPED.append(f"a={a} m={m} c0={c0} eps={eps}")
                else:
                    record(False, "lemons (iv)" if m < a else "lemons (iii)", "no N found below CAP")
                continue
            ok = True
            for _ in range(26):
                ok = ok and abs(c - lim) < eps
                c = F(a, m, c)
            record(ok, "lemons (iv)" if m < a else "lemons (iii)", "c_n within eps of the limit from an explicit N on")

# SymPy: fixed points and derivative
a_, m_, c_ = sp.symbols("a m c", positive=True)
h_ = sp.symbols("h", real=True)
Fs = a_ * c_ / (a_ * c_ + m_)
sols = sp.solve(sp.Eq(Fs, c_), c_)
record(len(sols) == 1 and sp.simplify(sols[0] - (1 - m_ / a_)) == 0, "lemons (ii)", "sympy: the positive fixed point is 1 - m/a")
record(sp.simplify(Fs.subs(c_, 1 - m_ / a_) - (1 - m_ / a_)) == 0, "lemons (ii)", "sympy: F(c*) = c*")
dF = sp.diff(Fs, c_)
record(sp.simplify(dF - a_ * m_ / (a_ * c_ + m_) ** 2) == 0, "lemons (iv)", "sympy: F'(c) = a m/(a c + m)^2")
cc = sp.symbols("c", real=True)
quot = (a_ * (cc + h_) / (a_ * (cc + h_) + m_) - a_ * cc / (a_ * cc + m_)) / h_
record(sp.simplify(sp.limit(quot, h_, 0) - a_ * m_ / (a_ * cc + m_) ** 2) == 0, "lemons (iv)", "sympy: difference quotient limit")
record(sp.simplify(dF.subs(c_, 0) - a_ / m_) == 0, "lemons (iv)", "sympy: F'(0) = a/m")
record(sp.simplify(dF.subs(c_, 1 - m_ / a_) - m_ / a_) == 0, "lemons (iv)", "sympy: F'(c*) = m/a")
u_, r_ = sp.symbols("u r", positive=True)
record(sp.simplify(1 / Fs - (1 + (m_ / a_) / c_)) == 0, "lemons (iii)-(iv)", "sympy: 1/F(c) = 1 + (m/a)(1/c)")
K_ = 1 / (1 - r_)
record(sp.simplify(1 + r_ * (K_ + x * (u_ - K_)) - (K_ + r_ * x * (u_ - K_))) == 0, "lemons (iv)", "sympy: closed-form induction step")
nn = sp.symbols("n", positive=True)
record(sp.limit(sp.Rational(2, 5) ** nn, nn, sp.oo) == 0, "lemons (iv)", "sympy: r^n -> 0 (r = 2/5)")

# Z3: refute the negations (F(c) is the unique y with y (a c + m) = a c, a c + m > 0)
za: Any = z3.Real("a")
zm: Any = z3.Real("m")
zc: Any = z3.Real("c")
zy2: Any = z3.Real("y")
hypF = [za > 0, zm > 0, zc > 0, zy2 * (za * zc + zm) == za * zc]
record(unsat(*hypF, z3.Xor(zy2 == zc, za * zc == za - zm)), "lemons (ii)", "z3: F(c) = c iff c = 1 - m/a (times a)")
record(unsat(*hypF, za <= zm, z3.Not(zy2 < zc)), "lemons (iii)", "z3: a <= m implies F(c) < c")
record(unsat(*hypF, zm < za, za * zc < za - zm, z3.Not(zy2 > zc)), "lemons (iv)", "z3: c < c* implies F(c) > c")
record(unsat(*hypF, zm < za, za * zc > za - zm, z3.Not(zy2 < zc)), "lemons (iv)", "z3: c > c* implies F(c) < c")
zc2: Any = z3.Real("c2")
record(unsat(za > 0, zm > 0, z3.Not(z3.Exists([zc2], z3.And(zc2 > 0, za * zc2 == zc2 * (za * zc2 + zm))) == (zm < za))),
       "lemons (ii)", "z3: a positive fixed point exists iff m < a")

# ---------------------------------------------------------------- Hypothesis
pos = st.fractions(min_value=Fr(1, 100), max_value=Fr(100))
unit = st.fractions(min_value=Fr(1, 100), max_value=Fr(99, 100))
N_EX = 300


@settings(max_examples=N_EX, deadline=None)
@given(pos, pos, unit, st.integers(min_value=0, max_value=25))
def prop_closed(wa_: Fr, wb_: Fr, p0_: Fr, t: int) -> None:
    v = p0_
    for _ in range(t):
        v = S(wa_, wb_, v)
    rho_ = wa_ / wb_
    assert v == p0_ * rho_**t / (p0_ * rho_**t + 1 - p0_)
    assert 0 < v < 1


@settings(max_examples=N_EX, deadline=None)
@given(pos, pos, pos)
def prop_lemons(av: Fr, mv: Fr, cv: Fr) -> None:
    cs = 1 - mv / av
    assert (F(av, mv, cv) == cv) == (cv == cs)
    if av <= mv:
        assert F(av, mv, cv) < cv
    elif cv < cs:
        assert F(av, mv, cv) > cv
    elif cv > cs:
        assert F(av, mv, cv) < cv


for prop, clause, name in ((prop_closed, "feedback (i),(iii)", "hypothesis: closed form and range on random rationals"),
                           (prop_lemons, "lemons (ii)-(iv)", "hypothesis: fixed point and sign of F(c) - c on random rationals")):
    try:
        prop()
        record(True, clause, name)
    except AssertionError:
        record(False, clause, name)

try:
    bad: Any = 0.5
    S(Fr(1), Fr(1), bad)
    record(False, "types", "beartype rejects a float share")
except Exception:
    record(True, "types", "beartype rejects a float share")

for clause in sorted(BY_CLAUSE):
    good, wrong = BY_CLAUSE[clause]
    print(f"{clause:20s} PASS {good:6d}  FAIL {wrong}")
print(f"convergence spot-checks skipped (a = m, eps < 1/{CAP}, rate exactly 1/n): {len(SKIPPED)}")
print(f"Hypothesis examples per property: {N_EX}")
print(f"PASS={PASS} FAIL={FAIL}")
raise SystemExit(0 if FAIL == 0 else 1)
