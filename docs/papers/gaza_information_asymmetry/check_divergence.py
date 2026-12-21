"""Independent checks of the divergence-bounds proposition (label prop:jsdbounds) and of
quant/divergence.py, the module that computes every divergence number in the paper.

Clauses (C1)-(C5) are clauses (i)-(v) of the proposition; the Lean file CalChecks/DivergenceBounds.lean
proves them as propC1-propC5. Nothing here reads the Lean file: the definitions are typed again from
the statement.

Sections 1-4 check the mathematics in a second implementation:
  SymPy        exact symbolic identities (derivatives, entropy form = KL form)
  Z3           the negation of each polynomial fact is refuted
  Arb          certified ball arithmetic at exact rational points (python-flint)
  Hypothesis   property-based search for counterexamples
  SciPy        a third implementation of the Jensen-Shannon divergence
Section 5 ties the module to that second implementation: its values and bounds are compared with the
certified ones, its input checks and helper functions are exercised, and the triangle inequality for
sqrt(D) (taken from the literature, not formalised) is searched for counterexamples.

Prints PASS/FAIL counts.
"""
from __future__ import annotations

import math
import random
import sys
from fractions import Fraction as Fr
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "quant"))

import sympy as sp
import z3
from beartype import beartype
from flint import arb, ctx, fmpq
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.distance import jensenshannon

import divergence as dv

ctx.prec = 256
PASS = 0
FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name)


# ---------------------------------------------------------------- Arb implementation
def A(q: Fr) -> arb:
    return arb(fmpq(q.numerator, q.denominator))


EPS = arb(2) ** (-200)


def log2() -> arb:
    """log 2 at the current working precision"""
    return arb(2).log()


def xlogx(q: Fr) -> arb:
    """q*log(q) with 0*log(0) = 0, q an exact rational in [0, 1]."""
    return arb(0) if q == 0 else A(q) * A(q).log()


def h(q: Fr) -> arb:
    """binary entropy in nats at an exact rational of [0, 1]"""
    return -xlogx(q) - xlogx(1 - q)


def js(x: Fr, y: Fr) -> arb:
    """the Lean definition: (h((x+y)/2) - (h x + h y)/2) / log 2"""
    return (h((x + y) / 2) - (h(x) + h(y)) / 2) / log2()


def kl(x: Fr, m: Fr) -> arb:
    """KL(Bern x || Bern m) in nats, 0 log(0/.) = 0; needs m=0 -> x=0 and m=1 -> x=1"""
    out = arb(0)
    for u, v in ((x, m), (1 - x, 1 - m)):
        if u != 0:
            assert v != 0
            out += A(u) * (A(u) / A(v)).log()
    return out


def js_kl(x: Fr, y: Fr) -> arb:
    m = (x + y) / 2
    return (kl(x, m) / 2 + kl(y, m) / 2) / log2()


def upper(a: Fr, b: Fr, c: Fr, d: Fr) -> arb:
    return max_arb([js(a, c), js(a, d), js(b, c), js(b, d)])


def max_arb(vals: list[arb]) -> arb:
    out = vals[0]
    for v in vals[1:]:
        out = out.max(v)
    return out


def lower_point(a: Fr, b: Fr, c: Fr, d: Fr) -> tuple[Fr, Fr]:
    """the point at which the Lean proof attains jsLower"""
    if b < c:
        return b, c
    if d < a:
        return a, d
    return max(a, c), max(a, c)


def lower(a: Fr, b: Fr, c: Fr, d: Fr) -> arb:
    if b < c:
        return js(b, c)
    if d < a:
        return js(a, d)
    return arb(0)


def le(u: arb, v: arb) -> bool:
    """certified u <= v + EPS"""
    return bool(u <= v + EPS)


# ---------------------------------------------------------------- 1. SymPy, exact
x, y = sp.symbols("x y", positive=True)
m = (x + y) / 2


def H(p: Any) -> Any:
    """binary entropy in nats, symbolic"""
    return -p * sp.log(p) - (1 - p) * sp.log(1 - p)


def KL(u: Any, v: Any) -> Any:
    """KL(Bern u || Bern v) in nats, symbolic"""
    return u * sp.log(u / v) + (1 - u) * sp.log((1 - u) / (1 - v))


J = H(m) - (H(x) + H(y)) / 2  # nats

d1 = ((sp.log(1 - m) - sp.log(m)) / 2 - (sp.log(1 - x) - sp.log(x)) / 2)
d2 = 1 / (2 * x * (1 - x)) - 1 / (4 * m * (1 - m))
check("sympy: first derivative (hasDerivAt_js_left)", sp.simplify(sp.diff(J, x) - d1) == 0)
check("sympy: second derivative (hasDerivAt_js_left_deriv)", sp.simplify(sp.diff(d1, x) - d2) == 0)
check("sympy: d2 J/dx2 directly", sp.simplify(sp.diff(J, x, 2) - d2) == 0)
check("sympy: 2m(1-m)-x(1-x) = (x-y)^2/2 + y(1-y)",
      sp.expand(2 * m * (1 - m) - x * (1 - x) - ((x - y) ** 2 / 2 + y * (1 - y))) == 0)
check("sympy: 4m(1-m) - 2x(1-x) = (x-y)^2 + 2y(1-y)",
      sp.expand(4 * m * (1 - m) - 2 * x * (1 - x) - ((x - y) ** 2 + 2 * y * (1 - y))) == 0)
mm = sp.symbols("mm", positive=True)
keyL = ((-sp.Rational(1, 2) / (1 - mm) - sp.Rational(1, 2) / mm) / 2 - (-1 / (1 - x) - 1 / x) / 2)
keyR = 1 / (2 * (x * (1 - x))) - 1 / (4 * (mm * (1 - mm)))
check("sympy: the `key` identity of hasDerivAt_js_left_deriv", sp.simplify(keyL - keyR) == 0)
check("sympy: symmetry of the nat form", sp.simplify(J - J.subs({x: y, y: x}, simultaneous=True)) == 0)
check("sympy: diagonal value", sp.simplify(J.subs(y, x)) == 0)
klform = KL(x, m) / 2 + KL(y, m) / 2
diff = sp.expand(sp.expand_log(J - klform, force=True))
check("sympy: entropy form = KL form (js_eq_klBin)", sp.simplify(diff) == 0)
# js 0 1 = 1: h(1/2) = log 2, h(0) = h(1) = 0
check("sympy: h(1/2) = log 2", sp.simplify(H(sp.Rational(1, 2)) - sp.log(2)) == 0)
check("sympy: lim h at 0 and 1 is 0",
      sp.limit(H(x), x, 0, "+") == 0 and sp.limit(H(x), x, 1, "-") == 0)

# ---------------------------------------------------------------- 2. Z3, refute the negation
# z3's bundled annotations give arithmetic operators very wide union types, so the real-valued
# terms are held as `Any` for the static checkers; z3 itself sort-checks every term at run time.
X: Any = z3.Real("x")
Y: Any = z3.Real("y")
Am: Any = z3.Real("a")
Bm: Any = z3.Real("b")
Cm: Any = z3.Real("c")
Dm: Any = z3.Real("d")


def unsat(*cons: Any) -> bool:
    s = z3.Solver()
    s.add(*cons)
    return bool(s.check() == z3.unsat)


Mz: Any = (X + Y) / 2
check("z3: 2x(1-x) <= 4m(1-m) on (0,1)x[0,1]",
      unsat(X > 0, X < 1, Y >= 0, Y <= 1, 2 * (X * (1 - X)) > 4 * (Mz * (1 - Mz))))
check("z3: strict version, (x-y)^2 + 2y(1-y) > 0 on (0,1)x[0,1] (deriv2_js_left_pos)",
      unsat(X > 0, X < 1, Y >= 0, Y <= 1, (X - Y) * (X - Y) + 2 * (Y * (1 - Y)) <= 0))
check("z3: x(1-x) > 0 and m(1-m) > 0 on (0,1)x[0,1]",
      unsat(X > 0, X < 1, Y >= 0, Y <= 1, z3.Or(X * (1 - X) <= 0, Mz * (1 - Mz) <= 0)))
check("z3: the two disjoint cases of (C4) exclude each other",
      unsat(Am <= Bm, Cm <= Dm, Bm < Cm, Dm < Am))
mx: Any = z3.If(Am >= Cm, Am, Cm)
check("z3: overlap case, max(a,c) lies in [a,b] and [c,d]",
      unsat(Am <= Bm, Cm <= Dm, z3.Not(Bm < Cm), z3.Not(Dm < Am),
            z3.Not(z3.And(Am <= mx, mx <= Bm, Cm <= mx, mx <= Dm))))
check("z3: midpoint 0 forces x = y = 0; midpoint 1 forces x = y = 1",
      unsat(X >= 0, X <= 1, Y >= 0, Y <= 1,
            z3.Or(z3.And(Mz == 0, z3.Or(X != 0, Y != 0)), z3.And(Mz == 1, z3.Or(X != 1, Y != 1)))))
T: Any = z3.Real("t")
check("z3: 0 = t/(1+t) * (-1) + 1/(1+t) * t with weights summing to 1",
      unsat(T > 0, z3.Or(T / (1 + T) * (-1) + 1 / (1 + T) * T != 0, T / (1 + T) + 1 / (1 + T) != 1)))

# ---------------------------------------------------------------- 3. Arb on exact rational grids
N = 24
grid = [Fr(i, N) for i in range(N + 1)]

ok_sym = ok_diag = ok_nonneg = ok_pos = ok_le1 = ok_kl = True
for gx in grid:
    ok_diag &= bool(abs(js(gx, gx)) <= EPS)
    for gy in grid:
        v = js(gx, gy)
        ok_sym &= bool(abs(v - js(gy, gx)) <= EPS)
        ok_nonneg &= le(arb(0), v)
        if gx != gy:
            ok_pos &= bool(v > 0)
        ok_le1 &= le(v, arb(1))
        ok_kl &= bool(abs(v - js_kl(gx, gy)) <= EPS)
check("arb (C1): symmetry on the grid", ok_sym)
check("arb (C1): js x x = 0 on the grid", ok_diag)
check("arb (C1): 0 <= js on the closed unit square grid", ok_nonneg)
check("arb: js > 0 off the diagonal (certified)", ok_pos)
check("arb (C1): js <= 1 on the closed unit square grid", ok_le1)
check("arb: js 0 1 = 1 and js 1 0 = 1",
      bool(abs(js(Fr(0), Fr(1)) - 1) <= EPS) and bool(abs(js(Fr(1), Fr(0)) - 1) <= EPS))
check("arb: entropy form = KL form on the closed grid (js_eq_klBin)", ok_kl)

# (C2) convexity in each argument: chord inequality with rational weights
ok_cx = ok_cy = ok_scx = ok_scy = True
weights = [Fr(1, 2), Fr(1, 3), Fr(3, 4), Fr(1, 10)]
for gy in grid[::3]:
    for i, x1 in enumerate(grid[::2]):
        for x2 in grid[::2][i + 1:]:
            for w in weights:
                z = w * x1 + (1 - w) * x2
                chord_x = A(w) * js(x1, gy) + A(1 - w) * js(x2, gy)
                chord_y = A(w) * js(gy, x1) + A(1 - w) * js(gy, x2)
                ok_cx &= le(js(z, gy), chord_x)
                ok_cy &= le(js(gy, z), chord_y)
                # x1 != x2 and 0 < w < 1 here, so strict convexity gives a certified strict gap
                ok_scx &= bool(js(z, gy) < chord_x)
                ok_scy &= bool(js(gy, z) < chord_y)
check("arb (C2): chord inequality in the first argument", ok_cx)
check("arb (C2): chord inequality in the second argument", ok_cy)
check("arb (js_strictConvexOn_left): strict chord inequality, certified", ok_scx)
check("arb (js_strictConvexOn_right): strict chord inequality, certified", ok_scy)

# (C3), (C4): random rational boxes, fine rational mesh inside the box
rng = random.Random(20261221)


def rand_box() -> tuple[Fr, Fr]:
    kind = rng.random()
    if kind < 0.15:
        u = Fr(rng.randint(0, 40), 40)
        return u, u  # degenerate interval
    u, v = sorted((Fr(rng.randint(0, 40), 40), Fr(rng.randint(0, 40), 40)))
    return u, v


def mesh(lo: Fr, hi: Fr, k: int = 8) -> list[Fr]:
    return [lo + (hi - lo) * Fr(i, k) for i in range(k + 1)]


ok_up = ok_lo = ok_up_att = ok_lo_att = ok_two = True
n_cases = {"b<c": 0, "d<a": 0, "overlap": 0}
boxes = [(Fr(0), Fr(1), Fr(0), Fr(1)), (Fr(0), Fr(0), Fr(1), Fr(1)), (Fr(1), Fr(1), Fr(0), Fr(0)),
         (Fr(0), Fr(1, 2), Fr(1, 2), Fr(1)), (Fr(1, 2), Fr(1), Fr(0), Fr(1, 2))]
while len(boxes) < 160:
    boxes.append((*rand_box(), *rand_box()))
for a, b, c, d in boxes:
    u, low = upper(a, b, c, d), lower(a, b, c, d)
    n_cases["b<c" if b < c else "d<a" if d < a else "overlap"] += 1
    for px in mesh(a, b):
        for py in mesh(c, d):
            v = js(px, py)
            ok_up &= le(v, u)
            ok_lo &= le(low, v)
    corners = [js(a, c), js(a, d), js(b, c), js(b, d)]
    ok_up_att &= any(bool(abs(cv - u) <= EPS) for cv in corners)
    # jsUpper_eq_max: the corners (a,c) and (b,d) never exceed the far corners (a,d), (b,c).
    # (This is why a mutant of `upper` that drops (a,c) or (b,d) is an equivalent mutant.)
    far = js(a, d).max(js(b, c))
    ok_two &= le(js(a, c), far) and le(js(b, d), far) and bool(abs(u - far) <= EPS)
    lx, ly = lower_point(a, b, c, d)
    ok_lo_att &= (a <= lx <= b) and (c <= ly <= d) and bool(abs(js(lx, ly) - low) <= EPS)
check("arb (C3): js <= corner max on 160 boxes x 81 mesh points", ok_up)
check("arb (C3): the bound equals one of the four corner values", ok_up_att)
check("arb (jsUpper_eq_max): four-corner max = max(js a d, js b c)", ok_two)
check("arb (C4): l <= js on 160 boxes x 81 mesh points", ok_lo)
check("arb (C4): l attained at (b,c), (a,d) or (max(a,c), max(a,c)) inside the box", ok_lo_att)
check("coverage: all three cases of (C4) exercised", all(n > 10 for n in n_cases.values()))

# (C5): the mean
ok_mean = ok_mean_att = True
for _ in range(60):
    K = rng.randint(1, 7)
    bx = [(*rand_box(), *rand_box()) for _ in range(K)]
    lo_sum = sum((lower(*t) for t in bx), arb(0)) / K
    up_sum = sum((upper(*t) for t in bx), arb(0)) / K
    for _ in range(12):
        p = [a + (b - a) * Fr(rng.randint(0, 16), 16) for a, b, _, _ in bx]
        q = [c + (d - c) * Fr(rng.randint(0, 16), 16) for _, _, c, d in bx]
        Dv = sum((js(pt, qt) for pt, qt in zip(p, q)), arb(0)) / K
        ok_mean &= le(lo_sum, Dv) and le(Dv, up_sum)
    # attainment: coordinatewise witnesses
    pl, ql = zip(*[lower_point(*t) for t in bx])
    ok_mean_att &= bool(abs(sum((js(u_, v_) for u_, v_ in zip(pl, ql)), arb(0)) / K - lo_sum) <= EPS)
    best = []
    for a, b, c, d in bx:
        cs = [(a, c), (a, d), (b, c), (b, d)]
        vals = [js(*pt) for pt in cs]
        u = upper(a, b, c, d)
        best.append(next(pt for pt, v in zip(cs, vals) if bool(abs(v - u) <= EPS)))
    ok_mean_att &= bool(abs(sum((js(u_, v_) for u_, v_ in best), arb(0)) / K - up_sum) <= EPS)
check("arb (C5): (sum l)/K <= D <= (sum u)/K on 60 random boxes x 12 points", ok_mean)
check("arb (C5): both bounds attained by coordinatewise witnesses", ok_mean_att)

# the whole-line lemmas cannot apply: slope of t -> js t 1 at 0 is unbounded below.
# 1 - js(2^-k, 1) is of size 2^-k, so this block needs more than k bits of working precision
# (at 256 bits the enclosures for k = 256, 1024 are too wide to certify anything).
ctx.prec = 4096
ok_slope = True
slopes = []
for k in (4, 16, 64, 256, 1024):
    t = Fr(1, 2 ** k)
    slope = (js(t, Fr(1)) - 1) / A(t)
    ok_slope &= bool(slope <= -(arb(2) ** k).log() / (2 * log2()))
    slopes.append(slope)
ok_slope &= all(bool(s2 < s1) for s1, s2 in zip(slopes, slopes[1:])) and bool(slopes[-1] < -500)
check("arb: (js t 1 - js 0 1)/t <= -log(1/t)/(2 log 2), unbounded below", ok_slope)
ctx.prec = 256

# ---------------------------------------------------------------- 4. Hypothesis + SciPy
unit = st.fractions(min_value=0, max_value=1, max_denominator=10 ** 6)
hyp_fail: list[str] = []


@settings(max_examples=400, deadline=None)
@given(unit, unit, unit, unit, unit, unit)
def prop_box(a0: Fr, b0: Fr, c0: Fr, d0: Fr, s: Fr, t: Fr) -> None:
    a, b = sorted((a0, b0))
    c, d = sorted((c0, d0))
    px, py = a + (b - a) * s, c + (d - c) * t
    v = js(px, py)
    if not (le(lower(a, b, c, d), v) and le(v, upper(a, b, c, d))):
        hyp_fail.append(f"box {a} {b} {c} {d} point {px} {py}")
    if not (le(arb(0), v) and le(v, arb(1))):
        hyp_fail.append(f"range {px} {py}")


@settings(max_examples=400, deadline=None)
@given(unit, unit)
def prop_scipy(px: Fr, py: Fr) -> None:
    ref = jensenshannon([float(px), 1 - float(px)], [float(py), 1 - float(py)], base=2) ** 2
    mine = float(js(px, py).mid())
    if abs(ref - mine) > 1e-9:
        hyp_fail.append(f"scipy {px} {py} {ref} {mine}")


prop_box()
check("hypothesis: (C1), (C3), (C4) on 400 random rational boxes and points", not hyp_fail)
n_before = len(hyp_fail)
prop_scipy()
check("hypothesis: js = SciPy Jensen-Shannon divergence in bits (400 points)", len(hyp_fail) == n_before)
for msg in hyp_fail[:5]:
    print("  counterexample:", msg)


# ---------------------------------------------------------------- 5. the module behind the paper's numbers
TOL = 1e-12


def fl(v: arb) -> float:
    return float(v.mid())


ok_js = True
for gx in grid:
    for gy in grid:
        ok_js &= abs(dv.binary_js(float(gx), float(gy)) - fl(js(gx, gy))) < TOL
check("module: binary_js equals the certified value on the grid (1e-12)", ok_js)

ok_b = True
for a, b, c, d in boxes:
    m_lo, m_hi = dv.binary_js_bounds(float(a), float(b), float(c), float(d))
    ok_b &= abs(m_lo - fl(lower(a, b, c, d))) < TOL and abs(m_hi - fl(upper(a, b, c, d))) < TOL
check("module: binary_js_bounds equals the certified (l, u) on 160 boxes (1e-12)", ok_b)

ok_m = True
for _ in range(60):
    K = rng.randint(1, 7)
    bx = [(*rand_box(), *rand_box()) for _ in range(K)]
    pbox = [(float(a), float(b)) for a, b, _, _ in bx]
    qbox = [(float(c), float(d)) for _, _, c, d in bx]
    m_lo, m_hi = dv.mean_binary_js_bounds(pbox, qbox)
    ok_m &= abs(m_lo - fl(sum((lower(*t) for t in bx), arb(0)) / K)) < TOL
    ok_m &= abs(m_hi - fl(sum((upper(*t) for t in bx), arb(0)) / K)) < TOL
    pp = [a + (b - a) * Fr(rng.randint(0, 16), 16) for a, b, _, _ in bx]
    qq = [c + (d - c) * Fr(rng.randint(0, 16), 16) for _, _, c, d in bx]
    ok_m &= abs(dv.mean_binary_js([float(v) for v in pp], [float(v) for v in qq])
                - fl(sum((js(u_, v_) for u_, v_ in zip(pp, qq)), arb(0)) / K)) < TOL
check("module: mean_binary_js and mean_binary_js_bounds equal the certified values (1e-12)", ok_m)

# the general (several-outcome) divergence on an example with exact rational masses
P4 = [Fr(40, 100), Fr(35, 100), Fr(15, 100), Fr(10, 100)]
Q4 = [Fr(10, 100), Fr(10, 100), Fr(30, 100), Fr(50, 100)]
J4 = arb(0)
for u4, v4 in zip(P4, Q4):
    m4 = (u4 + v4) / 2
    J4 += (A(u4) * (A(u4) / A(m4)).log() + A(v4) * (A(v4) / A(m4)).log()) / 2
J4 = J4 / log2()
check("module: jsd on a four-outcome example equals the certified value",
      abs(dv.jsd([float(v) for v in P4], [float(v) for v in Q4]) - fl(J4)) < TOL and bool(J4.rad() < EPS))
check("module: profile_js is jsd of the normalised profiles",
      abs(dv.profile_js([0.8, 0.7, 0.3, 0.2], [0.1, 0.1, 0.3, 0.5]) - dv.jsd([0.4, 0.35, 0.15, 0.1], [0.1, 0.1, 0.3, 0.5])) < TOL
      and math.isnan(dv.profile_js([0.0, 0.0], [0.5, 0.5])))

# sqrt(D) and the triangle inequality (Endres and Schindelin; not formalised): counterexample search
unit_f = st.floats(0.0, 1.0, allow_nan=False)
vec6 = st.lists(unit_f, min_size=6, max_size=6)
tri_fail: list[str] = []


@settings(max_examples=600, deadline=None)
@given(vec6, vec6, vec6)
def prop_triangle(p6: list[float], q6: list[float], r6: list[float]) -> None:
    dpq, dqr, dpr = (dv.metric(dv.mean_binary_js(u, v)) for u, v in ((p6, q6), (q6, r6), (p6, r6)))
    if dpr > dpq + dqr + 1e-9:
        tri_fail.append(f"{p6} {q6} {r6}")


prop_triangle()
check("hypothesis: sqrt(D) satisfies the triangle inequality on 600 random triples of profiles", not tri_fail)
check("module: metric is the square root, and 0 at 0", dv.metric(0.25) == 0.5 and dv.metric(0.0) == 0.0)

# input checks, helper functions
try:
    dv.binary_js(1.2, 0.3)
    check("module: binary_js rejects a prevalence outside [0, 1]", False)
except ValueError:
    check("module: binary_js rejects a prevalence outside [0, 1]", True)
try:
    not_a_float: Any = "0.1"
    beartype(dv.binary_js)(not_a_float, 0.2)
    check("beartype rejects a str prevalence", False)
except Exception:
    check("beartype rejects a str prevalence", True)
check("module: bias_corrected is 2 * point - mean of draws", math.isclose(dv.bias_corrected(0.2, [0.25, 0.27]), 0.14))
check("module: outlier_votes names the stratum left out of the closest pair",
      (dv.outlier_votes(0.1, 0.2, 0.3), dv.outlier_votes(0.3, 0.1, 0.2), dv.outlier_votes(0.3, 0.2, 0.1)) == ("c", "b", "a"))
check("module: on a tie outlier_votes returns the earlier label, as its docstring says",
      (dv.outlier_votes(0.1, 0.1, 0.3), dv.outlier_votes(0.3, 0.1, 0.1), dv.outlier_votes(0.1, 0.1, 0.1)) == ("b", "a", "a"))


# misclassification correction. The direct inverse recovers a known distribution exactly. The EM
# routine is checked on what EM guarantees: the divergence between the observed distribution and the
# fitted one never rises as iterations are added, and after k iterations from the uniform start it is
# at most log(2^K) / k (Csiszar and Tusnady's bound for this alternating minimisation).
def forward(pi: list[float], se: list[float], spc: list[float]) -> list[float]:
    obs = list(pi)
    for t3 in range(len(se)):
        bit = 1 << t3
        new = obs[:]
        for idx in range(len(pi)):
            if idx & bit:
                continue
            t0, t1 = obs[idx], obs[idx | bit]
            new[idx] = spc[t3] * t0 + (1 - se[t3]) * t1
            new[idx | bit] = (1 - spc[t3]) * t0 + se[t3] * t1
        obs = new
    return obs


def kl_nats(o: list[float], f: list[float]) -> float:
    return sum(u * math.log(u / v) for u, v in zip(o, f) if u > 0)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(0.01, 1.0), min_size=8, max_size=8),
       st.lists(st.floats(0.7, 0.99), min_size=3, max_size=3), st.lists(st.floats(0.7, 0.99), min_size=3, max_size=3))
def prop_correct(raw: list[float], se: list[float], spc: list[float]) -> None:
    tot = sum(raw)
    pi = [v / tot for v in raw]
    obs = forward(pi, se, spc)
    back = dv.correct_joint(obs, se, spc)
    assert back is not None and max(abs(u - v) for u, v in zip(back, pi)) < 1e-9
    prev = math.inf
    for k in (20, 200, 1000):
        em, direct_ok = dv.em_joint(obs, se, spc, iters=k, tol=0.0)
        gap = kl_nats(obs, forward(em, se, spc))
        assert direct_ok and abs(sum(em) - 1) < 1e-9 and min(em) >= 0
        assert gap <= prev + 1e-12 and gap <= math.log(8) / k + 1e-12
        prev = gap


try:
    prop_correct()
    check("hypothesis: correct_joint inverts the forward model; em_joint's fit improves monotonically "
          "and meets the log(2^K)/k bound (3 themes)", True)
except AssertionError:
    check("hypothesis: correct_joint inverts the forward model; em_joint's fit improves monotonically "
          "and meets the log(2^K)/k bound (3 themes)", False)
check("module: correct_joint reports an inadmissible correction as None",
      dv.correct_joint([0.9, 0.1], [0.5], [0.5]) is None and dv.correct_joint([0.05, 0.95], [0.9], [0.9]) is None)

print(f"cases of (C4) exercised: {n_cases}")
print(f"PASS={PASS} FAIL={FAIL}")
raise SystemExit(0 if FAIL == 0 else 1)
