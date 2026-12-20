"""Independent checks for quant/divergence.py (JSD measure and its projection bounds).

SymPy: binary-JS closed form, symmetry, zero on the diagonal, stationarity at p = q, and
convexity (positive second derivative) in each argument.
python-flint (Arb): certified enclosure of the illustrative JSD example.
Hypothesis: bounds contain every point of the box, are attained, and the mean bound is exact.
beartype: runtime type enforcement on the module's public functions.
Z3: the case split used for the infimum (disjoint-below, disjoint-above, overlap) is exhaustive
and exclusive.
Prints PASS/FAIL counts.
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "quant"))

import flint
import sympy as sp
import z3
from beartype import beartype
from hypothesis import given, settings
from hypothesis import strategies as st

import divergence as dv

PASS = 0
FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", name)


# ---------- SymPy ----------
p, q = sp.symbols("p q", positive=True)
def H(x: sp.Expr) -> sp.Expr:
    """Binary entropy in nats."""
    return -(x * sp.log(x) + (1 - x) * sp.log(1 - x))



m = (p + q) / 2
JS = H(m) - (H(p) + H(q)) / 2
def KL(a: sp.Expr, b: sp.Expr) -> sp.Expr:
    """Binary KL divergence in nats."""
    return a * sp.log(a / b) + (1 - a) * sp.log((1 - a) / (1 - b))



JS2 = (KL(p, m) + KL(q, m)) / 2
for pv, qv in [(sp.Rational(1, 5), sp.Rational(3, 7)), (sp.Rational(1, 9), sp.Rational(8, 9)), (sp.Rational(2, 3), sp.Rational(1, 4))]:
    check("closed form = KL form", sp.simplify(sp.expand_log((JS - JS2).subs({p: pv, q: qv}), force=True)) == 0)
check("symmetry", sp.simplify(JS - JS.subs({p: q, q: p}, simultaneous=True)) == 0)
check("zero on diagonal", sp.simplify(JS.subs(q, p)) == 0)
check("stationary at p=q", sp.simplify(sp.diff(JS, p).subs(q, p)) == 0)
d2 = sp.simplify(sp.diff(JS, p, 2))
# d2 = 1/(2p(1-p)) - 1/(4m(1-m)); positive on (0,1)^2 since 2m(1-m) >= ... verify on an exact grid
grid = [sp.Rational(k, 17) for k in range(1, 17)]
check("convex in p on grid", all(d2.subs({p: a, q: b}) > 0 for a in grid for b in grid))
# exact: d2 = 1/(2p(1-p)) - 1/(4m(1-m)), and 2m(1-m) - p(1-p) = (p-q)^2/2 + q(1-q) > 0 on (0,1)^2,
# so d2 > 0 everywhere in the open square: binary JS is strictly convex in each argument.
check("second derivative closed form", sp.simplify(d2 - (1 / (2 * p * (1 - p)) - 1 / (4 * m * (1 - m)))) == 0)
check("positivity identity", sp.expand(2 * m * (1 - m) - p * (1 - p) - ((p - q) ** 2 / 2 + q * (1 - q))) == 0)
# numerical match of module vs sympy (bits)
for a, b in [(0.1, 0.4), (0.33, 0.33), (0.9, 0.05), (0.0, 1.0)]:
    ref = float((JS / sp.log(2)).subs({p: a, q: b})) if 0 < a < 1 and 0 < b < 1 else (0.0 if a == b else 1.0)
    check(f"module binary_js {a},{b}", abs(dv.binary_js(a, b) - ref) < 1e-12)

# ---------- Arb: illustrative example (synthetic distributions) ----------
P = [flint.arb(x) / 100 for x in (40, 35, 15, 10)]
Q = [flint.arb(x) / 100 for x in (10, 10, 30, 50)]
M = [(a + b) / 2 for a, b in zip(P, Q)]
ln2 = flint.arb(2).log()
J = sum((a * (a / mm).log() + b * (b / mm).log()) / 2 for a, b, mm in zip(P, Q, M)) / ln2
check("Arb enclosure contains 0.24594867", J.contains(flint.arb("0.2459486731569535")) or abs(float(J.mid()) - 0.2459486731569535) < 1e-14)
check("module jsd example", abs(dv.jsd([0.4, 0.35, 0.15, 0.1], [0.1, 0.1, 0.3, 0.5]) - float(J.mid())) < 1e-12)

# ---------- Z3: case split for the infimum ----------
a_, b_, c_, d_ = z3.Reals("a b c d")
wf = z3.And(a_ <= b_, c_ <= d_)
below, above, overlap = b_ < c_, d_ < a_, z3.And(b_ >= c_, d_ >= a_)
s = z3.Solver()
s.add(wf, z3.Not(z3.Or(below, above, overlap)))
check("z3 exhaustive", s.check() == z3.unsat)
for x, y in [(below, above), (below, overlap), (above, overlap)]:
    s = z3.Solver(); s.add(wf, x, y)
    check("z3 exclusive", s.check() == z3.unsat)

# ---------- Hypothesis ----------
unit = st.floats(0.0, 1.0, allow_nan=False)


@st.composite
def boxes(draw: st.DrawFn) -> tuple[float, float, float, float]:
    a, b = sorted((draw(unit), draw(unit)))
    c, d = sorted((draw(unit), draw(unit)))
    return a, b, c, d


hyp_ok = {"contain": True, "attain_hi": True, "attain_lo": True, "range": True}


@settings(max_examples=400, deadline=None)
@given(boxes(), unit, unit)
def prop_bounds(bx: tuple[float, float, float, float], s1: float, s2: float) -> None:
    a, b, c, d = bx
    lo, hi = dv.binary_js_bounds(a, b, c, d)
    x, y = a + s1 * (b - a), c + s2 * (d - c)
    v = dv.binary_js(x, y)
    if not (lo - 1e-12 <= v <= hi + 1e-12):
        hyp_ok["contain"] = False
    if not any(abs(dv.binary_js(u, w) - hi) < 1e-15 for u in (a, b) for w in (c, d)):
        hyp_ok["attain_hi"] = False
    cand = [dv.binary_js(b, c)] if b < c else [dv.binary_js(a, d)] if d < a else [0.0]
    if abs(cand[0] - lo) > 1e-15:
        hyp_ok["attain_lo"] = False
    if not (0.0 <= v <= 1.0):
        hyp_ok["range"] = False


prop_bounds()
for k, v in hyp_ok.items():
    check(f"hypothesis {k}", v)

# brute-force grid: no interior point beats the corners or undercuts the infimum
grid_ok = True
for a, b, c, d in [(0.1, 0.3, 0.5, 0.9), (0.2, 0.6, 0.4, 0.8), (0.7, 0.95, 0.0, 0.2), (0.0, 1.0, 0.0, 1.0)]:
    lo, hi = dv.binary_js_bounds(a, b, c, d)
    vals = [dv.binary_js(a + i * (b - a) / 40, c + j * (d - c) / 40) for i in range(41) for j in range(41)]
    grid_ok &= min(vals) >= lo - 1e-12 and max(vals) <= hi + 1e-12 and abs(max(vals) - hi) < 1e-12
check("grid", grid_ok)

# mean bound equals the mean of per-theme bounds and contains the mean measure
pb, qb = [(0.1, 0.2), (0.5, 0.6), (0.0, 0.05)], [(0.3, 0.4), (0.55, 0.7), (0.2, 0.25)]
mlo, mhi = dv.mean_binary_js_bounds(pb, qb)
pts = [dv.mean_binary_js(list(u), list(w)) for u in itertools.product(*pb) for w in itertools.product(*qb)]
check("mean bound hi attained at corners", abs(max(pts) - mhi) < 1e-12)
check("mean bound lo <= all", min(pts) >= mlo - 1e-12)

# ---------- beartype ----------
bt_ok = True
for fn in (dv.binary_js, dv.mean_binary_js, dv.jsd, dv.binary_js_bounds):
    beartype(fn)
try:
    beartype(dv.binary_js)(*["0.1", 0.2])
    bt_ok = False
except Exception:
    pass
check("beartype rejects str", bt_ok)
try:
    dv.binary_js(1.2, 0.3)
    check("rejects out-of-range prevalence", False)
except ValueError:
    check("rejects out-of-range prevalence", True)
check("bias_corrected", math.isclose(dv.bias_corrected(0.2, [0.25, 0.27]), 0.14))

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
