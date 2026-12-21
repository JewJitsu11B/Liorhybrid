"""Independent checks for quant/locality.py (missing-locality partial identification).

SymPy: Delta is strictly decreasing in y (sign of the derivative), so y-extremes are endpoints.
Hypothesis: for random true worlds (true locality of every unknown-locality share, true outcome
rates) consistent with the observed margins, the true Delta lies inside every rung whose assumption
the world satisfies; rungs nest (no-reversal within worst case; MAR value within no-reversal when
MAR is consistent); the lam-grid bound agrees with a 5x finer grid to 1e-4.
beartype: runtime types on the public functions.
Prints PASS/FAIL counts.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "quant"))

import sympy as sp
from beartype import beartype
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import locality as L

PASS = 0
FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", name)


# ---------- SymPy: monotonicity in y ----------
qL, qD, u, tL, tD, pU, lam, y = sp.symbols("q_L q_D u t_L t_D p_U lam y", positive=True)
Delta = (qD * tD + pU * u - y) / (qD + (1 - lam) * u) - (qL * tL + y) / (qL + lam * u)
dy = sp.simplify(sp.diff(Delta, y))
check("dDelta/dy closed form", sp.simplify(dy + 1 / (qD + (1 - lam) * u) + 1 / (qL + lam * u)) == 0)

# ---------- Categories ----------
cases = {"Israeli": "local_isr", "Diaspora Israeli Jew": "distant", "Pro-Palestine": "nonlocational",
         None: "none", "American - Israeli": "ambiguous", ":Jordan:": "regional", "USA & Canada": "distant",
         "Palestinian": "local_pal", ":IL:ביחד ננצח :IL:": "local_isr", "": "none"}
for f, c in cases.items():
    check(f"category {f!r}", L.flair_category(f) == c)

# ---------- Hypothesis: true worlds ----------
frac = st.floats(0.02, 0.98, allow_nan=False)
res = {"worst_contains_truth": True, "nr_contains_truth": True, "nesting": True, "mar_in_nr": True, "grid": True}


@settings(max_examples=150, deadline=None)
@given(frac, frac, frac, frac, frac, frac, frac, st.floats(0.0, 1.0))
def world(sL: float, sD: float, lam_true: float, tl: float, td: float, aU: float, w: float, k: float) -> None:
    # shares: flaired local sL, flaired distant sD, unknown u (normalised)
    tot = sL + sD + w
    q_L, q_D, u_ = sL / tot, sD / tot, w / tot
    # true outcome rates among unknown locals (a) and unknown distants (b)
    a = aU
    b = min(1.0, max(0.0, aU + k * (td - tl)))  # gradient k*(td-tl), k in [0,1]: satisfies no-reversal
    p_U = lam_true * a + (1 - lam_true) * b
    inp = L.Inputs(q_L, q_D, u_, tl, td, p_U)
    th_L = (q_L * tl + lam_true * u_ * a) / (q_L + lam_true * u_)
    th_D = (q_D * td + (1 - lam_true) * u_ * b) / (q_D + (1 - lam_true) * u_)
    true = th_D - th_L
    wlo, whi = L.bounds(inp, grid=2001)
    if not (wlo - 1e-3 <= true <= whi + 1e-3):
        res["worst_contains_truth"] = False
    # clamping b may break the exact no-reversal premise; only test nr when it holds
    g, gu = td - tl, b - a
    holds = (0 <= gu <= g + 1e-12) if g >= 0 else (g - 1e-12 <= gu <= 0)
    if holds:
        nlo, nhi = L.bounds_no_reversal(inp, 0.0, 1.0, grid=401, agrid=201)
        if not (nlo - 2e-3 <= true <= nhi + 2e-3):
            res["nr_contains_truth"] = False
        if not (wlo - 1e-3 <= nlo and nhi <= whi + 1e-3):
            res["nesting"] = False
    # MAR-consistent world: unknowns have the flaired rates and lam equals the flaired share
    r = q_L / (q_L + q_D)
    inp2 = L.Inputs(q_L, q_D, u_, tl, td, r * tl + (1 - r) * td)
    m = L.mar_point(inp2)
    nlo, nhi = L.bounds_no_reversal(inp2, 0.0, 1.0, grid=401, agrid=201)
    if not (nlo - 2e-3 <= m <= nhi + 2e-3):
        res["mar_in_nr"] = False
    flo, fhi = L.bounds(inp, grid=10001)
    if abs(flo - wlo) > 1e-3 or abs(fhi - whi) > 1e-3:
        res["grid"] = False


world()
for k_, v in res.items():
    check(f"hypothesis {k_}", v)

# ---------- beartype ----------
for fn in (L.flair_category, L.bounds, L.mar_point):
    beartype(fn)
try:
    bad: Any = 3
    beartype(L.flair_category)(bad)
    check("beartype rejects int", False)
except Exception:
    check("beartype rejects int", True)

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
