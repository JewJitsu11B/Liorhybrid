"""Independent check of `lean/Custodes/Algebra/Marginal.lean` (exact arithmetic + an LP cross-check).

Builds the marginalization matrix from assignments directly (own code, not the Lean definition),
then checks:
* each Farkas witness y: y^T M >= 0 on every global assignment and y.p < 0 (exact, Fractions);
* each global distribution q: q >= 0, sums to 1, and M q = p (exact);
* scipy LP feasibility agrees (cyclic models infeasible, acyclic feasible);
* Vorob'ev, empirically: 200 random pairwise-consistent families on the acyclic cover XY, YZ all
  glue (LP); on the cyclic cover XY, YZ, XZ some do not, and each infeasible one is caught by a
  Farkas vector recomputed from the LP dual and verified exactly.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import random
import sys
from fractions import Fraction as F
from itertools import product

import numpy as np
from scipy.optimize import linprog

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


def marg(n, ctxs):
    """Rows: (context k, outcome (va, vb)) in order (0,0),(1,0),(0,1),(1,1); cols: assignments."""
    cols = list(product((0, 1), repeat=n))            # cols[g][i] = value of variable i ...
    cols = [tuple((g >> i) & 1 for i in range(n)) for g in range(2 ** n)]  # ... as bits of g
    rows = []
    for a, b in ctxs:
        for va, vb in ((0, 0), (1, 0), (0, 1), (1, 1)):
            rows.append([F(int(s[a] == va and s[b] == vb)) for s in cols])
    return rows


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def lp_feasible(M, p):
    A = np.array([[float(x) for x in r] for r in M])
    res = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=np.array([float(x) for x in p]),
                  bounds=[(0, None)] * A.shape[1], method="highs")
    return res.status == 0


def check_model(name, n, ctxs, p, y=None, q=None):
    M = marg(n, ctxs)
    for k in range(len(ctxs)):
        ok(f"{name}: context {k} is a distribution", sum(p[4 * k:4 * k + 4]) == 1 and min(p[4 * k:4 * k + 4]) >= 0)
    if y is not None:
        col = [dot(y, [M[r][g] for r in range(len(M))]) for g in range(2 ** n)]
        ok(f"{name}: y^T M >= 0", min(col) >= 0)
        ok(f"{name}: y.p < 0", dot(y, p) < 0)
        ok(f"{name}: LP infeasible", not lp_feasible(M, p))
    if q is not None:
        ok(f"{name}: q >= 0", min(q) >= 0)
        ok(f"{name}: sum q = 1", sum(q) == 1)
        ok(f"{name}: M q = p", [dot(r, q) for r in M] == list(p))
        ok(f"{name}: LP feasible", lp_feasible(M, p))


H = F(1, 2)
TRI = [(0, 1), (1, 2), (0, 2)]
PATH = [(0, 1), (1, 2)]
CHSH = [(0, 2), (0, 3), (1, 2), (1, 3)]


def farkas_from_lp(M, p):
    """Phase-1 dual: maximize -y.p s.t. y^T M >= 0, -1 <= y <= 1; round to rationals, verify."""
    A = np.array([[float(x) for x in r] for r in M])
    res = linprog(np.array([float(x) for x in p]), A_ub=-A.T, b_ub=np.zeros(A.shape[1]),
                  bounds=[(-1, 1)] * A.shape[0], method="highs")
    if res.status != 0 or res.fun > -1e-9:
        return None
    return [F(x).limit_denominator(64) for x in res.x]


def random_pair(rng, corr_ok=None):
    """A random 2x2 joint with uniform-ish marginals given by a correlation parameter."""
    t = F(rng.randint(0, 8), 8)                       # P(equal)
    return [t / 2, (1 - t) / 2, (1 - t) / 2, t / 2], t


def main() -> int:
    check_model("triangle", 3, TRI, [H, 0, 0, H, H, 0, 0, H, 0, H, H, 0],
                y=[1, 2, 2, 1, -1, 0, 0, -1, 0, -1, -1, 0])
    check_model("path", 3, PATH, [H, 0, 0, H, H, 0, 0, H], q=[H, 0, 0, 0, 0, 0, 0, H])
    check_model("PR box", 4, CHSH, [H, 0, 0, H, H, 0, 0, H, H, 0, 0, H, 0, H, H, 0],
                y=[1, 3, 3, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1])
    # the CHSH functional is <= 2 on every deterministic assignment (Bell), i.e. y^T M >= 0 above;
    # check the classical bound directly too
    best = max(sum(s * (1 if (va == vb) else -1) for s, (va, vb) in
                   zip((1, 1, 1, -1), ((a0, b0), (a0, b1), (a1, b0), (a1, b1))))
               for a0, a1, b0, b1 in product((0, 1), repeat=4))
    ok("CHSH classical bound = 2", best == 2)

    rng = random.Random(11)
    cyc_bad = 0
    for trial in range(200):
        pairs = [random_pair(rng) for _ in range(3)]
        p_tri = [x for pr, _ in pairs for x in pr]
        p_path = [x for pr, _ in pairs[:2] for x in pr]
        ok(f"Vorob'ev: acyclic trial {trial} glues", lp_feasible(marg(3, PATH), p_path))
        M = marg(3, TRI)
        if not lp_feasible(M, p_tri):
            cyc_bad += 1
            y = farkas_from_lp(M, p_tri)
            good = y is not None and min(dot(y, [M[r][g] for r in range(12)]) for g in range(8)) >= 0 \
                and dot(y, p_tri) < 0
            ok(f"cyclic trial {trial}: exact Farkas witness", good)
    ok(f"cyclic cover has non-gluing families ({cyc_bad}/200)", cyc_bad > 0)
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
