"""Independent check of `lean/Custodes/Algebra/Marginal.lean` (exact arithmetic + an LP cross-check).

Reads the models from the Lean file itself: each `checkFarkas` / `checkGlobal` theorem names its
contexts, its empirical model p and its witness (y or q), and those definitions are parsed from the
same file, so a changed number in the Lean data reaches this check. Builds the marginalization matrix
from assignments directly (own code, not the Lean definition), then checks:
* each Farkas witness y: y^T M >= 0 on every global assignment and y.p < 0 (exact, Fractions);
* each global distribution q: q >= 0, sums to 1, and M q = p (exact);
* scipy LP feasibility agrees (cyclic models infeasible, acyclic feasible);
* Vorob'ev, empirically: 200 random pairwise-consistent families on the acyclic cover XY, YZ all
  glue (LP); on the cyclic cover XY, YZ, XZ some do not, and each infeasible one is caught by a
  Farkas vector recomputed from the LP dual and verified exactly.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # BLAS would otherwise start one thread per core (measured up to 78)
import random
import re
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float
from scipy.optimize import OptimizeResult, linprog

if TYPE_CHECKING:
    import numpy.typing as npt
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray   # jaxtyping needs the bare class at run time; the checkers see the dtype

# Shapes (jaxtyping): a marginalization matrix M has one row per (context, outcome) and one column per
# global assignment; a distribution p has one entry per row. These annotations are inert when the
# script runs; tests/test_shapes_units.py imports the module through jaxtyping's hook with beartype,
# where a wrong shape raises.
Matrix = Float[FloatArray, "rows cols"]
RowVector = Float[FloatArray, "rows"]
Num = F | int     # exact entries: Fractions, with plain ints where the data writes 0, 1, -1


def _highs_one_thread(linprog: Callable[..., OptimizeResult]) -> None:
    """HiGHS sizes a global worker pool on its first solve (half the cores, 16 here); a first solve with
    threads=1 keeps the whole process to one solver thread. Results and output are unchanged."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # scipy notes that 'threads' is passed through to HiGHS
        linprog([1.0], A_ub=[[-1.0]], b_ub=[-1.0], method="highs", options={"threads": 1})

# Under G6 the check runs from a copy of python/; the gate passes the target root (read-only).
_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Algebra/Marginal.lean"

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


def bad(label: str) -> None:
    """A defect in reading the Lean data: counted as a FAIL, never as a PASS (the count stays comparable)."""
    global nfail
    nfail += 1
    print("FAIL", label)


def marg(n: int, ctxs: Sequence[tuple[int, int]]) -> list[list[F]]:
    """Rows: (context k, outcome (va, vb)) in order (0,0),(1,0),(0,1),(1,1); cols: assignments."""
    cols: list[tuple[int, ...]] = list(product((0, 1), repeat=n))   # cols[g][i] = value of variable i ...
    cols = [tuple((g >> i) & 1 for i in range(n)) for g in range(2 ** n)]  # ... as bits of g
    rows: list[list[F]] = []
    for a, b in ctxs:
        for va, vb in ((0, 0), (1, 0), (0, 1), (1, 1)):
            rows.append([F(int(s[a] == va and s[b] == vb)) for s in cols])
    return rows


def dot(u: Sequence[Num], v: Sequence[Num]) -> Num:
    return sum(x * y for x, y in zip(u, v))


def float_matrix(M: Sequence[Sequence[Num]]) -> Matrix:
    return np.array([[float(x) for x in r] for r in M])


def float_vector(p: Sequence[Num]) -> RowVector:
    return np.array([float(x) for x in p])


def lp_status(A: Matrix, b: RowVector) -> int:
    """HiGHS status of the feasibility LP  A q = b, q >= 0  (0 = feasible)."""
    res = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=b, bounds=[(0, None)] * A.shape[1], method="highs")
    return res.status


def lp_feasible(M: Sequence[Sequence[Num]], p: Sequence[Num]) -> bool:
    return lp_status(float_matrix(M), float_vector(p)) == 0


def check_model(name: str, n: int, ctxs: Sequence[tuple[int, int]], p: Sequence[Num],
                y: Sequence[Num] | None = None, q: Sequence[Num] | None = None) -> None:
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


# The covers of the Vorob'ev experiment below (this script's own recipe, not Lean data).
TRI = [(0, 1), (1, 2), (0, 2)]
PATH = [(0, 1), (1, 2)]

# A model as Marginal.lean states it: (theorem, variables, contexts, p, Farkas y or None, global q or None).
Model = tuple[str, int, list[tuple[int, int]], list[F], list[F] | None, list[F] | None]
CERT = re.compile(r"theorem (\w+) : (checkFarkas|checkGlobal) \(margMat (\d+) (\d+) (\w+)\) (\w+) (\w+) = true")


def parse_q(tok: str) -> F:
    """A rational as the Lean data writes it: `1/2`, `0`, `-1`, possibly parenthesised."""
    return F(tok.strip().strip("()").replace(" ", ""))


def parse_lean(src: str) -> list[Model]:
    """Every `checkFarkas` / `checkGlobal` certificate theorem of Marginal.lean, with its data resolved by name."""
    ctxs = {m.group(1): [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", m.group(2))]
            for m in re.finditer(r"def (\w+) : List \(ℕ × ℕ\) := \[(.*?)\]", src)}
    vecs: dict[str, tuple[int, list[F]]] = {}
    for m in re.finditer(r"def (\w+) : Fin (\d+) → ℚ :=\s*!\[(.*?)\]", src, re.S):
        vecs[m.group(1)] = (int(m.group(2)), [parse_q(x) for x in m.group(3).split(",")])
    models: list[Model] = []
    for m in CERT.finditer(src):
        thm, kind, k, c, ctx, p_name, w_name = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), \
            m.group(5), m.group(6), m.group(7)
        if ctx not in ctxs or p_name not in vecs or w_name not in vecs:
            bad(f"{thm}: {ctx}, {p_name} or {w_name} is not defined in Marginal.lean")
            continue
        cs, (kp, p), (kw, w) = ctxs[ctx], vecs[p_name], vecs[w_name]
        n = c.bit_length() - 1
        want_w = k if kind == "checkFarkas" else c
        if c != 2 ** n or k != 4 * len(cs) or kp != k or len(p) != k or kw != want_w or len(w) != want_w:
            bad(f"{thm}: sizes disagree (margMat {k} {c}, {len(cs)} contexts, |{p_name}| = {len(p)}, "
                f"|{w_name}| = {len(w)})")
            continue
        models.append((thm, n, cs, p, w if kind == "checkFarkas" else None, w if kind == "checkGlobal" else None))
    return models


def farkas_lp(Mt: Float[FloatArray, "cols rows"], p: RowVector) -> RowVector | None:
    """Phase-1 dual: maximize -y.p s.t. y^T M >= 0, -1 <= y <= 1 (float y, or None). Takes M transposed."""
    res = linprog(p, A_ub=-Mt, b_ub=np.zeros(Mt.shape[0]), bounds=[(-1, 1)] * Mt.shape[1], method="highs")
    if res.status != 0 or res.fun is None or res.fun > -1e-9:
        return None
    # Any: scipy-stubs types res.x as optype's Array1D, which neither checker resolves at python_version 3.10
    y: RowVector = res["x"]
    return y


def farkas_from_lp(M: Sequence[Sequence[Num]], p: Sequence[Num]) -> list[F] | None:
    """The LP dual rounded to rationals; the caller verifies it exactly."""
    y = farkas_lp(float_matrix(list(zip(*M))), float_vector(p))
    if y is None:
        return None
    return [F(x).limit_denominator(64) for x in y]


def random_pair(rng: random.Random) -> tuple[list[F], F]:
    """A random 2x2 joint with uniform-ish marginals given by a correlation parameter."""
    t = F(rng.randint(0, 8), 8)                       # P(equal)
    return [t / 2, (1 - t) / 2, (1 - t) / 2, t / 2], t


def main() -> int:
    _highs_one_thread(linprog)
    models = parse_lean(LEAN.read_text(encoding="utf-8"))
    if not models:
        bad(f"no checkFarkas / checkGlobal certificate found in {LEAN.name}")
    for thm, n, cs, p, y, q in models:     # Specker's triangle, the path cover, the PR box, in file order
        check_model(thm, n, cs, p, y=y, q=q)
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
