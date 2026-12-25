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
* the marginal-problem corpus (python/corpus/marginal, specs Q.marg_*, lean/Custodes/Inference/
  MarginalBounds.lean): each claim decided exactly from the tables and the target by vertex enumeration
  (sympy), never reading the witnesses, then the reported bounds, verdict and witnesses compared; planted
  faults refused for named reasons; the Frechet two-way bounds reproduced on 40 random margin pairs.
Prints PASS/FAIL counts; exits 1 on any FAIL. `check_marginal.py --certs FILE...` re-checks the given
marginal certificates only.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # BLAS would otherwise start one thread per core (measured up to 78)
import json
import math
import random
import re
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import sympy as sp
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


# ---------------------------------------------------------------------------------------------------------
# Marginal-problem certificates (lean/Custodes/Inference/MarginalBounds.lean, specs Q.marg_*): an exact
# re-check sharing no code with custodes_cert. The claim is decided from the tables and the target alone:
# both linear programs over the Frechet class { p >= 0 : M p = q } are solved by vertex enumeration in sympy
# (every basic solution of M p = q, exactly), never reading y, u, l or p_star; then the reported numbers are
# compared and the witnesses checked. M is built here from assignments: joint cells in mixed radix with
# variable 0 fastest, each scope's cells in mixed radix in its listed order, first variable fastest.

CORPUS = _ROOT / "python" / "corpus" / "marginal"
MARG_SPECS = ("Q.marg_upper", "Q.marg_lower", "Q.marg_verdict", "Q.marg_nonidentified", "Q.marg_no_joint")
Range = tuple[F, F] | None      # (min, max) of the target over the class, or None when the class is empty


class Malformed(ValueError):
    """A certificate this re-check cannot read; refused with a named reason."""


def _rat(v: object) -> F:
    if not isinstance(v, str):
        raise Malformed(f"not a rational string: {v!r}")
    try:
        return F(v)
    except (ValueError, ZeroDivisionError) as e:
        raise Malformed(f"not a rational string: {v!r}") from e


def _list(v: object) -> list[object] | None:
    """v as a JSON array (elements not yet inspected), or None."""
    return cast("list[object]", v) if isinstance(v, list) else None


def _obj(v: object) -> dict[str, object] | None:
    """v as a JSON object (values not yet inspected), or None."""
    return cast("dict[str, object]", v) if isinstance(v, dict) else None


def _rats(v: object, n: int | None = None) -> list[F]:
    xs = _list(v)
    if xs is None or (n is not None and len(xs) != n):
        raise Malformed(f"expected a list of {n} rationals")
    return [_rat(x) for x in xs]


def _ints(v: object) -> list[int]:
    xs = _list(v)
    if xs is None:
        raise Malformed("expected a list of integers")
    out: list[int] = []
    for x in xs:
        if not isinstance(x, int) or isinstance(x, bool):
            raise Malformed("expected a list of integers")
        out.append(x)
    return out


def joint_cells(ar: Sequence[int]) -> list[tuple[int, ...]]:
    """Every assignment of the variables, variable 0 fastest (so the index of a tuple is its mixed radix)."""
    return [tuple(reversed(t)) for t in product(*[range(a) for a in reversed(ar)])]


def scope_rows(ar: Sequence[int], scopes: Sequence[Sequence[int]]) -> list[list[F]]:
    """One row per (scope, scope cell): 1 on the joint cells that restrict to that scope cell."""
    js = joint_cells(ar)
    out: list[list[F]] = []
    for S in scopes:
        local = [tuple(reversed(t)) for t in product(*[range(ar[v]) for v in reversed(S)])]
        for cell in local:
            out.append([F(int(all(s[v] == cell[i] for i, v in enumerate(S)))) for s in js])
    return out


def frechet_vertices(M: Sequence[Sequence[F]], q: Sequence[F]) -> list[list[F]]:
    """Every vertex of { p >= 0 : M p = q }: the nonnegative basic solutions, exactly (sympy)."""
    full = sp.Matrix([[sp.Rational(str(x)) for x in r] for r in M])
    rhs = sp.Matrix([sp.Rational(str(x)) for x in q])
    r, c = full.rank(), len(M[0])
    if full.row_join(rhs).rank() != r:
        return []                       # M p = q has no solution at all
    out: list[list[F]] = []
    for B in combinations(range(c), r):
        sub = sp.Matrix([[full[i, j] for j in B] for i in range(len(M))])
        if sub.rank() < r:
            continue
        sol, _ = sub.gauss_jordan_solve(rhs)
        x = [F(str(sol[i])) for i in range(r)]
        if min(x, default=F(0)) < 0:
            continue
        p = [F(0)] * c
        for j, v in zip(B, x):
            p[j] = v
        if p not in out:
            out.append(p)
    return out


_VERTICES: dict[str, list[list[F]]] = {}     # by (arities, scopes, tables): several certificates share data


def target_range(ar: Sequence[int], scopes: Sequence[Sequence[int]], q: Sequence[F],
                 cf: Sequence[F]) -> Range:
    """(min, max) of cf.p over the class from its vertices (the class is a bounded polytope)."""
    key = repr((list(ar), [list(S) for S in scopes], list(q)))
    if key not in _VERTICES:
        _VERTICES[key] = frechet_vertices(scope_rows(ar, scopes), q)
    V = _VERTICES[key]
    if not V:
        return None
    vals = [dot(cf, p) for p in V]
    return F(min(vals)), F(max(vals))


def in_class(M: Sequence[Sequence[F]], q: Sequence[F], p: Sequence[F]) -> str | None:
    """None if p is a joint distribution matching every table, else why not."""
    if len(p) != len(M[0]):
        return "wrong length"
    if min(p) < 0:
        return "a negative cell"
    if sum(p) != 1:
        return "total mass is not one"
    if [dot(r, p) for r in M] != list(q):
        return "a table entry is missed"
    return None


def recheck_marginal(cert: object) -> str | None:
    """None if the certificate's claim holds and its witnesses check, else the named reason."""
    try:
        cobj = _obj(cert)
        if cobj is None or cobj.get("spec_id") not in MARG_SPECS:
            return f"out_of_scope: {cobj.get('spec_id') if cobj is not None else cert!r}"
        s, d = str(cobj["spec_id"]), _obj(cobj.get("data"))
        if d is None:
            raise Malformed("data")
        ar = _ints(d.get("vars"))
        sc_raw = _list(d.get("scopes"))
        if not sc_raw:
            raise Malformed("scopes")
        scopes = [_ints(S) for S in sc_raw]
        if not ar or min(ar) < 1 or any(not S or len(set(S)) != len(S) or min(S) < 0 or max(S) >= len(ar)
                                        for S in scopes):
            raise Malformed("arities or scopes")
        if math.prod(ar) > 1024:
            raise Malformed("more than 1024 joint cells")
        tb = _list(d.get("tables"))
        if tb is None or len(tb) != len(scopes):
            raise Malformed("one table per scope")
        tables = [_rats(t, math.prod(ar[v] for v in S)) for t, S in zip(tb, scopes)]
        if any(min(t) < 0 or sum(t) != 1 for t in tables):
            raise Malformed("every table must be nonnegative and sum to one")
    except Malformed as e:
        return f"malformed: {e}"
    q = [x for t in tables for x in t]
    M = scope_rows(ar, scopes)
    k, c = len(M), len(M[0])
    try:
        if s == "Q.marg_no_joint":
            if frechet_vertices(M, q):
                return "joint_exists: the tables admit a joint distribution"
            y = _rats(d.get("y"), k)
            if min(dot(y, [M[r][g] for r in range(k)]) for g in range(c)) < 0 or dot(y, q) >= 0:
                return "farkas_invalid: y^T M >= 0 and y.q < 0 fail"
            return None
        cf = _rats(d.get("c"), c)
        rng = target_range(ar, scopes, q, cf)
        if rng is None:
            return "vacuous: the tables admit no joint distribution, so no bound is a claim about one"
        lo, hi = rng
        if s == "Q.marg_nonidentified":
            if lo == hi:
                return f"identified: every matching joint gives {lo}"
            p, p2 = _rats(d.get("p"), c), _rats(d.get("p_prime"), c)
            for name, w in (("p", p), ("p_prime", p2)):
                why = in_class(M, q, w)
                if why:
                    return f"attain_invalid: {name} is not in the class ({why})"
            if dot(cf, p) == dot(cf, p2):
                return "same_target: p and p_prime give the same target"
            return None
        sides = {"Q.marg_upper": [("u", "y", "p_star", "upper")], "Q.marg_lower": [("l", "y", "p_star", "lower")],
                 "Q.marg_verdict": [("L", "y_lower", "p_lower", "lower"), ("U", "y_upper", "p_upper", "upper")]}[s]
        for vkey, ykey, pkey, side in sides:
            want = hi if side == "upper" else lo
            got = _rat(d.get(vkey))
            if got != want:
                return f"bound_mismatch: {vkey} = {got}, the {side} bound is {want}"
            y = _rats(d.get(ykey), k)
            col = [dot(y, [M[r][g] for r in range(k)]) for g in range(c)]
            dual_ok = all((a >= b) if side == "upper" else (a <= b) for a, b in zip(col, cf))
            if not dual_ok:
                return f"dual_infeasible: {ykey} violates M^T y {'>=' if side == 'upper' else '<='} c"
            if dot(y, q) != got:
                return f"dual_value: {ykey}.q = {dot(y, q)}, not {got}"
            p = _rats(d.get(pkey), c)
            why = in_class(M, q, p)
            if why:
                return f"attain_invalid: {pkey} is not in the class ({why})"
            if dot(cf, p) != got:
                return f"attain_value: c.{pkey} = {dot(cf, p)}, not {got}"
        if s == "Q.marg_verdict":
            tau = _rat(d.get("tau"))
            want_v = "accept" if tau < lo else "reject" if hi < tau else "abstain"
            if d.get("verdict") != want_v:
                return f"verdict_mismatch: claimed {d.get('verdict')!r}, the range [{lo}, {hi}] against {tau} " \
                       f"gives {want_v}"
        return None
    except Malformed as e:
        return f"malformed: {e}"


def corrupt(cert: Any, how: str) -> Any:
    """A planted fault: the certificate with one named corruption (the sha256 is not recomputed)."""
    c = json.loads(json.dumps(cert))
    d = c["data"]
    if how == "dual_cell_off":              # one dual entry one unit of the denominator lower
        y = [F(x) for x in d["y"]]
        i = max(range(len(y)), key=lambda j: y[j])
        y[i] -= F(1, F(d["u"]).denominator)
        d["y"] = [str(x) for x in y]
    elif how == "u_unit_below":             # the bound one unit of the denominator below the maximum
        u = F(d["u"])
        d["u"] = str(u - F(1, u.denominator))
    elif how == "p_star_entry_off":         # the attaining joint moves mass between two cells: a table entry missed
        p = [F(x) for x in d["p_star"]]
        i = next(j for j, x in enumerate(p) if x > 0)
        p[i] -= F(1, 5)
        p[(i + 1) % len(p)] += F(1, 5)
        d["p_star"] = [str(x) for x in p]
    elif how == "p_star_negative":          # every table still matched, one cell negative
        p = [F(x) for x in d["p_star"]]
        p = [p[0] - F(1, 5), p[1] + F(1, 5), p[2] + F(1, 5), p[3] - F(1, 5)]
        d["p_star"] = [str(x) for x in p]
    elif how == "inconsistent_tables":      # the second pair table moves Y to 3/4: no joint at all
        d["tables"][1] = ["1/8", "3/8", "1/8", "3/8"]
    elif how == "p_prime_equals_p":
        d["p_prime"] = list(d["p"])
    elif how == "verdict_to_accept":
        d["verdict"] = "accept"
    elif how == "tables_consistent":        # the third pair table made X = Z: a joint exists
        d["tables"][2] = ["1/2", "0", "0", "1/2"]
    elif how == "farkas_y_off":
        d["y"][0] = str(F(d["y"][0]) - 5)
    elif how == "tables_disagree":          # the pair tables of the bound disagree on Y (vacuity)
        d["tables"][1] = ["1/8", "3/8", "1/8", "3/8"]
    else:
        raise ValueError(how)
    return c


# (corpus certificate, corruption, the reason it must be refused for)
PLANTED: list[tuple[str, str, str]] = [
    ("sixty_forty_upper", "dual_cell_off", "dual_infeasible"),
    ("sixty_forty_upper", "u_unit_below", "bound_mismatch"),
    ("sixty_forty_upper", "p_star_entry_off", "attain_invalid"),
    ("sixty_forty_lower", "p_star_negative", "attain_invalid"),
    ("xor_upper", "inconsistent_tables", "vacuous"),
    ("xor_nonidentified", "p_prime_equals_p", "same_target"),
    ("sixty_forty_tie", "verdict_to_accept", "verdict_mismatch"),
    ("specker_no_joint", "tables_consistent", "joint_exists"),
    ("specker_no_joint", "farkas_y_off", "farkas_invalid"),
    ("xor_threeway_point", "tables_disagree", "vacuous"),
]


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check_marginal_corpus() -> None:
    files = sorted(CORPUS.glob("*.json"))
    ok(f"marginal corpus present ({len(files)} certificates)", len(files) >= 14)
    certs = {f.stem: json.loads(f.read_text(encoding="utf-8"), object_pairs_hook=once) for f in files}
    for name, cert in certs.items():
        why = recheck_marginal(cert)
        ok(f"marginal certificate {name}.json: {why}", why is None)
    for name, how, want in PLANTED:
        if name not in certs:
            bad(f"planted fault {name}/{how}: {name}.json missing")
            continue
        why = recheck_marginal(corrupt(certs[name], how))
        ok(f"planted fault {name}/{how}: refused as {why}, want {want}", why is not None and why.startswith(want))
    # Frechet (1951) / Hoeffding (1940), two binary events: the exact range of P(A and B) is
    # [max(0, a + b - 1), min(a, b)]; the vertex enumeration must reproduce it
    rng = random.Random(1951)
    for trial in range(40):
        a, b = F(rng.randint(0, 10), 10), F(rng.randint(0, 10), 10)
        r = target_range([2, 2], [[0], [1]], [1 - a, a, 1 - b, b], [F(0), F(0), F(0), F(1)])
        ok(f"Frechet trial {trial}: a = {a}, b = {b}: range {r}", r == (max(F(0), a + b - 1), min(a, b)))


def main() -> int:
    if sys.argv[1:2] == ["--certs"]:        # re-check the given marginal certificates only
        for f in sys.argv[2:]:
            why = recheck_marginal(json.loads(Path(f).read_text(encoding="utf-8"), object_pairs_hook=once))
            ok(f"marginal certificate {f}: {why}", why is None)
        print(f"PASS={npass} FAIL={nfail}")
        return 1 if nfail else 0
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
    check_marginal_corpus()
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
