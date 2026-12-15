"""Exact sharp NIE interval for python/check_mediation_example.py, with exact dual certificates.

check_mediation_example.py:113-130 (`sharp_nie`) computes the sharp interval of the natural indirect
effect by two floating-point HiGHS linear programs and reports [1.175, 3.350] as "numerical only".
This tool recomputes both programs in exact rational arithmetic and proves optimality:

  LP (sharp NIE, min and max):  optimise  sum_m w_m g_m,  w_m = P1(m) - P0(m),
      s.t.  g_n - g_m <= d(m, n)       for all m != n in GRID   (the hypothesis, Lipschitz in d)
            g_r  = OBS[r]              for r in OBS             (the mediator experiment)
            g_m >= 0                   for all m                (non-negative gain)

The data (GRID, OBS, P0, P1, cost, and the H1 cost parameters) are read from the script's own source
by AST, not retyped, and the script itself is not executed.

Solving: an own dense two-phase simplex in fractions.Fraction with Bland's rule (no HiGHS), run on
the primal AND separately on the LP dual. Checking: `verify_certificate` re-checks, in python-flint
fmpq arithmetic (a second exact implementation), that
  (1) the primal point is feasible,  (2) the dual multipliers are feasible,  (3) the objectives agree.
By weak duality (1)-(3) prove the endpoint is the exact optimum, whatever produced the numbers.

Planted faults (tools/independent/fixtures/arb/*.json with "tool": "mediation_exact"):
  corrupt one dual multiplier -> certificate refused; perturb an LP coefficient -> endpoint changes
  and the old certificate is refused for the perturbed LP.

Usage: python tools/independent/mediation_exact.py [--result FILE]
Prints PASS=n FAIL=m; exit 0 only if every genuine check passes and every fault is caught.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
from typing import Any, Callable, Sequence, TypedDict

Vec = list[Fr]
Mat = list[list[Fr]]
SimplexResult = tuple[str, Vec | None, Fr | None]     # (status, x, value); x and value set iff optimal


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True     # no free-threaded build before 3.13: the GIL is always on

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "check_mediation_example.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "arb"


# ----------------------------------------------------------------------------------------------
# exact two-phase simplex (Bland's rule):  minimise c.x  s.t.  A x <= b,  x >= 0
# ----------------------------------------------------------------------------------------------
def simplex_min(c: Sequence[Fr | int], A: Sequence[Sequence[Fr | int]],
                b: Sequence[Fr | int]) -> SimplexResult:
    """Return ("optimal", x, value) | ("infeasible", None, None) | ("unbounded", None, None)."""
    m, n = len(A), len(c)
    art_rows = [i for i in range(m) if b[i] < 0]
    k = len(art_rows)
    ncol = n + m + k
    T: Mat = []
    basis: list[int] = []
    for i in range(m):
        s = 1 if b[i] >= 0 else -1
        row = [Fr(s) * Fr(v) for v in A[i]] + [Fr(0)] * (m + k) + [Fr(s) * Fr(b[i])]
        row[n + i] = Fr(s)
        if s < 0:
            j = n + m + art_rows.index(i)
            row[j] = Fr(1)
            basis.append(j)
        else:
            basis.append(n + i)
        T.append(row)

    def run(cost: Vec, allowed: list[int]) -> str:
        while True:
            enter: int | None = None
            for j in allowed:
                if j in basis:
                    continue
                r = cost[j] - sum(cost[basis[i]] * T[i][j] for i in range(len(T)) if T[i][j])
                if r < 0:
                    enter = j
                    break
            if enter is None:
                return "optimal"
            best: tuple[Fr, int] | None = None
            for i in range(len(T)):
                if T[i][enter] > 0:
                    ratio = T[i][-1] / T[i][enter]
                    if best is None or ratio < best[0] or (ratio == best[0] and basis[i] < basis[best[1]]):
                        best = (ratio, i)
            if best is None:
                return "unbounded"
            pivot(best[1], enter)

    def pivot(r: int, j: int) -> None:
        pv = T[r][j]
        T[r] = [v / pv for v in T[r]]
        for i in range(len(T)):
            if i != r and T[i][j]:
                f = T[i][j]
                Ti, Tr = T[i], T[r]
                T[i] = [a - f * bb for a, bb in zip(Ti, Tr)]
        basis[r] = j

    if k:
        cost1 = [Fr(0)] * (n + m) + [Fr(1)] * k
        run(cost1, list(range(ncol)))
        if sum(T[i][-1] for i in range(len(T)) if basis[i] >= n + m) > 0:
            return "infeasible", None, None
        for i in range(len(T) - 1, -1, -1):           # drive zero-level artificials out of the basis
            if basis[i] >= n + m:
                col = next((jj for jj in range(n + m) if T[i][jj] != 0), None)
                if col is None:
                    del T[i]
                    del basis[i]
                else:
                    pivot(i, col)
    cost2 = [Fr(v) for v in c] + [Fr(0)] * (m + k)
    st = run(cost2, list(range(n + m)))
    if st == "unbounded":
        return "unbounded", None, None
    x = [Fr(0)] * n
    for i, j in enumerate(basis):
        if j < n:
            x[j] = T[i][-1]
    return "optimal", x, sum((Fr(ci) * xi for ci, xi in zip(c, x)), Fr(0))


def solve_with_dual(c: Vec, A: Mat, b: Vec) -> tuple[str, Vec | None, Vec | None, Fr | None]:
    """Primal min c.x, Ax<=b, x>=0, and its dual min b.y, -A^T y <= c, y>=0 (value = -primal)."""
    st, x, val = simplex_min(c, A, b)
    if st != "optimal":
        return st, None, None, None
    At: Mat = [[-A[i][j] for i in range(len(A))] for j in range(len(c))]
    st2, y, _ = simplex_min(list(b), At, list(c))
    if st2 != "optimal":
        return "dual_" + st2, x, None, val
    return "optimal", x, y, val


def verify_certificate(c: Sequence[Fr], A: Sequence[Sequence[Fr]], b: Sequence[Fr], x: Sequence[Fr],
                       y: Sequence[Fr]) -> tuple[bool, dict[str, bool], Fr]:
    """Exact (python-flint fmpq) check of a primal/dual pair for  min c.x, Ax <= b, x >= 0.

    Weak duality: for x primal-feasible and y >= 0 with A^T y + c >= 0,
    c.x >= -(A^T y).x >= -y.(A x) >= -b.y.  Equality c.x == -b.y proves both optimal.
    Returns (ok, details, value)."""
    from flint import fmpq

    def q(v: Fr | int) -> fmpq:
        f = Fr(v)
        return fmpq(f.numerator, f.denominator)

    cq = [q(v) for v in c]
    bq = [q(v) for v in b]
    Aq = [[q(v) for v in row] for row in A]
    xq = [q(v) for v in x]
    yq = [q(v) for v in y]
    zero = fmpq(0)
    det: dict[str, bool] = {}
    det["primal_nonneg"] = all(v >= zero for v in xq)
    det["primal_rows"] = all(sum((a * xv for a, xv in zip(row, xq)), zero) <= bi for row, bi in zip(Aq, bq))
    det["dual_nonneg"] = all(v >= zero for v in yq)
    det["dual_rows"] = all(sum((Aq[i][j] * yq[i] for i in range(len(Aq))), zero) + cq[j] >= zero
                           for j in range(len(cq)))
    pv = sum((a * b_ for a, b_ in zip(cq, xq)), zero)
    dv = -sum((a * b_ for a, b_ in zip(bq, yq)), zero)
    det["objectives_equal"] = pv == dv
    return all(det.values()), det, Fr(int(pv.p), int(pv.q))


# ----------------------------------------------------------------------------------------------
# data of check_mediation_example.py, read by AST
# ----------------------------------------------------------------------------------------------
class MedData(TypedDict):
    GRID: list[int]
    OBS: dict[int, Fr]
    P0: dict[int, Fr]
    P1: dict[int, Fr]
    d: Callable[[int, int], Fr]
    h1: tuple[Fr, ...]
    lines: dict[str, int]


class Side(TypedDict):
    c: Vec
    A: Mat
    b: Vec
    x: Vec
    y: Vec
    val: Fr


def load_data(path: Path = SCRIPT) -> MedData:
    src = path.read_text()
    tree = ast.parse(src)
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(a.name == "Fraction" for a in node.names):
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("GRID", "OBS", "P0", "P1")
                                                  for t in node.targets):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "cost":
            keep.append(node)
    # the namespace of code exec'd from the script: its values are as dynamic as exec makes them
    ns: dict[str, Any] = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    h1: tuple[Fr, ...] | None = None
    for call in ast.walk(tree):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "analyse"
                and len(call.args) >= 3 and isinstance(call.args[2], ast.Constant) and call.args[2].value == "H1"):
            h1 = tuple(eval(compile(ast.Expression(a), str(path), "eval"), ns) for a in call.args[:2])
    assert h1 is not None, "H1 call not found"
    lines = {n.name: n.lineno for n in tree.body if isinstance(n, ast.FunctionDef)}
    return {"GRID": ns["GRID"], "OBS": ns["OBS"], "P0": ns["P0"], "P1": ns["P1"], "d": ns["cost"](*h1),
            "h1": h1, "lines": lines}


def build_lp(data: MedData) -> tuple[Vec, Mat, Vec]:
    """Rows in the order of sharp_nie (itertools.product over GRID^2, m != n), then OBS equalities."""
    G, OBS, P0, P1, d = data["GRID"], data["OBS"], data["P0"], data["P1"], data["d"]
    w = [Fr(P1.get(m, 0)) - Fr(P0.get(m, 0)) for m in G]
    A: Mat = []
    b: Vec = []
    for m, n in product(G, repeat=2):
        if m != n:
            row = [Fr(0)] * len(G)
            row[n], row[m] = Fr(1), Fr(-1)
            A.append(row)
            b.append(Fr(d(m, n)))
    for r in sorted(OBS):
        e = [Fr(0)] * len(G)
        e[r] = Fr(1)
        A.append(e)
        b.append(Fr(OBS[r]))
        A.append([-v for v in e])
        b.append(-Fr(OBS[r]))
    return w, A, b


def sharp_exact(data: MedData) -> dict[str, Side]:
    """Exact endpoints with certificates: returns dict with lo/hi and (c, A, b, x, y) per side."""
    w, A, b = build_lp(data)
    out: dict[str, Side] = {}
    for side, c in (("lo", w), ("hi", [-v for v in w])):
        st, x, y, val = solve_with_dual(c, A, b)
        assert st == "optimal", (side, st)
        assert x is not None and y is not None and val is not None     # set whenever st == "optimal"
        out[side] = {"c": c, "A": A, "b": b, "x": x, "y": y, "val": val if side == "lo" else -val}
    return out


def dec(v: Fr, digits: int = 12) -> str:
    s = "-" if v < 0 else ""
    v = abs(v)
    ip = v.numerator // v.denominator
    frac = v - ip
    ds = int(frac * 10 ** digits)
    exact = frac * 10 ** digits == ds
    return f"{s}{ip}.{ds:0{digits}d}" + ("" if exact else "...")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result")
    args = ap.parse_args(argv)
    os.environ.setdefault("FLINT_NUM_THREADS", "1")
    import flint
    flint.ctx.threads = 1
    gil_off = not gil_enabled()

    npass = nfail = 0

    def ok(label: str, cond: bool) -> None:
        nonlocal npass, nfail
        if cond:
            npass += 1
        else:
            nfail += 1
            print("FAIL", label)

    ok("GIL off after importing flint", gil_off)
    data = load_data()
    print(f"data from {SCRIPT.relative_to(ROOT)} (sharp_nie at line {data['lines']['sharp_nie']}); "
          f"H1 cost a={data['h1'][0]}, b={data['h1'][1]}")
    sh = sharp_exact(data)
    for side in ("lo", "hi"):
        s = sh[side]
        good, det, _ = verify_certificate(s["c"], s["A"], s["b"], s["x"], s["y"])
        ok(f"{side}: exact primal/dual certificate verified (fmpq)", good)
        if not good:
            print("  ", det)
        print(f"  {side}: {s['val']} = {dec(s['val'])}  g* = {[str(v) for v in s['x']]}")
        print(f"      dual support: {sum(1 for v in s['y'] if v)} of {len(s['y'])} multipliers nonzero")
    lo, hi = sh["lo"]["val"], sh["hi"]["val"]
    print(f"sharp NIE (exact): [{lo}, {hi}] = [{dec(lo)}, {dec(hi)}]")
    eq_lo, eq_hi = lo == Fr("1.175"), hi == Fr("3.350")
    print(f"  equals 1.175 exactly: {eq_lo};  equals 3.350 exactly: {eq_hi}")
    ok("lo endpoint equals 1.175 exactly (the reported value)", eq_lo)
    ok("hi endpoint equals 3.350 exactly (the reported value)", eq_hi)
    # certified (Kan envelope) interval of analyse() lines 65-72, recomputed from the same data
    G, OBS, P0, P1, d = data["GRID"], data["OBS"], data["P0"], data["P1"], data["d"]
    U = {m: min(OBS[r] + d(r, m) for r in OBS) for m in G}
    L = {m: max(max(OBS[r] - d(m, r) for r in OBS), Fr(0)) for m in G}
    def E(P: dict[int, Fr], g: dict[int, Fr]) -> Fr:
        return sum((P[m] * g[m] for m in P), Fr(0))
    nie = (E(P1, L) - E(P0, U), E(P1, U) - E(P0, L))
    print(f"certified interval (envelopes): [{nie[0]}, {nie[1]}]")
    ok("exact sharp interval inside the certified interval", interval_checks(nie, lo, hi)[0])
    ok("certified interval is not sharp (strict on both ends)", interval_checks(nie, lo, hi)[1])

    # ------------------------------------------------------------------ planted faults
    faults: list[dict[str, object]] = []
    for fx in sorted(FIXTURES.glob("*.json")):
        spec: Fault = json.loads(fx.read_text())
        if spec.get("tool") != "mediation_exact":
            continue
        caught, why = run_fault(spec, data, sh)
        faults.append({"id": spec["id"], "caught": caught, "why": why})
        print(f"fault {spec['id']}: {'CAUGHT' if caught else 'MISSED'} - {why}")
    all_caught = bool(faults) and all(f["caught"] for f in faults)

    print(f"PASS={npass} FAIL={nfail}")
    code = 0 if (nfail == 0 and all_caught) else 1
    if args.result:
        # scope is the script and the one family; the individual checks are counted in result and
        # coverage (the two interval endpoints), never listed as scope items (G9 compares items as scope)
        res = {"tool": "arb", "version": flint.__version__,
               "command": [sys.executable, str(Path(__file__).relative_to(ROOT))] + (argv or sys.argv[1:]),
               "scope_actual": {"files": {str(SCRIPT.relative_to(ROOT)): sha(SCRIPT)},
                                "families": ["exact_lp_dual_certificate"]},
               "coverage": {"checked": 2, "in_scope": 2},
               "result": {"pass": npass, "fail": nfail, "exit": code},
               "faults": faults}
        Path(args.result).write_text(json.dumps(res, indent=1) + "\n")
    return code


def interval_checks(nie: tuple[Fr, Fr], lo: Fr, hi: Fr) -> tuple[bool, bool]:
    """(sharp inside certified, certified strictly wider on both ends)."""
    return nie[0] <= lo and hi <= nie[1], nie[0] < lo and hi < nie[1]


# a fault fixture is JSON (json.loads types it Any); its fields are those of fixtures/arb/med_*.json
Fault = dict[str, Any]


def run_fault(spec: Fault, data: MedData, sh: dict[str, Side]) -> tuple[bool, str]:
    kind = spec["kind"]
    if kind == "override_certified":
        nie = (Fr(spec["nie"][0]), Fr(spec["nie"][1]))
        inside, strict = interval_checks(nie, sh["lo"]["val"], sh["hi"]["val"])
        target = inside if spec["check"] == "inside" else strict
        return (not target), f"certified interval set to [{nie[0]}, {nie[1]}]: '{spec['check']}' refused={not target}"
    if kind == "corrupt_dual":
        s = sh[spec["side"]]
        y = list(s["y"])
        idx = next(i for i, v in enumerate(y) if v != 0) if spec.get("index") is None else spec["index"]
        y[idx] = y[idx] + Fr(spec["delta"])
        good, det, _ = verify_certificate(s["c"], s["A"], s["b"], s["x"], y)
        failed = [k for k, v in det.items() if not v]
        return (not good), f"y[{idx}] += {spec['delta']}: certificate refused={not good}, failed={failed}"
    if kind == "perturb_coef":
        d2 = data.copy()
        dist = spec["dist"]
        if dist not in ("P0", "P1"):
            return False, f"perturb_coef: {dist!r} is not an LP coefficient distribution (P0 or P1)"
        P = dict(data["P0"] if dist == "P0" else data["P1"])
        P[spec["m"]] = P.get(spec["m"], Fr(0)) + Fr(spec["delta"])
        if dist == "P0":
            d2["P0"] = P
        else:
            d2["P1"] = P
        sh2 = sharp_exact(d2)
        side = spec["side"]
        new, old = sh2[side]["val"], sh[side]["val"]
        g2, _, _ = verify_certificate(sh2[side]["c"], sh2[side]["A"], sh2[side]["b"], sh2[side]["x"], sh2[side]["y"])
        s = sh[side]
        stale, det, _ = verify_certificate(sh2[side]["c"], s["A"], s["b"], s["x"], s["y"])
        changed = new != old
        return (changed and g2 and not stale), (
            f"{spec['dist']}[{spec['m']}] += {spec['delta']}: {side} {old} -> {new} (changed={changed}); "
            f"new certificate verifies={g2}; old certificate refused on perturbed LP={not stale} "
            f"(failed={[k for k, v in det.items() if not v]})")
    return False, f"unknown fault kind {kind}"


if __name__ == "__main__":
    sys.exit(main())
