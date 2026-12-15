"""Rigorous enclosures (python-flint arb, 128-bit) of every float result in check_marginal.py and
check_mediation_example.py, and a check that each conclusion the scripts draw holds on the whole ball.

Both scripts are executed in this process (stdout captured, SystemExit caught), with
scipy.optimize.linprog wrapped so every HiGHS call is recorded (inputs and result); check_marginal's
`lp_feasible` and `farkas_from_lp` are wrapped in its namespace to pair each call with its exact
Fraction inputs. Nothing in python/ is modified.

Float results and their enclosures (see README_arb.md for the inventory with line numbers):

check_mediation_example.py
  sharp_lo, sharp_hi   HiGHS objectives (:128-130). Enclosure: ball(exact endpoint, r), exact endpoint
                       from mediation_exact.py (dual-certified), r = r_in + 1e-9, where r_in bounds the
                       effect of the float rounding of the LP inputs (sum |dw| * max U, rigorous since
                       0 <= g <= U on the feasible set) and 1e-9 is the script's own tolerance (:139-140).
                       Conclusions checked on the whole ball: the ok() at :140 and the label at :139.
  float(nie[0|1])      (:139-140). Enclosure: ball(exact, half an ulp); conversion is correctly rounded.
  printed decimals     (:97-100, :103, :138). Enclosure: ball(printed, half a unit of the last digit);
                       the exact value must lie in it.
check_marginal.py
  lp_feasible verdict  (:50-54, used at :65, :70, :114, :116). Float inputs must be exact (radius 0);
                       the verdict must equal the exact verdict, proved by an exact certificate
                       (feasible point, or Farkas vector), both re-checked in fmpq.
  farkas res.fun       (:82-84). Enclosure: ball(exact optimum of the same LP, 1e-9); the decision
                       res.fun > -1e-9 must be the same for every point of the ball.

Planted faults: tools/independent/fixtures/arb/*.json with "tool": "arb_enclosures".
Usage: python tools/independent/arb_enclosures.py [--result FILE]
Prints PASS=n FAIL=m; exit 0 only if every genuine check passes and every fault is caught.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "FLINT_NUM_THREADS"):
    os.environ[_v] = "1"   # BLAS pools would otherwise start one thread per core (measured: 62)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction as Fr  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import TYPE_CHECKING, Any, Callable, Sequence, TypedDict, Union  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT))      # tools/ is a namespace package under the repo root
from tools.independent import mediation_exact as mx  # noqa: E402

MED = ROOT / "python" / "check_mediation_example.py"
MAR = ROOT / "python" / "check_marginal.py"
FIXTURES = HERE / "fixtures" / "arb"
PREC = 128
SCRIPT_TOL = Fr(1, 10 ** 9)      # the tolerance both scripts use (mediation :139-140, marginal :84)

import flint  # noqa: E402
from flint import arb, fmpq  # noqa: E402

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

flint.ctx.prec = PREC
flint.ctx.threads = 1

Num = Union[Fr, int]
ExitCode = Union[str, int, None]        # SystemExit.code


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True     # no free-threaded build before 3.13: the GIL is always on


def A(v: Num | float | str) -> arb:
    """Exact rational -> arb (radius only from the 128-bit rounding)."""
    f = Fr(v)
    return arb(fmpq(f.numerator, f.denominator))


def ball(center: Num | float | str, rad: Num) -> arb:
    """Closed ball [center - rad, center + rad] as an arb (outward rounded)."""
    return A(center) + arb(0, A(rad).upper())


def inside(x: Num | float, b: arb) -> bool:
    return b.contains(A(Fr(x)))


# ------------------------------------------------------------------------------------ recording
class LPCall(TypedDict):
    """One recorded linprog call. c and kw are exactly what the executed script passed (lists or
    ndarrays, whatever its code builds), so they are held as Any."""
    c: Any
    kw: dict[str, Any]
    res: OptimizeResult


RECORD: list[LPCall] = []


def solver(f: Callable[..., OptimizeResult]) -> Callable[..., OptimizeResult]:
    """linprog seen as the recorder sees it: a callable forwarding whatever arguments a script passes
    (lists or ndarrays) and returning an OptimizeResult; its overloads are for callers, not for rec."""
    return f


def install_recorder() -> Callable[..., OptimizeResult]:
    import warnings

    import scipy.optimize as so
    real = solver(so.linprog)
    # scipy passes 'threads' through to HiGHS; scipy-stubs' _OptionsHighs does not list it
    pool_init: dict[str, Any] = {"options": {"threads": 1}}
    # HiGHS starts a global worker pool on its first solve, sized to half the cores (measured: 15
    # workers on 32 cores). Initialise it once with one thread, so the scripts' own calls (which are
    # not changed) reuse that pool and the process stays within the 3-thread budget.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # scipy warns that 'threads' is passed through to HiGHS
        if os.environ.get("ARB_FAULT_SKIP_POOL_INIT") != "1":   # planted fault switch for the thread check
            real([1.0], A_ub=[[-1.0]], b_ub=[-1.0], method="highs", **pool_init)

    skip_pool_init = os.environ.get("ARB_FAULT_SKIP_POOL_INIT") == "1"

    def rec(c: Any, *a: Any, **kw: Any) -> OptimizeResult:
        # the scripts' own HiGHS pool initialisation (options={"threads": 1}) computes no result of theirs
        pool_call = "threads" in (kw.get("options") or {})
        if pool_call and skip_pool_init:
            # the planted fault must also undo the scripts' own one-thread pool start, or it plants nothing
            kw = {k: v for k, v in kw.items() if k != "options"}
        res: OptimizeResult = real(c, *a, **kw)
        if not pool_call:
            RECORD.append({"c": copy.deepcopy(c), "kw": copy.deepcopy(kw), "res": res})
        return res

    setattr(so, "linprog", rec)     # monkeypatch: every script call goes through rec
    return real


# the namespace of a script exec'd here: its values are as dynamic as exec makes them
Namespace = dict[str, Any]


def exec_script(path: Path, name: str,
                prepare: Callable[[Namespace], ExitCode] | None = None) -> tuple[Namespace, str, ExitCode]:
    ns: Namespace = {"__name__": name, "__file__": str(path)}
    out = io.StringIO()
    code: ExitCode = None
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(path.read_text(), str(path), "exec"), ns)
            if prepare:
                code = prepare(ns)
        except SystemExit as e:
            code = e.code
    return ns, out.getvalue(), code


# ------------------------------------------------------------------------------------ mediation
class Seen(TypedDict, total=False):
    sh: tuple[float, float] | None
    nie: tuple[Fr, Fr] | None


class MedFacts(TypedDict):
    ns: Namespace
    text: str
    code: ExitCode
    calls: list[LPCall]
    sh: dict[str, mx.Side]
    certs: dict[str, bool]
    L: dict[int, Fr]
    U: dict[int, Fr]
    E: Callable[[dict[int, Fr], dict[int, Fr]], Fr]
    P0: dict[int, Fr]
    P1: dict[int, Fr]
    r_in: Fr
    max_dw: Fr | None
    inputs_b_exact: bool
    bounds_exact: bool
    sh_float: tuple[float | None, ...]
    nie: tuple[Fr, Fr] | None


def mediation_facts() -> MedFacts:
    RECORD.clear()
    seen: Seen = {}

    def prepare(ns: Namespace) -> ExitCode:
        # layout with main(): wrap analyse / sharp_nie to capture the values main() keeps local.
        # layout with top-level code (older): it already ran during exec; read its globals.
        if "main" not in ns:
            seen["sh"], seen["nie"] = ns.get("sh"), ns.get("res", (None, None))[1]
            return None
        an, sn = ns["analyse"], ns["sharp_nie"]

        def analyse(*a: Any, **kw: Any) -> Any:
            r = an(*a, **kw)
            if len(a) > 2 and a[2] == "H1":
                seen["nie"] = r[1]
            return r

        def sharp_nie(*a: Any, **kw: Any) -> Any:
            seen["sh"] = sn(*a, **kw)
            return seen["sh"]

        ns["analyse"], ns["sharp_nie"] = analyse, sharp_nie
        code: ExitCode = ns["main"]()
        return code

    ns, text, code = exec_script(MED, "__arb_exec__", prepare)
    if "main" not in ns:      # older layout: top-level code ran and exited via SystemExit before prepare
        seen["sh"], seen["nie"] = ns.get("sh"), ns.get("res", (None, None))[1]
    calls = list(RECORD)
    data = mx.load_data()
    sh = mx.sharp_exact(data)
    certs = {s: mx.verify_certificate(sh[s]["c"], sh[s]["A"], sh[s]["b"], sh[s]["x"], sh[s]["y"])[0]
             for s in ("lo", "hi")}
    G, OBS, P0, P1, d = data["GRID"], data["OBS"], data["P0"], data["P1"], data["d"]
    U = {m: min(OBS[r] + d(r, m) for r in OBS) for m in G}
    L = {m: max(max(OBS[r] - d(m, r) for r in OBS), Fr(0)) for m in G}

    def E(P: dict[int, Fr], g: dict[int, Fr]) -> Fr:
        return sum((P[m] * g[m] for m in P), Fr(0))
    w_exact = sh["lo"]["c"]
    # input rounding: HiGHS saw float(w); the feasible set is inside 0 <= g <= U, so the optimum moves
    # by at most sum_m |float(w_m) - w_m| * max_m U(m).  Constraints/bounds: checked exact below.
    w_float = [Fr(v) for v in calls[0]["c"]] if calls else []
    dw = [abs(a - b) for a, b in zip(w_float, w_exact)]
    r_in = sum(dw, Fr(0)) * max(U.values())
    b_float = [Fr(v) for v in calls[0]["kw"]["b_ub"]] if calls else []
    b_exact = [Fr(d(m, n)) for m in G for n in G if m != n]
    bounds_exact = calls and all((lo is None or Fr(lo) == Fr(OBS.get(m, 0))) and
                                 (hi is None or Fr(hi) == Fr(OBS[m]))
                                 for m, (lo, hi) in enumerate(calls[0]["kw"]["bounds"]))
    return {"ns": ns, "text": text, "code": code, "calls": calls, "sh": sh, "certs": certs,
            "L": L, "U": U, "E": E, "P0": P0, "P1": P1, "r_in": r_in,
            "max_dw": max(dw) if dw else None,
            "inputs_b_exact": b_float == b_exact, "bounds_exact": bool(bounds_exact),
            "sh_float": tuple(seen.get("sh") or (None, None)), "nie": seen.get("nie")}


def check_sharp_float(f: MedFacts, side: str, value: float) -> tuple[bool, arb]:
    """Enclosure of a HiGHS objective; returns (inside, ball)."""
    exact = f["sh"][side]["val"]
    b = ball(exact, f["r_in"] + SCRIPT_TOL)
    return inside(value, b), b


def check_mediation_conclusions(f: MedFacts, nie: tuple[Fr, Fr], sh0: float,
                                sh1: float) -> tuple[bool, bool, bool, bool]:
    """Lines 139-140 evaluated on whole balls: arb comparisons are True only if true for every point."""
    lo_b = ball(f["sh"]["lo"]["val"], f["r_in"] + SCRIPT_TOL)
    hi_b = ball(f["sh"]["hi"]["val"], f["r_in"] + SCRIPT_TOL)
    n0, n1 = (float_ball(x) for x in nie)
    tol = A(SCRIPT_TOL)
    # :140  float(nie[0]) <= sh[0] + 1e-9 and sh[1] <= float(nie[1]) + 1e-9
    ok140_ball = bool(n0 <= lo_b + tol) and bool(hi_b <= n1 + tol)
    ok140_script = float(nie[0]) <= sh0 + 1e-9 and sh1 <= float(nie[1]) + 1e-9
    # :139 label 'not sharp' iff not (|sh0 - nie0| < 1e-9 and |sh1 - nie1| < 1e-9)
    notsharp_ball = bool(abs(lo_b - n0) >= tol) or bool(abs(hi_b - n1) >= tol)
    notsharp_script = not (abs(sh0 - float(nie[0])) < 1e-9 and abs(sh1 - float(nie[1])) < 1e-9)
    return ok140_ball, ok140_script, notsharp_ball, notsharp_script


def float_ball(x: Num) -> arb:
    """Ball holding float(x): Python's Fraction -> float is correctly rounded, so |float(x)-x| <= ulp/2."""
    x = Fr(x)
    e = abs(x).numerator.bit_length() - abs(x).denominator.bit_length()   # 2^(e-1) < |x| < 2^(e+1)
    half_ulp = Fr(2) ** (e + 1 - 53) / 2
    return ball(x, half_ulp)


NUM = r"(-?\d+\.\d+)"
Key = Union[tuple[str, int], tuple[str], tuple[str, str]]     # ("L"|"U", m) | (label,) | ("tau", printed)
Printed = tuple[str, str, Key]                                  # (label, printed string, exact value key)


def printed_numbers(text: str) -> list[Printed]:
    """(label, printed string, exact value key) for every float the H1 report prints."""
    out: list[Printed] = []
    lines = text.splitlines()
    for ln in lines:
        if ln.startswith("  L(m) :") or ln.startswith("  U(m) :"):
            key = ln[2]
            for m, s in enumerate(ln.split(":", 1)[1].split()):
                out.append((f"{key}({m}) analyse report", s, (key, m)))
        elif ln.startswith("  E[Y(0,M(1))]"):
            for lab, s in zip(("lo1", "hi1", "lo0", "hi0"), re.findall(NUM, ln)):
                out.append((f"{lab} analyse report", s, (lab,)))
        elif ln.startswith("  NIE in"):
            for lab, s in zip(("nie0", "nie1"), re.findall(NUM, ln)[:2]):
                out.append((f"{lab} analyse report", s, (lab,)))
        elif ln.startswith("  is NIE >"):
            s = re.findall(NUM, ln)[0]
            out.append((f"tau {s} analyse report", s, ("tau", s)))
        elif ln.startswith("  sharp NIE (LP, numerical)"):
            for lab, s in zip(("sharp_lo", "sharp_hi"), re.findall(NUM, ln)[:2]):
                out.append((f"{lab} sharp line", s, (lab,)))
    return out


def exact_of(f: MedFacts, key: Key) -> Fr:
    if key[0] in ("L", "U"):
        m = key[1] if len(key) == 2 else None
        assert isinstance(m, int)       # ("L" | "U", m) keys carry the grid point m
        return (f["L"] if key[0] == "L" else f["U"])[m]
    E, P0, P1, L, U = f["E"], f["P0"], f["P1"], f["L"], f["U"]
    nie = f["nie"]
    assert nie is not None      # printed numbers are only checked once the H1 interval was captured
    vals = {"lo1": E(P1, L), "hi1": E(P1, U), "lo0": E(P0, L), "hi0": E(P0, U),
            "nie0": nie[0], "nie1": nie[1],
            "sharp_lo": f["sh"]["lo"]["val"], "sharp_hi": f["sh"]["hi"]["val"]}
    if len(key) == 2 and key[0] == "tau":
        return Fr(key[1])     # tau in (0, 1/2, 1, 2) printed with .1f: exact decimals
    return vals[key[0]]


def check_printed(s: str, exact: Fr) -> bool:
    k = len(s.split(".")[1])
    return ball(Fr(s), Fr(1, 2 * 10 ** k)).contains(A(exact))


# ------------------------------------------------------------------------------------ marginal
Matrix = Sequence[Sequence[Num]]
# ("feasible", x) or ("infeasible", y, v*)
Cert = Union[tuple[str, list[Fr]], tuple[str, list[Fr], Fr]]


def exact_feasible(M: Matrix, p: Sequence[Num]) -> Cert:
    """Exact A x = p, x >= 0. Returns ("feasible", x) or ("infeasible", y, v*) with certificates checked
    by verify_marginal_cert."""
    Arows = [list(r) for r in M] + [[-v for v in r] for r in M]
    b = list(p) + [-v for v in p]
    st, x, _ = mx.simplex_min([Fr(0)] * len(M[0]), Arows, b)
    if st == "optimal":
        assert x is not None        # set whenever st == "optimal"
        return ("feasible", x)
    v, y = farkas_exact(M, p)
    return ("infeasible", y, v)


def farkas_exact(M: Matrix, p: Sequence[Num]) -> tuple[Fr, list[Fr]]:
    """Exact optimum of the script's phase-1 dual (:80-83): min p.y, y^T M >= 0, -1 <= y <= 1.
    y = u - w, u, w in [0, 1]."""
    m, n = len(M), len(M[0])
    rows: list[list[Num]] = []
    b: list[Fr] = []
    for g in range(n):                     # -(M^T (u - w))_g <= 0
        rows.append([-M[r][g] for r in range(m)] + [M[r][g] for r in range(m)])
        b.append(Fr(0))
    for i in range(2 * m):
        e = [Fr(0)] * (2 * m)
        e[i] = Fr(1)
        rows.append(list(e))
        b.append(Fr(1))
    c = [Fr(v) for v in p] + [-Fr(v) for v in p]
    st, z, val = mx.simplex_min(c, rows, b)
    assert st == "optimal"
    assert z is not None and val is not None        # set whenever st == "optimal"
    return val, [z[i] - z[m + i] for i in range(m)]


def verify_marginal_cert(M: Matrix, p: Sequence[Num], cert: Cert) -> bool:
    def q(v: Num) -> fmpq:
        return fmpq(Fr(v).numerator, Fr(v).denominator)
    Mq = [[q(v) for v in r] for r in M]
    pq = [q(v) for v in p]
    zero = fmpq(0)
    if cert[0] == "feasible":
        x = [q(v) for v in cert[1]]
        return all(v >= zero for v in x) and all(sum((a * b for a, b in zip(r, x)), zero) == pi
                                                 for r, pi in zip(Mq, pq))
    y = [q(v) for v in cert[1]]
    cols = [sum((y[r] * Mq[r][g] for r in range(len(Mq))), zero) for g in range(len(Mq[0]))]
    return all(cv >= zero for cv in cols) and sum((a * b for a, b in zip(y, pq)), zero) < zero


class _LpRecBase(TypedDict):
    M: Matrix
    p: list[Num]
    verdict: bool
    rec: LPCall


class LpRec(_LpRecBase, total=False):
    """One lp_feasible call: its exact inputs, the script's float verdict, the HiGHS call it made;
    cert is filled in by check_lp_call."""
    cert: Cert


class _FkRecBase(TypedDict):
    M: Matrix
    p: list[Num]
    y: list[Fr] | None
    rec: LPCall


class FkRec(_FkRecBase, total=False):
    """One farkas_from_lp call; vstar is filled in by check_fk_call."""
    vstar: Fr


class MarFacts(TypedDict):
    text: str
    code: ExitCode
    lp: list[LpRec]
    fk: list[FkRec]


def marginal_facts() -> MarFacts:
    RECORD.clear()
    calls_lp: list[LpRec] = []
    calls_fk: list[FkRec] = []

    def prepare(ns: Namespace) -> ExitCode:
        orig_lp, orig_fk = ns["lp_feasible"], ns["farkas_from_lp"]

        def lp(M: Matrix, p: Sequence[Num]) -> bool:
            n0 = len(RECORD)
            v: bool = orig_lp(M, p)
            calls_lp.append({"M": M, "p": list(p), "verdict": v, "rec": RECORD[n0]})
            return v

        def fk(M: Matrix, p: Sequence[Num]) -> list[Fr] | None:
            n0 = len(RECORD)
            y: list[Fr] | None = orig_fk(M, p)
            calls_fk.append({"M": M, "p": list(p), "y": y, "rec": RECORD[n0]})
            return y

        ns["lp_feasible"], ns["farkas_from_lp"] = lp, fk
        code: ExitCode = ns["main"]()
        return code

    _, text, code = exec_script(MAR, "__arb_exec__", prepare)
    return {"text": text, "code": code, "lp": calls_lp, "fk": calls_fk}


def check_lp_call(c: LpRec) -> tuple[bool, str]:
    rec = c["rec"]
    in_exact = (all(Fr(a) == b for ra, rb in zip(rec["kw"]["A_eq"], c["M"]) for a, b in zip(ra, rb))
                and all(Fr(a) == b for a, b in zip(rec["kw"]["b_eq"], c["p"])))
    cert = c.get("cert") or exact_feasible(c["M"], c["p"])
    c["cert"] = cert
    exact_v = cert[0] == "feasible"
    good = in_exact and verify_marginal_cert(c["M"], c["p"], cert) and exact_v == c["verdict"]
    return good, f"inputs exact={in_exact} exact={cert[0]} float={'feasible' if c['verdict'] else 'infeasible'}"


def check_fk_call(c: FkRec, fun: float | None = None) -> tuple[bool, str]:
    if "vstar" not in c:
        c["vstar"] = farkas_exact(c["M"], c["p"])[0]
    vstar = c["vstar"]
    fun_: float = c["rec"]["res"].fun if fun is None else fun
    b = ball(vstar, SCRIPT_TOL)
    ins = inside(fun_, b)
    # :84 returns None iff res.fun > -1e-9; the same decision must hold on the whole ball
    script_returns = c["y"] is not None
    ball_returns = bool(b <= A(-SCRIPT_TOL))        # every point <= -1e-9
    ball_none = bool(b > A(-SCRIPT_TOL))
    decided = ball_returns if script_returns else ball_none
    return ins and decided, f"v*={vstar} res.fun={fun_!r} inside={ins} decision on whole ball={decided}"


# ------------------------------------------------------------------------------------ main
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def threads_now() -> int:
    try:
        return int(Path("/proc/self/status").read_text().split("Threads:")[1].split()[0])
    except Exception:
        return -1


OkFn = Callable[..., None]      # ok(label, cond, info="")


def mediation_float_checks(f: MedFacts, ok: OkFn, nums: list[Printed]) -> None:
    sh0, sh1 = f["sh_float"]
    nie, max_dw = f["nie"], f["max_dw"]
    # the caller runs these checks only with both HiGHS calls recorded (so dw is not empty), both
    # objectives returned and the H1 interval captured
    assert sh0 is not None and sh1 is not None and nie is not None and max_dw is not None
    print(f"  float LP inputs: constraint rhs exact={f['inputs_b_exact']}, bounds exact={f['bounds_exact']}, "
          f"objective max |float(w)-w| = {float(max_dw):.3e}; r_in = {float(f['r_in']):.3e}")
    ok("mediation: LP constraint data passed to HiGHS exactly", f["inputs_b_exact"] and f["bounds_exact"])
    for side, v in (("lo", sh0), ("hi", sh1)):
        ins, b = check_sharp_float(f, side, v)
        err = abs(Fr(v) - f["sh"][side]["val"])
        print(f"  sharp_{side}: float {v!r}; exact {f['sh'][side]['val']}; |float - exact| <= "
              f"{A(err).upper()}; enclosure {b}")
        ok(f"mediation: sharp_{side} float inside enclosure", ins)
    c = check_mediation_conclusions(f, nie, sh0, sh1)
    print(f"  sharp ok() on floats={c[1]}, on whole balls={c[0]};  'not sharp' label on floats={c[3]}, "
          f"on whole balls={c[2]}")
    ok("mediation: sharp-interval ok() holds on the whole enclosure", c[0] and c[1])
    ok("mediation: 'not sharp' label holds on the whole enclosure", c[2] == c[3] and c[2])
    for i, x in enumerate(nie):
        ok(f"mediation: float(nie[{i}]) inside half-ulp ball", float_ball(x).contains(A(Fr(float(x)))))
    bad = [(lab, s, str(exact_of(f, key))) for lab, s, key in nums if not check_printed(s, exact_of(f, key))]
    ties = [(lab, s, str(exact_of(f, key))) for lab, s, key in nums
            if abs(Fr(s) - exact_of(f, key)) == Fr(1, 2 * 10 ** len(s.split(".")[1]))]
    print(f"  printed decimals checked: {len(nums)}; outside their half-unit ball: {bad}; exact decimal ties: {ties}")
    ok("mediation: every printed decimal represents the exact value to its digits", len(nums) == 34 and not bad)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result")
    args = ap.parse_args(argv)
    npass = nfail = 0

    def ok(label: str, cond: bool, info: str = "") -> None:
        nonlocal npass, nfail
        if cond:
            npass += 1
        else:
            nfail += 1
            print("FAIL", label, info)

    install_recorder()
    importlib.import_module("numpy")    # imported only so that the GIL check below covers it
    ok("GIL off after importing flint, numpy, scipy", not gil_enabled())
    print(f"python-flint {flint.__version__}, arb precision {PREC} bits")

    # ---------------- mediation
    f = mediation_facts()
    pl = re.search(r"PASS=(\d+) FAIL=(\d+)", f["text"])
    print(f"[mediation] script exit={f['code']} {pl.group(0) if pl else '?'}; HiGHS calls recorded: {len(f['calls'])}")
    ok("mediation: script ran, 2 HiGHS calls recorded", f["code"] == 0 and len(f["calls"]) == 2)
    ok("mediation: exact endpoints dual-certified", all(f["certs"].values()))
    nums = printed_numbers(f["text"])
    if len(f["calls"]) == 2 and None not in f["sh_float"] and f["nie"] is not None:
        mediation_float_checks(f, ok, nums)
    else:   # scipy missing: sharp_nie returns None and the float path is not exercised (map D7)
        ok("mediation: HiGHS float path exercised", False, "sharp_nie returned None or no HiGHS calls")

    # ---------------- marginal
    g = marginal_facts()
    pl = re.search(r"PASS=(\d+) FAIL=(\d+)", g["text"])
    print(f"[marginal] script exit={g['code']} {pl.group(0) if pl else '?'}; lp_feasible calls {len(g['lp'])}, "
          f"farkas_from_lp calls {len(g['fk'])}")
    ok("marginal: script ran", g["code"] == 0 and len(g["lp"]) > 0)
    nfeas = sum(1 for c_ in g["lp"] if c_["verdict"])
    lp_bad: list[tuple[int, str]] = []
    for i, c_ in enumerate(g["lp"]):
        good, why = check_lp_call(c_)
        if not good:
            lp_bad.append((i, why))
        ok(f"marginal: lp_feasible call {i} verdict equals exact certified verdict", good, why)
    print(f"  lp_feasible: {len(g['lp'])} verdicts ({nfeas} feasible, {len(g['lp']) - nfeas} infeasible); "
          f"all inputs exact and all verdicts certified exactly: {not lp_bad}")
    fk_err: list[Fr] = []
    vstars: list[Fr] = []
    for i, k_ in enumerate(g["fk"]):
        good, why = check_fk_call(k_)
        assert "vstar" in k_            # set by check_fk_call
        vstars.append(k_["vstar"])
        fk_err.append(abs(Fr(k_["rec"]["res"].fun) - k_["vstar"]))
        ok(f"marginal: farkas_from_lp call {i} res.fun enclosed, decision holds on ball", good, why)
    if fk_err:
        print(f"  farkas res.fun: {len(fk_err)} calls; max |res.fun - v*| <= {A(max(fk_err)).upper()}; "
              f"v* values: {sorted({str(v) for v in vstars})}")

    # ---------------- faults
    faults: list[dict[str, object]] = []
    for fx in sorted(FIXTURES.glob("*.json")):
        spec: Fault = json.loads(fx.read_text())
        if spec.get("tool") != "arb_enclosures":
            continue
        try:
            caught, why = run_fault(spec, f, g)
        except Exception as exc:          # a fault that cannot be applied counts as missed
            caught, why = False, f"fault not applied: {exc!r}"
        faults.append({"id": spec["id"], "caught": caught, "why": why})
        print(f"fault {spec['id']}: {'CAUGHT' if caught else 'MISSED'} - {why}")
    all_caught = bool(faults) and all(x["caught"] for x in faults)

    nthreads = threads_now()
    print(f"threads in process at end: {nthreads}")
    ok("at most 3 threads", 0 < nthreads <= 3)
    ok("GIL still off at end", not gil_enabled())

    print(f"PASS={npass} FAIL={nfail}")
    code = 0 if (nfail == 0 and all_caught) else 1
    if args.result:
        in_scope = 2 + 2 + len(nums) + len(g["lp"]) + len(g["fk"])
        res = {"tool": "arb", "version": flint.__version__,
               "command": [sys.executable, str(Path(__file__).relative_to(ROOT))] + list(argv or sys.argv[1:]),
               "scope_actual": {"files": {str(MED.relative_to(ROOT)): sha(MED), str(MAR.relative_to(ROOT)): sha(MAR)},
                                "families": ["highs_objective", "float_conversion", "printed_decimal",
                                             "highs_feasibility_verdict", "farkas_phase1_objective"]},
               # the individual enclosure checks are counted here and in result, never listed as scope
               # items: G9 compares items as declared scope
               "coverage": {"checked": in_scope, "in_scope": in_scope},
               "result": {"pass": npass, "fail": nfail, "exit": code},
               "faults": faults}
        Path(args.result).write_text(json.dumps(res, indent=1) + "\n")
    return code


# a fault fixture is JSON (json.loads types it Any); its fields are those of fixtures/arb/enc_*.json
Fault = dict[str, Any]


def run_fault(spec: Fault, f: MedFacts, g: MarFacts) -> tuple[bool, str]:
    kind = spec["kind"]
    if kind == "perturb_sharp_float":
        side = spec["side"]
        rad = f["r_in"] + SCRIPT_TOL
        sh_side = f["sh_float"][0] if side == "lo" else f["sh_float"][1]
        assert sh_side is not None      # faults run after the float path was exercised
        v = sh_side + float(spec["factor"]) * float(rad)
        ins, b = check_sharp_float(f, side, v)
        return (not ins), f"sharp_{side} -> {v!r} (moved {spec['factor']} x radius {float(rad):.3e}); inside {b}: {ins}"
    if kind == "misprint_display":
        text = f["text"].replace(spec["old"], spec["new"], 1)
        nums = printed_numbers(text)
        bad = [(lab, s) for lab, s, key in nums if not check_printed(s, exact_of(f, key))]
        return bool(bad) and text != f["text"], f"'{spec['old']}' -> '{spec['new']}': refused {bad}"
    if kind == "flip_lp_verdict":
        cands = [c for c in g["lp"] if c["verdict"] == (spec["which"] == "feasible")]
        idx: int = spec["index"]
        c = cands[idx].copy()
        c["verdict"] = not c["verdict"]
        good, why = check_lp_call(c)
        return (not good), f"flipped verdict of a {spec['which']} call: refused={not good} ({why})"
    if kind == "perturb_farkas_fun":
        idx = spec["index"]
        k = g["fk"][idx]
        good, why = check_fk_call(k, k["rec"]["res"].fun + float(spec["delta"]))
        return (not good), f"res.fun += {spec['delta']}: refused={not good} ({why})"
    if kind == "override_nie":
        sx = {"sharp_lo": f["sh"]["lo"]["val"], "sharp_hi": f["sh"]["hi"]["val"]}
        n0, n1 = (sx[v] + Fr(dv) if v in sx else Fr(v) + Fr(dv)
                  for v, dv in zip(spec["nie"], spec.get("shift", ["0", "0"])))
        sh0, sh1 = f["sh_float"]
        assert sh0 is not None and sh1 is not None      # faults run after the float path was exercised
        c4 = check_mediation_conclusions(f, (n0, n1), sh0, sh1)
        check = spec["check"]
        passed = (c4[0] and c4[1]) if check == "inside" else (c4[2] == c4[3] and c4[2])
        return (not passed), (f"certified interval replaced by [{n0}, {n1}]: '{check}' check "
                              f"refused={not passed} (ok() floats={c4[1]} balls={c4[0]}; not-sharp floats={c4[3]} balls={c4[2]})")
    if kind == "nie_float_off_by_ulp":
        import math
        nie = f["nie"]
        assert nie is not None          # faults run after the H1 interval was captured
        idx = spec["index"]
        x = nie[idx]
        v = math.nextafter(float(x), math.inf)
        ins = float_ball(x).contains(A(Fr(v)))
        return (not ins), f"float(nie[{spec['index']}]) replaced by next double {v!r}: inside half-ulp ball={ins}"
    if kind == "perturb_marginal_input":
        idx = spec["index"]
        c = g["lp"][idx].copy()
        rec = c["rec"].copy()
        kw = copy.deepcopy(rec["kw"])
        kw["b_eq"][0] = kw["b_eq"][0] + float(spec["delta"])
        rec["kw"] = kw
        c["rec"] = rec
        good, why = check_lp_call(c)
        return (not good), f"b_eq[0] += {spec['delta']} in lp_feasible call {spec['index']}: refused={not good} ({why})"
    return False, f"unknown fault kind {kind}"


if __name__ == "__main__":
    sys.exit(main())
