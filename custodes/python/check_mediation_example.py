"""Worked example (plan phase I5): certified bounds on a mediated (indirect) effect, with abstention.

Synthetic data, labelled as such. A treatment X (0 = control, 1 = tutoring programme) shifts a
mediator M (weekly study hours, 0..10), which affects an outcome Y (test-score gain, >= 0).

Producer (untrusted) supplies:
  * a mediator experiment: g(m) = E[Y(0, m)] observed at m in {0, 4, 10};
  * the mediator distributions P(M = m | X = x) for x = 0, 1;
  * the hypothesis: an asymmetric cost d(m, m') = a * (m' - m)_+ + b * (m - m')_+, read as
    "one more hour raises the expected gain by at most a; one hour less raises it by at most b"
    (g(m') <= g(m) + d(m, m'));
  * causal assumptions (NOT checked here): sequential ignorability, so that
    E[Y(0, M(x))] = sum_m g(m) P(M = m | X = x), and the natural indirect effect is
    NIE = E[Y(0, M(1))] - E[Y(0, M(0))].

Custodes computes and checks:
  * the Lawvere axioms of d and consistency of the data (Consistent);
  * the Kan envelopes L, U on the grid and their admissibility (lower_admissible, upper_admissible);
  * expectation bounds (expect_bounds) and the NIE interval [lo1 - hi0, hi1 - lo0];
  * verdicts for thresholds tau; and that sampled admissible responses never violate them;
  * a second hypothesis that the data contradict (inconsistent), which is reported, not used.
The NIE interval is sound but need not be sharp (U and L may not be attained jointly); the sharp
interval is computed by linear programming as a numerical comparison only.

Units (Pint): mediator values are hours, outcome values and thresholds are score points, the cost
slopes a and b are score points per hour, probabilities are dimensionless. The slopes and the
thresholds enter as Pint quantities and are reduced to exact Fractions by `exact`, which refuses a
bare number, a quantity of another dimension, and a rescaled unit of the right dimension (minutes
for hours: Pint would convert it through a float). The tables GRID, OBS, P0, P1 stay plain exact
literals (hours to score points, hours to probabilities) because
tools/independent/mediation_exact.py reads them from this file's syntax tree.
Prints PASS/FAIL counts.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # BLAS would otherwise start one thread per core (measured up to 78)
import itertools
import random
from collections.abc import Callable, Mapping
from fractions import Fraction as Fr
from typing import TYPE_CHECKING

import pint

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

UREG = pint.UnitRegistry()
UREG.define("score_point = [test_score]")      # a test-score point (pint's own "point" is a length)
HOUR = UREG.Unit("hour")                        # mediator M: weekly study hours
SCORE_POINT = UREG.Unit("score_point")          # outcome Y: test-score gain
POINT_PER_HOUR = UREG.Unit("score_point / hour")  # cost slopes a, b
THRESHOLDS = tuple(UREG.Quantity(t, SCORE_POINT) for t in (Fr(0), Fr(1, 2), Fr(1), Fr(2)))

Table = dict[int, Fr]                  # mediator value (hours) -> exact value
Cost = Callable[[int, int], Fr]        # d(m, m') in score points
Expect = Callable[[Mapping[int, Fr], Mapping[int, Fr]], Fr | int]
Analysis = tuple[Cost, tuple[Fr | int, Fr | int], list[Table], Expect]

npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


def exact(q: "pint.Quantity[Fr] | pint.Quantity[int] | Fr | int", unit: pint.Unit) -> Fr:
    """The magnitude of q in `unit` as an exact Fraction (the point where units are stripped).

    A bare number is dimensionless and a quantity of another dimension cannot convert: both raise
    pint.DimensionalityError. A different unit of the same dimension (minutes for hours) also
    raises it: Pint converts through a float factor, which would end exact arithmetic."""
    qq = q if isinstance(q, pint.Quantity) else UREG.Quantity(q)
    if qq.dimensionality != unit.dimensionality:
        raise pint.DimensionalityError(qq.units, unit, qq.dimensionality, unit.dimensionality)
    if qq.units != unit:
        raise pint.DimensionalityError(qq.units, unit, extra_msg=": rescaling would leave exact arithmetic; "
                                       f"give the value in {unit}")
    # read through getattr: pint's magnitude TypeVar is Unknown to pyright; the isinstance below types it
    m: object = getattr(qq, "magnitude")
    if isinstance(m, bool) or not isinstance(m, (Fr, int)):
        raise TypeError(f"magnitude {m!r} is not an exact rational")
    return Fr(m)


GRID = list(range(11))
OBS = {0: Fr(2), 4: Fr(5), 10: Fr(6)}
P0 = {0: Fr(3, 10), 1: Fr(2, 10), 2: Fr(2, 10), 3: Fr(15, 100), 4: Fr(1, 10), 5: Fr(5, 100)}
P1 = {4: Fr(1, 10), 5: Fr(15, 100), 6: Fr(2, 10), 7: Fr(2, 10), 8: Fr(15, 100), 9: Fr(1, 10), 10: Fr(1, 10)}


def cost(a: Fr, b: Fr) -> Cost:
    return lambda m, n: a * max(n - m, 0) + b * max(m - n, 0)


def analyse(a: Fr, b: Fr, label: str, report: bool = True, *, unit: pint.Unit) -> Analysis | None:
    """a, b: the cost slopes as magnitudes in `unit`, which must be score points per hour."""
    a, b = exact(UREG.Quantity(a, unit), POINT_PER_HOUR), exact(UREG.Quantity(b, unit), POINT_PER_HOUR)
    d = cost(a, b)
    ok(all(d(m, m) == 0 for m in GRID), f"{label}: reflexive")
    ok(all(d(x, z) <= d(x, y) + d(y, z) for x, y, z in itertools.product(GRID, repeat=3)), f"{label}: triangle")
    consistent = all(OBS[p] <= OBS[q] + d(q, p) for p in OBS for q in OBS)
    if not consistent:
        bad = [(p, q) for p in OBS for q in OBS if OBS[p] > OBS[q] + d(q, p)]
        if report:
            p, q = bad[0]
            print(f"[{label}] hypothesis REJECTED: data inconsistent, g({p}) = {OBS[p]} > g({q}) + d({q},{p}) = "
                  f"{OBS[q] + d(q, p)}; L > U somewhere: "
                  f"{any(max(OBS[r] - d(m, r) for r in OBS) > min(OBS[r] + d(r, m) for r in OBS) for m in GRID)}")
        return None
    U = {m: min(OBS[r] + d(r, m) for r in OBS) for m in GRID}
    L = {m: max(max(OBS[r] - d(m, r) for r in OBS), Fr(0)) for m in GRID}
    def adm(g: Mapping[int, Fr]) -> bool:
        return (all(g[n] <= g[m] + d(m, n) for m in GRID for n in GRID)
                and all(g[r] == OBS[r] for r in OBS))
    ok(adm(U) and adm(L), f"{label}: envelopes admissible")

    def E(P: Mapping[int, Fr], g: Mapping[int, Fr]) -> Fr | int:
        return sum(P[m] * g[m] for m in P)
    lo1, hi1, lo0, hi0 = E(P1, L), E(P1, U), E(P0, L), E(P0, U)
    nie = (lo1 - hi0, hi1 - lo0)
    # sampled admissible responses: extend the data at random points, take an envelope
    rng = random.Random(1)
    samples: list[Table] = [U, L]
    for _ in range(400):
        obs = dict(OBS)
        for q in rng.sample(GRID, rng.randint(1, 4)):
            if q in obs:
                continue
            lo = max(max(obs[r] - d(q, r) for r in obs), Fr(0))
            hi = min(obs[r] + d(r, q) for r in obs)
            if lo > hi:
                break
            obs[q] = lo + (hi - lo) * Fr(rng.randint(0, 8), 8)
        env = rng.choice([
            {m: min(obs[r] + d(r, m) for r in obs) for m in GRID},
            {m: max(max(obs[r] - d(m, r) for r in obs), Fr(0)) for m in GRID}])
        if adm(env):
            samples.append(env)
    for g in samples:
        ok(lo1 <= E(P1, g) <= hi1 and lo0 <= E(P0, g) <= hi0, f"{label}: expect_bounds")
        ok(nie[0] <= E(P1, g) - E(P0, g) <= nie[1], f"{label}: NIE within certified interval")
    if report:
        print(f"[{label}] cost: +1 hour raises gain by <= {a}, -1 hour raises it by <= {b}")
        print("  m    : " + " ".join(f"{m:>5}" for m in GRID))
        print("  L(m) : " + " ".join(f"{float(L[m]):5.2f}" for m in GRID))
        print("  U(m) : " + " ".join(f"{float(U[m]):5.2f}" for m in GRID))
        print(f"  E[Y(0,M(1))] in [{float(lo1):.3f}, {float(hi1):.3f}],  E[Y(0,M(0))] in [{float(lo0):.3f}, {float(hi0):.3f}]")
        print(f"  NIE in [{float(nie[0]):.3f}, {float(nie[1]):.3f}]   (exact: [{nie[0]}, {nie[1]}])")
        for tau in (exact(t, SCORE_POINT) for t in THRESHOLDS):
            v = "accept" if tau < nie[0] else "reject" if nie[1] < tau else "abstain"
            print(f"  is NIE > {float(tau):.1f}?  {v}")
            for g in samples:
                eff = E(P1, g) - E(P0, g)
                if v == "accept":
                    ok(eff > tau, f"{label}: accept sound")
                if v == "reject":
                    ok(eff < tau, f"{label}: reject sound")
    return d, nie, samples, E


_highs_ready = False
def _highs_one_thread(linprog: "Callable[..., OptimizeResult]") -> None:
    """HiGHS sizes a global worker pool on its first solve (half the cores, 16 here); a first solve with
    threads=1 keeps the whole process to one solver thread. Results and output are unchanged."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # scipy notes that 'threads' is passed through to HiGHS
        linprog([1.0], A_ub=[[-1.0]], b_ub=[-1.0], method="highs", options={"threads": 1})


def sharp_nie(d: Cost) -> tuple[float, float] | None:
    """Sharp NIE interval by linear programming (numerical comparison only)."""
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None
    global _highs_ready
    if not _highs_ready:
        _highs_one_thread(linprog)
        _highs_ready = True
    w = [float(P1.get(m, 0) - P0.get(m, 0)) for m in GRID]
    A: list[list[float]] = []
    bnd: list[float] = []
    for m, n in itertools.product(GRID, repeat=2):
        if m != n:
            row = [0.0] * len(GRID)
            row[n], row[m] = 1.0, -1.0
            A.append(row)
            bnd.append(float(d(m, n)))
    bounds: list[tuple[float, float | None]] = [(float(OBS[m]), float(OBS[m])) if m in OBS else (0, None)
                                                for m in GRID]
    lo = linprog(w, A_ub=A, b_ub=bnd, bounds=bounds, method="highs")
    hi = linprog([-v for v in w], A_ub=A, b_ub=bnd, bounds=bounds, method="highs")
    if lo.fun is None or hi.fun is None:
        raise RuntimeError(f"HiGHS returned no objective: {lo.message}; {hi.message}")
    return lo.fun, -hi.fun


def main() -> None:
    res = analyse(Fr(1), Fr(1, 4), "H1", unit=POINT_PER_HOUR)
    # +1 hour raises gain by at most 1/2: contradicted by g(0)=2, g(4)=5
    analyse(Fr(1, 2), Fr(1, 4), "H2", unit=POINT_PER_HOUR)
    if res is None:
        raise AssertionError("H1: the data are consistent with this hypothesis, so analyse returns its results")
    d, nie, _, _ = res
    sh = sharp_nie(d)
    if sh is not None:
        print(f"  sharp NIE (LP, numerical): [{sh[0]:.3f}, {sh[1]:.3f}]  - certified interval is sound, "
              f"{'sharp' if abs(sh[0] - float(nie[0])) < 1e-9 and abs(sh[1] - float(nie[1])) < 1e-9 else 'not sharp'}")
        ok(float(nie[0]) <= sh[0] + 1e-9 and sh[1] <= float(nie[1]) + 1e-9, "sharp interval inside certified interval")
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
