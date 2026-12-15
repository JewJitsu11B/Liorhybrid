# Arb step (python-flint 0.9.0): exact sharp interval and float enclosures

Two tools, both run with `~/.venvs/custodes/bin/python` (3.14t, GIL off; both assert it).

| tool | what it proves | output |
|---|---|---|
| `mediation_exact.py` | the sharp NIE interval of `check_mediation_example.py` is exactly [47/40, 67/20] = [1.175, 3.350], each endpoint with a primal/dual certificate checked in exact arithmetic | `PASS=7 FAIL=0`, 4 faults caught |
| `arb_enclosures.py` | every float result of `check_marginal.py` and `check_mediation_example.py` lies in a rigorous enclosure, and every conclusion the scripts draw from it holds on the whole enclosure | `PASS=554 FAIL=0`, 8 faults caught |

Both accept `--result FILE` (tool step result JSON, format in docs/plans/ALL_GREEN_PLAN.md), print a
final `PASS=n FAIL=m`, and exit 0 only if every genuine check passes and every planted fault in
`fixtures/arb/` is caught. Neither modifies anything under `python/`.

## mediation_exact.py

The sharp interval is min and max of `sum_m (P1(m) - P0(m)) g(m)` over `g` with
`g(n) - g(m) <= d(m, n)` (m != n), `g(r) = OBS[r]`, `g >= 0`: exactly the LP of `sharp_nie`.
Data (GRID, OBS, P0, P1, cost, the H1 parameters) are read from the script by AST, not retyped.

* Solve: own two-phase dense simplex in `fractions.Fraction`, Bland's rule, run separately on the
  primal and on the dual. No HiGHS.
* Check (`verify_certificate`, in flint `fmpq`, a second exact implementation): primal feasible,
  dual multipliers `y >= 0` with `A^T y + c >= 0`, and `c.x == -b.y`. Weak duality then proves
  optimality regardless of who produced the numbers.
* Result: lo = 47/40 with g* = (2, 3, 4, 5, 5, 19/4, 9/2, 17/4, 4, 5, 6); hi = 67/20 with
  g* = (2, 2, 3, 4, 5, 6, 7, 27/4, 13/2, 25/4, 6); 11 of 116 dual multipliers nonzero on each side.
  Both endpoints equal 1.175 and 3.350 EXACTLY, not only to the printed digits.

## arb_enclosures.py

Runs both scripts in-process (stdout captured), with `scipy.optimize.linprog` wrapped to record every
HiGHS call, and the scripts' own functions wrapped to pair each call with its exact Fraction inputs.
Arb precision 128 bits.

| float result (file:line) | enclosure | conclusion checked on the whole ball |
|---|---|---|
| `sharp_nie` objectives, mediation :128-130 | ball(exact endpoint, r_in + 1e-9); r_in = sum abs(float(w) - w) * max U = 5.8e-16 (rigorous: 0 <= g <= U on the feasible set), 1e-9 = the script's tolerance | the `ok()` at :141 and the "not sharp" label at :140 |
| `float(nie[i])`, mediation :140-141 | ball(exact, half ulp) | (feeds the two conclusions above) |
| printed decimals, mediation :97-100, :103, :139 (34 numbers) | ball(printed, half a unit of the last digit) | the exact value lies in it |
| `lp_feasible` verdict, marginal :50-54 (403 calls) | inputs: radius 0 (every float equals its Fraction); verdict: exact certificate (feasible point or Farkas vector) checked in fmpq | float verdict equals exact verdict |
| `farkas_from_lp` `res.fun`, marginal :82-84 (137 calls) | ball(exact optimum of the same LP, 1e-9) | the decision `res.fun > -1e-9` is the same for every point |

Measured: HiGHS sharp endpoints 1.1750000000000003 and 3.35, errors <= 2.7e-16 and 8.9e-17.
All 137 phase-1 objectives are exact (error 0). Four printed decimals are exact decimal ties
(373/80, 47/16, 89/80, 273/80 at 3 digits), still within the closed half-unit ball.

## Threads

HiGHS starts a global worker pool on its first solve sized to half the cores (15 workers here), and
OpenBLAS starts one per core unless limited (62 measured). `arb_enclosures.py` sets the BLAS thread
variables to 1 and initialises the HiGHS pool once with `threads=1` before the scripts run; the
scripts' own calls are unchanged. Measured: 1 thread at the end; with the planted switch
`ARB_FAULT_SKIP_POOL_INIT=1` it is 16 and the check fails.

## Planted faults (fixtures/arb/*.json)

| id | tool | measured signal |
|---|---|---|
| arb_med_corrupt_dual_multiplier | mediation_exact | y[0] += 1/7: refused, failed dual_rows and objectives_equal |
| arb_med_perturb_lp_coefficient | mediation_exact | P1[7] += 1/100: lo 47/40 -> 487/400; new certificate verifies; old one refused |
| arb_med_certified_excludes_sharp | mediation_exact | certified [6/5, 273/80]: inside check refused |
| arb_med_certified_equals_sharp | mediation_exact | certified = sharp: strict check refused |
| arb_perturb_sharp_lo_float | arb_enclosures | 1.1750000020000015 (2 x radius) outside [1.175 +/- 1.01e-9] |
| arb_misprint_sharp_display | arb_enclosures | printed 1.176 refused |
| arb_flip_marginal_lp_verdict | arb_enclosures | flipped verdict refused (exact infeasible, float feasible) |
| arb_perturb_farkas_objective | arb_enclosures | res.fun = -0.749999, v* = -3/4: outside |
| arb_nie_float_off_by_one_ulp | arb_enclosures | 1.1125000000000003 outside the half-ulp ball |
| arb_marginal_float_input_inexact | arb_enclosures | b_eq[0] += 1e-12: inputs exact = False, refused |
| arb_certified_interval_excludes_sharp | arb_enclosures | the sharp-interval ok() refused on floats and balls |
| arb_not_sharp_label_wrong | arb_enclosures | "not sharp" label refused |

Environment faults (run by hand, not fixtures): `PYTHON_GIL=1` makes the GIL checks fail in both
tools (exit 1); `ARB_FAULT_SKIP_POOL_INIT=1` makes the thread check fail (16 threads).
