"""Pint dimensional-analysis checks for the rate equations of the n-lemmas paper (Lemma 4.4, Section 5.1).

Physical reading. Time t carries the dimension [time]; the Markov generator Q of Lemma 4.4 and the rates kappa, beta of
Definition 5.7 carry [1/time]; the continuous state (z, theta), the deficits y = 1 - z, the guard factor Gamma and the
shares eta are pure numbers. Rates and times are deliberately given in different units (per hour, per minute, per
day; seconds, minutes, hours) so that pint must convert; the registry uses non_int_type=Fraction, so every conversion
and every dimensionless exponent is an exact rational. Transcendental values (exp, log, matrix exponential) are then
evaluated in Arb (python-flint, 200-bit balls); every comparison is certified (a ball inequality holds for the
whole enclosure), with the tolerance 1e-50 where an equality is checked.

Checked (paper location -> check):
  * Lemma 4.4: Q in [1/time], columns summing to 0 per unit time; t Q dimensionless (t in minutes, Q per hour);
    exp(tQ) stochastic with positive diagonal; c_Q = max |Q_ii| in [1/time]; the bound
    exp(tQ) >= e^{-c_Q t}(I + t(Q + c_Q I)) is homogeneous and holds entrywise; exp(-tQ) has a negative entry;
    the semigroup law exp((s + t)Q) = exp(sQ) exp(tQ) with s in seconds and t in minutes.
    Figure m_markov's exp(0.5Q) and exp(-0.5Q) are nondimensionalised (t measured in the time unit of Q).
  * Definition 5.7: xi_pre (theta' = -beta theta), xi_res (z_i' = kappa Gamma y_i), Model I
    (kappa Gamma y_i (2 - sum z)) and the Model II face field kappa(y - (sum y/3)(1,1,1)) all have dimension [1/time];
    Gamma and the shares eta_i = y_i / sum y are dimensionless.
  * Prop. 5.8(a): Model I closed form (logistic s = sum y, s' = kappa s (1 - s)) solves the ODE with units attached
    (central difference in a dimensioned step); y_i/y_j constant.
  * Prop. 5.8(b): kappa * integral of Gamma dt is dimensionless and equals log sum y(0) at t_*; for Gamma = 1 and for
    the enforced-guard Gamma = 1 - theta0 e^{-beta t} (integral t - theta0 (1 - e^{-beta t})/beta, each term [time]).
  * Prop. 5.8(c): theta = 1 enforced gives Gamma = 0 and zero fields (in [1/time]).
  * Prop. 5.9: exponents kappa(1 - theta0) t_res and kappa(1 - theta0 e^{-beta t_pre}) t_res dimensionless; adv_i
    dimensionless; adv_i agrees with flowing the two linear fields in the two orders; adv_i >= 0 with equality iff
    theta0 y_i(0) t_pre t_res = 0; leading term kappa beta theta0 y_i(0) t_pre t_res dimensionless and the remainder
    scales as the third power of the times; the Lie bracket [xi_pre, xi_res] = beta kappa theta (0, y) has dimension
    [1/time]^2 (exact Jacobians of the polynomial fields) and vanishes when the guard is ignored.
    Figure f_order (kappa = beta = theta0 = y_i(0) = 1, t_res = 2) is nondimensionalised (time in units of 1/kappa).
  * Prop. 5.10: arrival time ln(3(1 - z1))/kappa has dimension [time] (kappa per day, answer in hours) and sum y = 1
    there; the face field vanishes at (2/3, 2/3, 2/3).
Negative controls (must be rejected): exp(Q) without t; t + Q; exp(t) with t in minutes; kappa ln(...) taken as a
time; xi_res written as kappa + y; the integral of Gamma written without 1/beta; a bracket claimed without kappa; and
controls of the comparisons: a stochastic matrix (and I = exp(0 Q)) has no negative entry; the logistic derivative does
not match twice the right-hand side; the integral with the sign of the theta0 term flipped does not match quadrature;
with theta = 1/2 < 1 the enforced field is not zero; vectors of different length or with one different entry differ.

Exact sample values are pinned (fields, shares, kappa t, hitting times, adv_i at one point, the leading term and the
bracket), so a changed constant, operator or sign is detected, not only a changed dimension. The Lemma 4.4 bound is
also tested from above: exp(tQ) - bound <= e^{-c_Q t}(e^{t a} - 1 - t a), a = ||Q + c_Q I||_1 (max column sum), at the
sampled t and at t = 1 s, where it is sharp to second order.

Harness. At start-up a self-test drives check() and rejects() through their PASS and FAIL paths in a sandbox (output
captured, counters restored) and confirms the private RNG reproduces its recorded draws; the six sampled generators and
times are compared with the recorded sample; the number of passing checks is pinned (EXPECTED_PASSES), and the exit
status of a run with a failure is tested in a child process. Any deviation prints a FAIL line and gives exit status 1.

Not applicable: see lightcone_pint.py for the list of sections with no physical dimension. No numpy arrays are used
(matrices are lists of exact rationals and Arb matrices), so jaxtyping does not apply.

Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import contextlib
import io
import random
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction

import pint
from flint import acb, arb, arb_mat, ctx, fmpq
from pint.facets.plain import PlainQuantity as Qty

# UREG is left to inference: beartype cannot resolve the generic pint.UnitRegistry annotation (NameError on _Unit in pint 0.26).
UREG = pint.UnitRegistry(non_int_type=Fraction)  # pyright: ignore[reportArgumentType]  # stub says type[float]; Fraction is supported at runtime
ctx.prec = 200
TOL: arb = arb(10) ** -50
RNG: random.Random = random.Random(20261213)  # private seeded RNG
RNG_FIRST_DRAWS: list[int] = [297515, 371774, 299932, 921183]   # randint(0, 10**6) x 4 from random.Random(20261213)
EXPECTED_PASSES: int = 449   # number of passing checks of a correct run; any other count is reported as FAIL

PASSES: list[int] = [0]
FAILS: list[int] = [0]


def check(cond: bool, label: str) -> None:
    if cond:
        PASSES[0] += 1
        print("PASS", label)
    else:
        FAILS[0] += 1
        print("FAIL", label)


def rejects(thunk: Callable[[], object], label: str) -> None:
    """Negative control: the dimensionally wrong expression must raise pint.DimensionalityError."""
    try:
        thunk()
    except pint.DimensionalityError:
        check(True, "negative control rejected: " + label)
        return
    check(False, "negative control NOT rejected: " + label)


def exit_status() -> int:
    return 0 if FAILS[0] == 0 else 1


SELF_TEST_OUT: str = ("PASS self-test a\nPASS self-test b\nFAIL self-test c\nFAIL self-test d\n"
                      "PASS negative control rejected: self-test e\nFAIL negative control NOT rejected: self-test f\n")


def rng_reproducible() -> bool:
    """The private RNG is seeded with 20261213: its first draws are the recorded ones (state restored)."""
    st = RNG.getstate()
    draws = [RNG.randint(0, 10 ** 6) for _ in range(4)]
    RNG.setstate(st)
    return draws == RNG_FIRST_DRAWS


def self_test() -> bool:
    """Drive check() and rejects() through both paths with captured output; restore the counters afterwards."""
    saved = (PASSES[0], FAILS[0])
    PASSES[0], FAILS[0] = 0, 0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check(True, "self-test a")
        check(True, "self-test b")
        after_pass = (PASSES[0], FAILS[0])
        status_clean = exit_status()
        check(False, "self-test c")
        check(False, "self-test d")
        rejects(lambda: q(1, "hour") + q(1, "1/hour"), "self-test e")      # raises: PASS
        rejects(lambda: q(1, "hour") + q(1, "minute"), "self-test f")      # does not raise: FAIL
        after_all = (PASSES[0], FAILS[0])
        status_failed = exit_status()
    PASSES[0], FAILS[0] = saved
    return [buf.getvalue(), after_pass, after_all, status_clean, status_failed, rng_reproducible()] == [SELF_TEST_OUT, (2, 0), (3, 3), 0, 1, True]


def child_exit_ok() -> bool:
    """Run this script as a plain program in the mode that records one failure; it must end FAIL and exit 1."""
    r = subprocess.run([sys.executable, "-B", __file__, "--exit-selftest"], capture_output=True, text=True, timeout=120)
    return [r.returncode, r.stdout.splitlines()[-1:]] == [1, ["PASS 0 / FAIL 2"]]


def finish() -> None:
    print(f"pint {pint.__version__}, python-flint Arb (prec {ctx.prec} bits)")
    if PASSES[0] != EXPECTED_PASSES:
        FAILS[0] += 1
        print(f"FAIL expected exactly {EXPECTED_PASSES} passing checks, counted {PASSES[0]}")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_status())


def q(x: Fraction | int, unit: str) -> Qty:
    return UREG.Quantity(Fraction(x), unit)


def has_dim(x: Qty, dim: str) -> bool:
    return bool(x.dimensionality == UREG.get_dimensionality(dim))


def frac(x: Qty) -> Fraction:
    """Exact magnitude of a quantity that must be dimensionless (raises DimensionalityError otherwise)."""
    m: Fraction = x.to("dimensionless").magnitude
    return Fraction(m)


def mp(x: Fraction) -> arb:
    return arb(fmpq(x.numerator, x.denominator))


def same(a: Qty, b: Qty) -> bool:
    return bool(a.dimensionality == b.dimensionality) and Fraction(a.to(b.units).magnitude) == Fraction(b.magnitude)


def qvec_eq(a: list[Qty], b: list[Qty]) -> bool:
    """Exact equality of two vectors of quantities: same length, and entry by entry `same`."""
    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))


def per_hour(xs: list[Fraction]) -> list[Qty]:
    return [q(x, "1/hour") for x in xs]


def section_controls() -> None:
    """Negative controls of the comparison helpers."""
    check(not same(q(1, "1/hour"), q(2, "1/hour")), "control: 1/hour and 2/hour differ (same dimension)")
    check(not qvec_eq(per_hour([Fraction(1)]), per_hour([Fraction(1), Fraction(0)])), "control: vectors of different length are not equal")
    check(not qvec_eq(per_hour([Fraction(1), Fraction(2)]), per_hour([Fraction(1), Fraction(3)])), "control: vectors differing in one entry are not equal")


# ------------------------------------------------------------------ Lemma 4.4
def random_generator() -> list[list[Qty]]:
    """3x3 Markov generator in 1/hour: off-diagonal >= 0, columns summing to 0."""
    off = [[Fraction(RNG.randint(0, 12), 6) if i != j else Fraction(0) for j in range(3)] for i in range(3)]
    for j in range(3):
        off[j][j] = -sum((off[i][j] for i in range(3) if i != j), Fraction(0))
    if all(off[i][j] == 0 for i in range(3) for j in range(3)):
        off[1][0], off[0][0] = Fraction(1), Fraction(-1)
    return [[q(off[i][j], "1/hour") for j in range(3)] for i in range(3)]


def expm_dimless(tq: list[list[Fraction]]) -> arb_mat:
    return arb_mat([[fmpq(x.numerator, x.denominator) for x in row] for row in tq]).exp()


def has_negative(m: arb_mat) -> bool:
    """Some entry is certainly below -1e-12."""
    return any(m[i, j] < -arb(10) ** -12 for i in range(3) for j in range(3))


# The six generators (entries times 6, in 1/hour), t in minutes and s in seconds drawn from RNG; see the harness note.
RECORDED_SAMPLE: list[tuple[list[list[int]], int, int]] = [
    ([[-11, 4, 5], [4, -13, 8], [7, 9, -13]], 60, 3573),
    ([[-3, 9, 1], [0, -14, 5], [3, 5, -6]], 76, 471),
    ([[-11, 0, 0], [0, -11, 1], [11, 11, -1]], 27, 1439),
    ([[-13, 8, 0], [4, -9, 12], [9, 1, -12]], 17, 47),
    ([[-18, 8, 9], [12, -9, 11], [6, 1, -20]], 44, 462),
    ([[-3, 3, 1], [0, -9, 11], [3, 6, -12]], 27, 2204),
]


def shift_gen(Q: list[list[Qty]], cq_: Qty) -> list[list[Qty]]:
    """Q + c_Q I."""
    return [[Q[i][j] + (cq_ if i == j else cq_ * 0) for j in range(3)] for i in range(3)]


def bound_gap(Q: list[list[Qty]], cq_: Qty, t: Qty) -> tuple[list[list[arb]], arb]:
    """Lemma 4.4: exp(tQ) - e^(-c_Q t)(I + t(Q + c_Q I)) entrywise, and the bound e^(-c t)(e^(t a) - 1 - t a) on it,
    a = ||Q + c_Q I||_1 (max column sum); exp(tQ) = e^(-c t) exp(t A) and 0 <= (A^k)_ij <= a^k give 0 <= gap <= bound."""
    E = expm_dimless([[frac(t * x) for x in row] for row in Q])
    shifted = shift_gen(Q, cq_)
    ct = mp(frac(cq_ * t))
    bound = [[(-ct).exp() * (mp(Fraction(1 if i == j else 0)) + mp(frac(t * shifted[i][j]))) for j in range(3)] for i in range(3)]
    gap = [[E[i, j] - bound[i][j] for j in range(3)] for i in range(3)]
    ta = mp(max(sum((frac(t * shifted[i][j]) for i in range(3)), Fraction(0)) for j in range(3)))
    return gap, (-ct).exp() * (ta.exp() - 1 - ta)


def second_order_small(r: arb) -> bool:
    return r < arb(10) ** -5


def section_markov() -> None:
    drawn: list[tuple[list[list[int]], int, int]] = []
    for trial in range(6):
        Q = random_generator()
        check(all(has_dim(x, "1/[time]") for row in Q for x in row), f"4.4 [{trial}]: generator Q has dimension 1/[time]")
        colsum: list[Qty] = [Q[0][j] + Q[1][j] + Q[2][j] for j in range(3)]
        check(all(same(s, q(0, "1/hour")) for s in colsum), f"4.4 [{trial}]: columns of Q sum to 0 per unit time")
        t = q(RNG.randint(1, 90), "minute")
        tq = [[frac(t * x) for x in row] for row in Q]
        check(all(has_dim(t * x, "[]") for row in Q for x in row), f"4.4 [{trial}]: t Q is dimensionless (t = {t.magnitude} min, Q per hour; exact rationals)")
        E = expm_dimless(tq)
        check(all(abs(E[0, j] + E[1, j] + E[2, j] - 1) < TOL for j in range(3)), f"4.4 [{trial}]: exp(tQ) has columns summing to 1")
        check(all(E[i, i] > 0 for i in range(3)), f"4.4 [{trial}]: exp(tQ) has positive diagonal")
        check(all(E[i, j] > -TOL for i in range(3) for j in range(3)), f"4.4 [{trial}]: exp(tQ) is entrywise nonnegative (stochastic)")
        check(not has_negative(E), f"4.4 [{trial}]: control: the stochastic exp(tQ) has no negative entry")
        diag: list[Qty] = [-Q[i][i] for i in range(3)]  # Q_ii <= 0, so |Q_ii| = -Q_ii
        cq_: Qty = max(diag, key=lambda x: Fraction(x.to("1/hour").magnitude))
        check(has_dim(cq_, "1/[time]"), f"4.4 [{trial}]: c_Q = max |Q_ii| has dimension 1/[time]")
        shifted = shift_gen(Q, cq_)
        check(all(bool(x >= q(0, "1/hour")) for row in shifted for x in row), f"4.4 [{trial}]: Q + c_Q I >= 0 (homogeneous, 1/[time])")
        gap, rem = bound_gap(Q, cq_, t)
        check(all(gap[i][j] > -TOL for i in range(3) for j in range(3)),
              f"4.4 [{trial}]: exp(tQ) >= e^(-c_Q t)(I + t(Q + c_Q I)) entrywise, every exponent dimensionless")
        check(all(gap[i][j] < rem + TOL for i in range(3) for j in range(3)),
              f"4.4 [{trial}]: exp(tQ) - bound <= e^(-c_Q t)(e^(t a) - 1 - t a), a = ||Q + c_Q I||_1")
        gap1, rem1 = bound_gap(Q, cq_, q(1, "s"))
        check(all(gap1[i][j] > -TOL for i in range(3) for j in range(3)), f"4.4 [{trial}]: the bound holds at t = 1 s")
        check(all(gap1[i][j] < rem1 + TOL for i in range(3) for j in range(3)),
              f"4.4 [{trial}]: at t = 1 s the bound is sharp to second order (gap <= e^(-c t)(e^(t a) - 1 - t a))")
        check(second_order_small(rem1), f"4.4 [{trial}]: at t = 1 s the remainder bound e^(-c t)(e^(t a) - 1 - t a) is below 1e-5 (second order)")
        check(not second_order_small(rem), f"4.4 [{trial}]: control: at t = {t.magnitude} min the remainder bound is not below 1e-5")
        En = expm_dimless([[-x for x in row] for row in tq])
        check(has_negative(En), f"4.4 [{trial}]: exp(-tQ) has a negative entry")
        s = q(RNG.randint(1, 3600), "s")
        drawn.append(([[int(6 * Fraction(x.to("1/hour").magnitude)) for x in row] for row in Q], int(Fraction(t.magnitude)), int(Fraction(s.magnitude))))
        st: Qty = s + t
        lhs = expm_dimless([[frac(st * x) for x in row] for row in Q])
        rhs = expm_dimless([[frac(s * x) for x in row] for row in Q]) * E
        check(has_dim(st, "[time]"), f"4.4 [{trial}]: s + t is a time (s in seconds, t in minutes)")
        check(max(abs(lhs[i, j] - rhs[i, j]) for i in range(3) for j in range(3)) < TOL,
              f"4.4 [{trial}]: exp((s + t)Q) = exp(sQ) exp(tQ) with s in seconds, t in minutes")
    if drawn != RECORDED_SAMPLE:
        FAILS[0] += 1
        print("FAIL harness: the sampled generators and times differ from the recorded sample (seed 20261213)")
    check(not has_negative(expm_dimless([[Fraction(0)] * 3 for _ in range(3)])), "4.4: control: exp(0 Q) = I has no negative entry")
    Q = random_generator()
    rejects(lambda: frac(Q[1][0]), "exp(Q) without t (Q per hour is not dimensionless)")
    rejects(lambda: q(1, "minute") + Q[1][0], "t + Q")
    rejects(lambda: mp(frac(q(5, "minute"))).exp(), "exp(t) with t in minutes")


# ------------------------------------------------------------------ Definition 5.7 fields
def gamma_factor(theta: Fraction, enforced: bool) -> Fraction:
    return 1 - theta if enforced else Fraction(1)


def xi_pre(beta: Qty, theta: Fraction) -> Qty:
    return -beta * theta


def xi_res(kappa: Qty, theta: Fraction, z: list[Fraction], enforced: bool) -> list[Qty]:
    g = gamma_factor(theta, enforced)
    return [kappa * g * (1 - zi) for zi in z]


def model1(kappa: Qty, theta: Fraction, z: list[Fraction], enforced: bool) -> list[Qty]:
    g = gamma_factor(theta, enforced)
    return [kappa * g * (1 - zi) * (2 - sum(z, Fraction(0))) for zi in z]


def face_field(kappa: Qty, z: list[Fraction]) -> list[Qty]:
    y = [1 - zi for zi in z]
    m = sum(y, Fraction(0)) / 3
    return [kappa * (yi - m) for yi in y]


def section_fields() -> None:
    kappa, beta = q(3, "1/hour"), q(Fraction(1, 20), "1/minute")
    theta = Fraction(2, 5)
    z = [Fraction(1, 5), Fraction(1, 2), Fraction(3, 4)]
    check(has_dim(xi_pre(beta, theta), "1/[time]"), "5.7: xi_pre theta' = -beta theta has dimension 1/[time]")
    check(same(xi_pre(beta, theta), q(Fraction(-6, 5), "1/hour")), "5.7: xi_pre = -(1/20 per minute)(2/5) = -6/5 per hour")
    cases: list[tuple[bool, str, list[Fraction], list[Fraction]]] = [
        (False, "ignored", [Fraction(12, 5), Fraction(3, 2), Fraction(3, 4)], [Fraction(33, 25), Fraction(33, 40), Fraction(33, 80)]),
        (True, "enforced", [Fraction(36, 25), Fraction(9, 10), Fraction(9, 20)], [Fraction(99, 125), Fraction(99, 200), Fraction(99, 400)])]
    for enf, tag, want_res, want_m1 in cases:
        check(all(has_dim(v, "1/[time]") for v in xi_res(kappa, theta, z, enf)), f"5.7: xi_res z_i' = kappa Gamma y_i in 1/[time] (guard {tag})")
        check(qvec_eq(xi_res(kappa, theta, z, enf), per_hour(want_res)), f"5.7: xi_res = kappa Gamma y = {[str(x) for x in want_res]} per hour (guard {tag})")
        check(all(has_dim(v, "1/[time]") for v in model1(kappa, theta, z, enf)), f"5.7: Model I kappa Gamma y_i (2 - sum z) in 1/[time] (guard {tag})")
        check(qvec_eq(model1(kappa, theta, z, enf), per_hour(want_m1)), f"5.7: Model I = kappa Gamma y (2 - 29/20) = {[str(x) for x in want_m1]} per hour (guard {tag})")
    # sum z = 2: on the face; the second point has a nonzero middle component of the field
    for zf, want in (([Fraction(1, 2), Fraction(2, 3), Fraction(5, 6)], [Fraction(1, 2), Fraction(0), Fraction(-1, 2)]),
                     ([Fraction(1, 3), Fraction(5, 6), Fraction(5, 6)], [Fraction(1), Fraction(-1, 2), Fraction(-1, 2)])):
        ff = face_field(kappa, zf)
        check(sum(zf, Fraction(0)) == 2, f"5.7: the point {[str(x) for x in zf]} lies on the face sum z = 2")
        check(all(has_dim(v, "1/[time]") for v in ff), "5.7: Model II face field kappa(y - (sum y/3)(1,1,1)) in 1/[time]")
        check(same(ff[0] + ff[1] + ff[2], q(0, "1/hour")), "5.7: the face field is tangent to sum z = 2 (components sum to 0 per hour)")
        check(qvec_eq(ff, per_hour(want)), f"5.7: face field = 3 per hour * (y - 1/3) = {[str(x) for x in want]} per hour")
    y = [1 - zi for zi in z]
    eta: list[Qty] = [q(yi, "dimensionless") / q(sum(y, Fraction(0)), "dimensionless") for yi in y]
    check(all(has_dim(e, "[]") for e in eta), "5.7: shares eta_i = y_i / sum y are dimensionless")
    check(sum((frac(e) for e in eta), Fraction(0)) == 1, "5.7: shares eta_i sum to 1")
    check([frac(e) for e in eta] == [Fraction(16, 31), Fraction(10, 31), Fraction(5, 31)], "5.7: shares eta = (4/5, 1/2, 1/4)/(31/20) = (16, 10, 5)/31")
    rejects(lambda: kappa + q(y[0], "dimensionless"), "xi_res written as kappa + y_i")
    # 5.8(c): theta = 1, guard enforced
    check(all(same(v, q(0, "1/hour")) for v in xi_res(kappa, Fraction(1), z, True) + model1(kappa, Fraction(1), z, True)),
          "5.8(c): theta = 1 enforced gives Gamma = 0 and zero fields in both models (1/[time])")
    check(not any(same(v, q(0, "1/hour")) for v in xi_res(kappa, Fraction(1, 2), z, True)),
          "5.8(c): control: with theta = 1/2 < 1 the enforced field is not zero")


def ode_ok(lhs: arb, rhs: arb) -> bool:
    """A central-difference derivative matches a right-hand side to 25 digits."""
    return abs(lhs - rhs) < arb(10) ** -25


def agree40(a: arb, b: arb) -> bool:
    return abs(a - b) < arb(10) ** -40


def section_model1() -> None:
    """5.8(a): logistic closed form solves the Model I ODE with units; ratios constant."""
    kappa = q(Fraction(3, 2), "1/hour")
    y0 = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
    s0 = sum(y0, Fraction(0))
    check(s0 == Fraction(7, 8), "5.8(a): s(0) = sum y(0) = 1/2 + 1/4 + 1/8 = 7/8")

    def S(t: Qty) -> arb:
        e = (-mp(frac(kappa * t))).exp()
        return mp(s0) / (mp(s0) + (1 - mp(s0)) * e)

    check(abs(S(q(0, "s")) - mp(s0)) < TOL, "5.8(a): the closed form satisfies the initial condition s(0) = sum y(0)")
    for tm, kt in ((10, Fraction(1, 4)), (45, Fraction(9, 8)), (200, Fraction(5))):
        t, h = q(tm, "minute"), q(Fraction(1, 10 ** 15), "s")
        check(frac(kappa * t) == kt, f"5.8(a): kappa t = (3/2 per hour)({tm} min) = {kt}, dimensionless")
        dS = (S(t + h) - S(t - h)) / (2 * mp(Fraction(h.to("hour").magnitude)))   # per hour
        rhs = mp(Fraction(kappa.to("1/hour").magnitude)) * S(t) * (1 - S(t))      # per hour
        check(ode_ok(dS, rhs), f"5.8(a): s' = kappa s (1 - s) in 1/hour at t = {tm} min (dimensioned step, 60 digits)")
        check(not ode_ok(dS, 2 * rhs), f"5.8(a): control: s' differs from 2 kappa s (1 - s) at t = {tm} min")
        ys = [mp(yi) * S(t) / mp(s0) for yi in y0]
        check(abs(ys[0] / ys[1] - mp(y0[0] / y0[1])) < TOL, f"5.8(a): y_1/y_2 constant (dimensionless) at t = {tm} min")
        check(abs(ys[1] / ys[2] - mp(y0[1] / y0[2])) < TOL, f"5.8(a): y_2/y_3 constant (dimensionless) at t = {tm} min")
        check(abs(ys[0] + ys[1] + ys[2] - S(t)) < TOL, f"5.8(a): y_1 + y_2 + y_3 = s at t = {tm} min")


def section_model2() -> None:
    """5.8(b), 5.10: hitting time."""
    kappa = q(2, "1/day")
    for c, sy_want in ((Fraction(0), Fraction(3)), (Fraction(1, 6), Fraction(5, 2)), (Fraction(1, 2), Fraction(3, 2))):
        sy0 = 3 * (1 - c)
        check(sy0 == sy_want, f"5.10: sum y(0) = 3(1 - z1) = {sy_want} for z = ({c}, {c}, {c})")
        tstar: Qty = q(1, "dimensionless") / kappa                      # unit time; multiplied by the log below
        check(has_dim(tstar, "[time]"), f"5.10: 1/kappa is a time (z1 = {c})")
        Lg = mp(sy0).log()
        t_hours = Lg * mp(Fraction(tstar.to("hour").magnitude))        # ln(3(1 - z1))/kappa in hours
        check(abs(t_hours - 12 * Lg) < TOL, f"5.10: t* = ln(3(1 - z1))/kappa = 12 ln(3(1 - z1)) hours for kappa = 2 per day (z1 = {c})")
        kt = mp(Fraction(kappa.to("1/hour").magnitude)) * t_hours       # kappa t*, dimensionless
        check(abs(kt - Lg) < TOL, f"5.8(b): kappa * integral of Gamma = kappa t* = log sum y(0) (Gamma = 1, z1 = {c})")
        check(abs(mp(sy0) * (-kt).exp() - 1) < TOL, f"5.10: at t* = ln(3(1 - z1))/kappa = {t_hours.str(12)} h, sum y = 1 (face reached)")
    rejects(lambda: (kappa * q(1, "dimensionless")).to("hour"), "kappa ln(3(1 - z1)) taken as a time")
    zc = [Fraction(2, 3)] * 3
    check(sum(zc, Fraction(0)) == 2, "5.10: (2/3, 2/3, 2/3) lies on the face sum z = 2")
    ff = face_field(kappa, zc)
    check(all(same(v, q(0, "1/day")) for v in ff), "5.10: face field vanishes at (2/3, 2/3, 2/3), 1/[time]")
    # enforced guard: Gamma = 1 - theta0 e^{-beta t}; integral = t - theta0 (1 - e^{-beta t})/beta
    beta, theta0 = q(1, "1/hour"), Fraction(1, 2)
    t = q(90, "minute")
    check(frac(beta * t) == Fraction(3, 2), "5.8(b): beta t = (1 per hour)(90 min) = 3/2, dimensionless")
    eb = (-mp(frac(beta * t))).exp()
    first: Qty = t
    second: Qty = theta0 / beta
    check(has_dim(first, "[time]"), "5.8(b): integral of Gamma = t - theta0(1 - e^(-beta t))/beta: the term t is a time")
    check(has_dim(second, "[time]"), "5.8(b): integral of Gamma = t - theta0(1 - e^(-beta t))/beta: theta0/beta is a time")
    integ = mp(Fraction(first.to("hour").magnitude)) - mp(Fraction(second.to("hour").magnitude)) * (1 - eb)
    bh = Fraction(beta.to("1/hour").magnitude)

    def gam(u: acb, analytic: bool) -> acb:
        return 1 - acb(mp(theta0)) * (-acb(mp(bh)) * u).exp()

    quad: arb = acb.integral(gam, 0, acb(mp(Fraction(t.to("hour").magnitude)))).real
    check(agree40(integ, quad), "5.8(b): the closed-form integral of Gamma matches quadrature (hours)")
    wrong = mp(Fraction(first.to("hour").magnitude)) + mp(Fraction(second.to("hour").magnitude)) * (1 - eb)
    check(not agree40(wrong, quad), "5.8(b): control: t + theta0(1 - e^(-beta t))/beta (sign flipped) does not match quadrature")
    check(abs(integ - (1 + (-mp(Fraction(3, 2))).exp() / 2)) < TOL, "5.8(b): the integral is 3/2 - (1/2)(1 - e^(-3/2)) = 1 + e^(-3/2)/2 hours")
    rejects(lambda: t - theta0 * q(1, "dimensionless"), "integral of Gamma written without 1/beta")


# ------------------------------------------------------------------ Proposition 5.9
def adv(kappa: Qty, beta: Qty, theta0: Fraction, y0: Fraction, tpre: Qty, tres: Qty) -> arb:
    a1 = frac(kappa * (1 - theta0) * tres)
    ebt = (-mp(frac(beta * tpre))).exp()
    a2 = mp(frac(kappa * tres)) * (1 - mp(theta0) * ebt)
    return mp(y0) * ((-mp(a1)).exp() - (-a2).exp())


def by_composition(kappa: Qty, beta: Qty, theta0: Fraction, y0: Fraction, tpre: Qty, tres: Qty) -> arb:
    """z^{pre;res} - z^{res;pre} by flowing the linear fields y' = -kappa(1 - theta) y, theta' = -beta theta."""
    th1 = mp(theta0) * (-mp(frac(beta * tpre))).exp()
    y_pre_res = mp(y0) * (-mp(frac(kappa * tres)) * (1 - th1)).exp()
    y_res_pre = mp(y0) * (-mp(frac(kappa * tres)) * (1 - mp(theta0))).exp()
    return (1 - y_pre_res) - (1 - y_res_pre)


def section_prop59() -> None:
    kappa, beta = q(4, "1/hour"), q(Fraction(1, 30), "1/minute")
    check(has_dim(kappa * (1 - Fraction(1, 3)) * q(5, "minute"), "[]"), "5.9: kappa(1 - theta0) t_res is dimensionless")
    check(frac(kappa * (1 - Fraction(1, 3)) * q(5, "minute")) == Fraction(2, 9), "5.9: kappa(1 - theta0) t_res = (4 per hour)(2/3)(5 min) = 2/9")
    check(frac(beta * q(2, "minute")) == Fraction(1, 15), "5.9: beta t_pre = (1/30 per minute)(2 min) = 1/15")
    a_pin = adv(kappa, beta, Fraction(1, 2), Fraction(1), q(2, "minute"), q(1, "hour"))
    check(abs(a_pin - ((-mp(Fraction(2))).exp() - (-4 + 2 * (-mp(Fraction(1, 15))).exp()).exp())) < TOL,
          "5.9: adv_i = e^-2 - e^(-4(1 - e^(-1/15)/2)) for theta0 = 1/2, y_i(0) = 1, t_pre = 2 min, t_res = 1 h")
    ths = (Fraction(0), Fraction(1, 2), Fraction(1))
    y0s = (Fraction(0), Fraction(1, 3), Fraction(1))
    check(all(0 <= x <= 1 for x in ths + y0s), "5.9: the grid values of theta0 and y_i(0) lie in [0, 1] (the state space of Def. 5.7)")
    zero_cases, pos_cases = 0, 0
    for th in ths:
        for y0 in y0s:
            for tp in (q(0, "s"), q(30, "s"), q(2, "minute")):
                for tr in (q(0, "minute"), q(1, "minute"), q(1, "hour")):
                    a = adv(kappa, beta, th, y0, tp, tr)
                    check(abs(a - by_composition(kappa, beta, th, y0, tp, tr)) < TOL, "5.9: closed form = composition of the two flows")
                    prod: Qty = th * y0 * tp * tr
                    check(has_dim(prod, "[time]**2"), f"5.9: theta0 y_i(0) t_pre t_res in [time]^2 ({th}, {y0}, {tp.magnitude} {tp.units:~}, {tr.magnitude} {tr.units:~})")
                    if Fraction(prod.magnitude) == 0:
                        zero_cases += 1
                        check(abs(a) < TOL, "5.9: adv_i = 0 when theta0 y_i(0) t_pre t_res = 0")
                    else:
                        pos_cases += 1
                        check(a > TOL, "5.9: adv_i > 0 when theta0 y_i(0) t_pre t_res != 0")
    check([zero_cases, pos_cases] == [65, 16], f"5.9: on the 81 grid points theta0 y_i(0) t_pre t_res = 0 exactly 65 times (2^4 = 16 nonzero); counted {zero_cases}, {pos_cases}")
    # leading term and third-order remainder
    th, y0 = Fraction(3, 4), Fraction(2, 3)
    rems: list[arb] = []
    for k in range(4):
        sc = Fraction(1, 10 ** k)
        tp, tr = q(sc * 6, "minute"), q(sc * 20, "s")
        lead: Qty = kappa * beta * th * y0 * tp * tr
        check(has_dim(lead, "[]"), f"5.9: leading term kappa beta theta0 y_i(0) t_pre t_res dimensionless (scale 10^-{k})")
        check(frac(lead) == Fraction(1, 450) * sc * sc, f"5.9: leading term = 8 per hour^2 * (1/2)(6 min)(20 s) * 10^-{2 * k} = 1/450 * 10^-{2 * k}")
        rems.append(abs(adv(kappa, beta, th, y0, tp, tr) - mp(frac(lead))))
    ratios = [rems[k] / rems[k + 1] for k in range(3)]
    check(all(r > 900 for r in ratios), "5.9: remainder scales as the cube of the times: ratios > 900 for a factor 10 (" + ", ".join(r.str(6) for r in ratios) + ")")
    check(all(r < 1100 for r in ratios), "5.9: remainder scales as the cube of the times: ratios < 1100 for a factor 10 (not 10^2 or 10^4)")
    # Lie bracket [X, Y] = DY.X - DX.Y in coordinates (theta, z1, z2, z3); fields are polynomial (degree <= 1 in each
    # coordinate), so central differences with an exact rational step give the exact Jacobian.
    theta, z = Fraction(2, 7), [Fraction(1, 3), Fraction(1, 5), Fraction(4, 5)]

    def X(p: list[Fraction]) -> list[Qty]:
        return [xi_pre(beta, p[0]), beta * 0, beta * 0, beta * 0]

    for enforced in (True, False):
        def Y(p: list[Fraction]) -> list[Qty]:
            return [kappa * 0] + xi_res(kappa, p[0], p[1:], enforced)

        def jac_times(F: Callable[[list[Fraction]], list[Qty]], p: list[Fraction], v: list[Qty]) -> list[Qty]:
            hstep = Fraction(1, 1000)
            out: list[Qty] = [q(0, "1/hour**2") for _ in range(4)]
            for j in range(4):
                pp = list(p); pm = list(p)
                pp[j] += hstep; pm[j] -= hstep
                fp, fm = F(pp), F(pm)
                for i in range(4):
                    out[i] = out[i] + (fp[i] - fm[i]) / (2 * hstep) * v[j]
            return out

        p = [theta] + z
        dyx = jac_times(Y, p, X(p))
        dxy = jac_times(X, p, Y(p))
        br: list[Qty] = [dyx[i] - dxy[i] for i in range(4)]
        check(all(has_dim(b, "1/[time]**2") for b in br), f"5.9: Lie bracket has dimension 1/[time]^2 (guard {'enforced' if enforced else 'ignored'})")
        if enforced:
            want = [q(0, "1/hour**2")] + [beta * kappa * theta * (1 - zi) for zi in z]
            check(all(same(b, w) for b, w in zip(br, want)), "5.9: [xi_pre, xi_res] = beta kappa theta (0, y1, y2, y3) exactly, with units")
            check(qvec_eq(br, [q(x, "1/hour**2") for x in (Fraction(0), Fraction(32, 21), Fraction(64, 35), Fraction(16, 35))]),
                  "5.9: [xi_pre, xi_res] = (2 per hour)(4 per hour)(2/7)(0, 2/3, 4/5, 1/5) = (0, 32/21, 64/35, 16/35) per hour^2")
            rejects(lambda: br[1] + beta * theta * (1 - z[0]), "bracket claimed as beta theta y (kappa missing)")
        else:
            check(all(same(b, q(0, "1/hour**2")) for b in br), "5.9: the bracket vanishes when the guard is ignored")


def main() -> None:
    if not self_test():
        print("FAIL harness self-test: check()/rejects() bookkeeping, the exit status or the RNG seed is wrong")
        sys.exit(1)
    if sys.argv[1:] == ["--exit-selftest"]:
        FAILS[0] = 1
        finish()
    section_controls()
    section_markov()
    section_fields()
    section_model1()
    section_model2()
    section_prop59()
    if not child_exit_ok():
        FAILS[0] += 1
        print("FAIL harness: a run with a failure does not end with FAIL and exit status 1")
    finish()


if __name__ == "__main__":
    main()
