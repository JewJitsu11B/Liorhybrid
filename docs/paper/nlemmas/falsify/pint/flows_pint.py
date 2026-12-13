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
time; xi_res written as kappa + y; the integral of Gamma written without 1/beta; a bracket claimed without kappa.

Not applicable: see lightcone_pint.py for the list of sections with no physical dimension. No numpy arrays are used
(matrices are lists of exact rationals and Arb matrices), so jaxtyping does not apply.

Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import random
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


def section_markov() -> None:
    for trial in range(6):
        Q = random_generator()
        check(all(has_dim(x, "1/[time]") for row in Q for x in row), f"4.4 [{trial}]: generator Q has dimension 1/[time]")
        colsum: list[Qty] = [Q[0][j] + Q[1][j] + Q[2][j] for j in range(3)]
        check(all(same(s, q(0, "1/hour")) for s in colsum), f"4.4 [{trial}]: columns of Q sum to 0 per unit time")
        t = q(RNG.randint(1, 90), "minute")
        tq = [[frac(t * x) for x in row] for row in Q]
        check(all(has_dim(t * x, "[]") for row in Q for x in row), f"4.4 [{trial}]: t Q is dimensionless (t = {t.magnitude} min, Q per hour; exact rationals)")
        E = expm_dimless(tq)
        check(all(abs(E[0, j] + E[1, j] + E[2, j] - 1) < TOL for j in range(3)) and all(E[i, i] > 0 for i in range(3))
              and all(E[i, j] > -TOL for i in range(3) for j in range(3)), f"4.4 [{trial}]: exp(tQ) is stochastic with positive diagonal")
        diag: list[Qty] = [-Q[i][i] for i in range(3)]  # Q_ii <= 0, so |Q_ii| = -Q_ii
        cq_: Qty = max(diag, key=lambda x: Fraction(x.to("1/hour").magnitude))
        check(has_dim(cq_, "1/[time]"), f"4.4 [{trial}]: c_Q = max |Q_ii| has dimension 1/[time]")
        shifted: list[list[Qty]] = [[Q[i][j] + (cq_ if i == j else cq_ * 0) for j in range(3)] for i in range(3)]
        check(all(bool(x >= q(0, "1/hour")) for row in shifted for x in row), f"4.4 [{trial}]: Q + c_Q I >= 0 (homogeneous, 1/[time])")
        ct = mp(frac(cq_ * t))
        bound = [[(-ct).exp() * (mp(Fraction(1 if i == j else 0)) + mp(frac(t * shifted[i][j]))) for j in range(3)] for i in range(3)]
        check(all(E[i, j] - bound[i][j] > -TOL for i in range(3) for j in range(3)),
              f"4.4 [{trial}]: exp(tQ) >= e^(-c_Q t)(I + t(Q + c_Q I)) entrywise, every exponent dimensionless")
        En = expm_dimless([[-x for x in row] for row in tq])
        check(any(En[i, j] < -arb(10) ** -12 for i in range(3) for j in range(3)), f"4.4 [{trial}]: exp(-tQ) has a negative entry")
        s = q(RNG.randint(1, 3600), "s")
        st: Qty = s + t
        lhs = expm_dimless([[frac(st * x) for x in row] for row in Q])
        rhs = expm_dimless([[frac(s * x) for x in row] for row in Q]) * E
        check(has_dim(st, "[time]") and max(abs(lhs[i, j] - rhs[i, j]) for i in range(3) for j in range(3)) < TOL,
              f"4.4 [{trial}]: exp((s + t)Q) = exp(sQ) exp(tQ) with s in seconds, t in minutes")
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
    for enf in (False, True):
        tag = "enforced" if enf else "ignored"
        check(all(has_dim(v, "1/[time]") for v in xi_res(kappa, theta, z, enf)), f"5.7: xi_res z_i' = kappa Gamma y_i in 1/[time] (guard {tag})")
        check(all(has_dim(v, "1/[time]") for v in model1(kappa, theta, z, enf)), f"5.7: Model I kappa Gamma y_i (2 - sum z) in 1/[time] (guard {tag})")
    zf = [Fraction(1, 2), Fraction(2, 3), Fraction(5, 6)]  # sum z = 2: on the face
    ff = face_field(kappa, zf)
    check(all(has_dim(v, "1/[time]") for v in ff) and same(ff[0] + ff[1] + ff[2], q(0, "1/hour")),
          "5.7: Model II face field kappa(y - (sum y/3)(1,1,1)) in 1/[time], tangent to sum z = 2")
    y = [1 - zi for zi in z]
    eta: list[Qty] = [q(yi, "dimensionless") / q(sum(y, Fraction(0)), "dimensionless") for yi in y]
    check(all(has_dim(e, "[]") for e in eta) and sum((frac(e) for e in eta), Fraction(0)) == 1, "5.7: shares eta_i = y_i / sum y are dimensionless and sum to 1")
    rejects(lambda: kappa + q(y[0], "dimensionless"), "xi_res written as kappa + y_i")
    # 5.8(c): theta = 1, guard enforced
    check(all(same(v, q(0, "1/hour")) for v in xi_res(kappa, Fraction(1), z, True) + model1(kappa, Fraction(1), z, True)),
          "5.8(c): theta = 1 enforced gives Gamma = 0 and zero fields in both models (1/[time])")


def section_model1() -> None:
    """5.8(a): logistic closed form solves the Model I ODE with units; ratios constant."""
    kappa = q(Fraction(3, 2), "1/hour")
    y0 = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
    s0 = sum(y0, Fraction(0))

    def S(t: Qty) -> arb:
        e = (-mp(frac(kappa * t))).exp()
        return mp(s0) / (mp(s0) + (1 - mp(s0)) * e)

    for tm in (10, 45, 200):
        t, h = q(tm, "minute"), q(Fraction(1, 10 ** 15), "s")
        dS = (S(t + h) - S(t - h)) / (2 * mp(Fraction(h.to("hour").magnitude)))   # per hour
        rhs = mp(Fraction(kappa.to("1/hour").magnitude)) * S(t) * (1 - S(t))      # per hour
        check(abs(dS - rhs) < arb(10) ** -25, f"5.8(a): s' = kappa s (1 - s) in 1/hour at t = {tm} min (dimensioned step, 60 digits)")
        ys = [mp(yi) * S(t) / mp(s0) for yi in y0]
        check(abs(ys[0] / ys[1] - mp(y0[0] / y0[1])) < TOL and abs(ys[1] / ys[2] - mp(y0[1] / y0[2])) < TOL,
              f"5.8(a): y_i/y_j constant (dimensionless) at t = {tm} min")


def section_model2() -> None:
    """5.8(b), 5.10: hitting time."""
    kappa = q(2, "1/day")
    for c in (Fraction(0), Fraction(1, 6), Fraction(1, 2)):
        sy0 = 3 * (1 - c)
        tstar: Qty = q(1, "dimensionless") / kappa                      # unit time; multiplied by the log below
        check(has_dim(tstar, "[time]"), f"5.10: 1/kappa is a time (z1 = {c})")
        Lg = mp(sy0).log()
        t_hours = Lg * mp(Fraction(tstar.to("hour").magnitude))        # ln(3(1 - z1))/kappa in hours
        kt = mp(Fraction(kappa.to("1/hour").magnitude)) * t_hours       # kappa t*, dimensionless
        check(abs(kt - Lg) < TOL, f"5.8(b): kappa * integral of Gamma = kappa t* = log sum y(0) (Gamma = 1, z1 = {c})")
        check(abs(mp(sy0) * (-kt).exp() - 1) < TOL, f"5.10: at t* = ln(3(1 - z1))/kappa = {t_hours.str(12)} h, sum y = 1 (face reached)")
    rejects(lambda: (kappa * q(1, "dimensionless")).to("hour"), "kappa ln(3(1 - z1)) taken as a time")
    ff = face_field(kappa, [Fraction(2, 3)] * 3)
    check(all(same(v, q(0, "1/day")) for v in ff), "5.10: face field vanishes at (2/3, 2/3, 2/3), 1/[time]")
    # enforced guard: Gamma = 1 - theta0 e^{-beta t}; integral = t - theta0 (1 - e^{-beta t})/beta
    beta, theta0 = q(1, "1/hour"), Fraction(1, 2)
    t = q(90, "minute")
    eb = (-mp(frac(beta * t))).exp()
    first: Qty = t
    second: Qty = theta0 / beta
    check(has_dim(first, "[time]") and has_dim(second, "[time]"), "5.8(b): integral of Gamma = t - theta0(1 - e^(-beta t))/beta, each term a time")
    integ = mp(Fraction(first.to("hour").magnitude)) - mp(Fraction(second.to("hour").magnitude)) * (1 - eb)
    bh = Fraction(beta.to("1/hour").magnitude)

    def gam(u: acb, analytic: bool) -> acb:
        return 1 - acb(mp(theta0)) * (-acb(mp(bh)) * u).exp()

    quad: arb = acb.integral(gam, 0, acb(mp(Fraction(t.to("hour").magnitude)))).real
    check(abs(integ - quad) < arb(10) ** -40, "5.8(b): the closed-form integral of Gamma matches quadrature (hours)")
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
    zero_cases, pos_cases, agree = 0, 0, True
    for th in (Fraction(0), Fraction(1, 2), Fraction(1)):
        for y0 in (Fraction(0), Fraction(1, 3), Fraction(1)):
            for tp in (q(0, "s"), q(30, "s"), q(2, "minute")):
                for tr in (q(0, "minute"), q(1, "minute"), q(1, "hour")):
                    a = adv(kappa, beta, th, y0, tp, tr)
                    agree = agree and abs(a - by_composition(kappa, beta, th, y0, tp, tr)) < TOL
                    prod: Qty = th * y0 * tp * tr
                    check(has_dim(prod, "[time]**2"), f"5.9: theta0 y_i(0) t_pre t_res in [time]^2 ({th}, {y0}, {tp.magnitude} {tp.units:~}, {tr.magnitude} {tr.units:~})")
                    if Fraction(prod.magnitude) == 0:
                        zero_cases += 1
                        check(abs(a) < TOL, "5.9: adv_i = 0 when theta0 y_i(0) t_pre t_res = 0")
                    else:
                        pos_cases += 1
                        check(a > TOL, "5.9: adv_i > 0 when theta0 y_i(0) t_pre t_res != 0")
    check(agree and zero_cases > 0 and pos_cases > 0, f"5.9: closed form = composition of the two flows on all 81 grid points ({zero_cases} zero, {pos_cases} positive)")
    # leading term and third-order remainder
    th, y0 = Fraction(3, 4), Fraction(2, 3)
    rems: list[arb] = []
    for k in range(4):
        sc = Fraction(1, 10 ** k)
        tp, tr = q(sc * 6, "minute"), q(sc * 20, "s")
        lead: Qty = kappa * beta * th * y0 * tp * tr
        check(has_dim(lead, "[]"), f"5.9: leading term kappa beta theta0 y_i(0) t_pre t_res dimensionless (scale 10^-{k})")
        rems.append(abs(adv(kappa, beta, th, y0, tp, tr) - mp(frac(lead))))
    ratios = [rems[k] / rems[k + 1] for k in range(3)]
    check(all(r > 500 and r < 2000 for r in ratios), "5.9: remainder scales as the cube of the times (ratios " + ", ".join(r.str(6) for r in ratios) + ")")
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
            rejects(lambda: br[1] + beta * theta * (1 - z[0]), "bracket claimed as beta theta y (kappa missing)")
        else:
            check(all(same(b, q(0, "1/hour**2")) for b in br), "5.9: the bracket vanishes when the guard is ignored")


def main() -> None:
    section_markov()
    section_fields()
    section_model1()
    section_model2()
    section_prop59()
    print(f"pint {pint.__version__}, python-flint Arb (prec {ctx.prec} bits)")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(0 if FAILS[0] == 0 else 1)


if __name__ == "__main__":
    main()
