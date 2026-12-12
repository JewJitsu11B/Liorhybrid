"""Closed-form replacement of the floating-point ODE integrations in semigroup/continuous_check.py (Section 5.1).

continuous_check.py integrates the flows of Definition 5.7 with an explicit Euler scheme (h = 1e-3) and compares
limits with tolerances. Every flow used there has a closed form, so no validated ODE integration is needed:
  * Model I with constant Gamma = 1: s = sum(y) solves the logistic equation s' = kappa s (1 - s), and
    y(t) = y(0) s(t)/s(0); shares are constant and z -> 1 - y(0)/sum y(0)  (Proposition 5.8(a)).
  * Model II with Gamma = 1 and sum z(0) <= 2: y = y(0) e^{-kappa t} until t* = log(sum y(0))/kappa, then on the face
    sum y = 1 the projected field gives y = 1/3 + (y(t*) - 1/3) e^{-kappa (t - t*)}, so eta -> (1/3,1/3,1/3) and
    z -> (2/3,2/3,2/3) (Proposition 5.8(b)); for z1 = z2 = z3 < 2/3 the arrival time is log(3(1 - z1))/kappa and all
    these starts merge at the barycentre (Proposition 5.10).
  * Two-state, guard enforced (Proposition 5.9): pre and res are linear; the ordering advantage
    adv_i = y_i(0)[exp(-kappa(1 - theta0) t_res) - exp(-kappa(1 - theta0 e^{-beta t_pre}) t_res)] and its
    second-order term kappa beta theta0 y_i(0) t_pre t_res are derived symbolically (sympy).
Each closed form is verified to solve its ODE exactly (sympy); the signs and values used by continuous_check.py and
Figure f_order are then certified with Arb enclosures (adv > 0 on a rational parameter grid; the limits at the
check's starting points). Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import itertools
import sys
from fractions import Fraction

import sympy as sp
from flint import arb, ctx, fmpq

PASSES: int = 0
FAILS: int = 0


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
        print("PASS", label)
    else:
        FAILS += 1
        print("FAIL", label)


def q(x: Fraction) -> arb:
    return arb(fmpq(x.numerator, x.denominator))


def adv_arb(kappa: Fraction, beta: Fraction, theta0: Fraction, y0: Fraction, tpre: Fraction, tres: Fraction) -> arb:
    k, b, th, y, tp, tr = q(kappa), q(beta), q(theta0), q(y0), q(tpre), q(tres)
    return y * ((-k * (1 - th) * tr).exp() - (-k * (1 - th * (-b * tp).exp()) * tr).exp())


def main() -> None:
    ctx.prec = 128
    t, k, s0 = sp.symbols("t kappa s0", positive=True)
    # Model I (Gamma = 1): y_i' = -kappa y_i (sum y - 1)  [z_i' = kappa y_i (2 - sum z), sum z = 3 - sum y]
    S = s0 / (s0 + (1 - s0) * sp.exp(-k * t))
    check(sp.simplify(sp.diff(S, t) - k * S * (1 - S)) == 0 and sp.simplify(S.subs(t, 0) - s0) == 0, "5.8(a): logistic s(t) solves s' = kappa s(1 - s)")
    y0 = sp.symbols("y0_1:4", nonnegative=True)
    ys = [yi * S / s0 for yi in y0]
    check(all(sp.simplify(sp.diff(yi, t) + k * yi * (S - 1)) == 0 for yi in ys), "5.8(a): y_i = y_i(0) s/s(0) solves Model I; shares y_i/s constant")
    check(sp.limit(S, t, sp.oo) == 1, "5.8(a): s -> 1, so z -> 1 - y(0)/sum y(0)")
    # Model II (Gamma = 1)
    sig = sp.symbols("Sigma", positive=True)           # sum y(0) > 1
    tstar = sp.log(sig) / k
    check(sp.simplify((sig * sp.exp(-k * tstar)) - 1) == 0, "5.8(b): sum y(0) e^{-kappa t*} = 1 at t* = log(sum y(0))/kappa")
    a = sp.symbols("a1:4")                              # y(t*) on the face, a1 + a2 + a3 = 1
    yf = [sp.Rational(1, 3) + (ai - sp.Rational(1, 3)) * sp.exp(-k * t) for ai in a]
    tot = sp.Add(*yf)
    ode_ok = all(sp.simplify((sp.diff(yi, t) + k * (yi - tot / 3)).subs(a[2], 1 - a[0] - a[1])) == 0 for yi in yf)
    face_ok = sp.simplify(tot.subs(a[2], 1 - a[0] - a[1]) - 1) == 0
    check(ode_ok and face_ok, "5.8(b): on the face, y = 1/3 + (y(t*) - 1/3)e^{-kappa(t - t*)} solves y' = -kappa(y - (sum y/3)(1,1,1)) and keeps sum y = 1")
    check(all(sp.limit(yi, t, sp.oo) == sp.Rational(1, 3) for yi in yf), "5.8(b): eta -> (1/3,1/3,1/3), z -> (2/3,2/3,2/3)")
    v = sp.symbols("v1:4")
    vv = [k * vi for vi in v]                           # unprojected z-velocity kappa*y, sum > 0 on the face
    proj = [vi - sp.Add(*vv) / 3 for vi in vv]
    check(sp.simplify(sp.Add(*proj)) == 0, "5.8(b): the projected field on the face is tangent (sum zero)")
    z1 = sp.symbols("z1", positive=True)
    check(sp.simplify(tstar.subs(sig, 3 * (1 - z1)) - sp.log(3 * (1 - z1)) / k) == 0, "5.10: diagonal start z1 < 2/3 arrives at the barycentre at log(3(1 - z1))/kappa")
    # Proposition 5.9 (two-state, guard enforced): y' = -kappa(1 - theta)y, theta' = -beta theta
    b, th0, yi0, tp, tr = sp.symbols("beta theta0 y0 t_pre t_res", positive=True)
    y_pr = yi0 * sp.exp(-k * (1 - th0 * sp.exp(-b * tp)) * tr)      # pre for t_pre, then res for t_res
    y_rp = yi0 * sp.exp(-k * (1 - th0) * tr)                       # res first (theta = theta0 frozen), then pre (y unchanged)
    yy = sp.Function("y")
    sol = sp.dsolve(sp.Eq(yy(t).diff(t), -k * (1 - th0 * sp.exp(-b * tp)) * yy(t)), yy(t), ics={yy(0): yi0})
    assert isinstance(sol, sp.Eq)
    check(sp.simplify(sol.rhs.subs(t, tr) - y_pr) == 0, "5.9: pre;res solution by dsolve")
    advs = sp.expand((1 - y_pr) - (1 - y_rp))
    formula = yi0 * (sp.exp(-k * (1 - th0) * tr) - sp.exp(-k * (1 - th0 * sp.exp(-b * tp)) * tr))
    check(sp.simplify(advs - formula) == 0, "5.9: z^{pre;res} - z^{res;pre} equals the stated formula")
    eps = sp.symbols("epsilon", positive=True)
    ser = sp.series(formula.subs({tp: eps * tp, tr: eps * tr}), eps, 0, 3).removeO()
    check(sp.simplify(ser - k * b * th0 * yi0 * tp * tr * eps**2) == 0, "5.9: second-order term kappa beta theta0 y0 t_pre t_res, no first-order term")
    # Arb: certified signs and values
    # continuous_check.py sample: z0 = (0.2, 0.3, 0.1), theta0 = 0.9, kappa = beta = 1, t_pre = t_res = 1
    adv_pos = True
    for zi in (Fraction(1, 5), Fraction(3, 10), Fraction(1, 10)):
        val = adv_arb(Fraction(1), Fraction(1), Fraction(9, 10), 1 - zi, Fraction(1), Fraction(1))
        adv_pos = adv_pos and bool(val > 0)
    check(adv_pos, "5.9 (continuous_check sample): P-first strictly dominates coordinatewise, certified adv_i > 0")
    # Figure f_order, left: kappa = beta = theta0 = y0 = 1 on a rational grid of (t_pre, t_res) in (0, 4]^2
    grid = [Fraction(n, 4) for n in range(1, 17)]
    left = all(bool(adv_arb(Fraction(1), Fraction(1), Fraction(1), Fraction(1), a1, a2) > 0) for a1, a2 in itertools.product(grid, grid))
    check(left, "Figure f_order (left): adv > 0 at all 256 grid points (Arb)")
    right = all(bool(adv_arb(Fraction(1), Fraction(1), th, Fraction(1), a1, Fraction(2)) > 0)
                for th in (Fraction(1, 4), Fraction(1, 2), Fraction(1)) for a1 in grid)
    check(right, "Figure f_order (right): adv > 0 for t_res = 2, theta0 in {1/4, 1/2, 1}, t_pre on the grid (Arb)")
    check(sp.simplify(formula.subs(th0, 0)) == 0 and sp.simplify(formula.subs(tp, 0)) == 0 and sp.simplify(formula.subs(tr, 0)) == 0,
          "5.9: adv = 0 when theta0 = 0, t_pre = 0 or t_res = 0 (exact)")
    # Model I / II limits at continuous_check.py starting points: certified closed-form values at t = 40, kappa = 1
    z0s = [(Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)), (Fraction(1, 5), Fraction(3, 10), Fraction(1, 10))]
    for z0 in z0s:
        yv = [1 - c for c in z0]
        s0v = sum(yv, Fraction(0))
        St = q(s0v) / (q(s0v) + (1 - q(s0v)) * arb(-40).exp())
        zI = [1 - q(c) * St / q(s0v) for c in yv]
        limI = [1 - c / s0v for c in yv]
        okI = all(bool(abs(zI[i] - q(limI[i])) < arb("1e-15")) for i in range(3))
        ts = q(s0v).log()                                            # t* with kappa = 1
        ystar = [q(c) * (-ts).exp() for c in yv]
        y40 = [arb(1) / 3 + (c - arb(1) / 3) * (-(40 - ts)).exp() for c in ystar]
        okII = bool(ts > 0) and all(bool(abs(1 - c - arb(2) / 3) < arb("1e-15")) for c in y40)
        check(okI and okII, f"5.8: from z0 = {tuple(str(c) for c in z0)}, Model I at t = 40 within 1e-15 of 1 - y0/sum y0, Model II within 1e-15 of (2/3,2/3,2/3)")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
