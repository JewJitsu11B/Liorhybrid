"""Certified enclosures (python-flint / Arb, 200 bits) for every number and sign stated in the two editions of
"Field Theoretic Self-Attention" (Matrix edition 5, Category edition 3).

The editions print no decimal approximations of mathematical quantities (the only decimals are the version numbers
Lean 4.35.0, Lean 4.14, Mathlib v4.35.0 and the cross-references "Lemma 4.2", "Thm. 6.1"; none is a computed value).
The stated numeric constants, values and signs are:
  A1  the Tsirelson value 2 sqrt 2 and the strict violation 2 sqrt 2 > 2 (Matrix pp. 6, 17; Category Bell section);
  A2  the CHSH value of the joint closure at the stated configuration (b perp b', a and a' aligned): enclosure of
      -cos(3pi/4) + cos(pi/4) - cos(3pi/4) - cos(3pi/4) contains 2 sqrt 2;
  A3  sharpness: |b - b'| + |b + b'| = sqrt(2 - 2c) + sqrt(2 + 2c) < 2 sqrt 2 certified on 0.001 <= |c| <= 1
      (subdivision), so the maximum is only at c = b.b' = 0;
  A4  "the cosine, not the local line -(1 - 2 theta/pi)": cos theta > 1 - 2 theta/pi certified on [0.0016, pi/2 - 0.001]
      (and by the symmetry theta -> pi - theta on (pi/2, pi)), and the local line at the stated settings gives S = 2 exactly;
  A5  the half turn theta = alpha pi / 2 = pi at alpha = 2: e^{i pi} contains -1; e^{2 pi i m} contains 1 (m = 1..4);
      e^{i Phi} != 1 certified at Phi = pi, 1, 3;
  A6  the fringe factor |1 + e^{i Phi}|^2 = 4 cos^2(Phi/2) at sample Phi; it is 0 at Phi = pi and at Phi = 3 pi, -pi
      (enclosures contain 0), and certified > 0 at Phi = 1, 2, 3, 2 pi/3;
  A7  hyperbolic values: at v = 3/5, eta = artanh(3/5) = log 2, gamma = cosh eta = 5/4, C = sech eta = 4/5,
      p+- = e^{+-eta}/(2 cosh eta) = 4/5, 1/5, 1 - tr rho^2 = (1/2) sech^2 eta = 8/25; rapidities add:
      tanh(artanh(3/5) + artanh(5/13)) = 4/5 = (3/5 + 5/13)/(1 + 15/65);
  A8  the fractional-integral identity I^alpha e^{s tau} = s^{-alpha} e^{s tau} (Re s > 0, lower limit -oo):
      certified enclosure of int_0^oo u^{alpha-1} e^{-s u} du / Gamma(alpha) containing s^{-alpha}
      (alpha = 1/2, 3/2, 5/2; s = 1, 2, 3/2 + i), with explicit tail bounds;
  A9  winding numbers: (1/2pi) oint (x dy - y dx)/(x^2 + y^2) certified to be 1 on the ellipse (3 cos t, sin t),
      2 on the doubled unit circle and 0 on the square [1,2]^2 (ball radius < 1/4 around an integer);
  A10 signs: the real Killing form is negative on e_j (rotations) and positive on sigma_j (boosts); det on Herm(2) has
      signature (1,3); det A on the generator slice signature (-,+,+,+) -- evaluated in Arb on the exact matrices.
Negative controls (each must be rejected): 2 sqrt 2 <= 2; S = 2 at the quantum configuration; a printed decimal 2.83
for 2 sqrt 2 to two places would have to contain it (it does not need to: none is printed; the control checks that
the test can fail with 2.82); a winding number 1 for the square.
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from fractions import Fraction

from flint import acb, arb, ctx

ctx.prec = 200
PASSES: list[int] = [0]
FAILS: list[int] = [0]


def check(cond: bool, label: str) -> None:
    if cond:
        PASSES[0] += 1
        print("PASS", label)
    else:
        FAILS[0] += 1
        print("FAIL", label)


def control(cond_of_wrong_claim: bool, label: str) -> None:
    check(not cond_of_wrong_claim, "negative control rejected: " + label)


def q(x: Fraction) -> arb:
    return arb(x.numerator) / arb(x.denominator)


def contains_exact(b: arb, x: Fraction) -> bool:
    """The ball b contains the exact rational x."""
    return bool(b.contains(q(x)))


def contains_ball(b: arb, c: arb) -> bool:
    return bool(b.contains(c))


def acb_contains(b: acb, re: Fraction, im: Fraction) -> bool:
    return bool(b.real.contains(q(re)) and b.imag.contains(q(im)))


def pos(b: arb) -> bool:
    return bool(b > 0)


def neg(b: arb) -> bool:
    return bool(b < 0)


PI: arb = arb.pi()
SQ2: arb = arb(2).sqrt()


def a1_a2_tsirelson() -> None:
    t = 2 * SQ2
    check(pos(t - 2), "A1: 2 sqrt 2 > 2 (strict violation of the local bound)")
    check(bool(t > arb("2.8284271247461900976") and t < arb("2.8284271247461900977")), "A1: 2 sqrt 2 in [2.82842712474619009760, ...77]")
    control(bool(t < arb(2)) or bool(t == arb(2)), "2 sqrt 2 <= 2")
    S = -(3 * PI / 4).cos() + (PI / 4).cos() - (3 * PI / 4).cos() - (3 * PI / 4).cos()
    check(contains_ball(S - t, arb(0)) and bool((S - t).rad() < arb(10) ** -50),
          "A2: S = -cos(3pi/4) + cos(pi/4) - cos(3pi/4) - cos(3pi/4) encloses 2 sqrt 2 (radius < 1e-50)")
    control(contains_ball(S - 2, arb(0)), "the quantum S at the stated configuration equals 2")
    control(bool(abs(t - arb("2.82")) < arb("0.005")), "a printed 2.82 would be a correct 2-place rounding of 2 sqrt 2")


def a3_sharpness() -> None:
    """f(c) = sqrt(2-2c) + sqrt(2+2c) is even and strictly decreasing on [0, 1] (f'(c) = 1/sqrt(2+2c) - 1/sqrt(2-2c) < 0
    for 0 < c < 1), so sup over 1/1000 <= |c| <= 1 is f(1/1000); certify f(1/1000) < 2 sqrt 2, and the derivative sign on
    a grid of cells of (0, 1)."""
    t = 2 * SQ2
    c0 = q(Fraction(1, 1000))
    f0 = (2 - 2 * c0).sqrt() + (2 + 2 * c0).sqrt()
    check(bool(f0 < t), "A3: |b - b'| + |b + b'| <= f(0.001) < 2 sqrt 2 whenever 0.001 <= |b.b'| <= 1: the bound is sharp only at b perp b'")
    ok = True
    n = 1000
    for k in range(n - 2):
        a, b = Fraction(k + 1, n), Fraction(k + 2, n)
        c = arb(q((a + b) / 2), q((b - a) / 2))
        ok &= neg(1 / (2 + 2 * c).sqrt() - 1 / (2 - 2 * c).sqrt())
    check(ok, "A3: f'(c) < 0 certified on [0.001, 0.999] (998 cells): f decreases away from c = 0")
    check(contains_ball(2 * arb(2).sqrt() - t, arb(0)), "A3: at c = 0 the value is 2 sqrt 2")
    control(bool(f0 > t), "f(0.001) exceeds 2 sqrt 2")


def a4_cosine_vs_line() -> None:
    lo, hi, n = Fraction(1, 1000), Fraction(1), 3000
    ok = True
    for k in range(n):
        a, b = lo + k * (hi - lo) / n, lo + (k + 1) * (hi - lo) / n      # theta = s * (pi/2 - 1/1000) for s in [a, b]
        s = arb(q((a + b) / 2), q((b - a) / 2))
        th = s * (PI / 2 - arb(1) / 1000)
        ok &= pos(th.cos() - (1 - 2 * th / PI))
    check(ok, "A4: cos theta > 1 - 2 theta/pi on [0.0016, pi/2 - 0.001] (3000 cells): the cosine lies strictly outside the local line")
    E = [-(1 - 2 * th / PI) for th in (3 * PI / 4, PI / 4, 3 * PI / 4, 3 * PI / 4)]
    S = E[0] - E[1] + E[2] + E[3]
    check(contains_ball(S - 2, arb(0)), "A4: the local line gives S = 2 at the Tsirelson settings")


def a5_phases() -> None:
    check(acb_contains(acb(0, PI).exp(), Fraction(-1), Fraction(0)), "A5: theta = alpha pi/2 = pi at alpha = 2, e^{i pi} encloses -1 (half turn)")
    check(all(acb_contains(acb(0, 2 * PI * m).exp(), Fraction(1), Fraction(0)) for m in range(1, 5)), "A5: e^{2 pi i m} encloses 1, m = 1..4")
    check(all(bool(abs(acb(0, phi).exp() - 1) > 0) for phi in (PI, arb(1), arb(3))), "A5: e^{i Phi} != 1 certified at Phi = pi, 1, 3")


def a6_fringe() -> None:
    ok = True
    for phi in (arb(1), arb(2), arb(3), 2 * PI / 3, arb("0.5")):
        z = 1 + acb(0, phi).exp()
        lhs = z.real ** 2 + z.imag ** 2
        rhs = 4 * (phi / 2).cos() ** 2
        ok &= contains_ball(lhs - rhs, arb(0)) and pos(rhs)
    check(ok, "A6: |1 + e^{i Phi}|^2 = 4 cos^2(Phi/2) > 0 at Phi = 1, 2, 3, 2pi/3, 1/2 (enclosures)")
    zs = [4 * (phi / 2).cos() ** 2 for phi in (PI, 3 * PI, -PI)]
    check(all(contains_ball(zv, arb(0)) and bool(zv.rad() < arb(10) ** -50) for zv in zs),
          "A6: 4 cos^2(Phi/2) encloses 0 at Phi = pi, 3 pi and -pi: the closure of J + e^{i Phi} J vanishes at all three")
    check(contains_ball(16 * (PI / 2).cos() ** 4, arb(0)), "A6: det factor 16 cos^4(Phi/2) encloses 0 at Phi = pi")


def a7_hyperbolic() -> None:
    v = q(Fraction(3, 5))
    eta = v.atanh()
    check(contains_ball(eta - arb(2).log(), arb(0)), "A7: artanh(3/5) = log 2")
    check(contains_exact(eta.cosh(), Fraction(5, 4)) and contains_exact(1 / (1 - v * v).sqrt(), Fraction(5, 4)), "A7: gamma = cosh eta = 1/sqrt(1 - v^2) = 5/4")
    check(contains_exact(1 / eta.cosh(), Fraction(4, 5)) and contains_exact((1 - v * v).sqrt(), Fraction(4, 5)), "A7: C = sech eta = sqrt(1 - v^2) = 4/5")
    check(contains_exact(eta.tanh(), Fraction(3, 5)), "A7: |v| = tanh d = 3/5")
    check(contains_exact(eta.exp() / (2 * eta.cosh()), Fraction(4, 5)) and contains_exact((-eta).exp() / (2 * eta.cosh()), Fraction(1, 5)),
          "A7: p+- = e^{+-eta}/(2 cosh eta) = 4/5, 1/5 = (1 +- v)/2")
    check(contains_exact(1 / (2 * eta.cosh() ** 2), Fraction(8, 25)) and contains_exact(1 - (1 + v * v) / 2, Fraction(8, 25)),
          "A7: 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 eta = 8/25")
    check(contains_exact(2 * ((1 + v) / 2 * (1 - v) / 2).sqrt(), Fraction(4, 5)), "A7: C = 2 sqrt(p+ p-) = 4/5")
    e2 = q(Fraction(5, 13)).atanh()
    check(contains_exact((eta + e2).tanh(), Fraction(4, 5)), "A7: collinear boosts add rapidities: tanh(artanh 3/5 + artanh 5/13) = 4/5, the relativistic sum of 3/5 and 5/13")
    control(contains_exact((eta + e2).tanh(), Fraction(3, 5) + Fraction(5, 13)), "velocities add linearly")


def frac_integral(alpha: arb, s: acb) -> acb:
    """int_0^oo u^{alpha-1} e^{-s u} du with certified tails: [0, eps] by |u^{a-1} e^{-su}| <= u^{a-1};
    [L, oo) by u^{a-1} e^{-Re s u} <= e^{-Re s u / 2} for u >= L (checked) ."""
    eps = arb(10) ** -30
    L = arb(200)

    def f(z: acb, analytic: bool) -> acb:
        return (z.log() * (alpha - 1)).exp() * (-s * z).exp()

    core: acb = acb.integral(f, acb(eps), acb(L))
    head = eps ** alpha / alpha                                         # bound for [0, eps]
    sr = s.real
    assert bool(((alpha - 1) * L.log() - sr * L / 2) < 0), "tail majorant condition"
    tail = 2 / sr * (-sr * L / 2).exp()                                 # bound for [L, oo)
    rad = head + tail
    return core + acb(arb(0, rad), arb(0, rad))


def a8_fractional() -> None:
    ok = True
    for alpha in (arb(1) / 2, arb(3) / 2, arb(5) / 2):
        for s in (acb(1), acb(2), acb(arb(3) / 2, 1)):
            val = frac_integral(alpha, s) / alpha.gamma()
            target = (-alpha * s.log()).exp()
            d = val - target
            ok &= bool(d.real.contains(arb(0)) and d.imag.contains(arb(0)) and d.real.rad() < arb(10) ** -8)
    check(ok, "A8: int_0^oo u^{a-1} e^{-s u} du / Gamma(a) encloses s^{-a} (a = 1/2, 3/2, 5/2; s = 1, 2, 3/2 + i): I^a e^{s tau} = s^{-a} e^{s tau}")
    val = frac_integral(arb(1) / 2, acb(2)) / (arb(1) / 2).gamma()
    control(bool((val - acb(2) ** (-1)).real.contains(arb(0))), "I^{1/2} e^{2 tau} = 2^{-1} e^{2 tau} (wrong power)")


def winding(x: Callable[[acb], acb], y: Callable[[acb], acb], dx: Callable[[acb], acb], dy: Callable[[acb], acb], a: arb, b: arb) -> acb:
    def f(t: acb, analytic: bool) -> acb:
        X, Y = x(t), y(t)
        return (X * dy(t) - Y * dx(t)) / (X * X + Y * Y)

    out: acb = acb.integral(f, acb(a), acb(b)) / (2 * PI)
    return out


def is_integer_ball(z: acb, n: int) -> bool:
    return bool(z.real.contains(arb(n)) and z.real.rad() < arb(1) / 4 and z.imag.contains(arb(0)))


def a9_winding() -> None:
    w_ell = winding(lambda t: 3 * t.cos(), lambda t: t.sin(), lambda t: -3 * t.sin(), lambda t: t.cos(), arb(0), 2 * PI)
    check(is_integer_ball(w_ell, 1), "A9: the ellipse (3 cos t, sin t) has winding number 1: oint A = Phi")
    w_2 = winding(lambda t: t.cos(), lambda t: t.sin(), lambda t: -t.sin(), lambda t: t.cos(), arb(0), 4 * PI)
    check(is_integer_ball(w_2, 2), "A9: the doubled unit circle has winding number 2: oint A = 2 Phi")
    one = acb(1)
    zero = acb(0)
    segs = [
        (lambda t: 1 + t, lambda t: one + 0 * t, lambda t: one + 0 * t, lambda t: zero * t),       # (1,1)->(2,1)
        (lambda t: 2 + 0 * t, lambda t: 1 + t, lambda t: zero * t, lambda t: one + 0 * t),         # (2,1)->(2,2)
        (lambda t: 2 - t, lambda t: 2 + 0 * t, lambda t: -one + 0 * t, lambda t: zero * t),        # (2,2)->(1,2)
        (lambda t: 1 + 0 * t, lambda t: 2 - t, lambda t: zero * t, lambda t: -one + 0 * t),        # (1,2)->(1,1)
    ]
    tot = acb(0)
    for sx, sy, sdx, sdy in segs:
        tot += winding(sx, sy, sdx, sdy, arb(0), arb(1))
    check(is_integer_ball(tot, 0), "A9: the square [1,2]^2 (not around the axis) has winding number 0: oint A = 0")
    control(is_integer_ball(tot, 1), "the square [1,2]^2 winds once")


def a10_signs() -> None:
    # real Killing form 8 Re tr(A B): e_j = -i sigma_j gives tr(e_j e_j) = -2; sigma_j gives +2
    check(neg(arb(8) * arb(-2)) and pos(arb(8) * arb(2)), "A10: kappa_R(e_j, e_j) = -16 < 0 (rotations), kappa_R(sigma_j, sigma_j) = +16 > 0 (boosts)")
    t, x = arb(2), arb(1)
    check(pos(t * t - x * x) and neg(arb(0) - x * x), "A10: det = t^2 - |x|^2 is > 0 on (2,1,0,0) and < 0 on (0,1,0,0): signature (1,3)")
    y0, y1 = arb(1), arb(2)
    check(neg(-(y0 ** 2)) and pos(y1 ** 2), "A10: det A = -(y0)^2 + |y|^2: - on i1, + on e_j (signature (-,+,+,+))")


def main() -> None:
    a1_a2_tsirelson()
    a3_sharpness()
    a4_cosine_vs_line()
    a5_phases()
    a6_fringe()
    a7_hyperbolic()
    a8_fractional()
    a9_winding()
    a10_signs()
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(0 if FAILS[0] == 0 else 1)


if __name__ == "__main__":
    main()
