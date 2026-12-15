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

import io
import sys
from collections.abc import Callable
from typing import TextIO
from fractions import Fraction

from flint import acb, arb, ctx

ctx.prec = 200
EXPECTED_CHECKS: int = 81   # checks before finish()'s count check, its self-test included
PASSES: list[int] = [0]
FAILS: list[int] = [0]


def record(cond: bool, label: str, tally: list[int], out: io.TextIOBase | TextIO) -> None:
    """Count one claim in tally = [passes, fails] and print its PASS/FAIL line to out."""
    if cond:
        tally[0] += 1
        print("PASS", label, file=out)
    else:
        tally[1] += 1
        print("FAIL", label, file=out)


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def harness_selftest() -> bool:
    """The bookkeeping on a scratch tally: two passes, two fails, the printed lines, the exit codes."""
    t = [0, 0]
    buf = io.StringIO()
    for c, lab in ((True, "a"), (False, "b"), (True, "c"), (False, "d")):
        record(c, lab, t, buf)
    return ([t, buf.getvalue(), [exit_code(0), exit_code(1), exit_code(3)]]
            == [[2, 2], "PASS a\nFAIL b\nPASS c\nFAIL d\n", [0, 1, 1]])


def check(cond: bool, label: str) -> None:
    t = [PASSES[0], FAILS[0]]
    record(cond, label, t, sys.stdout)
    PASSES[0], FAILS[0] = t


def finish(expected: int) -> None:
    """Last two checks: the harness self-test and the pinned number of checks; then the summary and exit status."""
    check(harness_selftest(), "harness self-test (counting, PASS/FAIL lines, exit codes)")
    check(PASSES[0] + FAILS[0] == expected, f"{expected} checks were run")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


def control(cond_of_wrong_claim: bool, label: str) -> None:
    check(not cond_of_wrong_claim, "negative control rejected: " + label)


def q(x: Fraction) -> arb:
    return arb(x.numerator) / arb(x.denominator)


def tight(b: arb) -> bool:
    """A finite ball of radius < 1e-30 (an infinite or NaN ball contains everything and certifies nothing)."""
    return bool(b.is_finite() and b.rad() < arb(10) ** -30)


def contains_exact(b: arb, x: Fraction) -> bool:
    """The tight ball b contains the exact rational x."""
    return tight(b) and bool(b.contains(q(x)))


def contains_ball(b: arb, c: arb) -> bool:
    return tight(b) and bool(b.contains(c))


def rad_below(b: arb, k: int) -> bool:
    """b is finite with radius < 10^-k."""
    return bool(b.is_finite()) and bool(b.rad() < arb(10) ** -k)


def near(x: arb, y: arb, k: int) -> bool:
    """|x - y| < 10^-k, certified."""
    return bool(abs(x - y) < arb(10) ** -k)


def in_window(x: arb, lo: str, hi: str) -> bool:
    """lo < x < hi, certified (decimal strings, read exactly at the working precision)."""
    return bool(x > arb(lo)) and bool(x < arb(hi))


def exceeds(x: arb, bound: int) -> bool:
    return pos(x - bound)


def phase(theta: arb) -> acb:
    """e^{i theta}."""
    return acb(0, theta).exp()


def not_one(z: acb) -> bool:
    """|z - 1| > 0, certified."""
    return bool(abs(z - 1) > 0)


def acb_contains(b: acb, re: Fraction, im: Fraction) -> bool:
    return tight(b.real) and tight(b.imag) and bool(b.real.contains(q(re))) and bool(b.imag.contains(q(im)))


def pos(b: arb) -> bool:
    return bool(b > 0)


def neg(b: arb) -> bool:
    return bool(b < 0)


Path = Callable[[acb], acb]
PI: arb = arb.pi()
SQ2: arb = arb(2).sqrt()


def helper_controls() -> None:
    """The certification predicates on known balls: each must reject a ball it should not accept."""
    check(tight(arb(1)), "helpers: an exact ball is tight")
    control(tight(arb(1, arb(10) ** -20)), "a ball of radius 1e-20 is tight (< 1e-30)")
    control(tight(arb(1) / arb(0)), "1/0 (not finite) is tight")
    control(acb_contains(acb(1, arb(0, 1)), Fraction(1), Fraction(0)), "a ball with imaginary radius 1 certifies the value 1")
    control(neg(arb(1) / 2), "1/2 is negative")
    control(pos(-arb(1) / 2), "-1/2 is positive")
    control(rad_below(arb(0, arb(10) ** -40), 50), "a ball of radius 1e-40 has radius below 1e-50")
    control(tiles([(Fraction(0), Fraction(1)), (Fraction(1), Fraction(2))], Fraction(0), Fraction(3)), "cells ending at 2 tile [0, 3]")
    control(tiles([(Fraction(0), Fraction(1)), (Fraction(1), Fraction(2)), (Fraction(5, 2), Fraction(3))], Fraction(0), Fraction(3)),
            "cells with a gap (2, 5/2) tile [0, 3]")
    control(tiles([(Fraction(0), Fraction(1)), (Fraction(1), Fraction(1)), (Fraction(1), Fraction(3))], Fraction(0), Fraction(3)),
            "cells with a degenerate cell tile [0, 3]")
    check(tiles([(Fraction(0), Fraction(1)), (Fraction(1), Fraction(3))], Fraction(0), Fraction(3)), "helpers: two contiguous cells tile [0, 3]")


def a1_a2_tsirelson() -> None:
    t = 2 * SQ2
    check(exceeds(t, 2), "A1: 2 sqrt 2 > 2 (strict violation of the local bound)")
    control(exceeds(SQ2, 2), "sqrt 2 > 2 (the strictness test must reject it)")
    lo, hi = "2.8284271247461900976", "2.8284271247461900977"
    check(in_window(t, lo, hi), "A1: 2 sqrt 2 in [2.82842712474619009760, ...77]")
    control(in_window(t + arb(10) ** -19, lo, hi), "2 sqrt 2 + 1e-19 lies in the same window")
    control(in_window(t - arb(10) ** -19, lo, hi), "2 sqrt 2 - 1e-19 lies in the same window")
    control(bool(t < arb(2)) or bool(t == arb(2)), "2 sqrt 2 <= 2")
    S = -(3 * PI / 4).cos() + (PI / 4).cos() - (3 * PI / 4).cos() - (3 * PI / 4).cos()
    check(contains_ball(S - t, arb(0)), "A2: S = -cos(3pi/4) + cos(pi/4) - cos(3pi/4) - cos(3pi/4) encloses 2 sqrt 2 (radius < 1e-50) [1/2]")
    check(rad_below(S - t, 50), "A2: S = -cos(3pi/4) + cos(pi/4) - cos(3pi/4) - cos(3pi/4) encloses 2 sqrt 2 (radius < 1e-50) [2/2] [1/2]")
    check(tight(S - t), "A2: S = -cos(3pi/4) + cos(pi/4) - cos(3pi/4) - cos(3pi/4) encloses 2 sqrt 2 (radius < 1e-50) [2/2] [2/2]")
    control(contains_ball(S - 2, arb(0)), "the quantum S at the stated configuration equals 2")
    control(bool(abs(t - arb("2.82")) < arb("0.005")), "a printed 2.82 would be a correct 2-place rounding of 2 sqrt 2")


def tiles(cells: list[tuple[Fraction, Fraction]], lo: Fraction, hi: Fraction) -> bool:
    """The cells [a_k, b_k] are non-degenerate, consecutive, and run from lo to hi."""
    return (cells[0][0] == lo and cells[-1][1] == hi and all(a < b for a, b in cells)
            and all(cells[k][1] == cells[k + 1][0] for k in range(len(cells) - 1)))


def cell_ball(a: Fraction, b: Fraction) -> arb:
    """The ball [(a + b)/2 +- (b - a)/2], which contains the whole cell [a, b]."""
    return arb(q((a + b) / 2), q((b - a) / 2))


def cell_ok(a: Fraction, b: Fraction) -> bool:
    c = cell_ball(a, b)
    return bool(c.contains(q(a))) and bool(c.contains(q(b)))


def fprime(c: arb) -> arb:
    """f'(c) for f(c) = sqrt(2 - 2c) + sqrt(2 + 2c)."""
    return 1 / (2 + 2 * c).sqrt() - 1 / (2 - 2 * c).sqrt()


def line_gap(th: arb) -> arb:
    """cos theta - (1 - 2 theta/pi): the cosine minus the local (straight-line) correlation."""
    return th.cos() - (1 - 2 * th / PI)


def theta_of(s: arb) -> arb:
    """theta = s (pi/2 - 1/1000)."""
    return s * (PI / 2 - arb(1) / 1000)


def a3_sharpness() -> None:
    """f(c) = sqrt(2-2c) + sqrt(2+2c) is even and strictly decreasing on [0, 1] (f'(c) = 1/sqrt(2+2c) - 1/sqrt(2-2c) < 0
    for 0 < c < 1), so sup over 1/1000 <= |c| <= 1 is f(1/1000); certify f(1/1000) < 2 sqrt 2, and the derivative sign on
    a grid of cells of (0, 1)."""
    t = 2 * SQ2
    c0 = q(Fraction(1, 1000))
    f0 = (2 - 2 * c0).sqrt() + (2 + 2 * c0).sqrt()
    check(near(f0, t, 6), "A3: f(0.001) = 2 sqrt 2 - O(1e-7) (value pinned: within 1e-6 of 2 sqrt 2)")
    check(bool(f0 < t), "A3: |b - b'| + |b + b'| <= f(0.001) < 2 sqrt 2 whenever 0.001 <= |b.b'| <= 1: the bound is sharp only at b perp b'")
    ok: list[bool] = []
    n = 1000
    cells = [(Fraction(k + 1, n), Fraction(k + 2, n)) for k in range(n - 2)]
    check(tiles(cells, Fraction(1, 1000), Fraction(999, 1000)), "A3: the 998 cells tile [0.001, 0.999]")
    check(all(cell_ok(a, b) for a, b in cells[:5] + cells[-5:]), "A3: each cell ball contains its cell (end cells)")
    for a, b in cells:
        c = cell_ball(a, b)
        ok.append(neg(fprime(c)))
    check(contains_ball(fprime(arb(1) / 2) - (1 / arb(3).sqrt() - 1), arb(0)), "A3: f'(1/2) = 1/sqrt 3 - 1 (formula pinned)")
    check(ok == [True] * 998, "A3: f'(c) < 0 certified on [0.001, 0.999] (998 cells): f decreases away from c = 0")
    check(contains_ball(2 * arb(2).sqrt() - t, arb(0)), "A3: at c = 0 the value is 2 sqrt 2")
    control(bool(f0 > t), "f(0.001) exceeds 2 sqrt 2")
    control(near((2 - 2 * q(Fraction(1, 10))).sqrt() + (2 + 2 * q(Fraction(1, 10))).sqrt(), t, 6), "f(0.1) is within 1e-6 of 2 sqrt 2")


def a4_cosine_vs_line() -> None:
    lo, hi, n = Fraction(1, 1000), Fraction(1), 3000
    ok: list[bool] = []
    cells = [(lo + k * (hi - lo) / n, lo + (k + 1) * (hi - lo) / n) for k in range(n)]     # theta = s (pi/2 - 1/1000), s in [a, b]
    check(tiles(cells, Fraction(1, 1000), Fraction(1)), "A4: the 3000 cells tile s in [0.001, 1]")
    check(all(cell_ok(a, b) for a, b in cells[:5] + cells[-5:]), "A4: each cell ball contains its cell (end cells)")
    check(contains_ball(theta_of(arb(1)) - (PI / 2 - arb(1) / 1000), arb(0)), "A4: s = 1 is theta = pi/2 - 1/1000")
    check(contains_ball(line_gap(PI / 4) - (SQ2 / 2 - arb(1) / 2), arb(0)), "A4: the gap at theta = pi/4 is sqrt 2/2 - 1/2 (formula pinned)")
    for a, b in cells:
        ok.append(pos(line_gap(theta_of(cell_ball(a, b)))))
    check(ok == [True] * 3000, "A4: cos theta > 1 - 2 theta/pi on [0.0016, pi/2 - 0.001] (3000 cells): the cosine lies strictly outside the local line")
    E = [-(1 - 2 * th / PI) for th in (3 * PI / 4, PI / 4, 3 * PI / 4, 3 * PI / 4)]
    S = E[0] - E[1] + E[2] + E[3]
    check(contains_ball(S - 2, arb(0)), "A4: the local line gives S = 2 at the Tsirelson settings")


def a5_phases() -> None:
    check(acb_contains(phase(PI), Fraction(-1), Fraction(0)), "A5: theta = alpha pi/2 = pi at alpha = 2, e^{i pi} encloses -1 (half turn)")
    check({m: acb_contains(phase(2 * PI * m), Fraction(1), Fraction(0)) for m in range(1, 5)} == {1: True, 2: True, 3: True, 4: True},
          "A5: e^{2 pi i m} encloses 1, m = 1..4")
    check({k: not_one(phase(phi)) for k, phi in enumerate((PI, arb(1), arb(3)))} == {0: True, 1: True, 2: True},
          "A5: e^{i Phi} != 1 certified at Phi = pi, 1, 3")
    control(not_one(phase(2 * PI)), "e^{2 pi i} != 1")


def a6_fringe() -> None:
    ok: list[bool] = []
    for phi in (arb(1), arb(2), arb(3), 2 * PI / 3, arb("0.5")):
        z = 1 + phase(phi)
        lhs = z.real ** 2 + z.imag ** 2
        rhs = 4 * (phi / 2).cos() ** 2
        ok += [contains_ball(lhs - rhs, arb(0)), pos(rhs)]
    check(ok == [True] * 10, "A6: |1 + e^{i Phi}|^2 = 4 cos^2(Phi/2) > 0 at Phi = 1, 2, 3, 2pi/3, 1/2 (enclosures)")
    zs = [4 * (phi / 2).cos() ** 2 for phi in (PI, 3 * PI, -PI)]
    check([contains_ball(zv, arb(0)) for zv in zs] + [rad_below(zv, 50) for zv in zs] == [True] * 6,
          "A6: 4 cos^2(Phi/2) encloses 0 at Phi = pi, 3 pi and -pi: the closure of J + e^{i Phi} J vanishes at all three")
    check(contains_ball(16 * (PI / 2).cos() ** 4, arb(0)), "A6: det factor 16 cos^4(Phi/2) encloses 0 at Phi = pi")


def a7_hyperbolic() -> None:
    v = q(Fraction(3, 5))
    eta = v.atanh()
    check(contains_ball(eta - arb(2).log(), arb(0)), "A7: artanh(3/5) = log 2")
    check(contains_exact(eta.cosh(), Fraction(5, 4)), "A7: gamma = cosh eta = 1/sqrt(1 - v^2) = 5/4 [1/2]")
    check(contains_exact(1 / (1 - v * v).sqrt(), Fraction(5, 4)), "A7: gamma = cosh eta = 1/sqrt(1 - v^2) = 5/4 [2/2]")
    check(contains_exact(1 / eta.cosh(), Fraction(4, 5)), "A7: C = sech eta = sqrt(1 - v^2) = 4/5 [1/2]")
    check(contains_exact((1 - v * v).sqrt(), Fraction(4, 5)), "A7: C = sech eta = sqrt(1 - v^2) = 4/5 [2/2]")
    check(contains_exact(eta.tanh(), Fraction(3, 5)), "A7: |v| = tanh d = 3/5")
    check(contains_exact(eta.exp() / (2 * eta.cosh()), Fraction(4, 5)), "A7: p+- = e^{+-eta}/(2 cosh eta) = 4/5, 1/5 = (1 +- v)/2 [1/2]")
    check(contains_exact((-eta).exp() / (2 * eta.cosh()), Fraction(1, 5)), "A7: p+- = e^{+-eta}/(2 cosh eta) = 4/5, 1/5 = (1 +- v)/2 [2/2]")
    check(contains_exact(1 / (2 * eta.cosh() ** 2), Fraction(8, 25)), "A7: 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 eta = 8/25 [1/2]")
    check(contains_exact(1 - (1 + v * v) / 2, Fraction(8, 25)), "A7: 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 eta = 8/25 [2/2]")
    check(contains_exact(2 * ((1 + v) / 2 * (1 - v) / 2).sqrt(), Fraction(4, 5)), "A7: C = 2 sqrt(p+ p-) = 4/5")
    e2 = q(Fraction(5, 13)).atanh()
    check(contains_exact((eta + e2).tanh(), Fraction(4, 5)), "A7: collinear boosts add rapidities: tanh(artanh 3/5 + artanh 5/13) = 4/5, the relativistic sum of 3/5 and 5/13")
    control(contains_exact((eta + e2).tanh(), Fraction(3, 5) + Fraction(5, 13)), "velocities add linearly")


def tail_bound(sr: arb, L: arb) -> arb:
    """int_L^oo e^{-sr u / 2} du = (2/sr) e^{-sr L / 2}."""
    return 2 / sr * (-sr * L / 2).exp()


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
    tail = tail_bound(sr, L)                                            # bound for [L, oo)
    rad = head + tail
    return core + acb(arb(0, rad), arb(0, rad))


def a8_fractional() -> None:
    ok: list[bool] = []
    for alpha in (arb(1) / 2, arb(3) / 2, arb(5) / 2):
        for s in (acb(1), acb(2), acb(arb(3) / 2, 1)):
            val = frac_integral(alpha, s) / alpha.gamma()
            target = (-alpha * s.log()).exp()
            d = val - target
            ok += [bool(d.real.contains(arb(0))), bool(d.imag.contains(arb(0))), rad_below(d.real, 8)]
    check(ok == [True] * 27, "A8: int_0^oo u^{a-1} e^{-s u} du / Gamma(a) encloses s^{-a} (a = 1/2, 3/2, 5/2; s = 1, 2, 3/2 + i): I^a e^{s tau} = s^{-a} e^{s tau}")
    a52, L = arb(5) / 2, arb(200)

    def g(z: acb, analytic: bool) -> acb:
        return (z.log() * (a52 - 1)).exp() * (-z).exp()

    piece = acb.integral(g, acb(L), acb(L + 50)).real
    check(bool(piece < tail_bound(arb(1), L)), "A8: the tail bound exceeds int_200^250 u^{3/2} e^{-u} du (a = 5/2, s = 1)")
    check(contains_ball(tail_bound(arb(2), arb(4)) - (-arb(4)).exp(), arb(0)), "A8: tail bound (2/s) e^{-s L/2} = e^{-4} at s = 2, L = 4")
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


def square(x0: int | Fraction, y0: int | Fraction) -> list[tuple[Path, Path, Path, Path]]:
    """The unit square with lower-left corner (x0, y0), counter-clockwise, as four segments t in [0, 1]."""
    one = acb(1)
    zero = acb(0)
    a, b = q(Fraction(x0)), q(Fraction(y0))
    return [
        (lambda t: a + t, lambda t: b + 0 * t, lambda t: one + 0 * t, lambda t: zero * t),
        (lambda t: a + 1 + 0 * t, lambda t: b + t, lambda t: zero * t, lambda t: one + 0 * t),
        (lambda t: a + 1 - t, lambda t: b + 1 + 0 * t, lambda t: -one + 0 * t, lambda t: zero * t),
        (lambda t: a + 0 * t, lambda t: b + 1 - t, lambda t: zero * t, lambda t: -one + 0 * t),
    ]


def loop_winding(segs: list[tuple[Path, Path, Path, Path]]) -> acb:
    tot = acb(0)
    for sx, sy, sdx, sdy in segs:
        tot += winding(sx, sy, sdx, sdy, arb(0), arb(1))
    return tot


def a9_winding() -> None:
    w_ell = winding(lambda t: 3 * t.cos(), lambda t: t.sin(), lambda t: -3 * t.sin(), lambda t: t.cos(), arb(0), 2 * PI)
    check(is_integer_ball(w_ell, 1), "A9: the ellipse (3 cos t, sin t) has winding number 1: oint A = Phi")
    w_2 = winding(lambda t: t.cos(), lambda t: t.sin(), lambda t: -t.sin(), lambda t: t.cos(), arb(0), 4 * PI)
    check(is_integer_ball(w_2, 2), "A9: the doubled unit circle has winding number 2: oint A = 2 Phi")
    tot = loop_winding(square(1, 1))
    check(is_integer_ball(loop_winding(square(Fraction(-1, 2), Fraction(-1, 2))), 1),
          "A9: the same square moved to [-1/2, 1/2]^2 (around the axis) has winding number 1 (the loop code is not vacuous)")
    check(is_integer_ball(acb(arb(1, arb(1) / 5)), 1), "A9: the integer test accepts a ball of radius 1/5 around 1")
    control(is_integer_ball(acb(arb(1, arb(3) / 10)), 1), "a ball of radius 3/10 identifies the integer 1")
    check(is_integer_ball(tot, 0), "A9: the square [1,2]^2 (not around the axis) has winding number 0: oint A = 0")
    control(is_integer_ball(tot, 1), "the square [1,2]^2 winds once")


def a10_signs() -> None:
    # real Killing form 8 Re tr(A B): e_j = -i sigma_j gives tr(e_j e_j) = -2; sigma_j gives +2
    check(contains_exact(arb(8) * arb(-2), Fraction(-16)), "A10: kappa_R values -16 and +16 [1/2]")
    check(contains_exact(arb(8) * arb(2), Fraction(16)), "A10: kappa_R values -16 and +16 [2/2]")
    check(neg(arb(8) * arb(-2)), "A10: kappa_R(e_j, e_j) = -16 < 0 (rotations), kappa_R(sigma_j, sigma_j) = +16 > 0 (boosts) [1/2]")
    check(pos(arb(8) * arb(2)), "A10: kappa_R(e_j, e_j) = -16 < 0 (rotations), kappa_R(sigma_j, sigma_j) = +16 > 0 (boosts) [2/2]")
    t, x = arb(3), arb(2)
    check(contains_exact(t * t - x * x, Fraction(5)), "A10: det = 5 on (3,2,0,0), -4 on (0,2,0,0) [1/2]")
    check(contains_exact(arb(0) - x * x, Fraction(-4)), "A10: det = 5 on (3,2,0,0), -4 on (0,2,0,0) [2/2]")
    check(pos(t * t - x * x), "A10: det = t^2 - |x|^2 is > 0 on (3,2,0,0) and < 0 on (0,2,0,0): signature (1,3) [1/2]")
    check(neg(arb(0) - x * x), "A10: det = t^2 - |x|^2 is > 0 on (3,2,0,0) and < 0 on (0,2,0,0): signature (1,3) [2/2]")
    y0, y1 = arb(2), arb(3)
    check(contains_exact(-(y0 ** 2), Fraction(-4)), "A10: det A = -4 on 2 i1, 9 on 3 e_j [1/2]")
    check(contains_exact(y1 ** 2, Fraction(9)), "A10: det A = -4 on 2 i1, 9 on 3 e_j [2/2]")
    check(neg(-(y0 ** 2)), "A10: det A = -(y0)^2 + |y|^2: - on i1, + on e_j (signature (-,+,+,+)) [1/2]")
    check(pos(y1 ** 2), "A10: det A = -(y0)^2 + |y|^2: - on i1, + on e_j (signature (-,+,+,+)) [2/2]")


def main() -> None:
    helper_controls()
    a1_a2_tsirelson()
    a3_sharpness()
    a4_cosine_vs_line()
    a5_phases()
    a6_fringe()
    a7_hyperbolic()
    a8_fractional()
    a9_winding()
    a10_signs()
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
