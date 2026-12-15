"""Pint dimensional analysis of every formula with a physical reading in the two editions of "Field Theoretic
Self-Attention" (Matrix edition 5, Category edition 3).

The papers write their formulas in natural units (c = 1, hbar_eff and tau_E as scales). Here each one is given SI
units and checked for dimensional homogeneity, with exact rational magnitudes (pint registry, non_int_type=Fraction;
SI constants c, h, e, k_B are exact) and transcendental values evaluated in Arb only after pint certifies that the
argument is dimensionless.
  U1  Carrier: Z_a = A_a e^{-H_a/tau_E} + B_a e^{i S_a/hbar_eff}, A_a + B_a = 1: H_a and tau_E are energies (tau_E the
      thermal width k_B T), S_a and hbar_eff actions; the exponents and Z_a are dimensionless; at alpha = 2 the sign
      e^{i pi} = -1 is dimensionless; the Boltzmann factor at H = 1/10 eV, T = 300 K is enclosed in Arb.
  U2  Born: with J in an amplitude unit [a], c(J) = J J^+ is [a]^2, rho_hat = c/tr c, p_m = tr(E_m c)/tr c, v and
      C = 2|det J|/tr J J^+ are dimensionless; effects E_m and observers u (det u = 1) are dimensionless.
  U3  Lorentz: X = (c t) 1 + x.sigma in metres: det X = c^2 t^2 - |x|^2 [m^2], <X, Y> [m^2], v = x/(c t),
      gamma = cosh d = <X/sqrt det X, u> and eta = artanh(v) dimensionless; boosts e^{eta sigma_z/2} dimensionless;
      collinear rapidities add (3/5 c (+) 5/13 c = 4/5 c, exact); the Doppler factors e^{+-eta}; C = sqrt(det X)/<X,u>.
  U4  Gauge and flux: the paper's Phi is a phase; physically Phi = q Phi_B / hbar (dimensionless). The flux quantum
      Phi_B = h/e gives Phi = 2 pi exactly, so e^{i Phi} = 1 <=> Phi in 2 pi Z is the flux quantization; the one-form
      A = Phi/(2 pi) (x dy - y dx)/(x^2 + y^2) has components in 1/m and A.dx is dimensionless; D_A = d - i A is
      homogeneous; the two-path cross term e^{-i Delta} with Delta = oint A is dimensionless; F = dA is in 1/m^2.
  U5  CAL: T = alpha J(x) - (1 - alpha) int k(tau; x, x') (...) J(x') d^4x'. Homogeneity forces [k] = 1/[d^4 x'].
      FINDING: the Born-rule limit printed as k = delta(tau - tau_0) has [k] = 1/[time]; then
      int delta(tau - tau_0) J(x') d^4x' carries [J] x m^4/s, not [J], and is an integral over the 3-surface
      tau = tau_0, not J(x') at one point: T^{alpha=2, delta} = 2 J(x) + J(x') needs a four-dimensional delta
      delta^4(x' - x'_0) [1/m^4] (and trivial Pi, P, Phi).
      FINDING: with the same alpha as the order of the accumulation integral, I^alpha J carries [J] x s^alpha, so
      alpha J + (1 - alpha) I^alpha J is not homogeneous unless proper time is measured in units of a fixed scale
      tau_0 (tau/tau_0) -- the papers do not state one. I^alpha e^{s tau} = s^{-alpha} e^{s tau} is homogeneous
      (s in 1/s, s^{-alpha} in s^alpha), and so is the semigroup law I^alpha I^beta = I^{alpha+beta}.
Negative controls (each must raise pint.DimensionalityError): H/T with T in kelvin in an exponent; S/hbar with S in
joules; c t + x with t in seconds; Phi_B alone in e^{i Phi}; adding J to the delta(tau)-memory term; adding J to
I^{1/2} J; tr(E c) + tr c with E in metres.
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import io
import sys
from collections.abc import Callable
from typing import TextIO
from fractions import Fraction

import pint
from flint import acb, arb, ctx
from pint.facets.plain import PlainQuantity as Qty

UREG = pint.UnitRegistry(non_int_type=Fraction)  # pyright: ignore[reportArgumentType]  # stub says type[float]; Fraction is supported at runtime
UREG.define("ampl = [amplitude]")           # the carrier's amplitude unit, left abstract
ctx.prec = 200
EXPECTED_CHECKS: int = 58   # checks before finish()'s count check, its self-test included
PI_TOL: Fraction = Fraction(1, 10 ** 12)   # float precision of Phi/2 against pi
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


def raises_dim(thunk: Callable[[], object]) -> bool:
    """thunk() raises pint.DimensionalityError."""
    try:
        thunk()
    except pint.DimensionalityError:
        return True
    return False


def rejects(thunk: Callable[[], object], label: str) -> None:
    """Negative control: the dimensionally wrong expression must raise pint.DimensionalityError."""
    check(raises_dim(thunk), "negative control rejected: " + label)


def tight_contains(b: arb, x: arb) -> bool:
    """b is a finite ball of radius < 1e-30 that contains x (an infinite ball contains everything)."""
    return bool(b.is_finite() and b.rad() < arb(10) ** -30 and b.contains(x))


def in_window(x: arb, lo: str, hi: str) -> bool:
    return bool(x > arb(lo)) and bool(x < arb(hi))


def phase(theta: arb) -> acb:
    """e^{i theta}."""
    return acb(0, theta).exp()


def near_pi(x: Fraction, tol: Fraction) -> bool:
    """|x - pi| < tol, certified with Arb."""
    return bool(abs(ab(x) - arb.pi()) < ab(tol))


def q(x: Fraction | int, unit: str) -> Qty:
    return UREG.Quantity(Fraction(x), unit)


def const(name: str) -> Qty:
    return UREG.Quantity(Fraction(1), name)


def frac(x: Qty) -> Fraction:
    """Exact magnitude of a quantity that must be dimensionless (raises DimensionalityError otherwise)."""
    m: Fraction = x.to("dimensionless").magnitude
    return Fraction(m)


def has_dim(x: Qty, dim: str) -> bool:
    return bool(x.dimensionality == UREG.get_dimensionality(dim))


def ab(x: Fraction) -> arb:
    return arb(x.numerator) / arb(x.denominator)


def harness_controls() -> None:
    control(tight_contains(arb(1, arb(10) ** -20), arb(1)), "a ball of radius 1e-20 is tight (< 1e-30)")
    check(not raises_dim(lambda: q(1, "m") + q(2, "m")), "negative control rejected: a homogeneous sum counted as a dimension error")
    check(raises_dim(lambda: frac(q(1, "m"))), "a length is not dimensionless (raises_dim detects it)")


def u1_carrier() -> None:
    kB = const("boltzmann_constant")
    hbar = const("hbar")
    H = q(Fraction(1, 10), "eV")
    T = q(300, "K")
    tauE: Qty = (kB * T).to("eV")
    r = frac(H / tauE)
    check(has_dim(tauE, "[energy]"), "U1: tau_E = k_B T is an energy and H_a/tau_E is dimensionless [1/2]")
    check(r > 0, "U1: tau_E = k_B T is an energy and H_a/tau_E is dimensionless [2/2]")
    boltz = (-ab(r)).exp()
    check(r == Fraction("1.602176634e-20") / (Fraction("1.380649e-23") * 300), "U1: H/tau_E = 0.1 eV/(k_B 300 K) exactly (SI-exact constants)")
    check(in_window(boltz, "0.02089", "0.02090"), "U1: e^{-H/tau_E} at H = 0.1 eV, T = 300 K lies in (0.02089, 0.02090) (Arb)")
    control(in_window(boltz - arb("0.00001"), "0.02089", "0.02090"), "e^{-H/tau_E} - 1e-5 lies in the same window")
    control(in_window(boltz + arb("0.00001"), "0.02089", "0.02090"), "e^{-H/tau_E} + 1e-5 lies in the same window")
    S: Qty = q(Fraction(3, 2), "J*s") * Fraction(1, 10 ** 34)
    ph = frac(S / hbar)
    check(ph > 0, "U1: S_a/hbar_eff is dimensionless (S an action, hbar_eff = hbar)")
    A, B = q(Fraction(2, 5), "dimensionless"), q(Fraction(3, 5), "dimensionless")
    Z = ab(frac(A)) * boltz + ab(frac(B))                                                   # magnitudes only; Z_a is a pure number
    check(frac(A + B) == 1, "U1: A_a + B_a = 1 and Z_a are dimensionless [1/2]")
    check(isinstance(Z, arb), "U1: A_a + B_a = 1 and Z_a are dimensionless [2/2]")
    check(tight_contains(phase(arb.pi()).real, arb(-1)), "U1: e^{i theta} at theta = alpha pi/2 = pi is the dimensionless -1")
    rejects(lambda: frac(H / T), "H/T with T in kelvin as an exponent")
    rejects(lambda: frac(q(1, "J") / hbar), "S/hbar with S in joules")


def u2_born() -> None:
    a = q(1, "ampl")
    J: list[list[Qty]] = [[a * 2, a * 1], [a * 0, a * 3]]                                    # real entries suffice for dimensions
    c00: Qty = J[0][0] * J[0][0] + J[0][1] * J[0][1]
    c11: Qty = J[1][0] * J[1][0] + J[1][1] * J[1][1]
    trc: Qty = c00 + c11
    detJ: Qty = J[0][0] * J[1][1] - J[0][1] * J[1][0]
    check(has_dim(trc, "[amplitude]**2"), "U2: tr c(J) and det J carry [amplitude]^2 [1/2]")
    check(has_dim(detJ, "[amplitude]**2"), "U2: tr c(J) and det J carry [amplitude]^2 [2/2]")
    check(frac(c00 / trc) == Fraction(5, 14), "U2: rho_hat = c/tr c is dimensionless")
    E = q(Fraction(1, 3), "dimensionless")
    p = frac(E * c00 / trc)
    check(p == Fraction(5, 42), "U2: p_m = tr(E_m c)/tr c is dimensionless for dimensionless effects")
    C = frac(2 * detJ / trc)
    check(C == Fraction(6, 7), "U2: C = 2|det J|/tr J J^+ is dimensionless (= 6/7 here)")
    v2 = 1 - C * C
    check(v2 == Fraction(13, 49), "U2: v^2 = 1 - C^2 is dimensionless")
    rejects(lambda: E * q(1, "m") * c00 + trc, "tr(E c) + tr c with E in metres")


def u3_lorentz() -> None:
    c = const("speed_of_light")
    t, x = q(5, "s"), [q(3, "m") * 299792458, q(0, "m"), q(0, "m")]
    ct: Qty = (c * t).to("m")
    det: Qty = ct * ct - sum((xi * xi for xi in x), q(0, "m**2"))
    check(has_dim(det, "[length]**2"), "U3: det X = c^2 t^2 - |x|^2 has dimension length^2")
    v = frac(x[0] / ct)
    check(v == Fraction(3, 5), "U3: v = x/(c t) is dimensionless (= 3/5)")
    sq = ab(frac(det / q(1, "m**2"))).sqrt()
    g = ab(frac(ct / q(1, "m"))) / sq
    check(tight_contains(g, ab(Fraction(5, 4))), "U3: gamma = <X/sqrt det X, 1> = c t / sqrt(det X) = 5/4 (dimensionless, Arb)")
    eta = ab(v).atanh()
    check(tight_contains(eta.cosh(), ab(Fraction(5, 4))), "U3: eta = artanh(v/c) dimensionless, cosh eta = gamma, C = sech eta = 4/5 [1/2]")
    check(tight_contains(1 / eta.cosh(), ab(Fraction(4, 5))), "U3: eta = artanh(v/c) dimensionless, cosh eta = gamma, C = sech eta = 4/5 [2/2]")
    check(tight_contains(eta.exp(), arb(2)), "U3: the Doppler factors e^{+-eta} = 2, 1/2 are pure numbers [1/2]")
    check(tight_contains((-eta).exp(), ab(Fraction(1, 2))), "U3: the Doppler factors e^{+-eta} = 2, 1/2 are pure numbers [2/2]")
    v1, v2 = q(Fraction(3, 5), "speed_of_light"), q(Fraction(5, 13), "speed_of_light")
    vsum: Qty = (v1 + v2) / (1 + v1 * v2 / (c * c))
    check(frac(vsum / c) == Fraction(4, 5), "U3: relativistic sum 3/5 c (+) 5/13 c = 4/5 c; rapidities add (dimensionless)")
    u = q(1, "dimensionless")
    Cq: Qty = (det ** Fraction(1, 2)) / (ct * u)
    check(has_dim(Cq, "[]"), "U3: C = sqrt(det X)/<X, u> is dimensionless for a dimensionless observer u (det u = 1)")
    rejects(lambda: t + x[0], "c t + x written as t + x with t in seconds")
    rejects(lambda: frac(t * t - x[0] * x[0]), "t^2 - |x|^2 with t in s and x in m")


def u4_flux() -> None:
    h = const("planck_constant")
    hbar = const("hbar")
    e = const("elementary_charge")
    PhiB: Qty = (h / e).to("Wb")
    Phi = frac(e * PhiB / hbar)
    pi_ = Fraction(Phi) / 2
    check(has_dim(PhiB, "[magnetic_flux]"), "U4: Phi = q Phi_B/hbar is dimensionless and equals 2 pi for the flux quantum h/e (to float precision; exact SI constants) [1/2]")
    check(near_pi(pi_, PI_TOL), "U4: Phi = q Phi_B/hbar is dimensionless and equals 2 pi for the flux quantum h/e (to float precision; exact SI constants) [2/2]")
    check(tight_contains(phase(2 * arb.pi()).real, arb(1)), "U4: e^{i Phi} = 1 at Phi = 2 pi: flux quantization")
    control(near_pi(pi_ + Fraction(1, 10 ** 9), PI_TOL), "Phi/2 + 1e-9 is within 1e-12 of pi")
    control(tight_contains(phase(arb.pi()).real, arb(1)), "e^{i pi} = 1")
    xx, yy = q(3, "m"), q(4, "m")
    Ax: Qty = -yy / (xx * xx + yy * yy) * Fraction(1, 2)                       # Phi/(2 pi) = 1/2 (dimensionless) times 1/m
    Ay: Qty = xx / (xx * xx + yy * yy) * Fraction(1, 2)
    check(has_dim(Ax, "1/[length]"), "U4: A = (Phi/2pi)(x dy - y dx)/(x^2+y^2) has components in 1/m [1/2]")
    check(has_dim(Ay, "1/[length]"), "U4: A = (Phi/2pi)(x dy - y dx)/(x^2+y^2) has components in 1/m [2/2]")
    dx = q(Fraction(1, 100), "m")
    check(has_dim(Ax * dx + Ay * dx, "[]"), "U4: A.dx is dimensionless, so oint A = m Phi and e^{-i Delta} are pure")
    ds = q(1, "m")
    check(has_dim(q(1, "ampl") / ds, "[amplitude]/[length]"), "U4: D_A J = dJ/ds - i A J is homogeneous (both terms [J]/m) [1/2]")
    check(has_dim(Ax * q(1, "ampl"), "[amplitude]/[length]"), "U4: D_A J = dJ/ds - i A J is homogeneous (both terms [J]/m) [2/2]")
    F: Qty = Ax / ds
    check(has_dim(F, "1/[length]**2"), "U4: F = dA has dimension 1/length^2")
    rejects(lambda: frac(PhiB), "e^{i Phi} with Phi_B in webers (missing q/hbar)")


def u5_cal() -> None:
    J = q(1, "ampl")
    d4x = q(1, "m**4")
    k_ok = q(1, "1/m**4")
    mem: Qty = k_ok * J * d4x
    check(has_dim(alpha_J(J) + mem, "[amplitude]"), "U5: with [k] = 1/[d^4 x'] the law alpha J - (1 - alpha) int k J d^4x' is homogeneous")
    delta_tau = q(1, "1/s")                                                  # delta(tau - tau_0)
    mem_tau: Qty = delta_tau * J * d4x
    check(not has_dim(mem_tau, "[amplitude]"), "U5 FINDING: with k = delta(tau - tau_0) as printed, the memory term carries [J] m^4/s, not [J] [1/2]")
    check(has_dim(mem_tau, "[amplitude]*[length]**4/[time]"), "U5 FINDING: with k = delta(tau - tau_0) as printed, the memory term carries [J] m^4/s, not [J] [2/2]")
    delta4 = q(1, "1/m**4")
    check(has_dim(delta4 * J * d4x, "[amplitude]"), "U5: a four-dimensional delta^4(x' - x'_0) [1/m^4] gives J(x'_0) with the units of J")
    rejects(lambda: 2 * J + mem_tau, "2 J(x) + int delta(tau - tau_0) J d^4x' (as printed)")
    s_ = q(2, "1/s")
    al = Fraction(1, 2)
    Ia: Qty = s_ ** (-al)
    check(has_dim(Ia, "[time]**0.5"), "U5: s^{-alpha} carries time^alpha, as does the Riemann-Liouville kernel (tau - t)^{alpha-1} dt/Gamma(alpha)")
    tau = q(3, "s")
    check(has_dim(s_ * tau, "[]"), "U5: s tau in e^{s tau} is dimensionless")
    IJ: Qty = J * q(1, "s") ** al
    prod: Qty = s_ ** (-Fraction(1, 2)) * s_ ** (-Fraction(1, 3))
    check(bool(prod.dimensionality == (s_ ** (-Fraction(5, 6))).dimensionality), "U5: s^{-alpha} s^{-beta} = s^{-(alpha+beta)} is homogeneous (semigroup law) [1/2]")
    check(dict(prod.dimensionality) == {"[time]": Fraction(5, 6)}, "U5: s^{-alpha} s^{-beta} = s^{-(alpha+beta)} is homogeneous (semigroup law) [2/2]")
    check(not has_dim(IJ, "[amplitude]"), "U5 FINDING: I^alpha J carries [J] s^alpha; alpha J + (1 - alpha) I^alpha J needs a time scale tau_0")
    rejects(lambda: J + IJ, "J + I^{1/2} J without a time scale")
    tau0 = q(1, "s")
    check(has_dim(J + IJ / tau0 ** al, "[amplitude]"), "U5: with tau/tau_0 (a fixed scale) the sum is homogeneous")


def alpha_J(J: Qty) -> Qty:
    return J * 2


def main() -> None:
    harness_controls()
    u1_carrier()
    u2_born()
    u3_lorentz()
    u4_flux()
    u5_cal()
    print(f"pint {pint.__version__}, python-flint Arb (prec {ctx.prec} bits)")
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
