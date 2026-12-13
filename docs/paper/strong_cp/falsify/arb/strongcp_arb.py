"""Certified enclosures (python-flint / Arb ball arithmetic) for every floating-point value printed in
"Strong CP as a Property of the Algebraic Medium". Each printed value is checked as printed: a value given to k
decimals must be the correctly rounded value of the certified enclosure; a value given with "..." must be a
truncation of it.

  A1  App. B.1: D_IR = 27.778412...   A2: alpha^-1(0) = 137.035999177945...
  A3  App. B.1: distance to CODATA 2022 137.035999177(21) is 0.045 standard uncertainties
  A4  App. B.1: alpha^-1(MZ) = 128 - 1/14 - 1/14000 = 127.9285 (exact) and (127.9285 - 127.930)/0.008 = -0.1875 (exact),
      printed as 0.19 standard uncertainties below
  A5  App. B.2: m_H = v 28/55 - 14 sqrt2/100 = 125.150 for v = 246.22
  A6  Example 5.5: each printed entry of M_d (5 decimals, real and imaginary parts)
  A7  Example 5.5: J = 3.16e-5, det[Mu, Md] = 3.584 i (real part enclosure contains 0), arg det(Mu Md) = 0
      (det(Mu Md) has a certified positive real part and an imaginary enclosure containing 0)
  A8  Example 5.5: the eigenvalues of M_d are m_d, m_s, m_b (characteristic polynomial coefficients enclose those of
      (x - m_d)(x - m_s)(x - m_b))
Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
from __future__ import annotations

import sys
from fractions import Fraction as Fr

from flint import acb, acb_mat, arb, ctx, fmpq

PASSES: list[int] = [0]
FAILS: list[int] = [0]


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def check(ok: bool, label: str) -> None:
    print(tally(ok), label)


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def q(s: str) -> arb:
    """Exact rational ball from a decimal string."""
    f = Fr(s)
    return arb(fmpq(f.numerator, f.denominator))


def inside(x: arb, lo: str, hi: str) -> bool:
    """Certified lo <= x < hi."""
    return bool(x >= q(lo)) and bool(x < q(hi))


def rounds_to(x: arb, printed: str) -> bool:
    """Certified: x lies in [printed - u/2, printed + u/2), u = one unit in the last printed decimal."""
    dec = len(printed.split(".")[1]) if "." in printed else 0
    u = Fr(1, 10**dec)
    p = Fr(printed)
    return inside(x, _s(p - u / 2), _s(p + u / 2))


def _s(f: Fr) -> str:
    return f"{f.numerator}/{f.denominator}"


def selftest() -> None:
    """Unit tests of the harness and of the two certified comparison helpers, on boundary cases (silent)."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)
    # inside: closed below, open above, certified
    assert inside(q("1"), "1", "2") and inside(q("3/2"), "1", "2")
    assert not inside(q("2"), "1", "2") and not inside(q("1/2"), "1", "2") and not inside(q("5/2"), "1", "2")
    assert not inside(q("1") + arb(0, q("1e-30")), "1", "2")      # a ball straddling the edge is not certified inside
    # rounds_to: [p - u/2, p + u/2) with u one unit in the last printed decimal
    # (exact ties are tested at dyadic points, where an Arb ball is exact; elsewhere just inside / outside the edges)
    assert rounds_to(q("0.04451"), "0.045") and rounds_to(q("0.04549"), "0.045")
    assert not rounds_to(q("0.04551"), "0.045") and not rounds_to(q("0.04449"), "0.045")
    assert rounds_to(q("2.5"), "3") and not rounds_to(q("3.5"), "3") and not rounds_to(q("2.49"), "3")
    assert rounds_to(q("-0.000604"), "-0.00060") and not rounds_to(q("-0.000594"), "-0.00060")
    assert not rounds_to(q("-0.000606"), "-0.00060")
    assert rounds_to(q("0.1875"), "0.19") and not rounds_to(q("0.1875"), "0.18")


def main() -> None:
    selftest()
    ctx.prec = 200
    # A1, A2, A3
    DIR = 27 + 1 / arb(2).sqrt() + q("1") / 14 - q("1") / (133 * 61)
    check(inside(DIR, "27.778412", "27.778413"), f"A1 D_IR = 27.778412...   enclosure {DIR.str(20)}")
    a0 = 137 + 1 / DIR
    check(inside(a0, "137.035999177945", "137.035999177946"), f"A2 alpha^-1(0) = 137.035999177945...   enclosure {a0.str(20)}")
    z0 = (a0 - q("137.035999177")) / q("21e-9")
    check(rounds_to(z0, "0.045"), f"A3 distance to CODATA 2022 rounds to 0.045 sigma   enclosure {z0.str(10)}")
    # A4 (exact rational)
    aZ = Fr(128) - Fr(1, 14) - Fr(1, 14000)
    zZ = (aZ - Fr("127.930")) / Fr("0.008")
    check(aZ == Fr("127.9285") and zZ == Fr(-3, 16) and rounds_to(arb(fmpq(3, 16)), "0.19"),
          f"A4 alpha^-1(MZ) = {aZ} = 127.9285 exactly; z = {zZ} = -0.1875, |z| rounds to 0.19")
    # A5
    mH = q("246.22") * 28 / 55 - 14 * arb(2).sqrt() / 100
    check(rounds_to(mH, "125.150"), f"A5 m_H rounds to 125.150   enclosure {mH.str(15)}")
    # A6-A8: Example 5.5 with the printed PDG 2026 inputs, complex ball matrices
    mu_, mc_, mt_ = q("0.00216"), q("1.2729"), q("172.60")
    md_, ms_, mb_ = q("0.00470"), q("0.0929"), q("4.186")
    s12, s23, s13, dl = q("0.22517"), q("0.04189"), q("0.003763"), q("1.154")
    c12, c23, c13 = [(1 - x * x).sqrt() for x in (s12, s23, s13)]
    ph = acb(0, dl).exp()
    phc = acb(0, -dl).exp()
    V = acb_mat([[c12 * c13, s12 * c13, s13 * phc],
                 [-s12 * c23 - c12 * s23 * s13 * ph, c12 * c23 - s12 * s23 * s13 * ph, s23 * c13],
                 [s12 * s23 - c12 * c23 * s13 * ph, -c12 * s23 - s12 * c23 * s13 * ph, c23 * c13]])
    Vd = acb_mat([[V[j, i].conjugate() for j in range(3)] for i in range(3)])
    Dd = acb_mat([[md_, 0, 0], [0, ms_, 0], [0, 0, mb_]])
    Mu = acb_mat([[mu_, 0, 0], [0, mc_, 0], [0, 0, mt_]])
    Md = V * Dd * Vd
    printed = [[("0.00923", "0"), ("0.01960", "-0.00060"), ("0.00555", "-0.01436")],
               [("0.01960", "0.00060"), ("0.09562", "0"), ("0.17146", "0.00007")],
               [("0.00555", "0.01436"), ("0.17146", "-0.00007"), ("4.17875", "0")]]
    bad: list[str] = []
    for i in range(3):
        for j in range(3):
            re_p, im_p = printed[i][j]
            z = Md[i, j]
            ok_re = rounds_to(z.real, re_p)
            ok_im = rounds_to(z.imag, im_p) if im_p != "0" else bool(abs(z.imag) < q("0.000005"))
            if not (ok_re and ok_im):
                bad.append(f"({i + 1},{j + 1}): printed {re_p}{'+' if not im_p.startswith('-') else ''}{im_p}i, "
                           f"certified {z.real.str(8)} {z.imag.str(8)}i")
    check(not bad, "A6 every printed entry of M_d is the correctly rounded 5-decimal value" + ("" if not bad else ": " + "; ".join(bad)))
    J = (V[0, 1] * V[1, 2] * V[0, 2].conjugate() * V[1, 1].conjugate()).imag
    check(rounds_to(J * 10**5, "3.16"), f"A7 J = 3.16e-5   enclosure {J.str(10)}")
    C = Mu * Md - Md * Mu
    dc = C.det()
    check(rounds_to(dc.imag, "3.584") and dc.real.contains(0) and bool(abs(dc.real) < q("1e-40")),
          f"A7 det[Mu, Md] = 3.584 i GeV^6 (real part encloses 0)   enclosure {dc.imag.str(10)} i")
    dp = (Mu * Md).det()
    check(bool(dp.real > 0) and dp.imag.contains(0), f"A7 det(Mu Md) has certified positive real part and imaginary part enclosing 0: arg = 0   {dp.real.str(10)}")
    # A8: characteristic polynomial of Md: x^3 - e1 x^2 + e2 x - e3
    e1 = Md[0, 0] + Md[1, 1] + Md[2, 2]
    e2 = (Md[0, 0] * Md[1, 1] - Md[0, 1] * Md[1, 0] + Md[0, 0] * Md[2, 2] - Md[0, 2] * Md[2, 0]
          + Md[1, 1] * Md[2, 2] - Md[1, 2] * Md[2, 1])
    e3 = Md.det()
    t1, t2, t3 = md_ + ms_ + mb_, md_ * ms_ + md_ * mb_ + ms_ * mb_, md_ * ms_ * mb_
    check(all(bool((x - acb(y)).real.contains(0)) and bool(x.imag.contains(0)) and bool(abs(x - acb(y)) < q("1e-50"))
              for x, y in ((e1, t1), (e2, t2), (e3, t3))),
          "A8 the characteristic polynomial of M_d is (x - m_d)(x - m_s)(x - m_b) to 1e-50: eigenvalues m_d, m_s, m_b")
    print(f"python-flint, Arb precision {ctx.prec} bits")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
