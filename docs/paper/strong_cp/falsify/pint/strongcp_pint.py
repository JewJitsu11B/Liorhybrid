"""Pint check of every formula with physical units in "Strong CP as a Property of the Algebraic Medium".

  U1  Example 5.5: the inputs in MeV and GeV combine to M_d in GeV; M_d entry (3,3) = 4.17875 GeV
  U2  Theorem 5.1: det(Mu Md) has dimension mass^6 (GeV^6) and equals the product of the six masses
  U3  Lemma 5.3 / Example 5.5: det[Mu, Md] has dimension mass^6; both sides of eq. (4) are GeV^6 (J dimensionless);
      the value is 3.584 i GeV^6
  U4  App. B.1: alpha^-1(0) = 133 + 4 + 1/D_IR and alpha^-1(MZ) are dimensionless; the distances to CODATA and PDG are
      dimensionless numbers of standard uncertainties
  U5  App. B.2: m_H = v 28/55 - (14 sqrt2/100) GeV: homogeneous only with the second term in GeV (a bare number
      subtracted from a mass is rejected by Pint); with it, m_H = 125.150 GeV
  U6  App. C: flux tube A = Phi/(2 pi r) along the circle; the loop integral over r = R is Phi (webers)
Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
from __future__ import annotations

import cmath
import math
import sys

import numpy as np
import pint
from jaxtyping import Complex
from collections.abc import Callable

UR = pint.UnitRegistry()
Qty = pint.Quantity


def Q(m: int | float | complex | np.ndarray, u: str) -> Qty:
    q = UR.Quantity(m, u)
    assert isinstance(q, pint.Quantity)
    return q


PASSES: list[int] = [0]
FAILS: list[int] = [0]
CMat = Complex[np.ndarray, "3 3"]


def tally(ok: bool | np.bool_) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def check(ok: bool | np.bool_, label: str) -> None:
    print(tally(ok), label)


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def rejects(f: Callable[[], object]) -> bool:
    """True iff evaluating f raises a Pint DimensionalityError."""
    try:
        f()
    except pint.DimensionalityError:
        return True
    return False


def selftest() -> None:
    """Unit tests of the harness and of rejects() (silent)."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)
    g = Q(1.0, "GeV")
    assert rejects(lambda: g - 1.0) and not rejects(lambda: g - Q(1.0, "MeV")) and not rejects(lambda: g / 2)


def ckm(s12: float, s23: float, s13: float, d: float) -> CMat:
    c12, c23, c13 = (math.sqrt(1 - x * x) for x in (s12, s23, s13))
    e = cmath.exp(1j * d)
    return np.array([[c12 * c13, s12 * c13, s13 / e],
                     [-s12 * c23 - c12 * s23 * s13 * e, c12 * c23 - s12 * s23 * s13 * e, s23 * c13],
                     [s12 * s23 - c12 * c23 * s13 * e, -c12 * s23 - s12 * c23 * s13 * e, c23 * c13]], dtype=complex)


def main() -> None:
    selftest()
    mu, md, ms = Q(2.16, "MeV"), Q(4.70, "MeV"), Q(92.9, "MeV")
    mc, mb, mt = Q(1.2729, "GeV"), Q(4.186, "GeV"), Q(172.60, "GeV")
    up = [x.to("GeV") for x in (mu, mc, mt)]
    dn = [x.to("GeV") for x in (md, ms, mb)]
    V = ckm(0.22517, 0.04189, 0.003763, 1.154)
    Dd = np.diag([x.magnitude for x in dn]).astype(complex)
    Md = Q(V @ Dd @ V.conj().T, "GeV")
    Mu = Q(np.diag([x.magnitude for x in up]).astype(complex), "GeV")
    check(Md.dimensionality == UR.GeV.dimensionality and abs(Md.magnitude[2, 2].real - 4.17875) < 5e-6,
          f"U1 M_d in GeV; (M_d)_33 = {Md.magnitude[2, 2].real:.5f} GeV")
    MM: Qty = Mu @ Md
    detp = Q(np.linalg.det(MM.magnitude), str(MM.units**3))     # unit of a 3x3 determinant: (unit of entries)^3
    prod: Qty = up[0] * up[1] * up[2] * dn[0] * dn[1] * dn[2]
    check(prod.dimensionality == detp.dimensionality == (UR.GeV**6).dimensionality
          and abs(detp.to("GeV**6").magnitude - prod.to("GeV**6").magnitude) < 1e-15,
          f"U2 det(Mu Md) = prod masses = {prod.to('GeV**6'):.6e}")
    comm: Qty = Mu @ Md - Md @ Mu
    detc = Q(np.linalg.det(comm.magnitude), str(comm.units**3))
    J = (V[0, 1] * V[1, 2] * V[0, 2].conjugate() * V[1, 1].conjugate()).imag
    vd: Qty = (up[0] - up[1]) * (up[1] - up[2]) * (up[2] - up[0]) * (dn[0] - dn[1]) * (dn[1] - dn[2]) * (dn[2] - dn[0])
    rhs = 2j * J * vd
    check(detc.dimensionality == rhs.dimensionality == (UR.GeV**6).dimensionality
          and abs(detc.to("GeV**6").magnitude - rhs.to("GeV**6").magnitude) < 1e-9
          and abs(detc.to("GeV**6").magnitude.imag - 3.584) < 5e-4,
          f"U3 det[Mu, Md] = 2iJ prod(differences), both GeV^6; value {detc.to('GeV**6').magnitude.imag:.4f} i GeV^6")
    DIR = Q(27 + 1 / math.sqrt(2) + 1 / 14 - 1 / (133 * 61), "dimensionless")
    a0: Qty = Q(133, "dimensionless") + Q(4, "dimensionless") + 1 / DIR
    aZ: Qty = Q(128, "dimensionless") - Q(1 / 14, "dimensionless") - Q(1 / 14000, "dimensionless")
    z0: Qty = (a0 - Q(137.035999177, "dimensionless")) / Q(21e-9, "dimensionless")
    zZ: Qty = (aZ - Q(127.930, "dimensionless")) / Q(0.008, "dimensionless")
    check(all(x.dimensionless for x in (a0, aZ, z0, zZ))
          and abs(a0.magnitude - 137.035999177945) < 1e-11 and abs(aZ.magnitude - 127.9285) < 1e-11
          and round(z0.magnitude, 3) == 0.045 and abs(zZ.magnitude + 0.1875) < 1e-9,
          "U4 alpha^-1 readings and their distances are dimensionless; values 137.035999177945, 127.9285, 0.045, -0.1875")
    v = Q(246.22, "GeV")
    rejected = rejects(lambda: v * 28 / 55 - 14 * math.sqrt(2) / 100)
    mH: Qty = v * 28 / 55 - Q(14 * math.sqrt(2) / 100, "GeV")
    check(rejected and mH.dimensionality == UR.GeV.dimensionality and abs(mH.to("GeV").magnitude - 125.150) < 5e-4,
          f"U5 m_H: a bare 14 sqrt2/100 subtracted from v 28/55 is rejected; with GeV, m_H = {mH.to('GeV'):.3f}")
    Phi, R = Q(2.5e-15, "Wb"), Q(0.3, "fm")
    A_theta: Qty = Phi / (2 * math.pi * R)                  # tangential component of A on the circle r = R
    loop: Qty = A_theta * (2 * math.pi * R)
    check(A_theta.dimensionality == (UR.Wb / UR.m).dimensionality and abs((loop - Phi).to("Wb").magnitude) < 1e-30,
          "U6 flux tube: A has units Wb/m; the loop integral over r = R is Phi")
    print(f"pint {pint.__version__}")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
