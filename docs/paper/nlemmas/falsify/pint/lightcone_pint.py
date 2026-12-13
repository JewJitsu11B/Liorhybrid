"""Pint dimensional-analysis checks for the light-cone, Bloch-ball and Lorentz material of the n-lemmas paper.

Physical reading. The coordinates zeta = (zeta0; zeta1, zeta2, zeta3) of G = zeta0 I + zeta.sigma in Herm(2)
(Propositions 3.9, 3.13) are given physical dimensions in two ways:
  * four-momentum in energy units, zeta = (E, p c) [energy], so det G = E^2 - |p c|^2 = (m c^2)^2;
  * a space-time event with c explicit, zeta = (c t, x) [length], so det G = c^2 t^2 - |x|^2.
All magnitudes are exact rationals (a pint registry with non_int_type=Fraction, so unit conversions are exact),
complex entries are pairs of quantities, and the transcendental values (artanh, exp, log) are evaluated as certified Arb
balls (python-flint, 200 bits) only after pint has certified that their argument is dimensionless. Boosts use beta = 15/17
(gamma = 17/8, e^{alpha/2} = 2, e^alpha = 4) and beta = 3/5 (e^alpha = 2), so every boosted coordinate is rational.

Checked (paper location -> check group):
  * Prop. 3.9 / 3.13 setup: every entry of G has the unit of zeta; tr G = 2 zeta0.
  * Prop. 3.13(a): det G = zeta0^2 - |zeta|^2 is homogeneous of dimension [zeta]^2, equals (m c^2)^2 for a massive
    particle and (c t)^2 - |x|^2 for an event; eigenvalues zeta0 +- |zeta|; timelike / null / apex cases (N = 2, 1, 0);
    the dilemma rows diag(E, 0), diag(0, E) are null (photons along +-zeta3).
  * Prop. 3.13(b), 3.12(b), 3.15: det(h G h^dagger) = |det h|^2 det G with h dimensionless (SL(2,C) and GL(2,C) on
    Herm(2) in [energy]^2; GL(3,C) on Herm(3), a cubic in [energy]^3); the cone is preserved.
  * Prop. 3.13(c): rapidity alpha = artanh(v/c) is dimensionless (v given in km/s, c from pint's speed_of_light);
    exp(alpha) = sqrt((1+beta)/(1-beta)); zeta0 +- zeta3 -> e^{+-alpha}(zeta0 +- zeta3) agrees exactly with the textbook
    boost E' = gamma(E + beta p_z c), p_z' c = gamma(p_z c + beta E); zeta1, zeta2 unchanged; the interval is preserved
    with units attached; G11/G22 is dimensionless and multiplied by e^{2 alpha}, so the log-odds shift is 2 alpha;
    rapidities add under the relativistic velocity addition law.
  * Prop. 3.14(a)-(b): omega = G / tr G is dimensionless, its zeta0 is 1/2, the Bloch vector 2 zeta(omega) = p c / E
    = v / c is dimensionless with |r| = beta (the speed in units of c); poles, centre (particle at rest), Bloch sphere
    (photon), apex (tr G = 0, no state); omega does not depend on the energy unit.
  * Prop. 3.14(c) and the Moebius paragraph after it: amplitudes psi in [energy]^{1/2} give G = psi psi^dagger in
    [energy]; psi1/psi2 is dimensionless and multiplied by e^alpha; the Moebius image of the ratio is dimensionless and
    equals (h11 w + h12)/(h21 w + h22); diag(lambda, 1/lambda) acts by w -> lambda^2 w.
  * Prop. 3.12(d): h_i = (omega'_ii / omega_ii)^{1/2} is dimensionless, also when omega and omega' use different units.
  * Appendix A (Physlib cross-check): eta = diag(1,-1,-1,-1) is dimensionless; the contravariant boost L satisfies
    L^T eta L = eta; Physlib's covariant-coordinate matrix Lambda = eta L eta, and eta Lambda eta moves the
    contravariant zeta exactly as h G h^dagger does (units preserved), while Lambda itself would boost by -alpha;
    h and -h give the same L (double cover); zeta^T eta zeta = det G (signature (+,-,-,-)).
Negative controls (must be rejected): E + p with p in eV/c; (t, x) with t in seconds and x in metres in the
dimensionless metric; log(G11) with G11 in eV; exp(v) with v a velocity; |zeta| <= 1/2 for an unnormalised G;
psi1 + G11; a claimed det in [energy]^2 for Herm(3); state G/tr G at the apex.

Not applicable (no physical dimension): Sections 2 and 2.1 (n-lemmas, agents), Section 3 apart from the items above
(the cube encoding, B3, S3 Weyl group, Props 3.3-3.8 are group theory on dimensionless Born weights), Section 4
(partial satisfaction, LP levels; the Markov semigroup of Lemma 4.4 is in flows_pint.py), Sections 6 and 7
(categories, exterior and Clifford algebras), Section 8 (games: payoffs are utilities, without physical unit),
Appendix B (informal), Appendix C (colour: centre charges are elements of Z/N_c and the scalars e^{2 pi i k/N_c}
have the dimensionless exponent 2 pi i k/N_c; representation theory only; one sanity check is included),
Appendix Oy (objections are natural numbers). No numpy arrays are used, so jaxtyping does not apply.

Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import pint
from flint import arb, ctx, fmpq
from pint.facets.plain import PlainQuantity as Qty

# pint's stub types non_int_type as type[float]; at runtime Fraction is supported and makes conversions exact.
# UREG is left to inference: beartype cannot resolve the generic pint.UnitRegistry annotation (NameError on _Unit in pint 0.26).
UREG = pint.UnitRegistry(non_int_type=Fraction)  # pyright: ignore[reportArgumentType]  # stub says type[float]; Fraction is supported at runtime
ctx.prec = 200
TOL: arb = arb(10) ** -50


def ab(x: Fraction) -> arb:
    return arb(fmpq(x.numerator, x.denominator))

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


def same(a: Qty, b: Qty) -> bool:
    """Same dimension and exactly equal magnitude after exact conversion."""
    return bool(a.dimensionality == b.dimensionality) and Fraction(a.to(b.units).magnitude) == Fraction(b.magnitude)


@dataclass(frozen=True)
class CQ:
    """Complex quantity re + i im with both parts in the same dimension (exact rational magnitudes)."""
    re: Qty
    im: Qty

    def __add__(self, o: CQ) -> CQ:
        return CQ(self.re + o.re, self.im + o.im)

    def __sub__(self, o: CQ) -> CQ:
        return CQ(self.re - o.re, self.im - o.im)

    def __mul__(self, o: CQ) -> CQ:
        return CQ(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def conj(self) -> CQ:
        return CQ(self.re, -self.im)

    def abs2(self) -> Qty:
        return self.re * self.re + self.im * self.im


def cq(re: Fraction | int, im: Fraction | int, unit: str) -> CQ:
    return CQ(q(re, unit), q(im, unit))


def ceq(a: CQ, b: CQ) -> bool:
    return same(a.re, b.re) and same(a.im, b.im)


Mat = list[list[CQ]]


def matmul(a: Mat, b: Mat) -> Mat:
    n, k, m = len(a), len(b), len(b[0])
    out: Mat = []
    for i in range(n):
        row: list[CQ] = []
        for j in range(m):
            acc = a[i][0] * b[0][j]
            for t in range(1, k):
                acc = acc + a[i][t] * b[t][j]
            row.append(acc)
        out.append(row)
    return out


def dagger(a: Mat) -> Mat:
    return [[a[j][i].conj() for j in range(len(a))] for i in range(len(a[0]))]


def congr(h: Mat, g: Mat) -> Mat:
    return matmul(matmul(h, g), dagger(h))


def det2(a: Mat) -> CQ:
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def det3(a: Mat) -> CQ:
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def herm2(z0: Qty, z1: Qty, z2: Qty, z3: Qty) -> Mat:
    """G = [[z0 + z3, z1 - i z2], [z1 + i z2, z0 - z3]] (Proposition 3.13)."""
    zero: Qty = z0 * 0
    return [[CQ(z0 + z3, zero), CQ(z1, -z2)], [CQ(z1, z2), CQ(z0 - z3, zero)]]


def coords(g: Mat) -> tuple[Qty, Qty, Qty, Qty]:
    """Inverse of herm2: (z0, z1, z2, z3) from a Hermitian 2x2 matrix."""
    return ((g[0][0].re + g[1][1].re) / 2, g[1][0].re, g[1][0].im, (g[0][0].re - g[1][1].re) / 2)


def dimless(re: Fraction | int, im: Fraction | int = 0) -> CQ:
    return cq(re, im, "dimensionless")


def norm3sq(z1: Qty, z2: Qty, z3: Qty) -> Qty:
    return z1 * z1 + z2 * z2 + z3 * z3


def is_real(c: CQ) -> bool:
    return Fraction(c.im.magnitude) == 0


def section_det_and_cone() -> None:
    """Prop. 3.9 setup and Prop. 3.13(a): units of G and det G; cone cases."""
    mc2 = q(Fraction(51099895000, 100000), "eV")                 # electron rest energy (CODATA 2018), exact rational
    gamma, beta = Fraction(5, 4), Fraction(3, 5)
    bdir = (Fraction(2, 3), Fraction(1, 3), Fraction(2, 3))       # unit vector
    e: Qty = gamma * mc2
    pc: list[Qty] = [gamma * beta * d * mc2 for d in bdir]
    g = herm2(e, pc[0], pc[1], pc[2])
    check(all(has_dim(x.re, "[energy]") and has_dim(x.im, "[energy]") for row in g for x in row),
          "3.13 setup: every entry of G = E I + p c . sigma has dimension [energy]")
    tr = g[0][0] + g[1][1]
    check(same(tr.re, 2 * e), "3.14(a): tr G = 2 zeta0 = 2E, dimension [energy]")
    d = det2(g)
    check(has_dim(d.re, "[energy]**2") and is_real(d), "3.13(a): det G is real with dimension [energy]^2")
    check(same(d.re, e * e - norm3sq(pc[0], pc[1], pc[2])), "3.13(a): det G = zeta0^2 - |zeta|^2 exactly (with units)")
    check(same(d.re, mc2 * mc2), "3.13(a): det G = (m c^2)^2, the invariant mass (electron, |v| = 3c/5)")
    absz: Qty = gamma * beta * mc2                                       # |p c|, rational since |bdir| = 1
    check(same(absz * absz, norm3sq(pc[0], pc[1], pc[2])), "3.13(a): |zeta| = gamma beta m c^2 exactly")
    eig: tuple[Qty, Qty] = (e + absz, e - absz)
    for lam in eig:  # eigenvalues zeta0 +- |zeta|: det(G - lam I) = 0
        sh = [[g[0][0] - CQ(lam, lam * 0), g[0][1]], [g[1][0], g[1][1] - CQ(lam, lam * 0)]]
        check(same(det2(sh).re, q(0, "eV**2")) and is_real(det2(sh)), "3.13(a): zeta0 +- |zeta| is an eigenvalue, in [energy]")
    check(bool(e > absz) and bool(d.re > q(0, "eV**2")), "3.13(a): massive particle: zeta0 > |zeta|, timelike (N = 2 interior)")
    # photon along a unit direction: null
    eph = q(Fraction(7, 2), "keV")
    g_ph = herm2(eph, Fraction(2, 3) * eph, Fraction(1, 3) * eph, Fraction(2, 3) * eph)
    check(same(det2(g_ph).re, q(0, "eV**2")), "3.13(a): photon |p c| = E: det G = 0 (null, rank one)")
    # dilemma rows: diag(E, 0) and diag(0, E) are photons along +zeta3 and -zeta3 with energy E/2
    erow = q(1, "eV")
    for sgn, name in ((1, "diag(E,0)"), (-1, "diag(0,E)")):
        gr = herm2(erow / 2, erow * 0, erow * 0, sgn * erow / 2)
        ok = same(det2(gr).re, q(0, "eV**2")) and same(gr[0][0].re, erow if sgn == 1 else erow * 0)
        check(ok, f"3.13(a): row {name} is null: zeta0 = |zeta| = E/2 > 0")
    gi = herm2(erow, erow * 0, erow * 0, erow * 0)
    check(same(det2(gi).re, erow * erow), "3.13(a): diag(E,E) (N = 2) is timelike, det = E^2 > 0 (particle at rest)")
    g0 = herm2(erow * 0, erow * 0, erow * 0, erow * 0)
    check(all(same(x.re, q(0, "eV")) and same(x.im, q(0, "eV")) for row in g0 for x in row), "3.13(a): apex G = 0 has dimension [energy] and is 0")
    # event reading with c explicit
    c = UREG.Quantity(Fraction(1), "speed_of_light")
    t = q(Fraction(1, 299792458), "s")                               # c t = 1 m exactly
    x1, x2, x3 = q(Fraction(1, 3), "m"), q(Fraction(2, 3), "m"), q(Fraction(2, 3), "m")
    ge = herm2((c * t).to("m"), x1, x2, x3)
    check(has_dim(ge[0][0].re, "[length]") and same((c * t).to("m"), q(1, "m")), "3.13 event reading: zeta0 = c t is a length, c t = 1 m exactly")
    check(same(det2(ge).re, (c * t) ** 2 - norm3sq(x1, x2, x3)) and same(det2(ge).re, q(0, "m**2")),
          "3.13(a) event reading: det G = c^2 t^2 - |x|^2 in [length]^2 (here null: light ray)")
    rejects(lambda: herm2(t, x1, x2, x3), "zeta0 = t in seconds with zeta in metres (c omitted)")
    rejects(lambda: q(1, "eV") + q(1, "eV/speed_of_light"), "E + p with p in eV/c (c omitted)")
    check(same(q(1, "eV") + q(1, "eV/speed_of_light") * c, q(2, "eV")), "E + p c with p in eV/c is homogeneous")


def section_congruence() -> None:
    """Prop. 3.13(b), 3.12(b), 3.15: det(h G h^dagger) = |det h|^2 det G with dimensionless h."""
    g = herm2(q(5, "eV"), q(1, "eV"), q(-2, "eV"), q(3, "eV"))
    # h in SL(2, C): product of elementary matrices with Gaussian-rational entries
    h1: Mat = [[dimless(1), dimless(Fraction(1, 2), 1)], [dimless(0), dimless(1)]]
    h2: Mat = [[dimless(1), dimless(0)], [dimless(-2, Fraction(1, 3)), dimless(1)]]
    h3: Mat = [[dimless(0, 2), dimless(0)], [dimless(0), dimless(0, Fraction(-1, 2))]]
    h = matmul(matmul(h1, h2), h3)
    dh = det2(h)
    check(ceq(dh, dimless(1)), "3.13(b): det h = 1 for the sample h in SL(2,C) (dimensionless)")
    g2 = congr(h, g)
    check(all(has_dim(x.re, "[energy]") for row in g2 for x in row), "3.13(b): h G h^dagger has the dimension of G")
    check(ceq(det2(g2), det2(g)), "3.13(b): det(h G h^dagger) = det G exactly, [energy]^2 (Lorentz invariance)")
    z = coords(g2)
    check(bool(z[0] > q(0, "eV")) and bool(z[0] * z[0] >= norm3sq(z[1], z[2], z[3])), "3.13(b): cone preserved (zeta0' >= |zeta'|)")
    hg: Mat = [[dimless(1, 1), dimless(2)], [dimless(0), dimless(1, -1)]]  # det = 2, |det|^2 = 4
    gg = congr(hg, g)
    check(ceq(det2(gg), CQ(det2(hg).abs2() * det2(g).re, q(0, "eV**2"))), "3.12(b)/3.15: det(h G h^dagger) = |det h|^2 det G for h in GL(2,C)")
    # Herm(3): homogeneous cubic in [energy]^3
    e = "eV"
    g3: Mat = [[cq(3, 0, e), cq(1, -1, e), cq(0, 2, e)], [cq(1, 1, e), cq(4, 0, e), cq(-1, 0, e)], [cq(0, -2, e), cq(-1, 0, e), cq(5, 0, e)]]
    h3m: Mat = [[dimless(1), dimless(2, 1), dimless(0)], [dimless(0), dimless(1, 0), dimless(Fraction(1, 2))], [dimless(1, -1), dimless(0), dimless(2)]]
    d3, dh3 = det3(g3), det3(h3m)
    check(has_dim(d3.re, "[energy]**3") and is_real(d3), "3.9/3.15: det on Herm(3) is real, a homogeneous cubic of dimension [energy]^3")
    d3c = det3(congr(h3m, g3))
    check(ceq(d3c, CQ(dh3.abs2() * d3.re, q(0, "eV**3"))), "3.15: det(h G h^dagger) = |det h|^2 det G on Herm(3) (GL(3,C), exact)")
    rejects(lambda: d3.re + q(1, "eV**2"), "a Herm(3) determinant compared with an [energy]^2 quantity")


def boost_matrix(beta: Fraction) -> list[list[Fraction]]:
    """Contravariant Lorentz boost along zeta3 acting on (zeta0, zeta1, zeta2, zeta3)."""
    s = 1 - beta * beta
    # gamma rational for the betas used here: s must be a rational square
    num, den = s.numerator, s.denominator
    gnum, gden = math.isqrt(num), math.isqrt(den)
    assert gnum * gnum == num and gden * gden == den, "gamma must be rational for this check"
    gamma = Fraction(gden, gnum)
    gb = gamma * beta
    return [[gamma, Fraction(0), Fraction(0), gb], [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1), Fraction(0)], [gb, Fraction(0), Fraction(0), gamma]]


def apply4(m: list[list[Fraction]], v: list[Qty]) -> list[Qty]:
    out: list[Qty] = []
    for i in range(4):
        acc: Qty = m[i][0] * v[0]
        for j in range(1, 4):
            acc = acc + m[i][j] * v[j]
        out.append(acc)
    return out


def mat4mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[sum((a[i][k] * b[k][j] for k in range(4)), Fraction(0)) for j in range(4)] for i in range(4)]


def transpose4(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[j][i] for j in range(4)] for i in range(4)]


ETA: list[list[Fraction]] = [[Fraction(1 if i == j == 0 else (-1 if i == j else 0)) for j in range(4)] for i in range(4)]


def section_boost() -> None:
    """Prop. 3.13(c): rapidity, light-cone scaling, interval, log-odds; Appendix A eta Lambda eta."""
    c = UREG.Quantity(Fraction(1), "speed_of_light")
    for beta, lam in ((Fraction(15, 17), Fraction(2)), (Fraction(3, 5), None)):
        v: Qty = (beta * c).to("km/s")                                    # e.g. 15/17 c = 264522.757... km/s, exact
        b = frac(v / c)                                              # dimensionless, exact
        check(b == beta, f"3.13(c): v/c is dimensionless and exact (v = {beta} c given in km/s)")
        alpha: arb = ab(b).atanh()
        ratio = (1 + b) / (1 - b)                                    # e^{2 alpha}
        check(abs((2 * alpha).exp() - ab(ratio)) < TOL,
              f"3.13(c): alpha = artanh(v/c) is dimensionless and e^(2 alpha) = (1+beta)/(1-beta) = {ratio} (Arb, certified)")
        # momentum four-vector of a massive particle, zeta in eV
        z0, z1, z2, z3 = q(13, "eV"), q(3, "eV"), q(-4, "eV"), q(5, "eV")
        g = herm2(z0, z1, z2, z3)
        L = boost_matrix(b)
        zb = apply4(L, [z0, z1, z2, z3])
        gamma = L[0][0]
        check(same(zb[0], gamma * (z0 + b * z3)) and same(zb[3], gamma * (z3 + b * z0)),
              "3.13(c): textbook boost E' = gamma(E + beta p_z c), p_z' c = gamma(p_z c + beta E), [energy]")
        check(same(zb[0] + zb[3], (gamma * (1 + b)) * (z0 + z3)) and gamma * (1 + b) * gamma * (1 + b) == ratio,
              "3.13(c): zeta0 + zeta3 -> e^alpha (zeta0 + zeta3) with e^alpha = gamma(1 + beta)")
        check(same(zb[0] - zb[3], gamma * (1 - b) * (z0 - z3)) and gamma * (1 - b) * gamma * (1 + b) == 1,
              "3.13(c): zeta0 - zeta3 -> e^-alpha (zeta0 - zeta3)")
        check(same(zb[1], z1) and same(zb[2], z2), "3.13(c): zeta1, zeta2 unchanged")
        gbst = herm2(zb[0], zb[1], zb[2], zb[3])
        check(ceq(det2(gbst), det2(g)) and same(det2(g).re, z0 * z0 - norm3sq(z1, z2, z3)),
              "3.13(c): the boost preserves the interval zeta0^2 - |zeta|^2 = 119 eV^2 with units attached")
        r0: Qty = g[0][0].re / g[1][1].re
        r1: Qty = gbst[0][0].re / gbst[1][1].re
        check(frac(r1) == ratio * frac(r0), "3.13(c): G11/G22 is dimensionless and multiplied by e^(2 alpha)")
        shift: arb = ab(frac(r1)).log() - ab(frac(r0)).log()
        check(abs(shift - 2 * alpha) < TOL, "3.13(c): log-odds log(G11/G22) shifts by 2 alpha (Arb, certified)")
        if lam is not None:
            # h = diag(lam, 1/lam), lam = e^{alpha/2} = 2 rational: congruence equals the boost
            check(lam * lam == gamma * (1 + b), "3.13(c): e^(alpha/2) = 2 for beta = 15/17")
            h: Mat = [[dimless(lam), dimless(0)], [dimless(0), dimless(1 / lam)]]
            gh = congr(h, g)
            check(all(ceq(gh[i][j], gbst[i][j]) for i in range(2) for j in range(2)),
                  "3.13(c): h G h^dagger with h = diag(e^(alpha/2), e^(-alpha/2)) equals the boosted G entrywise, [energy]")
            # Appendix A: Physlib's matrix acts on covariant coordinates; the one moving zeta is eta Lambda eta
            check(mat4mul(mat4mul(transpose4(L), ETA), L) == ETA, "App. A: L^T eta L = eta (dimensionless, Lorentz)")
            lam_phys = mat4mul(mat4mul(ETA, L), ETA)                 # Physlib's Lambda (covariant action)
            cov = apply4(ETA, [z0, z1, z2, z3])
            cov_b = apply4(lam_phys, cov)
            check(all(same(a, bq) for a, bq in zip(apply4(ETA, cov_b), zb)),
                  "App. A: Lambda acting on covariant eta zeta, raised back with eta, reproduces h G h^dagger's zeta ([energy])")
            check(all(same(a, bq) for a, bq in zip(apply4(mat4mul(mat4mul(ETA, lam_phys), ETA), [z0, z1, z2, z3]), zb)),
                  "App. A: eta Lambda eta moves contravariant zeta exactly as the boost does")
            wrong = apply4(lam_phys, [z0, z1, z2, z3])
            check(all(same(a, bq) for a, bq in zip(wrong, apply4(boost_matrix(-b), [z0, z1, z2, z3]))) and not same(wrong[0], zb[0]),
                  "App. A: Physlib's Lambda applied to contravariant zeta is the boost by -alpha (the convention matters)")
            hm: Mat = [[dimless(-lam), dimless(0)], [dimless(0), dimless(-1 / lam)]]
            check(all(ceq(congr(hm, g)[i][j], gh[i][j]) for i in range(2) for j in range(2)), "3.13(b): h and -h act identically (double cover)")
            quad = sum((ETA[i][i] * x * x for i, x in enumerate([z0, z1, z2, z3])), q(0, "eV**2"))
            check(same(quad, det2(g).re), "App. A: zeta^T eta zeta = det G, signature (+,-,-,-), [energy]^2")
            rejects(lambda: apply4(ETA, [q(1, "s"), q(1, "m"), q(0, "m"), q(0, "m")]), "dimensionless eta on (t [s], x [m]) summed")
            c2: Qty = (c * c).to("m**2/s**2")
            ev = [q(2, "s"), q(1, "m"), q(0, "m"), q(0, "m")]
            interval: Qty = c2 * ev[0] * ev[0] - ev[1] * ev[1]
            check(has_dim(interval, "[length]**2"), "App. A: with (t, x) the metric needs diag(c^2, -1, -1, -1); interval in [length]^2")
    # rapidity additivity (velocity addition law), dimensionless throughout
    b1, b2 = Fraction(3, 5), Fraction(15, 17)
    b12 = (b1 + b2) / (1 + b1 * b2)
    check(((1 + b12) / (1 - b12)) == ((1 + b1) / (1 - b1)) * ((1 + b2) / (1 - b2)),
          "3.13(c): rapidities add: e^(2(alpha1 + alpha2)) matches relativistic velocity addition, exactly")
    vel: Qty = q(3, "m/s")
    rejects(lambda: ab(frac(vel)).exp(), "exp(v) with v a velocity (rapidity must be artanh(v/c))")
    rejects(lambda: frac(q(3, "eV")), "log(G11) with G11 in eV (only the ratio G11/G22 is dimensionless)")


def section_bloch() -> None:
    """Prop. 3.14(a)-(b): G / tr G is dimensionless; Bloch vector = v/c."""
    mc2 = q(Fraction(938272088160, 1000), "keV")                     # proton rest energy (CODATA 2018), exact rational
    gamma, beta = Fraction(5, 4), Fraction(3, 5)
    g = herm2(gamma * mc2, q(0, "keV"), gamma * beta * Fraction(3, 5) * mc2, gamma * beta * Fraction(4, 5) * mc2)
    tr: Qty = g[0][0].re + g[1][1].re
    om = [[CQ(x.re / tr, x.im / tr) for x in row] for row in g]
    check(all(has_dim(x.re, "[]") and has_dim(x.im, "[]") for row in om for x in row), "3.14(a): omega = G / tr G is dimensionless")
    w0, w1, w2, w3 = coords(om)
    check(frac(w0) == Fraction(1, 2), "3.14(a): the state omega has zeta0 = 1/2 (a pure number)")
    r: list[Qty] = [2 * w1, 2 * w2, 2 * w3]
    check(all(has_dim(x, "[]") for x in r), "3.14(a): Bloch vector 2 zeta(omega) is dimensionless")
    rr = frac(norm3sq(r[0], r[1], r[2]))
    check(rr == beta * beta, "3.14(a): |Bloch vector| = |p c|/E = v/c = 3/5 (speed in units of c), exactly")
    check(rr <= 1 and frac(norm3sq(w1, w2, w3)) <= Fraction(1, 4), "3.14(a): massive particle: |zeta(omega)| <= 1/2 (inside the Bloch ball)")
    gk = [[CQ(x.re.to("eV"), x.im.to("eV")) for x in row] for row in g]
    trk: Qty = gk[0][0].re + gk[1][1].re
    check(all(frac(gk[i][j].re / trk) == frac(om[i][j].re) and frac(gk[i][j].im / trk) == frac(om[i][j].im) for i in range(2) for j in range(2)),
          "3.14(a): omega does not depend on the energy unit (keV vs eV)")
    eph = q(9, "MeV")
    gph = herm2(eph, q(0, "MeV"), Fraction(3, 5) * eph, Fraction(4, 5) * eph)
    trp: Qty = gph[0][0].re + gph[1][1].re
    p0, p1, p2, p3 = coords([[CQ(x.re / trp, x.im / trp) for x in row] for row in gph])
    check(frac(norm3sq(p1, p2, p3)) == Fraction(1, 4), "3.14(a): photon: |zeta(omega)| = 1/2 (Bloch sphere, pure state)")
    e = q(1, "eV")
    for sgn, pole in ((1, Fraction(1, 2)), (-1, Fraction(-1, 2))):
        grow = herm2(e / 2, e * 0, e * 0, sgn * e / 2)
        t: Qty = grow[0][0].re + grow[1][1].re
        c = coords([[CQ(x.re / t, x.im / t) for x in row] for row in grow])
        check(frac(c[3]) == pole and frac(c[1]) == 0 and frac(c[2]) == 0, f"3.14(b): row pole zeta = (0, 0, {pole}), dimensionless")
    gi = herm2(e, e * 0, e * 0, e * 0)
    ti: Qty = gi[0][0].re + gi[1][1].re
    ci = coords([[CQ(x.re / ti, x.im / ti) for x in row] for row in gi])
    check(all(frac(x) == 0 for x in ci[1:]), "3.14(b): G = E I (particle at rest) is the centre zeta = 0")
    g0 = herm2(e * 0, e * 0, e * 0, e * 0)
    t0: Qty = g0[0][0].re + g0[1][1].re
    try:
        _ = g0[0][0].re / t0
        check(False, "3.14(b): apex G = 0 has no state (G / tr G must be undefined)")
    except ZeroDivisionError:
        check(True, "3.14(b): apex G = 0 (tr G = 0) has no state: G / tr G is undefined")
    rejects(lambda: bool(norm3sq(g[1][0].re, g[1][0].im, g[0][0].re - g[1][1].re) <= q(Fraction(1, 4), "dimensionless")),
            "|zeta|^2 <= 1/4 applied to an unnormalised G in keV")


def section_amplitudes() -> None:
    """Prop. 3.14(c), Moebius paragraph, Prop. 3.12(d)."""
    u = "eV**0.5"
    psi = [cq(3, 1, u), cq(2, -1, u)]
    g = [[psi[i] * psi[j].conj() for j in range(2)] for i in range(2)]
    check(all(has_dim(x.re, "[energy]") for row in g for x in row), "3.14(c): amplitudes in [energy]^(1/2) give G = psi psi^dagger in [energy]")
    check(ceq(det2(g), cq(0, 0, "eV**2")), "3.14(c): G = psi psi^dagger is rank one (null), det = 0 eV^2")
    lam = Fraction(2)                                                # e^{alpha/2} for beta = 15/17
    bpsi = [psi[0] * dimless(lam), psi[1] * dimless(1 / lam)]
    # ratio psi1/psi2 as complex number: psi1 conj(psi2) / |psi2|^2
    def ratio(p: list[CQ]) -> CQ:
        n = p[0] * p[1].conj()
        d = p[1].abs2()
        return CQ(n.re / d, n.im / d)
    w, wb = ratio(psi), ratio(bpsi)
    check(has_dim(w.re, "[]") and has_dim(w.im, "[]"), "3.14(c): psi1/psi2 is dimensionless")
    check(ceq(wb, w * dimless(lam * lam)), "3.14(c): the boost multiplies psi1/psi2 by e^alpha = 4")
    north = [cq(1, 0, u), cq(0, 0, u)]
    bn = [north[0] * dimless(lam), north[1] * dimless(1 / lam)]
    check(ceq(bn[1], cq(0, 0, u)) and has_dim(bn[0].re, "[energy]**0.5"), "3.14(c): the boost fixes the pole psi2 = 0 (ratio infinity)")
    h: Mat = [[dimless(1, 1), dimless(2)], [dimless(Fraction(1, 2)), dimless(3, -1)]]
    hp = [h[0][0] * psi[0] + h[0][1] * psi[1], h[1][0] * psi[0] + h[1][1] * psi[1]]
    lhs = ratio(hp)
    # Moebius of w: (h11 w + h12)/(h21 w + h22)
    nm = h[0][0] * w + h[0][1]
    dn = h[1][0] * w + h[1][1]
    rhs = nm * dn.conj()
    dd = dn.abs2()
    check(has_dim(lhs.re, "[]") and ceq(lhs, CQ(rhs.re / dd, rhs.im / dd)), "Moebius paragraph: (h psi)1/(h psi)2 = (h11 w + h12)/(h21 w + h22), dimensionless")
    lc = dimless(1, 2)
    hd = [psi[0] * lc, psi[1] * dimless(Fraction(1, 5), Fraction(-2, 5))]   # diag(lambda, 1/lambda), 1/(1+2i) = (1-2i)/5
    check(ceq(ratio(hd), w * lc * lc), "Moebius paragraph: diag(lambda, 1/lambda) acts by w -> lambda^2 w")
    rejects(lambda: psi[0].re + g[0][0].re, "psi1 + G11 ([energy]^(1/2) + [energy])")
    # Prop. 3.12(d): h_i = (omega'_ii/omega_ii)^(1/2), dimensionless even across units
    om = [q(4, "eV"), q(1, "eV"), q(0, "eV")]
    omp = [q(Fraction(9, 1000), "keV"), q(Fraction(1, 4), "eV"), q(0, "eV")]
    hsq = [frac(omp[i] / om[i]) if Fraction(om[i].magnitude) != 0 else Fraction(1) for i in range(3)]
    check(all(hsq[i] * om[i] == omp[i] for i in range(2)) and hsq[0] == Fraction(9, 4) and hsq[1] == Fraction(1, 4),
          "3.12(d): h_i^2 = omega'_ii/omega_ii is dimensionless; h_i^2 omega_ii = omega'_ii (h_i = 3/2, 1/2, 1)")
    # Appendix C sanity: the centre phase exponent 2 pi i k / N_c is a pure number
    k, nc = q(4, "dimensionless"), q(3, "dimensionless")
    check(frac(k / nc) == Fraction(4, 3), "App. C: centre charge exponent k/N_c is dimensionless (no physical unit enters)")


def main() -> None:
    section_det_and_cone()
    section_congruence()
    section_boost()
    section_bloch()
    section_amplitudes()
    print(f"pint {pint.__version__}, python-flint Arb (prec {ctx.prec} bits)")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(0 if FAILS[0] == 0 else 1)


if __name__ == "__main__":
    main()
