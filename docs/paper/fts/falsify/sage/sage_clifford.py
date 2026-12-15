"""Sage second implementation: Cl(3,0) = M2(C) and the dictionary rows of both FTS editions.

Sage's CliffordAlgebra(x^2 + y^2 + z^2) (generators square to +1) is compared with M2(C) through the Pauli map
phi: e_j -> sigma_j (the paper's cliffordToM2).
Claims checked (M = Matrix edition page, C = Category edition page; dictionary M1, C1; Lorentz row M9-10, C9):
  dim Cl(3,0) = 8, grades 0..3 of dims 1, 3, 3, 1; phi is an algebra isomorphism (64 basis products, real rank 8).
  I = e1 e2 e3 central, I^2 = -1, phi(I) = i 1; reversion -> dagger; Clifford conjugation -> adjugate;
  reversion flips grades 2, 3; Clifford conjugation flips grades 1, 2; q q-bar central and = det phi(q);
  Re tr phi(q) = 2 <q>_0 and 1/2 tr phi(q) = <q>_0 + <q>_3 (I -> i); paravectors -> Herm(2); grades 2+3 -> u(2);
  bivectors -> su(2); the channel units e_1 = s_z s_y, e_2 = s_x s_z, e_3 = s_y s_x; i e_1 = sigma_x.
  Every real-algebra isomorphism sends I to +i or -i (the only square roots of -1 in the centre C 1);
  the second isomorphism (entrywise conjugation after phi) sends I -> -i and det J to its conjugate.
  Tested (FINDINGS.md): "two such isomorphisms" (there are infinitely many; two classes modulo inner automorphisms);
  the dictionary's strict paravector condition <q>_0 > |<q>_1| vs the closed Bloch ball P(Herm+).
  Invariance: Re tr, |det| are preserved by every automorphism (inner and conjugation); C and |v| are preserved by
  *-automorphisms (unitary inner, conjugation) and moved by an inner automorphism by a non-unitary matrix.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH sage sage_clifford.py
"""
import itertools
from collections.abc import Iterable
from typing import SupportsInt

from sage.all import QQ, CliffordAlgebra, DiagonalQuadraticForm, PolynomialRing, matrix  # pyright: ignore[reportMissingImports]  # sage ships no stubs

from sgcommon import I_, KI, SageObj, Tally, adj2, conj_poly, dag, mat, one2, pauli, re_, realify, ssum

T = Tally(47)   # pinned: checks before finish()'s count check, its self-test included
SIG: list[SageObj] = pauli()
CL: SageObj = CliffordAlgebra(DiagonalQuadraticForm(QQ, [1, 1, 1]))
GENS: list[SageObj] = list(CL.gens())


def blade(key: Iterable[SupportsInt]) -> tuple[int, ...]:
    """Sorted generator indices of a Sage Clifford basis key (a FrozenBitset)."""
    return tuple(sorted(int(t) for t in key))


def phi_blade(b: tuple[int, ...], images: list[SageObj]) -> SageObj:
    m = one2()
    for j in b:
        m = m * images[j]
    return m


def phi(x: SageObj, images: list[SageObj]) -> SageObj:
    """Extend e_j -> images[j] linearly over Sage's blade basis."""
    out = mat([[0, 0], [0, 0]])
    for k, c in x.monomial_coefficients().items():
        out = out + c * phi_blade(blade(k), images)
    return out


def is_hom(images: list[SageObj]) -> bool:
    keys = list(CL.basis().keys())
    for k1, k2 in itertools.product(keys, repeat=2):
        b1 = CL.basis()[k1]
        b2 = CL.basis()[k2]
        if phi(b1 * b2, images) != phi(b1, images) * phi(b2, images):
            return False
    return True


def grade_part(x: SageObj, g: int) -> SageObj:
    return sum((c * CL.basis()[k] for k, c in x.monomial_coefficients().items() if len(blade(k)) == g), CL.zero())


def conc_sq(j: SageObj) -> SageObj:
    """C^2 = 4 |det J|^2 / (tr J J^dagger)^2 (exact)."""
    d = j.det()
    return re_(4 * d * d.conjugate()) / re_((j * dag(j)).trace()) ** 2


def vel_sq(j: SageObj) -> SageObj:
    """|v|^2 = 1 - C^2."""
    return 1 - conc_sq(j)


def structure() -> None:
    basis = [CL.basis()[k] for k in CL.basis().keys()]
    T.check(CL.dimension() == 8, "dim Cl(3,0) = 8")
    dims = [sum(1 for k in CL.basis().keys() if len(blade(k)) == g) for g in range(4)]
    T.check(dims == [1, 3, 3, 1], "grades 0..3 have dimensions 1, 3, 3, 1")
    T.check(all(g * g == CL.one() for g in GENS), "Sage convention: e_j^2 = +1")
    T.check(is_hom(SIG), "phi: e_j -> sigma_j is an algebra homomorphism (64 basis products)")
    T.check(matrix(QQ, [realify(phi(b, SIG)) for b in basis]).rank() == 8, "phi is bijective onto M2(C) (real rank 8)")
    T.control(is_hom([SIG[0], SIG[1], SIG[1]]), "e_j -> (s_x, s_y, s_y) is a homomorphism")
    pseudo = GENS[0] * GENS[1] * GENS[2]
    T.check(all(pseudo * b == b * pseudo for b in basis), "I = e1 e2 e3 central, I^2 = -1 [1/2]")
    T.check(pseudo * pseudo == -CL.one(), "I = e1 e2 e3 central, I^2 = -1 [2/2]")
    T.check(phi(pseudo, SIG) == I_ * one2(), "phi(I) = i 1")
    rev_ok = all(phi(b.transpose(), SIG) == dag(phi(b, SIG)) for b in basis)
    T.check(rev_ok, "reversion -> dagger")
    T.check(all(phi(b.conjugate(), SIG) == adj2(phi(b, SIG)) for b in basis), "Clifford conjugation -> adjugate")
    T.control(all(phi(b.conjugate(), SIG) == dag(phi(b, SIG)) for b in basis), "Clifford conjugation -> dagger")
    T.check(all((b.transpose() == -b) == (len(blade(k)) in (2, 3)) for k, b in zip(CL.basis().keys(), basis)),
            "reversion flips exactly grades 2 and 3")
    T.check(all((b.conjugate() == -b) == (len(blade(k)) in (1, 2)) for k, b in zip(CL.basis().keys(), basis)),
            "Clifford conjugation flips exactly grades 1 and 2")
    # norm and traces on a general element
    r = PolynomialRing(QQ, ["q%d" % k for k in range(8)])
    clr = CliffordAlgebra(DiagonalQuadraticForm(r, [1, 1, 1]))
    q = ssum([r.gen(n) * clr.basis()[k] for n, k in enumerate(clr.basis().keys())], clr.zero())
    nq = q * q.conjugate()
    T.check(nq == grade_part_r(nq, clr, 0) + grade_part_r(nq, clr, 3), "q q-bar lies in the centre (grades 0 + 3)")
    rk = PolynomialRing(KI, ["q%d" % k for k in range(8)])
    phq = ssum([rk.gen(n) * matrix(rk, phi_blade(blade(k), SIG)) for n, k in enumerate(clr.basis().keys())], matrix(rk, 2, 2))
    phn = ssum([rk(c) * matrix(rk, phi_blade(blade(k), SIG)) for k, c in nq.monomial_coefficients().items()], matrix(rk, 2, 2))
    T.check(phn == phq.det() * matrix.identity(rk, 2), "phi(q q-bar) = (det phi(q)) 1: the norm is the determinant")
    s0 = scalar_coeff(q, clr, ())
    s3 = scalar_coeff(q, clr, (0, 1, 2))
    T.check(phq.trace() / 2 == rk(s0) + I_ * rk(s3), "1/2 tr phi(q) = <q>_0 + <q>_3 with I -> i")
    T.check(phq.trace() + conj_matrix_trace(phq) == 4 * rk(s0), "Re tr phi(q) = 2 <q>_0")
    # grade blocks
    herm = all(dag(phi(b, SIG)) == phi(b, SIG) for k, b in zip(CL.basis().keys(), basis) if len(blade(k)) <= 1)
    antiherm = all(dag(phi(b, SIG)) == -phi(b, SIG) for k, b in zip(CL.basis().keys(), basis) if len(blade(k)) >= 2)
    su2 = all(phi(b, SIG).trace() == 0 for k, b in zip(CL.basis().keys(), basis) if len(blade(k)) == 2)
    T.check(herm, "paravectors -> Herm(2); grades 2+3 -> u(2); bivectors -> su(2) [1/3]")
    T.check(antiherm, "paravectors -> Herm(2); grades 2+3 -> u(2); bivectors -> su(2) [2/3]")
    T.check(su2, "paravectors -> Herm(2); grades 2+3 -> u(2); bivectors -> su(2) [3/3]")
    e = [-I_ * s for s in SIG]
    T.check(e[0] == SIG[2] * SIG[1], "channel units: e1 = s_z s_y, e2 = s_x s_z, e3 = s_y s_x [1/3]")
    T.check(e[1] == SIG[0] * SIG[2], "channel units: e1 = s_z s_y, e2 = s_x s_z, e3 = s_y s_x [2/3]")
    T.check(e[2] == SIG[1] * SIG[0], "channel units: e1 = s_z s_y, e2 = s_x s_z, e3 = s_y s_x [3/3]")
    T.check(all(I_ * e[j] == SIG[j] for j in range(3)), "i e_j = sigma_j (h i = sigma_x with h = i 1)")
    t, x1, x2, x3 = r.gen(0), r.gen(1), r.gen(2), r.gen(3)
    pv = t * clr.one() + x1 * clr.gens()[0] + x2 * clr.gens()[1] + x3 * clr.gens()[2]
    T.check(pv * pv.conjugate() == (t**2 - x1**2 - x2**2 - x3**2) * clr.one(), "paravector norm t^2 - |x|^2")


def grade_part_r(x: SageObj, alg: SageObj, g: int) -> SageObj:
    return sum((c * alg.basis()[k] for k, c in x.monomial_coefficients().items() if len(blade(k)) == g), alg.zero())


def scalar_coeff(x: SageObj, alg: SageObj, b: tuple[int, ...]) -> SageObj:
    for k, c in x.monomial_coefficients().items():
        if blade(k) == b:
            return c
    return alg.base_ring().zero()


def conj_matrix_trace(m: SageObj) -> SageObj:
    return conj_poly(m.trace())


def isomorphisms() -> None:
    # every real-algebra iso maps the central I with I^2 = -1 into the centre C 1: the roots of x^2 + 1 in QQ(i)
    px = PolynomialRing(KI, "X")
    roots = sorted(str(rt) for rt, _ in (px.gen() ** 2 + 1).roots())
    T.check(roots == sorted([str(I_), str(-I_)]), "square roots of -1 in the centre are +i, -i only")
    conj_imgs = [s.apply_map(conj_entry) for s in SIG]
    T.check(is_hom(conj_imgs), "second isomorphism e_j -> conj(sigma_j) is a homomorphism")
    pseudo = GENS[0] * GENS[1] * GENS[2]
    T.check(phi(pseudo, conj_imgs) == -I_ * one2(), "second isomorphism sends I -> -i")
    j = mat([[1 + I_, 2], [I_, 3]])  # det J = 3 + i is not real
    T.check(j.apply_map(conj_entry).det() == j.det().conjugate(), "complex conjugation sends det J to its conjugate (complex readout not invariant) [1/2]")
    T.check(j.det() != j.det().conjugate(), "complex conjugation sends det J to its conjugate (complex readout not invariant) [2/2]")
    # a third isomorphism: inner automorphism by a non-unitary G after phi; I -> +i, but differs from phi
    g = mat([[1, 1], [0, 1]])
    inner_imgs = [g * s * g.inverse() for s in SIG]
    T.check(is_hom(inner_imgs), "G phi G^-1 (G non-unitary) is a third real-algebra isomorphism with I -> +i [1/3]")
    T.check(phi(pseudo, inner_imgs) == I_ * one2(), "G phi G^-1 (G non-unitary) is a third real-algebra isomorphism with I -> +i [2/3]")
    T.check(inner_imgs != SIG, "G phi G^-1 (G non-unitary) is a third real-algebra isomorphism with I -> +i [3/3]")
    T.check(not all(phi(b.transpose(), inner_imgs) == dag(phi(b, inner_imgs)) for b in [CL.basis()[k] for k in CL.basis().keys()]),
            "the third isomorphism does not carry reversion to dagger (not a *-isomorphism)")
    # invariance of readouts
    u = mat([[QQ(3) / 5, QQ(4) / 5], [QQ(-4) / 5, QQ(3) / 5]])
    T.check(u * dag(u) == one2(), "sample unitary")
    samples = [j, mat([[2, I_], [0, 1]]), mat([[1, 0], [0, 0]]) + mat([[0, 1], [0, 0]])]
    ok_real = all(re_((g * x * g.inverse()).trace()) == re_(x.trace()) and (g * x * g.inverse()).det() == x.det()
                  for x in samples)
    T.check(ok_real, "Re tr and det (hence |det|) preserved by inner automorphisms")
    T.check(all(conc_sq(u * x * dag(u)) == conc_sq(x) and conc_sq(x.apply_map(conj_entry)) == conc_sq(x) for x in samples[:2]),
            "C preserved by *-automorphisms (unitary inner, conjugation)")
    T.check(conc_sq(g * j * g.inverse()) != conc_sq(j), "C and |v| moved by an inner automorphism by a non-unitary matrix [1/2]")
    T.check(vel_sq(g * j * g.inverse()) != vel_sq(j), "C and |v| moved by an inner automorphism by a non-unitary matrix [2/2]")
    T.control(conc_sq(g * j * g.inverse()) == conc_sq(j), "C invariant under every algebra automorphism")


def conj_entry(z: SageObj) -> SageObj:
    return z.conjugate()


def bloch_condition() -> None:
    # dictionary row: paravectors with <q>_0 > |<q>_1|, mod R>0  <->  Bloch ball P(Herm+) (closed: includes pure states)
    pure = (one2() + SIG[2]) / 2
    t = re_(pure.trace() / 2)
    xs = [re_((pure * s).trace() / 2) for s in SIG]
    psd = pure.charpoly().roots(KI)
    T.check(all(ev >= 0 for ev, _ in [(re_(rt), m) for rt, m in psd]), "1/2 (1 + sigma_z) lies in Herm+ \\ 0 [1/2]")
    T.check(pure != 0, "1/2 (1 + sigma_z) lies in Herm+ \\ 0 [2/2]")
    T.check(not (t * t > sum(x * x for x in xs)), "but its paravector has <q>_0 = |<q>_1|: the strict condition excludes it")
    T.check(t * t >= sum(x * x for x in xs), "the non-strict condition <q>_0 >= |<q>_1|, q != 0 includes it [1/2]")
    T.check(t > 0, "the non-strict condition <q>_0 >= |<q>_1|, q != 0 includes it [2/2]")


def main() -> None:
    structure()
    isomorphisms()
    bloch_condition()
    T.finish()


if __name__ in ("__main__", "sage.all"):  # "sage.all" when run as `sage <script>.py`
    main()
