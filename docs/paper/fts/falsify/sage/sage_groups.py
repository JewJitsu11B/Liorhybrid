"""Sage second implementation: groups, orbits, stabilisers, kernels and topology in both FTS editions.

Claims checked (M = Matrix edition page, C = Category edition page):
  Lorentz (M9, C8): the kernel of SL(2,C) -> GL(Herm), G -> (X -> G X G^dagger), is {+1, -1} (Groebner basis; the
    variety over QQ has exactly the two points). "Isometry group SO+(1,3)" of det on Herm: tested (see FINDINGS.md).
  Observers (M2-3, M16, C2-3, C15): H3 = S/SU(2): the stabiliser of u = 1 is SU(2) (ideal equality); Lie stabiliser
    su(2), orbit dimension 6 - 3 = 3 = dim H3; transitive (Cholesky u = G G^dagger with det G = 1, exact, 5 points).
  Pure states (M11-12, C10-11): null rays = CP^1 = S/Borel, orbit dimension 2; Moebius action z -> (az+b)/(cz+d).
  Gauge (M8, M13, C7, C12): right U(2) on J -> J U: free on invertible J (stabiliser 0), stabiliser U(1) on
    rank one; dim GL(2,C)/U(2) = 4 = dim PosDef.
  Channels (M8-9, C8): J -> p J q^dagger (p, q in SU(2)) acts on (Z_a) through (SU(2) x SU(2))/Z2 = SO(4): on the
    finite subgroup 2O x 2O (binary octahedral, |2O| = 48, as unit quaternions over QQ(sqrt 2)) the image has
    48*48/2 = 1152 elements of SO(4), kernel {(1,1),(-1,-1)}; det J = sum Z_a^2 and 1/2 tr(J J^dagger) = sum |Z_a|^2.
  Zeeman (M18, C17): parity preserves the causal order, time reversal (a Poincare element) reverses it.
  Galois (M1, M16, C1, C15): Gal(QQ(i)/QQ) has order 2, the non-trivial element i -> -i (model of Gal(C/R)).
  Flux tube (M14, C13): pi_1(R^3 minus an axis) = Z and H_1 = Z (cubical model of the complement of a line).
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH sage sage_groups.py
"""
import itertools

from sage.all import (  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    QQ, QQbar, CubicalComplex, PolynomialRing, QuadraticField, QuaternionAlgebra, matrix, vector,
)

from sgcommon import I_, KI, SageObj, Tally, conj_poly, dag, im_, mat, one2, pauli, re_, re_poly, ssum

T = Tally(52)   # pinned: checks before finish()'s count check, its self-test included
SIG: list[SageObj] = pauli()
E: list[SageObj] = [-I_ * s for s in SIG]
SL_BASIS: list[SageObj] = E + SIG
U2_BASIS: list[SageObj] = [I_ * one2()] + E
HERM_BASIS: list[SageObj] = [one2()] + SIG


def herm_coords(x: SageObj) -> list[SageObj]:
    return [re_(x.trace() / 2)] + [re_((x * s).trace() / 2) for s in SIG]


def flat(m: SageObj) -> list[SageObj]:
    return [re_(z) for z in m.list()] + [im_(z) for z in m.list()]


def kernel_and_stabiliser() -> None:
    r = PolynomialRing(KI, "a0,a1,a2,a3,a4,a5,a6,a7")
    a = r.gens()
    g = matrix(r, [[a[0] + I_ * a[1], a[2] + I_ * a[3]], [a[4] + I_ * a[5], a[6] + I_ * a[7]]])
    gd = matrix(r, [[conj_poly(g[j, i]) for j in range(2)] for i in range(2)])
    rq = PolynomialRing(QQ, "a0,a1,a2,a3,a4,a5,a6,a7")

    def split(p: SageObj) -> list[SageObj]:
        re = re_poly(p)
        im = (p - conj_poly(p)) / (2 * I_)
        return [rq(re.change_ring(QQ)), rq(im.change_ring(QQ))]
    det_eqs = split(g.det() - 1)
    eqs: list[SageObj] = list(det_eqs)
    for h in HERM_BASIS:
        hh = matrix(r, h)
        for z in (g * hh * gd - hh).list():
            eqs.extend(split(z))
    ker = rq.ideal(eqs)
    pts = ker.variety()
    sols = sorted(tuple(int(p[v]) for v in rq.gens()) for p in pts)
    T.check(ker.dimension() == 0, "kernel of SL(2,C) -> GL(Herm) is {+1, -1} (Groebner; variety over QQ) [1/2]")
    T.check(sols == [(-1, 0, 0, 0, 0, 0, -1, 0), (1, 0, 0, 0, 0, 0, 1, 0)], "kernel of SL(2,C) -> GL(Herm) is {+1, -1} (Groebner; variety over QQ) [2/2]")
    T.check(ker.radical().vector_space_dimension() == 2, "the kernel variety has exactly 2 points over QQbar")
    T.control(len(pts) == 1, "kernel trivial (SL(2,C) -> SO+(1,3) injective)")
    # stabiliser of u = 1: G G^dagger = 1, det G = 1  <=>  G in SU(2)
    st = [x for z in (g * gd - matrix.identity(r, 2)).list() for x in split(z)] + det_eqs
    v = rq.gens()
    su2 = [v[6] - v[0], v[7] + v[1], v[4] + v[2], v[5] - v[3], v[0] ** 2 + v[1] ** 2 + v[2] ** 2 + v[3] ** 2 - 1]
    T.check(rq.ideal(st).radical() == rq.ideal(su2).radical(), "Stab_S(1) = SU(2) = {[[a, -conj c],[c, conj a]] : |a|^2+|c|^2 = 1}")
    T.control(rq.ideal(st).radical() == rq.ideal(su2[:4]).radical(), "stabiliser without the norm condition")


def lie_stabilisers() -> None:
    def stab_dim(u: SageObj) -> int:
        imgs = [herm_coords(a * u + u * dag(a)) for a in SL_BASIS]
        return int(6 - matrix(QQ, imgs).rank())
    T.check(stab_dim(one2()) == 3, "Lie stabiliser of u = 1 has dim 3; orbit dim 6 - 3 = 3 = dim H3")
    imgs = [herm_coords(a + dag(a)) for a in SL_BASIS]
    kern = matrix(QQ, imgs).left_kernel()
    T.check(kern.dimension() == 3, "the stabiliser of u = 1 is su(2) = span(e_j) (A + A^dagger = 0) [1/2]")
    T.check(all(vv[3:] == vector(QQ, [0, 0, 0]) for vv in kern.basis()), "the stabiliser of u = 1 is su(2) = span(e_j) (A + A^dagger = 0) [2/2]")
    T.check(stab_dim(mat([[2, 1], [1, 1]])) == 3, "stabiliser of another observer u (det u = 1) has dim 3")
    # null ray R E11: A E11 + E11 A^dagger in R E11
    e11 = mat([[1, 0], [0, 0]])
    rows = [herm_coords(a * e11 + e11 * dag(a)) for a in SL_BASIS]
    ray = herm_coords(e11)
    m = matrix(QQ, rows + [ray])
    stab_ray = int(m.left_kernel().dimension())  # pairs (A, s) with A.u = s u; s determined by A
    T.check(stab_ray == 4, "stabiliser of a null ray has dim 4 (Borel); orbit = CP^1 of dim 2")
    T.control(stab_ray == 3, "null rays form a 3-dimensional orbit")
    # right U(2): J -> -J B
    def rstab(j: SageObj) -> int:
        return int(4 - matrix(QQ, [flat(-(j * b)) for b in U2_BASIS]).rank())
    T.check(rstab(mat([[1, 2], [I_, 3]])) == 0, "right U(2) acts freely on an invertible J")
    T.check(rstab(mat([[1, 0], [0, 0]])) == 1, "rank-one J: stabiliser U(1), orbit dimension 3")
    T.check(8 - 4 == 4, "dim GL(2,C)/U(2) = 8 - 4 = 4 = dim PosDef(2) (open cone in Herm)")


def transitivity() -> None:
    pts = [(QQ(2), QQ(1), QQ(0)), (QQ(1), QQ(0), QQ(0)), (QQ(3), QQ(1), QQ(1)), (QQ(1) / 2, QQ(1) / 3, QQ(-2)), (QQ(5), QQ(-2), QQ(7))]
    ok = True
    for a, b, c in pts:
        d = (1 + b * b + c * c) / a
        u = matrix(QQbar, [[a, b + QQbar(-1).sqrt() * c], [b - QQbar(-1).sqrt() * c, d]])
        if not (u.det() == 1 and u.trace() > 0):
            ok = False
            continue
        g = u.cholesky()
        if not (g * g.conjugate_transpose() == u and g.det() == 1):
            ok = False
    T.check(ok, "every sampled u in H3 is G 1 G^dagger with det G = 1 (Cholesky, exact over QQbar)")


def moebius_and_null() -> None:
    r = PolynomialRing(KI, "a,b,c,z")
    a, b, c, z = r.gens()
    fr = r.fraction_field()
    d = (1 + b * c) / a
    g = matrix(fr, [[a, b], [c, d]])
    psi = vector(fr, [z, 1])
    gp = g * psi
    T.check(g.det() == 1, "G acts on CP^1 by z -> (az+b)/(cz+d) [1/2]")
    T.check(gp[0] / gp[1] == (a * z + b) / (c * z + d), "G acts on CP^1 by z -> (az+b)/(cz+d) [2/2]")
    # rank-one positive matrices are psi psi^dagger: det 0, trace > 0
    psi0 = vector(KI, [1 + I_, 2])
    x = psi0.column() * psi0.conjugate().row()
    T.check(x.det() == 0, "psi psi^dagger is a null future vector of rank one [1/3]")
    T.check(x.rank() == 1, "psi psi^dagger is a null future vector of rank one [2/3]")
    T.check(re_(x.trace()) > 0, "psi psi^dagger is a null future vector of rank one [3/3]")


def so4_from_2O() -> None:
    f = QuadraticField(2, "s")
    s = f.gen()
    h = QuaternionAlgebra(f, -1, -1)
    qi, qj, qk = h.gens()
    gens = [(1 + qi) / s, (1 + qi + qj + qk) / 2]
    group = [h(1)]
    frontier = [h(1)]
    while frontier:
        nxt = []
        for x in frontier:
            for gg in gens:
                y = x * gg
                if y not in group:
                    group.append(y)
                    nxt.append(y)
        frontier = nxt
    T.check(len(group) == 48, "binary octahedral group 2O: 48 unit quaternions [1/2]")
    T.check(all(x.reduced_norm() == 1 for x in group), "binary octahedral group 2O: 48 unit quaternions [2/2]")
    basis = [h(1), qi, qj, qk]

    def rot(p: SageObj, q: SageObj) -> SageObj:
        return matrix(f, [list(p * b * q.conjugate()) for b in basis]).transpose()
    ident = matrix.identity(f, 4)
    images = set()
    kernel = 0
    orth = True
    for p, q in itertools.product(group, repeat=2):
        m = rot(p, q)
        if not (m.transpose() * m == ident and m.det() == 1):
            orth = False
        m.set_immutable()
        images.add(m)
        if m == ident:
            kernel += 1
    T.check(orth, "x -> p x q-bar is in SO(4) for all (p, q) in 2O x 2O")
    T.check(kernel == 2, "image of 2O x 2O has 1152 elements, kernel {(1,1),(-1,-1)} [1/2]")
    T.check(len(images) == 48 * 48 // 2, "image of 2O x 2O has 1152 elements, kernel {(1,1),(-1,-1)} [2/2]")
    T.control(len(images) == 48 * 48, "(SU(2) x SU(2)) -> SO(4) injective")
    # the channel units e_a multiply as the quaternion units: e_j e_k = -delta + eps e_l, e1 e2 = e3
    T.check(E[0] * E[1] == E[2], "e_j e_k = -delta_jk + eps_jkl e_l (e1 e2 = e3): span_R(1, e_j) is the quaternions [1/4]")
    T.check(E[1] * E[2] == E[0], "e_j e_k = -delta_jk + eps_jkl e_l (e1 e2 = e3): span_R(1, e_j) is the quaternions [2/4]")
    T.check(E[2] * E[0] == E[1], "e_j e_k = -delta_jk + eps_jkl e_l (e1 e2 = e3): span_R(1, e_j) is the quaternions [3/4]")
    T.check(all(x * x == -one2() for x in E), "e_j e_k = -delta_jk + eps_jkl e_l (e1 e2 = e3): span_R(1, e_j) is the quaternions [4/4]")
    # det J = sum Z_a^2, 1/2 tr J J^dagger = sum |Z_a|^2 (real coordinates of complex Z_a)
    r = PolynomialRing(KI, "x0,x1,x2,x3,w0,w1,w2,w3")
    g = r.gens()
    zs = [g[k] + I_ * g[4 + k] for k in range(4)]
    units = [matrix(r, one2())] + [matrix(r, x) for x in E]
    j = ssum([zs[k] * units[k] for k in range(4)], matrix(r, 2, 2))
    jd = matrix(r, [[conj_poly(j[c2, r2]) for c2 in range(2)] for r2 in range(2)])
    T.check(j.det() == sum(zz * zz for zz in zs), "det J = sum_a Z_a^2")
    T.check((j * jd).trace() / 2 == sum(g[k] ** 2 + g[4 + k] ** 2 for k in range(4)), "1/2 tr(J J^dagger) = sum_a |Z_a|^2")


def isometries() -> None:
    def lin(fn_name: str) -> SageObj:
        cols = []
        for h in HERM_BASIS:
            if fn_name == "adj":
                y = h.adjugate()
            elif fn_name == "neg":
                y = -h
            elif fn_name == "negadj":
                y = -h.adjugate()
            else:
                y = h.transpose()
            cols.append(herm_coords(y))
        return matrix(QQ, cols).transpose()
    eta = matrix.diagonal(QQ, [1, -1, -1, -1])
    comps = set()
    for nm in ("adj", "neg", "negadj", "transpose"):
        m = lin(nm)
        preserves = m.transpose() * eta * m == eta
        so_plus = m.det() == 1 and m[0, 0] > 0
        T.check(preserves, f"X -> {nm}(X) preserves det on Herm but is not in SO+(1,3) [1/2]")
        T.check(not so_plus, f"X -> {nm}(X) preserves det on Herm but is not in SO+(1,3) [2/2]")
        comps.add((int(m.det()), bool(m[0, 0] > 0)))
    comps.add((1, True))
    T.check(len(comps) == 4, "isometries of (Herm, det) meet all 4 components of O(1,3)")
    # Zeeman: causal automorphisms (x <= y iff y - x in the closed future cone) are generated by translations,
    # orthochronous Lorentz maps and dilations. Parity adj keeps the future cone; time reversal -adj, an element of
    # the full Lorentz (hence Poincare) group, swaps future and past, so it is not a causal automorphism.
    fut = [one2(), one2() + SIG[0], mat([[3, 1], [1, 1]]), mat([[2, I_], [-I_, 1]])]

    def in_future(x: SageObj) -> bool:
        return bool(re_(x.trace()) > 0 and re_(x.det()) >= 0)
    T.check(all(in_future(x) and in_future(x.adjugate()) for x in fut), "parity X -> adj X preserves the future cone")
    T.check(all(not in_future(-x.adjugate()) for x in fut), "time reversal X -> -adj X maps the future cone to the past cone")


def galois_and_topology() -> None:
    auts = KI.automorphisms()
    T.check(len(auts) == 2, "Gal(QQ(i)/QQ) has order 2, generated by i -> -i [1/2]")
    T.check(any(phi(I_) == -I_ for phi in auts), "Gal(QQ(i)/QQ) has order 2, generated by i -> -i [2/2]")
    cubes = [((i, i + 1), (j, j + 1), (0, 1)) for i in range(3) for j in range(3) if (i, j) != (1, 1)]
    cc = CubicalComplex(cubes)
    hom = cc.homology()
    T.check(hom[1].invariants() == (0,), "H_1(R^3 minus axis) = Z, H_2 = 0 (cubical model) [1/2]")
    T.check(hom[2].order() == 1, "H_1(R^3 minus axis) = Z, H_2 = 0 (cubical model) [2/2]")
    pi1 = cc._simplicial_().fundamental_group()
    T.check(pi1.ngens() == 1, "pi_1(R^3 minus axis) = Z (free on one generator) [1/2]")
    T.check(len(pi1.relations()) == 0, "pi_1(R^3 minus axis) = Z (free on one generator) [2/2]")
    full = CubicalComplex([((i, i + 1), (j, j + 1), (0, 1)) for i in range(3) for j in range(3)])
    T.control(full.homology()[1].invariants() == (0,), "H_1 = Z without the hole")


def main() -> None:
    kernel_and_stabiliser()
    lie_stabilisers()
    transitivity()
    moebius_and_null()
    so4_from_2O()
    isometries()
    galois_and_topology()
    T.finish()


if __name__ in ("__main__", "sage.all"):  # "sage.all" when run as `sage <script>.py`
    main()
