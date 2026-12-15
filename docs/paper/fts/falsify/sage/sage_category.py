"""Sage second implementation: the Category edition's categorical claims, on finite groups and small matrices.

Claims checked (C = Category edition page, M = Matrix edition page):
  Notation (C1, M2): [BG, Set]/(G/H) = [BH, Set]: on G = S4 with H = S3 and H = D8 (all subgroups K <= H), the
    fibre functor X -> p^-1(eH) and induction Y -> G x_H Y are mutually inverse up to isomorphism (explicit maps
    checked bijective and equivariant) and the hom-sets correspond (counts of maps over G/H = counts of H-maps of
    fibres; brute force on S3 > C2, orbit counting on S4).
  Res -| Ind adjunction (C1 Res; the slice equivalence above): Hom_G(G x_H Y, X) = Hom_H(Y, Res X) (counts), and
    Frobenius reciprocity <Ind psi, chi>_G = <psi, Res chi>_H for all irreducible characters (GAP) of
    SL(2,5) > SL(2,3) (binary icosahedral > binary tetrahedral, finite subgroups of SU(2)) and S4 > D8;
    Ind_H^G 1 = permutation character of G/H.
  FdHilb / CPM (C1, C10, M2, M11): cup/cap snake equations (n = 2, 3); |J>> = (J (x) 1)|cup>; the dagger is an
    involutive contravariant functor, monoidal; c(J) = J J^dagger = tr_right |J>><<J| = (id (x) T)|J>><<J|;
    discard after a unitary on the discarded factor = discard (T o U = T); Choi matrices: partial trace, discard
    and congruence are completely positive, the transpose is positive but not CP (negative control);
    essential uniqueness of purification on examples (rank two and rank one).
  Monoidal (C11, M12): (J_A (x) J_B)(J_A (x) J_B)^dag = J_A J_A^dag (x) J_B J_B^dag; tr(X (x) Y) = tr X tr Y;
    det(X (x) Y) = (det X)^2 (det Y)^2 for 2 x 2 (det not multiplicative on (x)).
  Effects (C8, M8): ev(E, rho) = tr(E rho) invariant under rho -> G rho G^dag, E -> G^-dag E G^-1; the condition
    sum E_n = 1 survives exactly for unitary G.
  Bell (C16, M17): rho = 1/4 (1 (x) 1 + sum_j e_j (x) e_j) is the singlet; 2|eps><eps| = sum_a e_a (x) e_a;
    E(a,b) = -a.b; marginals 1/2 1; every deterministic answer sheet gives S = +-2; 2 sqrt 2 attained at the
    stated configuration (b perp b'); |b - b'|^2 + |b + b'|^2 = 4 (so |S| <= 2 sqrt 2).
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH sage sage_category.py
"""
import itertools

from sage.all import (  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    QQ, QQbar, PolynomialRing, SymmetricGroup, libgap, matrix, vector,
)

from sgcommon import I_, KI, SageObj, Tally, all_true, conj_poly, dag, mat, one2, pauli, re_poly

T = Tally(70)   # pinned: checks before finish()'s count check, its self-test included
SIG: list[SageObj] = pauli()
E: list[SageObj] = [-I_ * s for s in SIG]


# ----------------------------------------------------------------------------------------------- finite G-sets
class FinGroup:
    """A finite group as a multiplication table on indices 0..n-1 (index 0 is the identity)."""

    def __init__(self, elements: list[SageObj]) -> None:
        one = elements[0].parent().one()
        els = [one] + [g for g in elements if g != one]
        self.els: list[SageObj] = els
        idx = {g: k for k, g in enumerate(els)}
        self.n: int = len(els)
        self.mul: list[list[int]] = [[idx[a * b] for b in els] for a in els]
        self.inv: list[int] = [idx[a.inverse()] for a in els]
        self.idx: dict[SageObj, int] = idx


class GSet:
    """A finite left G-set: act[g][x] is g.x for group index g and point index x."""

    def __init__(self, grp: FinGroup, act: list[list[int]]) -> None:
        self.grp = grp
        self.act = act
        self.size: int = len(act[0])

    def is_action(self) -> bool:
        g = self.grp
        if any(self.act[0][x] != x for x in range(self.size)):
            return False
        return all(self.act[g.mul[a][b]][x] == self.act[a][self.act[b][x]]
                   for a in range(g.n) for b in range(g.n) for x in range(self.size))

    def stab(self, x: int) -> frozenset[int]:
        return frozenset(a for a in range(self.grp.n) if self.act[a][x] == x)

    def orbit_reps(self) -> list[int]:
        seen: set[int] = set()
        reps = []
        for x in range(self.size):
            if x not in seen:
                reps.append(x)
                seen.update(self.act[a][x] for a in range(self.grp.n))
        return reps


def restrict(x: GSet, h: FinGroup, hsub: list[int]) -> GSet:
    """Res^G_H, where hsub[k] is the G-index of the k-th element of H."""
    return GSet(h, [x.act[hsub[k]] for k in range(h.n)])


def coset_space(g: FinGroup, k: frozenset[int]) -> tuple[GSet, list[frozenset[int]]]:
    cosets: list[frozenset[int]] = []
    for a in range(g.n):
        c = frozenset(g.mul[a][b] for b in k)
        if c not in cosets:
            cosets.append(c)
    pos = {c: i for i, c in enumerate(cosets)}
    act = [[pos[frozenset(g.mul[a][b] for b in c)] for c in cosets] for a in range(g.n)]
    return GSet(g, act), cosets


def induce(g: FinGroup, hsub: list[int], y: GSet) -> tuple[GSet, list[tuple[int, int]], list[int]]:
    """G x_H Y: classes of (g, y) under (g h, y) ~ (g, h.y). Returns the G-set, a representative pair for each class,
    and the projection to G/H given as the class index of [g] in coset_space(g, H)."""
    hset = frozenset(hsub)
    cls: dict[tuple[int, int], int] = {}
    reps: list[tuple[int, int]] = []
    for a in range(g.n):
        for yy in range(y.size):
            if (a, yy) in cls:
                continue
            c = len(reps)
            reps.append((a, yy))
            for k, hg in enumerate(hsub):
                # (a, yy) ~ (a h^-1, h.yy)
                cls[(g.mul[a][g.inv[hg]], y.act[k][yy])] = c
    act = [[cls[(g.mul[x][reps[c][0]], reps[c][1])] for c in range(len(reps))] for x in range(g.n)]
    gh, cosets = coset_space(g, hset)
    proj = [cosets.index(frozenset(g.mul[reps[c][0]][b] for b in hset)) for c in range(len(reps))]
    return GSet(g, act), reps, proj


def count_maps_brute(x: GSet, xp: GSet, over: tuple[list[int], list[int]] | None) -> int:
    """Number of equivariant maps X -> X' (optionally over a base: p' o f = p), by enumerating all functions."""
    n = 0
    for f in itertools.product(range(xp.size), repeat=x.size):
        if over is not None and any(over[1][f[i]] != over[0][i] for i in range(x.size)):
            continue
        if all(f[x.act[a][i]] == xp.act[a][f[i]] for a in range(x.grp.n) for i in range(x.size)):
            n += 1
    return n


def count_maps_orbits(x: GSet, xp: GSet, over: tuple[list[int], list[int]] | None) -> int:
    """Same count by orbits: each orbit representative goes to a point fixed by its stabiliser (same base point)."""
    n = 1
    for r in x.orbit_reps():
        s = x.stab(r)
        ok = [q for q in range(xp.size) if s <= xp.stab(q) and (over is None or over[1][q] == over[0][r])]
        n *= len(ok)
    return n


def fibre(x: GSet, p: list[int], base_pt: int, h: FinGroup, hsub: list[int]) -> tuple[GSet, list[int]]:
    pts = [i for i in range(x.size) if p[i] == base_pt]
    pos = {q: k for k, q in enumerate(pts)}
    act = [[pos[x.act[hsub[k]][q]] for q in pts] for k in range(h.n)]
    return GSet(h, act), pts


def slice_case(gg: SageObj, hh: SageObj, label: str, brute: bool) -> None:
    g = FinGroup(list(gg))
    h = FinGroup(list(hh))
    hsub = [g.idx[gg(e)] for e in h.els]
    hset = frozenset(hsub)
    base, cosets = coset_space(g, hset)
    e_pt = [i for i, c in enumerate(cosets) if 0 in c][0]
    ok_act: list[bool] = [base.is_action()]
    k_subs = [frozenset(g.idx[gg(e)] for e in k) for k in hh.conjugacy_classes_subgroups()]
    ysets = [coset_space(h, frozenset(h.idx[e] for e in k))[0] for k in hh.conjugacy_classes_subgroups()]
    ok_round_y: list[bool] = []
    ok_round_x: list[bool] = []
    ok_hom: list[bool] = []
    ok_adj: list[bool] = []
    for y in ysets + [disjoint(ysets[0], ysets[-1])]:
        ind, reps, proj = induce(g, hsub, y)
        ok_act += [ind.is_action(), y.is_action()]
        # projection equivariant
        ok_act += [all(proj[ind.act[a][c]] == base.act[a][proj[c]] for a in range(g.n) for c in range(ind.size))]
        f0, pts = fibre(ind, proj, e_pt, h, hsub)
        # y -> [1, y] is an H-isomorphism Y -> fibre
        to_f = [pts.index(ind_class(ind, reps, 0, yy, g, hsub, y)) for yy in range(y.size)]
        ok_round_y += [sorted(to_f) == list(range(f0.size)), len(to_f) == f0.size, all(
            to_f[y.act[k][yy]] == f0.act[k][to_f[yy]] for k in range(h.n) for yy in range(y.size))]
        # adjunction counts Hom_G(Ind Y, X) = Hom_H(Y, Res X) for X = G/K, K <= H
        for k in k_subs[:3]:
            xk, _ = coset_space(g, k)
            lhs = count_maps_orbits(ind, xk, None)
            rhs = count_maps_orbits(y, restrict(xk, h, hsub), None)
            ok_adj += [lhs == rhs]
            if brute:
                ok_adj += [lhs == count_maps_brute(ind, xk, None), rhs == count_maps_brute(y, restrict(xk, h, hsub), None)]
    # G-sets over G/H: X = G/K (K <= H) with gK -> gH, and X = G/H x G/L with projection; fibre then induce
    xs: list[tuple[GSet, list[int]]] = []
    for k in k_subs:
        xk, ck = coset_space(g, k)
        xs.append((xk, [cosets.index(frozenset(g.mul[min(c)][b] for b in hset)) for c in ck]))
    for lsub in (k_subs[0], k_subs[-1]):
        xl, _ = coset_space(g, lsub)
        pairs = [(i, j) for i in range(base.size) for j in range(xl.size)]
        act = [[pairs.index((base.act[a][i], xl.act[a][j])) for (i, j) in pairs] for a in range(g.n)]
        xs.append((GSet(g, act), [i for (i, j) in pairs]))
    for x, p in xs:
        ok_act += [x.is_action(), all(p[x.act[a][i]] == base.act[a][p[i]] for a in range(g.n) for i in range(x.size))]
        f0, pts = fibre(x, p, e_pt, h, hsub)
        ind, reps, proj = induce(g, hsub, f0)
        # [g, x0] -> g.x0 is a G-bijection over G/H
        phi = [x.act[reps[c][0]][pts[reps[c][1]]] for c in range(ind.size)]
        ok_round_x += [sorted(phi) == list(range(x.size)), all(
            phi[ind.act[a][c]] == x.act[a][phi[c]] for a in range(g.n) for c in range(ind.size)), all(
            p[phi[c]] == proj[c] for c in range(ind.size))]
    # hom-sets over G/H vs H-maps of fibres
    for (x, p), (xp, pp) in itertools.product(xs[:4], repeat=2):
        over = count_maps_orbits(x, xp, (p, pp))
        fx, _ = fibre(x, p, e_pt, h, hsub)
        fxp, _ = fibre(xp, pp, e_pt, h, hsub)
        hm = count_maps_orbits(fx, fxp, None)
        ok_hom += [over == hm]
        if brute and x.size <= 6 and xp.size <= 6:
            ok_hom += [over == count_maps_brute(x, xp, (p, pp)), hm == count_maps_brute(fx, fxp, None)]
    T.check(all_true(ok_act), f"{label}: all constructed sets are actions and all projections are equivariant")
    T.check(all_true(ok_round_y), f"{label}: fibre(G x_H Y) = Y as H-sets, for every transitive Y and a disjoint union")
    T.check(all_true(ok_round_x), f"{label}: G x_H fibre(X) = X over G/H (explicit equivariant bijection)")
    T.check(all_true(ok_hom), f"{label}: maps over G/H = H-maps between fibres (counts)")
    T.check(all_true(ok_adj), f"{label}: Hom_G(G x_H Y, X) = Hom_H(Y, Res X) (counts)")


def ind_class(ind: GSet, reps: list[tuple[int, int]], a: int, yy: int, g: FinGroup, hsub: list[int], y: GSet) -> int:
    """Class index of the pair (a, yy) in G x_H Y."""
    for c, (ra, ry) in enumerate(reps):
        for k, hg in enumerate(hsub):
            if g.mul[ra][g.inv[hg]] == a and y.act[k][ry] == yy:
                return c
    raise ValueError("pair not found")


def disjoint(y1: GSet, y2: GSet) -> GSet:
    n1 = y1.size
    return GSet(y1.grp, [y1.act[k] + [n1 + q for q in y2.act[k]] for k in range(y1.grp.n)])


def slice_blocks() -> None:
    s3 = SymmetricGroup(3)
    c2 = s3.subgroup([s3("(1,2)")])
    slice_case(s3, c2, "S3 > C2", True)
    s4 = SymmetricGroup(4)
    slice_case(s4, s4.subgroup([s4("(1,2)"), s4("(1,2,3)")]), "S4 > S3", False)
    slice_case(s4, s4.subgroup([s4("(1,2,3,4)"), s4("(1,3)")]), "S4 > D8", False)
    # negative control: the orbit count with the base condition dropped differs from the H-side count
    g = FinGroup(list(s3))
    h = FinGroup(list(c2))
    hsub = [g.idx[s3(e)] for e in h.els]
    base, _ = coset_space(g, frozenset(hsub))
    T.control(count_maps_orbits(base, base, None) == count_maps_orbits(restrict(base, h, hsub), restrict(base, h, hsub), None),
              "Hom_G(G/H, G/H) = Hom_H(Res G/H, Res G/H) (restriction is not an equivalence)")


def frobenius_blocks() -> None:
    for gname, g in (("SL(2,5) > SL(2,3)", libgap.SL(2, 5)), ("S4 > D8", libgap.SymmetricGroup(4))):
        if gname.startswith("SL"):
            hh = libgap.IsomorphicSubgroups(g, libgap.SL(2, 3))[0].Image()
        else:
            hh = libgap.SylowSubgroup(g, 2)
        tg = g.CharacterTable()
        th = hh.CharacterTable()
        ok: list[bool] = []
        diff = False
        idx = int(g.Size()) // int(hh.Size())
        for psi in th.Irr():
            ind = libgap.InducedClassFunction(psi, g)
            for chi in tg.Irr():
                lhs = libgap.ScalarProduct(tg, ind, chi)
                rhs = libgap.ScalarProduct(th, psi, libgap.RestrictedClassFunction(chi, hh))
                ok += [lhs == rhs]
                diff = diff or lhs != rhs * idx
        T.check(all_true(ok), f"{gname}: <Ind psi, chi>_G = <psi, Res chi>_H for all irreducible psi, chi")
        T.check(diff, f"{gname}: negative control (reciprocity with a spurious factor [G:H]) rejected")
        triv = th.Irr()[0]
        T.check(libgap.InducedClassFunction(triv, g) == libgap.PermutationCharacter(g, hh), f"{gname}: Ind 1 = permutation character of G/H")


# ------------------------------------------------------------------------------------------------- FdHilb, CPM
def kron(a: SageObj, b: SageObj) -> SageObj:
    return a.tensor_product(b)


def cup(n: int) -> SageObj:
    return matrix(KI, n * n, 1, [1 if i % (n + 1) == 0 else 0 for i in range(n * n)])


def partial_trace_right(m: SageObj, n: int, k: int) -> SageObj:
    """tr over the second factor of C^n (x) C^k (index i*k + a)."""
    return matrix(m.base_ring(), n, n, [sum(m[i * k + a, j * k + a] for a in range(k)) for i in range(n) for j in range(n)])


def choi(f_name: str, n: int) -> SageObj:
    out = None
    for i, j in itertools.product(range(n), repeat=2):
        eij = matrix(KI, n, n, {(i, j): 1})
        img = apply_map(f_name, eij)
        term = kron(eij, img)
        out = term if out is None else out + term
    assert out is not None
    return out


def apply_map(f_name: str, x: SageObj) -> SageObj:
    g = mat([[1, 2], [I_, 3]])
    if f_name == "ptrace":
        return partial_trace_right(x, 2, 2)
    if f_name == "discard":
        return matrix(KI, 1, 1, [x.trace()])
    if f_name == "congruence":
        return g * x * dag(g)
    return x.transpose()


def fdhilb_blocks() -> None:
    for n in (2, 3):
        c = cup(n)
        idn = matrix.identity(KI, n)
        s1 = kron(dag(c), idn) * kron(idn, c)
        s2 = kron(idn, dag(c)) * kron(c, idn)
        T.check(s1 == idn, f"snake equations for cup/cap on C^{n} [1/2]")
        T.check(s2 == idn, f"snake equations for cup/cap on C^{n} [2/2]")
        T.control(kron(2 * dag(c), idn) * kron(idn, c) == idn, f"snake with a rescaled cap on C^{n}")
    r = PolynomialRing(KI, "a,b,c,d,p,q,s,t")
    v = r.gens()
    j = matrix(r, [[v[0] + I_ * v[4], v[1] + I_ * v[5]], [v[2] + I_ * v[6], v[3] + I_ * v[7]]])
    T.check([re_poly(z) for z in j.list()] + [re_poly(-I_ * z) for z in j.list()] == list(v),
            "the ansatz J is the general complex 2x2 matrix (real parts a..d, imaginary parts p..t)")
    jd = matrix(r, [[conj_poly(j[cc, rr]) for cc in range(2)] for rr in range(2)])
    cupr = matrix(r, cup(2))
    jj = kron(j, matrix.identity(r, 2)) * cupr
    T.check(jj.list() == j.list(), "|J>> = (J (x) 1)|cup> is J flattened row-major (map-state duality)")
    rho = jj * matrix(r, 1, 4, [conj_poly(z) for z in jj.list()])
    T.check(partial_trace_right(rho, 2, 2) == j * jd, "c(J) = J J^dagger = tr_right |J>><<J| = (id (x) T)|J>><<J|")
    T.control(partial_trace_right(rho, 2, 2) == j * j.transpose(), "closure = J J^T")
    # T o U = T: a unitary on the discarded factor is forgotten (symbolic SU(2) element, modulo |a|^2+|b|^2 = 1)
    ru = PolynomialRing(KI, "a,b,c,d,p,q,s,t,u0,u1,u2,u3")
    w = ru.gens()
    uu = matrix(ru, [[w[8] + I_ * w[9], -w[10] + I_ * w[11]], [w[10] + I_ * w[11], w[8] - I_ * w[9]]])
    ud = matrix(ru, [[conj_poly(uu[cc, rr]) for cc in range(2)] for rr in range(2)])
    rho_u = matrix(ru, rho)
    one_u = matrix.identity(ru, 2)
    rotated = kron(one_u, uu) * rho_u * kron(one_u, ud)
    norm = w[8] ** 2 + w[9] ** 2 + w[10] ** 2 + w[11] ** 2
    ideal = ru.ideal([norm - 1])
    diffm = partial_trace_right(rotated, 2, 2) - partial_trace_right(rho_u, 2, 2)
    T.check(all(ideal.reduce(z) == 0 for z in diffm.list()), "T o (1 (x) U) = T for every U in SU(2) (causality on the column factor)")
    jm = matrix(ru, j)
    jmd = matrix(ru, jd)
    T.check(all(ideal.reduce(z) == 0 for z in (jm * uu * ud * jmd - jm * jmd).list()), "c(JU) = c(J) for U in SU(2)")
    # dagger: contravariant, involutive, monoidal (samples)
    a1 = mat([[1, I_], [2, 3 - I_]])
    b1 = mat([[I_, 0], [1, 1 + I_]])
    T.check(dag(a1 * b1) == dag(b1) * dag(a1), "dagger: (AB)^dag = B^dag A^dag, involutive, (A (x) B)^dag = A^dag (x) B^dag [1/3]")
    T.check(dag(dag(a1)) == a1, "dagger: (AB)^dag = B^dag A^dag, involutive, (A (x) B)^dag = A^dag (x) B^dag [2/3]")
    T.check(dag(kron(a1, b1)) == kron(dag(a1), dag(b1)), "dagger: (AB)^dag = B^dag A^dag, involutive, (A (x) B)^dag = A^dag (x) B^dag [3/3]")
    # Choi matrices
    for nm in ("ptrace", "discard", "congruence"):
        dim = 4 if nm == "ptrace" else 2
        ch = choi(nm, dim)
        T.check(ch == dag(ch), f"Choi matrix of {nm} is positive semidefinite (CP) [1/2]")
        T.check(min(ch.change_ring(QQbar).eigenvalues()) >= 0, f"Choi matrix of {nm} is positive semidefinite (CP) [2/2]")
    cht = choi("transpose", 2)
    T.control(min(cht.change_ring(QQbar).eigenvalues()) >= 0, "transpose map is completely positive")
    # essential uniqueness of purification
    jinv = mat([[1, 2], [I_, 3]])
    u = mat([[QQ(3) / 5, 4 * I_ / 5], [4 * I_ / 5, QQ(3) / 5]])
    k = jinv * u
    T.check(u * dag(u) == one2(), "rank 2: c(K) = c(J) gives K = J U with U = J^-1 K unitary [1/4]")
    T.check(k * dag(k) == jinv * dag(jinv), "rank 2: c(K) = c(J) gives K = J U with U = J^-1 K unitary [2/4]")
    T.check(jinv.inverse() * k == u, "rank 2: c(K) = c(J) gives K = J U with U = J^-1 K unitary [3/4]")
    T.check((jinv.inverse() * k) * dag(jinv.inverse() * k) == one2(), "rank 2: c(K) = c(J) gives K = J U with U = J^-1 K unitary [4/4]")
    vv = vector(KI, [1, 1 + I_])
    ok1: list[bool] = []
    for w2 in ([QQ(3) / 5, 4 * I_ / 5], [I_, QQ(0)], [QQ(5) / 13, QQ(12) / 13]):
        wv = vector(KI, w2)
        jr = vv.column() * vector(KI, [1, 0]).row()
        kr = vv.column() * wv.conjugate().row()
        ucomp = mat([[wv[0].conjugate(), wv[1].conjugate()], [-wv[1], wv[0]]])
        ok1 += [kr * dag(kr) == jr * dag(jr), jr * ucomp == kr, ucomp * dag(ucomp) == one2()]
    T.check(all_true(ok1), "rank 1: c(K) = c(J) and K = J U with an explicit unitary U (3 cases)")
    kbad = vv.column() * vector(KI, [1, 1]).row()
    T.control(kbad * dag(kbad) == vv.column() * vector(KI, [1, 0]).row() * dag(vv.column() * vector(KI, [1, 0]).row()),
              "a non-unitarily related K with the same closure")


def monoidal_and_effects() -> None:
    r = PolynomialRing(KI, ["x%d" % k for k in range(16)])
    v = r.gens()
    ja = matrix(r, [[v[0] + I_ * v[1], v[2] + I_ * v[3]], [v[4] + I_ * v[5], v[6] + I_ * v[7]]])
    jb = matrix(r, [[v[8] + I_ * v[9], v[10] + I_ * v[11]], [v[12] + I_ * v[13], v[14] + I_ * v[15]]])

    def dg(m: SageObj) -> SageObj:
        return matrix(r, [[conj_poly(m[cc, rr]) for cc in range(int(m.nrows()))] for rr in range(int(m.ncols()))])
    jab = kron(ja, jb)
    T.check(jab * dg(jab) == kron(ja * dg(ja), jb * dg(jb)), "closure is strict monoidal: c(J_A (x) J_B) = c(J_A) (x) c(J_B)")
    x = ja * dg(ja)
    y = jb * dg(jb)
    T.check(kron(x, y).trace() == x.trace() * y.trace(), "tr(X (x) Y) = tr X tr Y")
    T.check(kron(x, y).det() == x.det() ** 2 * y.det() ** 2, "det(X (x) Y) = (det X)^2 (det Y)^2 for 2 x 2 factors")
    T.control(kron(x, y).det() == x.det() * y.det(), "det multiplicative on (x)")
    # effects
    g = mat([[2, I_], [0, QQ(1) / 2]])
    rho = mat([[2, 1 + I_], [1 - I_, 3]])
    eff = mat([[1, I_], [-I_, 4]])
    gi = g.inverse()
    T.check((dag(gi) * eff * gi * (g * rho * dag(g))).trace() == (eff * rho).trace(), "ev(E, rho) invariant under the contragredient pair")
    T.check(dag(gi) * one2() * gi != one2(), "sum E_n = 1 is moved by a non-unitary G (a boost)")
    u = mat([[QQ(3) / 5, QQ(4) / 5], [QQ(-4) / 5, QQ(3) / 5]])
    T.check(dag(u.inverse()) * one2() * u.inverse() == one2(), "sum E_n = 1 is kept by a unitary G")


def bell_blocks() -> None:
    one = one2()
    rho = (kron(one, one) + sum((kron(e, e) for e in E), matrix(KI, 4, 4))) / 4
    eps = vector(KI, [0, 1, -1, 0])
    epsep = eps.column() * eps.conjugate().row()
    T.check(2 * epsep == kron(one, one) + sum((kron(e, e) for e in E), matrix(KI, 4, 4)), "2|eps><eps| = sum_a e_a (x) e_a")
    T.check(rho == epsep / 2, "rho is the singlet projector (trace 1, pure) [1/3]")
    T.check(rho.trace() == 1, "rho is the singlet projector (trace 1, pure) [2/3]")
    T.check(rho * rho == rho, "rho is the singlet projector (trace 1, pure) [3/3]")
    T.check(partial_trace_right(rho, 2, 2) == one / 2, "marginal is 1/2 1 (fair coin)")
    r = PolynomialRing(KI, "a1,a2,a3,b1,b2,b3")
    a = r.gens()[:3]
    b = r.gens()[3:]
    sg = [matrix(r, s) for s in SIG]
    adot = a[0] * sg[0] + a[1] * sg[1] + a[2] * sg[2]
    bdot = b[0] * sg[0] + b[1] * sg[1] + b[2] * sg[2]
    T.check((kron(adot, bdot) * matrix(r, rho)).trace() == -(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]), "E(a,b) = -a.b")
    T.control((kron(adot, bdot) * matrix(r, rho)).trace() == a[0] * b[0] + a[1] * b[1] + a[2] * b[2], "E(a,b) = +a.b")
    # deterministic answer sheets
    vals = []
    for A, A2, B, B2 in itertools.product((1, -1), repeat=4):
        vals.append(A * B - A * B2 + A2 * B + A2 * B2)
    T.check(sorted(set(vals)) == [-2, 2], "all 16 deterministic answer sheets give S = +-2 [1/2]")
    T.check(len(vals) == 16, "all 16 deterministic answer sheets give S = +-2 [2/2]")
    # Tsirelson at a = z, a' = x, b = (z + x)/sqrt2, b' = (x - z)/sqrt2
    s2 = QQbar(2).sqrt()

    def e_(u: list[SageObj], w: list[SageObj]) -> SageObj:
        return -sum((p * q for p, q in zip(u, w)), QQbar(0))
    az = [QQbar(0), QQbar(0), QQbar(1)]
    ax = [QQbar(1), QQbar(0), QQbar(0)]
    bb = [1 / s2, QQbar(0), 1 / s2]
    bp = [1 / s2, QQbar(0), -1 / s2]
    sval = e_(az, bb) - e_(az, bp) + e_(ax, bb) + e_(ax, bp)
    T.check(abs(sval) == 2 * s2, "|S| = 2 sqrt 2 attained with b perp b' [1/2]")
    T.check(sum(p * q for p, q in zip(bb, bp)) == 0, "|S| = 2 sqrt 2 attained with b perp b' [2/2]")
    rr = PolynomialRing(QQ, "b1,b2,b3,c1,c2,c3")
    bv = rr.gens()[:3]
    cv = rr.gens()[3:]
    lhs = sum((p - q) ** 2 for p, q in zip(bv, cv)) + sum((p + q) ** 2 for p, q in zip(bv, cv))
    T.check(rr.ideal([sum(p * p for p in bv) - 1, sum(q * q for q in cv) - 1]).reduce(lhs - 4) == 0,
            "|b-b'|^2 + |b+b'|^2 = 4 for unit b, b' (so |b-b'| + |b+b'| <= 2 sqrt 2)")


def main() -> None:
    slice_blocks()
    frobenius_blocks()
    fdhilb_blocks()
    monoidal_and_effects()
    bell_blocks()
    T.finish()


if __name__ in ("__main__", "sage.all"):  # "sage.all" when run as `sage <script>.py`
    main()
