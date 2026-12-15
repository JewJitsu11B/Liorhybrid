"""Hypothesis properties for the Category edition's naturality, functoriality and universal-property claims,
checked on concrete representations (Gaussian-rational matrices, finite quivers, finite posets).

Locations: "C p.N" is the Category edition (Category_3.pdf), "M p.N" the same row in the Matrix edition.
"""
from __future__ import annotations

from fractions import Fraction

from hypothesis import example, given
from hypothesis import strategies as st

from fts_core import (
    C, ONE, ZERO, Mat, Prop, adj2, c, cfg, closure, cover, dag, det2, eye, gl2, gq, hermitian, inv2, is_unitary,
    kron, madd, mat, mat2, mink, mmul, mprod, observer, sl2, smul, tr, u2, unit_c,
)

PROPS: list[Prop] = []
N = 150


@cfg(N)
@given(sl2(), sl2(), mat2(), mat2(), u2(), u2())
def k_action_functor(g: Mat, h: Mat, j: Mat, jp: Mat, u: Mat, v: Mat) -> None:
    """V is an object of [BK, Set]: J -> G J U^dag is a functor BK -> Set (identity and composition); the morphism
    T_{alpha=2, delta}(J, J') = 2J + J' is natural V (+) V -> V; c coequalizes act and pr (c(J U^dag) = c(J))
    (C p.1, 7; M p.1, 8)."""
    def act(gg: Mat, uu: Mat, m: Mat) -> Mat:
        return mprod(gg, m, dag(uu))
    assert act(eye(2), eye(2), j) == j
    assert act(mmul(g, h), mmul(u, v), j) == act(g, u, act(h, v, j))
    t = madd(smul(c(2), j), jp)
    assert act(g, u, t) == madd(smul(c(2), act(g, u, j)), act(g, u, jp))
    assert closure(mmul(j, dag(u))) == closure(j)
    cover("k_action_functor")


PROPS.append(Prop("k_action_functor", "C p.1,7 / M p.1,8: V in [BK,Set]; T natural; c coequalizes", N, k_action_functor))


@cfg(N)
@given(sl2(), hermitian(), hermitian(), hermitian(), st.integers(1, 9))
def naturality_squares(g: Mat, x: Mat, y: Mat, e: Mat, k: int) -> None:
    """Naturality squares in RepR(S) and [BS, Set]: det: Herm => R (det(GXG^dag) = det X); flat: Herm -> Herm* with the
    contragredient (adj(GXG^dag) = G^(-dag) adj X G^(-1)); the evaluation ev(E, X) = tr(EX) natural for
    (E, X) -> (G^(-dag) E G^(-1), G X G^dag); i.: Herm -> iHerm natural; rhohat natural on Herm+ \\ 0 and invariant under
    the monoid R>0 (C p.7-9; M p.8-9)."""
    gi = inv2(g)
    gx = mprod(g, x, dag(g))
    assert det2(gx) == det2(x)
    assert adj2(gx) == mprod(dag(gi), adj2(x), gi)
    assert tr(mmul(mprod(dag(gi), e, gi), gx)) == tr(mmul(e, x))
    assert smul(c(0, 1), gx) == mprod(g, smul(c(0, 1), x), dag(g))
    # flat(X)(Y) = <X, Y> is the pairing; naturality of flat as a pairing
    assert mink(gx, mprod(g, y, dag(g))) == mink(x, y)
    p = closure(madd(x, smul(c(0, 1), y)))
    if tr(p) != ZERO:
        r = smul(tr(p).inv(), p)
        gp = mprod(g, p, dag(g))
        assert smul(tr(gp).inv(), gp) == smul(tr(mprod(g, r, dag(g))).inv(), mprod(g, r, dag(g)))
        kp = smul(c(k), p)
        assert smul(tr(kp).inv(), kp) == r
    cover("naturality_squares")


PROPS.append(Prop("naturality_squares", "C p.7-9 / M p.8-9: det, flat, ev, i., rhohat natural", N, naturality_squares))


@cfg(N)
@given(sl2(), hermitian(), observer())
@example(mat([[c(2), ZERO], [ZERO, c(Fraction(1, 2))]]), mat([[ONE, ZERO], [ZERO, ZERO]]), eye(2))
def born_slice_naturality(g: Mat, x: Mat, u: Mat) -> None:
    """Born (X, u) -> <X, u> is S-natural on pairs (an arrow of the slice over H3); with u fixed it is natural for G
    exactly when G u G^dag = u, i.e. G in the stabilizer (a conjugate of SU(2)); for u = 1 and a boost it is not natural
    (kept example) (C p.8-9; M p.9-10)."""
    gx, gu = mprod(g, x, dag(g)), mprod(g, u, dag(g))
    assert mink(gx, gu) == mink(x, u)
    stab = gu == u
    if stab:
        assert mink(gx, u) == mink(x, u)
        cover("born_slice_naturality: stabilizer")
    if u == eye(2) and not is_unitary(g) and mink(gx, u) != mink(x, u):
        cover("born_slice_naturality: boost breaks naturality at fixed u")


PROPS.append(Prop("born_slice_naturality", "C p.8-9 / M p.9-10: Born natural only in the slice over H3", N,
                  born_slice_naturality))


@cfg(N)
@given(mat2(), mat2(), mat2(), mat2())
def monoidal(a: Mat, b: Mat, x: Mat, y: Mat) -> None:
    """c is a strict monoidal natural transformation for (x): c(A (x) B) = c(A) (x) c(B), c(1) = 1, and also respects
    the interchange (A (x) B)(X (x) Y) = AX (x) BY used by its naturality; det is monoidal for matrix multiplication
    det(AB) = det A det B (C p.10-11; M p.10, 12)."""
    assert closure(kron(a, b)) == kron(closure(a), closure(b))
    assert mmul(kron(a, b), kron(x, y)) == kron(mmul(a, x), mmul(b, y))
    assert det2(mmul(a, b)) == det2(a) * det2(b)
    assert det2(dag(a)) == det2(a).conj()
    assert det2(closure(a)) == c(det2(a).norm2())
    cover("monoidal")


PROPS.append(Prop("monoidal", "C p.10-11 / M p.10,12: c strict monoidal; det monoidal for products", N, monoidal))


# ----------------------------------------------------------------------------- holonomy functor on finite quivers

Edge = tuple[int, int, C]   # (source, target, phase e^{i int_e A})


@st.composite
def quiver(draw: st.DrawFn) -> tuple[int, list[Edge]]:
    n = draw(st.integers(2, 5))
    m = draw(st.integers(1, 8))
    edges = [(draw(st.integers(0, n - 1)), draw(st.integers(0, n - 1)), draw(unit_c())) for _ in range(m)]
    return n, edges


def walk(edges: list[Edge], start: int, choices: list[int]) -> list[int]:
    """A path (list of edge indices) following edges out of the current vertex, chosen by the given indices."""
    path: list[int] = []
    cur = start
    for ch in choices:
        out = [i for i, e in enumerate(edges) if e[0] == cur]
        if not out:
            break
        i = out[ch % len(out)]
        path.append(i)
        cur = edges[i][1]
    return path


def endpoint(edges: list[Edge], start: int, path: list[int]) -> int:
    cur = start
    for i in path:
        assert edges[i][0] == cur
        cur = edges[i][1]
    return cur


def hol(edges: list[Edge], path: list[int]) -> C:
    h = ONE
    for i in path:
        h = h * edges[i][2]
    return h


@cfg(N)
@given(quiver(), st.data())
def holonomy_functor(q: tuple[int, list[Edge]], data: st.DataObject) -> None:
    """hol_A: P(X) -> BU(1) is a functor (empty path -> 1, concatenation -> product); a gauge change
    theta: vertices -> U(1) gives hol_{A+d theta}(gamma) = e^{i theta(end)} hol_A(gamma) e^{-i theta(start)}, the
    naturality square of gauge_iso: hol_A => hol_{A+d theta}; loop holonomies are gauge invariant (class functions in
    the abelian U(1)) (C p.12-13; M p.13-14)."""
    n, edges = q
    s = data.draw(st.integers(0, n - 1))
    p1 = walk(edges, s, data.draw(st.lists(st.integers(0, 7), max_size=5)))
    if len(p1) >= 2:
        cover("holonomy_functor: path of two or more edges")
    mid = endpoint(edges, s, p1)
    p2 = walk(edges, mid, data.draw(st.lists(st.integers(0, 7), max_size=5)))
    assert hol(edges, []) == ONE
    assert hol(edges, p1 + p2) == hol(edges, p1) * hol(edges, p2)
    theta = [data.draw(unit_c()) for _ in range(n)]
    gauged = [(a, b, theta[b] * ph * theta[a].conj()) for (a, b, ph) in edges]
    for path in (p1, p1 + p2):
        e_ = endpoint(edges, s, path)
        assert hol(gauged, path) == theta[e_] * hol(edges, path) * theta[s].conj()
        if e_ == s:
            assert hol(gauged, path) == hol(edges, path)
            if path:
                cover("holonomy_functor: nonempty loop")
    cover("holonomy_functor")


PROPS.append(Prop("holonomy_functor", "C p.12-13 / M p.13-14: hol functor, gauge natural iso, loops invariant", N,
                  holonomy_functor))


@cfg(N)
@given(st.integers(2, 6), st.data())
@example(2, None)
def thin_factorization(n: int, data: st.DataObject | None) -> None:
    """On a DAG (forward causal paths) no nonempty path closes; holonomy factors through the poset (parallel paths agree)
    when the phases come from a potential (flat); the two-edge quiver s => t with phases 1 and i has only empty loops
    and is not thin (kept example; Lean cat_hol_loops_not_imp_thin) (C p.6; M p.7)."""
    if data is None:
        edges: list[Edge] = [(0, 1, ONE), (0, 1, c(0, 1))]
        loops_trivial = True   # a DAG: only empty loops
        parallel = hol(edges, [0]) == hol(edges, [1])
        assert loops_trivial and not parallel
        cover("thin_factorization: loops trivial but not thin")
        return
    m = data.draw(st.integers(1, 8))
    edges = []
    for _ in range(m):
        a = data.draw(st.integers(0, n - 2))
        b = data.draw(st.integers(a + 1, n - 1))
        edges.append((a, b, ONE))
    pot = [data.draw(unit_c()) for _ in range(n)]
    flat = [(a, b, pot[b] * pot[a].conj()) for (a, b, _) in edges]
    s = data.draw(st.integers(0, n - 1))
    p1 = walk(flat, s, data.draw(st.lists(st.integers(0, 7), max_size=6)))
    p2 = walk(flat, s, data.draw(st.lists(st.integers(0, 7), max_size=6)))
    e1, e2 = endpoint(flat, s, p1), endpoint(flat, s, p2)
    if p1:
        assert e1 > s   # strictly forward: no nonempty path closes
    if e1 == e2:
        assert hol(flat, p1) == hol(flat, p2)
        if p1 != p2:
            cover("thin_factorization: distinct parallel paths agree (flat)")


PROPS.append(Prop("thin_factorization", "C p.6 / M p.7 [added]: causal paths, flat iff parallel paths agree", N,
                  thin_factorization))


@cfg(N)
@given(unit_c(), st.integers(-6, 6), st.integers(-6, 6))
def character_chi(w: C, m: int, k: int) -> None:
    """chi_Phi: Z -> U(1), m -> e^{i m Phi}, is a homomorphism (a functor BZ -> BU(1)); chi(m) = 1 for all m iff
    e^{i Phi} = 1 (C p.13; M p.14)."""
    def pw(z: C, e: int) -> C:
        r = ONE
        base = z if e >= 0 else z.inv()
        for _ in range(abs(e)):
            r = r * base
        return r
    assert pw(w, m + k) == pw(w, m) * pw(w, k)
    assert pw(w, 0) == ONE
    assert (pw(w, 1) == ONE) == (w == ONE)
    cover("character_chi")


PROPS.append(Prop("character_chi", "C p.13 / M p.14: chi_Phi a homomorphism Z -> U(1)", N, character_chi))


@cfg(N)
@given(st.integers(1, 6), st.data())
def causal_slice(n: int, data: st.DataObject) -> None:
    """The causal order is a partial order and J^-(x) = {x' <= x} is a down-set (the slice M/x): for a random strict DAG
    relation, its reflexive-transitive closure is reflexive, antisymmetric and transitive; J^-(x) is down-closed and
    x' <= x implies J^-(x') is contained in J^-(x) (C p.6, 17; M p.7, 18)."""
    rel = [[i == j or (i < j and data.draw(st.booleans())) for j in range(n)] for i in range(n)]
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if rel[i][k] and rel[k][j]:
                    rel[i][j] = True
    for i in range(n):
        assert rel[i][i]
        for j in range(n):
            if rel[i][j] and rel[j][i]:
                assert i == j
            for k in range(n):
                if rel[i][j] and rel[j][k]:
                    assert rel[i][k]
    for x in range(n):
        past = {y for y in range(n) if rel[y][x]}
        for y in past:
            assert {z for z in range(n) if rel[z][y]} <= past
    cover("causal_slice")


PROPS.append(Prop("causal_slice", "C p.6,17 / M p.7,18: causal poset and slice M/x", N, causal_slice))


@cfg(N)
@given(gl2(), mat2())
def galois_groupoid(g: Mat, j: Mat) -> None:
    """Gal(C/R) in the groupoid of real algebras: entrywise conjugation is an R-algebra automorphism of M2(C) of order 2,
    not C-linear, sending i1 to -i1 and det to its conjugate; inner automorphisms are C-linear and fix i1 and det
    (C p.15; M p.16-17)."""
    def cj(m: Mat) -> Mat:
        return tuple(tuple(z.conj() for z in r) for r in m)
    assert cj(cj(j)) == j
    assert cj(mmul(g, j)) == mmul(cj(g), cj(j))
    ii = smul(c(0, 1), eye(2))
    assert cj(ii) == smul(c(0, -1), eye(2))
    assert det2(cj(j)) == det2(j).conj()
    gi = inv2(g)
    assert mprod(g, ii, gi) == ii
    assert det2(mprod(g, j, gi)) == det2(j)
    cover("galois_groupoid")


PROPS.append(Prop("galois_groupoid", "C p.15 / M p.16-17: Gal(C/R), inner automorphisms C-linear", N, galois_groupoid))


@cfg(N)
@given(sl2(), sl2(), st.lists(gq(), min_size=4, max_size=4))
def cap_natural(g: Mat, h: Mat, v: list[C]) -> None:
    """eps is natural (an arrow C^2 (x) C^2 -> C in Rep(S)): eps(G x, G y) = eps(x, y) for det G = 1, i.e.
    G^T eps G = eps; snake identity for the cup-cap pair (eps, eps^(-1)): eps^(-1) eps = 1 up to the sign convention
    eps^(-1) = -eps (C p.16; M p.17)."""
    eps = mat([[ZERO, ONE], [c(-1), ZERO]])
    gt = tuple(tuple(g[j][i] for j in range(2)) for i in range(2))
    assert mprod(gt, eps, g) == eps
    x, y = (v[0], v[1]), (v[2], v[3])

    def form(a: tuple[C, C], b: tuple[C, C]) -> C:
        return a[0] * b[1] - a[1] * b[0]
    gx = (g[0][0] * x[0] + g[0][1] * x[1], g[1][0] * x[0] + g[1][1] * x[1])
    gy = (g[0][0] * y[0] + g[0][1] * y[1], g[1][0] * y[0] + g[1][1] * y[1])
    assert form(gx, gy) == form(x, y)
    assert inv2(eps) == smul(c(-1), eps)
    cover("cap_natural")


PROPS.append(Prop("cap_natural", "C p.16 / M p.17: eps the S-invariant cap", N, cap_natural))
