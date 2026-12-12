"""Appendix C (Propositions C.2–C.5, the Davenport remark) and Lemma 4.4, on random small systems. Exact arithmetic."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product


import sympy
from hypothesis import example, given
from hypothesis import strategies as st

from nl_core import Prop, all_subsets, cfg, cover, rank_q, rank_sparse

PROPS: list[Prop] = []

# ----------------------------------------------------------------------------- SU(N) invariants by weights


@lru_cache(maxsize=None)
def invariant_dim(nc: int, kp: int, km: int) -> int:
    """dim of SU(nc)-invariants in N^{⊗kp} ⊗ N*^{⊗km}.

    SU(nc) is connected, so invariants are the vectors killed by sl(nc, C): weight-zero vectors (index counts of
    quarks minus antiquarks constant over colours) killed by the simple raising operators E_{i,i+1}. On a quark slot
    E_{ij} sends index j to i; on an antiquark slot it sends index i to j with sign −1.
    """
    k = kp + km
    basis = list(product(range(nc), repeat=k))

    def weight(b: tuple[int, ...]) -> tuple[int, ...]:
        w = [0] * nc
        for s, a in enumerate(b):
            w[a] += 1 if s < kp else -1
        return tuple(w)
    zero = [b for b in basis if len(set(weight(b))) == 1]
    if not zero:
        return 0
    col = {b: j for j, b in enumerate(zero)}
    rows: dict[tuple[int, tuple[int, ...]], dict[int, int]] = {}
    for b in zero:
        for i in range(nc - 1):
            for s, a in enumerate(b):
                if s < kp and a == i + 1:
                    nb, sign = b[:s] + (i,) + b[s + 1:], 1
                elif s >= kp and a == i:
                    nb, sign = b[:s] + (i + 1,) + b[s + 1:], -1
                else:
                    continue
                r = rows.setdefault((i, nb), {})
                r[col[b]] = r.get(col[b], 0) + sign
    return len(zero) - rank_sparse(list(rows.values()))


def epsilon_invariant(nc: int) -> bool:
    """ε (as a vector in N^{⊗N}) has weight zero and is killed by every E_{i,i+1}."""
    vec: dict[tuple[int, ...], int] = {}
    for p in permutations(range(nc)):
        inv = sum(1 for a, b in combinations(p, 2) if a > b)
        vec[p] = -1 if inv % 2 else 1
    for i in range(nc - 1):
        out: dict[tuple[int, ...], int] = {}
        for b, c in vec.items():
            for s, a in enumerate(b):
                if a == i + 1:
                    nb = b[:s] + (i,) + b[s + 1:]
                    out[nb] = out.get(nb, 0) + c
        if any(v != 0 for v in out.values()):
            return False
    return True


N_C2 = 120


@cfg(N_C2)
@given(st.integers(2, 4).flatmap(lambda nc: st.tuples(st.just(nc), st.integers(0, 6 if nc < 4 else 5))))
@example((2, 0))
@example((3, 3))
def propC2_fundamentals(a: tuple[int, int]) -> None:
    """C.2(a),(c): N^{⊗k} (and its dual, i.e. k-linear forms) has a nonzero invariant iff N | k; for k = N the
    invariants are the line spanned by ε. (Independent of colour_check.py's Weyl integration: sl(N) weights.)"""
    nc, k = a
    d = invariant_dim(nc, k, 0)
    assert (d > 0) == (k % nc == 0)
    assert (invariant_dim(nc, 0, k) > 0) == (k % nc == 0)
    if k == nc:
        assert d == 1 and epsilon_invariant(nc)


PROPS.append(Prop("propC2_fundamentals", "Prop C.2(a),(c)", N_C2, "N_c ∈ {2,3,4}, k ≤ 6 (≤ 5 for N_c = 4)",
                  propC2_fundamentals))

N_C3A = 150


@cfg(N_C3A)
@given(st.integers(2, 4).flatmap(lambda nc: st.tuples(st.just(nc), st.integers(0, 4), st.integers(0, 4))
                                 .filter(lambda t: t[1] + t[2] <= (6 if nc < 4 else 5))))
@example((2, 1, 1))
@example((3, 0, 3))
def propC3a_singlet(a: tuple[int, int, int]) -> None:
    """C.3(a): N^{⊗k+} ⊗ N*^{⊗k−} contains a singlet iff k+ ≡ k− (mod N)."""
    nc, kp, km = a
    assert (invariant_dim(nc, kp, km) > 0) == ((kp - km) % nc == 0)


PROPS.append(Prop("propC3a_singlet", "Prop C.3(a)", N_C3A, "N_c ∈ {2,3,4}, k+ + k− ≤ 6 (≤ 5 for N_c = 4)",
                  propC3a_singlet))


def crit_feasible(charges: list[int], nc: int) -> bool:
    """Def C.1 with ℛ = zero-sum subsets in Z/N_c (K = indices of `charges`)."""
    k = len(charges)
    if k == 0:
        return False  # Definition C.1 requires K nonempty
    full = frozenset(range(k))

    def zs(j: frozenset[int]) -> bool:
        return sum(charges[i] for i in j) % nc == 0
    return zs(full) and not any(zs(j) for j in all_subsets(range(k)) if j and j != full)


N_C3B = 1500


@cfg(N_C3B)
@given(st.integers(2, 6), st.lists(st.sampled_from([1, -1]), min_size=1, max_size=9))
@example(2, [1, 1])
@example(2, [1, -1])
def propC3b_classify(nc: int, charges: list[int]) -> None:
    """C.3(b): with charges ±1 in Z/N_c, critically collectively feasible iff K is a quark–antiquark pair,
    N_c quarks or N_c antiquarks; in particular |K| ≤ N_c."""
    cf = crit_feasible(charges, nc)
    q, a = charges.count(1), charges.count(-1)
    expect = (q == 1 and a == 1) or (q == nc and a == 0) or (q == 0 and a == nc)
    assert cf == expect, (nc, charges, cf)
    if cf:
        cover("C.3(b): critically feasible cluster")
        assert len(charges) <= nc


PROPS.append(Prop("propC3b_classify", "Prop C.3(b)", N_C3B, "N_c ∈ [2,6], 1–9 constituents with charge ±1",
                  propC3b_classify))

N_DAV = 1500


@cfg(N_DAV)
@given(st.integers(1, 7).flatmap(lambda nc: st.tuples(st.just(nc), st.lists(st.integers(0, nc - 1), min_size=1, max_size=9))))
def davenport_remark(a: tuple[int, list[int]]) -> None:
    """Remark after C.3: a minimal zero-sum sequence over Z/N_c (any charges) has length ≤ N_c (Davenport)."""
    nc, charges = a
    if crit_feasible(charges, nc):
        cover("Davenport: minimal zero-sum seen")
        assert len(charges) <= nc


PROPS.append(Prop("davenport_remark", "Appendix C remark after C.3 (Davenport bound D(Z/N) = N)", N_DAV,
                  "N_c ∈ [1,7], 1–9 charges in Z/N_c", davenport_remark))

# ----------------------------------------------------------------------------- C.4 exchange parity

TRANSP: list[tuple[int, int]] = [(0, 1), (1, 2), (0, 2)]
Constraint = tuple[int, int]  # (index into TRANSP, sign ±1)


def perm_tensor_matrix(nc: int, tau: tuple[int, int]) -> list[list[int]]:
    basis = list(product(range(nc), repeat=3))
    idx = {b: i for i, b in enumerate(basis)}
    d = len(basis)
    m = [[0] * d for _ in range(d)]
    for b in basis:
        nb = list(b)
        nb[tau[0]], nb[tau[1]] = nb[tau[1]], nb[tau[0]]
        m[idx[tuple(nb)]][idx[b]] = 1
    return m


def std_matrix(tau: tuple[int, int]) -> list[list[int]]:
    """S_3 standard representation on {x ∈ Q^3 : Σx = 0}, basis b1 = e1 − e2, b2 = e2 − e3."""
    basis = [(1, -1, 0), (0, 1, -1)]
    cols: list[tuple[int, int]] = []
    for v in basis:
        w = list(v)
        w[tau[0]], w[tau[1]] = w[tau[1]], w[tau[0]]
        cols.append((w[0], w[0] + w[1]))  # coordinates (α, β) with w = α b1 + β b2
    return [[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]]


def block_diag(blocks: list[list[list[int]]]) -> list[list[int]]:
    d = sum(len(b) for b in blocks)
    m = [[0] * d for _ in range(d)]
    o = 0
    for b in blocks:
        for i, r in enumerate(b):
            for j, v in enumerate(r):
                m[o + i][o + j] = v
        o += len(b)
    return m


@lru_cache(maxsize=None)
def rep_matrices(kind: tuple[str, int, int, int]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """kind = ('tensor', N_c, 0, 0) for N_c^{⊗3}, or ('sum', a, b, c) for triv^a ⊕ sgn^b ⊕ std^c
    (every finite-dimensional complex S_3-representation is isomorphic to one of these)."""
    out: list[tuple[tuple[int, ...], ...]] = []
    for tau in TRANSP:
        if kind[0] == "tensor":
            m = perm_tensor_matrix(kind[1], tau)
        else:
            m = block_diag([[[1]]] * kind[1] + [[[-1]]] * kind[2] + [std_matrix(tau)] * kind[3])
        out.append(tuple(tuple(r) for r in m))
    return tuple(out)


@lru_cache(maxsize=None)
def common_dim(kind: tuple[str, int, int, int], cons: frozenset[Constraint]) -> int:
    """dim of {x : ρ(τ)x = s x for every (τ, s) in cons} (exact rank)."""
    mats = rep_matrices(kind)
    d = len(mats[0])
    rows: list[list[Fraction | int]] = []
    for ti, s in cons:
        m = mats[ti]
        for i in range(d):
            rows.append([m[i][j] - (s if i == j else 0) for j in range(d)])
    return d - rank_q(rows) if rows else d


KINDS: st.SearchStrategy[tuple[str, int, int, int]] = st.one_of(
    st.tuples(st.just("tensor"), st.integers(2, 4), st.just(0), st.just(0)),
    st.tuples(st.just("sum"), st.integers(0, 2), st.integers(0, 2), st.integers(0, 2)),
)
CONSTRAINTS: list[Constraint] = [(t, s) for t in range(3) for s in (1, -1)]


N_C4 = 300


@cfg(N_C4)
@given(KINDS, st.frozensets(st.sampled_from(CONSTRAINTS)))
@example(("tensor", 3, 0, 0), frozenset({(0, -1), (1, -1), (2, 1)}))
@example(("sum", 0, 0, 0), frozenset({(0, 1), (1, 1), (2, 1)}))
def propC4_exchange(kind: tuple[str, int, int, int], fam: frozenset[Constraint]) -> None:
    """C.4: (a) constraints on distinct transpositions with opposite signs have no common nonzero x;
    (b) a pairwise-compatible family of ≥ 2 constraints is jointly compatible, so (V∖{0}, K, σ) is never an
    n-lemma with n ≥ 3; (c) on N_c^{⊗3}, distinct transpositions are compatible iff both symmetric, or both
    antisymmetric and N_c ≥ 3."""
    def ok(js: frozenset[Constraint]) -> bool:
        return common_dim(kind, js) > 0
    cl = sorted(fam)
    for c1, c2 in combinations(cl, 2):
        if c1[0] != c2[0] and c1[1] != c2[1]:
            assert not ok(frozenset({c1, c2}))
        if kind[0] == "tensor" and c1[0] != c2[0]:
            expect = (c1[1] == c2[1] == 1) or (c1[1] == c2[1] == -1 and kind[1] >= 3)
            assert ok(frozenset({c1, c2})) == expect
    if len(cl) >= 2 and all(ok(frozenset(p)) for p in combinations(cl, 2)):
        assert ok(fam)
        cover("C.4(b): pairwise compatible family")
    n = len(cl)
    if n >= 3:
        # n-lemma test with X = V ∖ {0}: achievable J iff common eigenspace nonzero (∅ achievable iff V ≠ 0)
        nl = (not ok(fam)) and all(ok(fam - {c}) for c in cl)
        assert not nl


PROPS.append(Prop("propC4_exchange", "Prop C.4(a),(b),(c)", N_C4,
                  "V = N_c^{⊗3} (N_c ∈ {2,3,4}) or triv^a ⊕ sgn^b ⊕ std^c (a,b,c ≤ 2); any subset of the 6 constraints",
                  propC4_exchange))

# ----------------------------------------------------------------------------- C.5 determinant bridge

GQ: st.SearchStrategy[sympy.Expr] = st.builds(
    lambda a, b, c, d: sympy.Rational(a, c) + sympy.I * sympy.Rational(b, d),
    st.integers(-3, 3), st.integers(-3, 3), st.integers(1, 3), st.integers(1, 3))


def mat(rows: int, cols: int) -> st.SearchStrategy[sympy.Matrix]:
    return st.lists(st.lists(GQ, min_size=cols, max_size=cols), min_size=rows, max_size=rows).map(sympy.Matrix)


def ent(m: sympy.MatrixBase, i: int, j: int) -> sympy.Expr:
    e = m[i, j]
    assert isinstance(e, sympy.Expr)
    return e


def zero(e: sympy.Expr) -> bool:
    return bool(sympy.expand(e) == 0)


N_C5 = 80


@cfg(N_C5)
@given(st.integers(1, 4).flatmap(lambda k: mat(k, k)), mat(3, 3), st.integers(3, 5).flatmap(lambda l: mat(3, l)))
def propC5_det_bridge(sq: sympy.Matrix, p3: sympy.Matrix, pl: sympy.Matrix) -> None:
    """C.5(a) det(ΨΨ†) = |det Ψ|²; (b) Leibniz/ε form and det G = 6|⟨ε̂|Ψ•1⊗Ψ•2⊗Ψ•3⟩|²; (c) Cauchy–Binet for 3×ℓ.
    Gaussian-rational entries, exact sympy arithmetic."""
    da = sq.det(method="berkowitz")
    assert zero((sq * sq.H).det(method="berkowitz") - da * sympy.conjugate(da))
    d3 = p3.det(method="berkowitz")
    leib = sympy.S(0)
    for p in permutations(range(3)):
        sgn = -1 if sum(1 for a, b in combinations(p, 2) if a > b) % 2 else 1
        leib += sgn * ent(p3, p[0], 0) * ent(p3, p[1], 1) * ent(p3, p[2], 2)
    assert zero(d3 - leib)
    overlap = leib / sympy.sqrt(6)  # ⟨ε̂| ... ⟩ with ε̂ = ε/√6 real
    g3 = (p3 * p3.H).det(method="berkowitz")
    assert zero(g3 - 6 * overlap * sympy.conjugate(overlap))
    gl = (pl * pl.H).det(method="berkowitz")
    cb = sympy.S(0)
    for cset in combinations(range(pl.shape[1]), 3):
        sub = sympy.Matrix([[ent(pl, i, cset[j]) for j in range(3)] for i in range(3)])
        dsub = sub.det(method="berkowitz")
        cb += dsub * sympy.conjugate(dsub)
    assert zero(gl - cb)


PROPS.append(Prop("propC5_det_bridge", "Prop C.5(a),(b),(c)", N_C5,
                  "Gaussian-rational Ψ (num ∈ [−3,3], den ∈ [1,3]); square 1–4, 3×3, 3×ℓ with ℓ ∈ [3,5]", propC5_det_bridge))

N_C5D = 16


@cfg(N_C5D)
@given(st.tuples(st.integers(0, 1), st.integers(0, 1), st.integers(0, 1)))
def propC5d_diag(v: tuple[int, int, int]) -> None:
    """C.5(d): det G_v ≠ 0 iff v = (0,0,0), with G_v = diag(δ(v)), δ = 1 − v (Def 3.11)."""
    g = sympy.diag(*[1 - x for x in v])
    assert (g.det() != 0) == (v == (0, 0, 0))


PROPS.append(Prop("propC5d_diag", "Prop C.5(d)", N_C5D, "v ∈ {0,1}^3", propC5d_diag))

# ----------------------------------------------------------------------------- Lemma 4.4


@st.composite
def stochastic(draw: st.DrawFn) -> list[list[Fraction]]:
    """Column-stochastic k×k rational matrix: λ·(permutation) + (1−λ)·(random stochastic), λ ∈ {0, ½, 1, random}."""
    k = draw(st.integers(1, 4))
    perm = draw(st.permutations(list(range(k))))
    lam = draw(st.sampled_from([Fraction(0), Fraction(1, 2), Fraction(1), Fraction(draw(st.integers(0, 10)), 10)]))
    cols: list[list[Fraction]] = []
    for j in range(k):
        w = draw(st.lists(st.integers(0, 3), min_size=k, max_size=k))
        if sum(w) == 0:
            w[j] = 1
        s = sum(w)
        cols.append([lam * (1 if perm[j] == i else 0) + (1 - lam) * Fraction(w[i], s) for i in range(k)])
    return [[cols[j][i] for j in range(k)] for i in range(k)]


N_L44 = 400


@cfg(N_L44)
@given(stochastic())
def lem44_stochastic_inverse(w: list[list[Fraction]]) -> None:
    """Lemma 4.4 (Lean form: any finite size): W ≥ 0 column-stochastic with W⁻¹ ≥ 0 ⇒ W is a permutation matrix."""
    k = len(w)
    assert all(sum(w[i][j] for i in range(k)) == 1 for j in range(k))
    m = sympy.Matrix(w)
    if m.det() == 0:
        return
    inv = m.inv()
    if all(bool(ent(inv, i, j) >= 0) for i in range(k) for j in range(k)):
        cover("L4.4: stochastic inverse nonnegative")
        assert all(x in (0, 1) for r in w for x in r)


PROPS.append(Prop("lem44_stochastic_inverse", "Lemma 4.4 (first sentence)", N_L44,
                  "k ≤ 4; mixtures of a permutation and a random stochastic matrix", lem44_stochastic_inverse))
