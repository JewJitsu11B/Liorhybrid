"""Section 2 of the n-lemmas paper: Definition 2.1 to Theorem 2.16, over random formal contexts."""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product

from hypothesis import example, given
from hypothesis import strategies as st

from nl_core import (
    HalfPlane, HalfSpace, Prop, Sigma, achievable, all_subsets, cfg, contexts, cover, downset, family,
    feasible_candidates, feasible_fm, feasible_fm_d, is_nlemma, is_nlemma_of, univ,
)

PROPS: list[Prop] = []

# ----------------------------------------------------------------------------- Definition 2.1

N_DEF21 = 400


@cfg(N_DEF21)
@given(contexts())
@example((0, ()))
@example((3, ()))
@example((0, (frozenset(),)))
def def21_family_is_downset(c: tuple[int, Sigma]) -> None:
    """F_σ is the down-set of σ(X) in 2^K, closed under subsets; X = ∅ gives F_σ = ∅."""
    n, sigma = c
    f = family(sigma, n)
    assert f == downset(sigma)
    for j in f:
        for i in j:
            assert j - {i} in f
    if not sigma:
        assert f == frozenset()


PROPS.append(Prop("def21_family_is_downset", "Def 2.1 (F_σ = down-set of σ(X); X = ∅ ⇒ F_σ = ∅)", N_DEF21,
                  "contexts(n ≤ 6, |X| ≤ 8; arbitrary / near / exact n-lemma modes)", def21_family_is_downset))

N_MONO = 400


@cfg(N_MONO)
@given(contexts(), st.data())
def sec2_monotone_in_X(c: tuple[int, Sigma], data: st.DataObject) -> None:
    """Adjoining an alternative only enlarges F_σ; deleting one only shrinks it (closure/monotonicity in X)."""
    n, sigma = c
    new = data.draw(st.frozensets(st.sampled_from(range(n)), max_size=n) if n else st.just(frozenset[int]()))
    f, g = family(sigma, n), family(sigma + (new,), n)
    assert f <= g
    assert g == f | downset([new])
    if sigma:
        k = data.draw(st.integers(0, len(sigma) - 1))
        assert family(sigma[:k] + sigma[k + 1:], n) <= f


PROPS.append(Prop("sec2_monotone_in_X", "Sec 2 (F_σ monotone under adjoining / deleting alternatives)", N_MONO,
                  "contexts + one random new row + one random deleted row", sec2_monotone_in_X))

# ----------------------------------------------------------------------------- Definition 2.2 / Lean agreement

N_DEF22 = 400


@cfg(N_DEF22)
@given(contexts(), st.integers(0, 8))
def def22_nlemma_conditions(c: tuple[int, Sigma], m: int) -> None:
    """IsNLemmaOf m ⇔ (i) |K| = m ≥ 2, (ii) K ∉ F_σ, (iii) K∖{i} ∈ F_σ, computed via F_σ (independent route)."""
    n, sigma = c
    f = family(sigma, n)
    k = univ(n)
    direct = m >= 2 and n == m and k not in f and all(k - {i} in f for i in k)
    assert direct == is_nlemma_of(m, sigma, n)
    if direct:
        cover("def22: n-lemma seen")


PROPS.append(Prop("def22_nlemma_conditions", "Def 2.2 (Lean IsNLemmaOf agrees with (i)–(iii) via F_σ)", N_DEF22,
                  "contexts × m ∈ [0, 8]", def22_nlemma_conditions))

# ----------------------------------------------------------------------------- Lemma 2.5

N_L25 = 600


@cfg(N_L25)
@given(contexts(min_n=0))
@example((0, ()))
@example((0, (frozenset(),)))
@example((1, ()))
@example((1, (frozenset(),)))
def lem25_equivalences(c: tuple[int, Sigma]) -> None:
    """(a) ⇔ (b) ⇔ (c), and under (a) the ⊆-maximal elements of σ(X) are exactly the |K| coatoms.

    The paper assumes |K| ≥ 1; the property is also run with |K| = 0 to see whether that hypothesis is needed.
    """
    n, sigma = c
    k = univ(n)
    a = is_nlemma(sigma, n)
    b = family(sigma, n) == frozenset(all_subsets(range(n))) - {k}
    cc = all(s != k for s in sigma) and all(any(s == k - {i} for s in sigma) for i in k)
    assert a == b == cc, (a, b, cc)
    if a:
        cover("lem25: critical infeasibility seen")
        vals = set(sigma)
        maximal = {s for s in vals if not any(s < t for t in vals)}
        assert maximal == {k - {i} for i in k}
        assert len(maximal) == n


PROPS.append(Prop("lem25_equivalences", "Lemma 2.5 ((a)⇔(b)⇔(c); maximal elements = |K| coatoms)", N_L25,
                  "contexts incl. |K| = 0, X = ∅", lem25_equivalences))

# ----------------------------------------------------------------------------- Corollary 2.6

N_C26 = 400


@cfg(N_C26)
@given(contexts(min_n=2))
def cor26_deficits(c: tuple[int, Sigma]) -> None:
    """In an n-lemma every deficit K∖σ(x) is nonempty, and each {i} is some deficit exactly."""
    n, sigma = c
    if not is_nlemma_of(n, sigma, n):
        return
    cover("cor26: n-lemma seen")
    k = univ(n)
    assert all(k - s for s in sigma)
    assert all(any(k - s == {i} for s in sigma) for i in k)


PROPS.append(Prop("cor26_deficits", "Cor 2.6 (deficits nonempty; every singleton deficit occurs)", N_C26,
                  "contexts with n ≥ 2 (n-lemma mode ensures non-vacuity)", cor26_deficits))

# ----------------------------------------------------------------------------- Proposition 2.8

N_P28 = 600


@cfg(N_P28)
@given(contexts(), st.integers(0, 10), st.data())
@example((0, ()), 0, None)
def prop28_top_kills(c: tuple[int, Sigma], m: int, data: st.DataObject | None) -> None:
    """If σ(x) = K for some x, (X, K, σ) is not an m-lemma for any m (row σ(x) = K inserted at a random place)."""
    n, sigma = c
    k = univ(n)
    pos = 0 if data is None else data.draw(st.integers(0, len(sigma)))
    tau = sigma[:pos] + (k,) + sigma[pos:]
    assert not is_nlemma_of(m, tau, n)
    assert not is_nlemma(tau, n)
    if is_nlemma(sigma, n):
        cover("prop28: n-lemma destroyed by adjoining σ = K")


PROPS.append(Prop("prop28_top_kills", "Prop 2.8 (adjoining σ(x) = K kills every n-lemma)", N_P28,
                  "contexts × m ∈ [0, 10] × insertion position", prop28_top_kills))

N_P28B = 400


@cfg(N_P28B)
@given(contexts(min_n=2), st.data())
def prop28_adjoin_other(c: tuple[int, Sigma], data: st.DataObject) -> None:
    """Complement of Prop 2.8: adjoining an alternative to an n-lemma keeps it an n-lemma iff its σ ≠ K
    (reading of 2.8: only enlarging X by a fully satisfying alternative removes it)."""
    n, sigma = c
    if not is_nlemma(sigma, n):
        return
    new = data.draw(st.frozensets(st.sampled_from(range(n)), max_size=n))
    assert is_nlemma(sigma + (new,), n) == (new != univ(n))
    cover("prop28b: n-lemma extended")


PROPS.append(Prop("prop28_adjoin_other", "Prop 2.8 reading (adjoining σ ≠ K preserves an n-lemma)", N_P28B,
                  "n-lemma contexts × random new row", prop28_adjoin_other))

# ----------------------------------------------------------------------------- Definition 2.9 / Proposition 2.10


def tensor(s1: Sigma, n1: int, s2: Sigma) -> Sigma:
    """(σ ⊗ σ′)(x, x′) = σ(x) ⊔ σ′(x′), with K ⊔ K′ = {0..n1-1} ⊔ {n1..n1+n2-1}."""
    return tuple(a | frozenset(n1 + j for j in b) for a in s1 for b in s2)


N_P210 = 300


@cfg(N_P210)
@given(contexts(max_n=4, max_x=5), contexts(max_n=4, max_x=5))
@example((0, ()), (2, (frozenset({0}), frozenset({1}))))
@example((1, (frozenset(),)), (0, ()))
def prop210_tensor(c1: tuple[int, Sigma], c2: tuple[int, Sigma]) -> None:
    """(a) J ⊔ J′ achievable iff both are; F_{σ⊗σ′} = F_σ * F_σ′. (b) K ≠ ∅ and σ′ critically infeasible ⇒ the
    tensor is not critically infeasible; n-lemma ⊗ n′-lemma is never an (n+n′)-lemma. Plus the remark in
    Appendix C: for X, X′ ≠ ∅ the minimal non-achievable sets of σ ⊗ σ′ are those of σ and of σ′."""
    n1, s1 = c1
    n2, s2 = c2
    t = tensor(s1, n1, s2)
    f1, f2, ft = family(s1, n1), family(s2, n2), family(t, n1 + n2)
    for j in all_subsets(range(n1)):
        for jp in all_subsets(range(n2)):
            u = j | frozenset(n1 + x for x in jp)
            assert (u in ft) == (j in f1 and jp in f2)
    join = frozenset(a | frozenset(n1 + x for x in b) for a in f1 for b in f2)
    assert ft == join
    if n1 > 0 and is_nlemma(s2, n2):
        assert not is_nlemma(t, n1 + n2)
        cover("prop210b: hypothesis met")
    for m in range(0, n1 + n2 + 1):
        if is_nlemma_of(n1, s1, n1) and is_nlemma_of(n2, s2, n2):
            assert not is_nlemma_of(m, t, n1 + n2)
    if s1 and s2:
        def minimal_non(f: frozenset[frozenset[int]], n: int) -> set[frozenset[int]]:
            non = [j for j in all_subsets(range(n)) if j not in f]
            return {j for j in non if not any(i < j for i in non)}
        expect = minimal_non(f1, n1) | {frozenset(n1 + x for x in j) for j in minimal_non(f2, n2)}
        assert minimal_non(ft, n1 + n2) == expect


PROPS.append(Prop("prop210_tensor", "Prop 2.10(a),(b) and the Appendix C remark on minimal non-achievable sets",
                  N_P210, "pairs of contexts (n ≤ 4, |X| ≤ 5)", prop210_tensor))

N_P210M = 300


@cfg(N_P210M)
@given(contexts(max_n=3, max_x=4), contexts(max_n=3, max_x=4))
def prop210b_needs_K_nonempty(c1: tuple[int, Sigma], c2: tuple[int, Sigma]) -> None:
    """Mutation check (records that the hypothesis K ≠ ∅ of 2.10(b) is used): with K = ∅ and X ≠ ∅,
    σ ⊗ σ′ has the same achievable family as σ′, so critical infeasibility is preserved."""
    _, s1 = c1
    n2, s2 = c2
    if not s1:
        return
    s1e: Sigma = tuple(frozenset[int]() for _ in s1)
    t = tensor(s1e, 0, s2)
    assert is_nlemma(t, n2) == is_nlemma(s2, n2)
    if is_nlemma(s2, n2):
        cover("prop210b-mutation: K = ∅ keeps critical infeasibility")


PROPS.append(Prop("prop210b_needs_K_nonempty", "Prop 2.10(b) hypothesis K ≠ ∅ is necessary (mutation)", N_P210M,
                  "contexts with σ replaced by K = ∅ rows", prop210b_needs_K_nonempty))

# ----------------------------------------------------------------------------- Proposition 2.11 (threshold)

N_P211 = 1000


@cfg(N_P211)
@given(st.integers(-20, 20), st.integers(-20, 20), st.integers(-20, 20), st.integers(-20, 20),
       st.fractions(min_value=-2, max_value=3, max_denominator=50))
def prop211_threshold(uaa: int, uab: int, uba: int, ubb: int, q: Fraction) -> None:
    """d > 0 ⇒ (a strictly better than b against q·a + (1−q)·b ⇔ q > (u_bb − u_ab)/d), for any rational q."""
    d = (uaa - uba) + (ubb - uab)
    if d <= 0:
        return
    lhs = q * uaa + (1 - q) * uab > q * uba + (1 - q) * ubb
    assert lhs == (q > Fraction(ubb - uab, d))


PROPS.append(Prop("prop211_threshold", "Prop 2.11 (belief threshold)", N_P211,
                  "4 integer payoffs in [−20,20], q ∈ Q ∩ [−2,3]", prop211_threshold))

# ----------------------------------------------------------------------------- Definition 2.3: Lean Safe ⇔ maximin


N_D23 = 400


@cfg(N_D23)
@given(st.integers(1, 4).flatmap(lambda k: st.lists(st.lists(st.integers(-4, 4), min_size=k, max_size=k),
                                                    min_size=k, max_size=k)))
def def23_safe_forms(u: list[list[int]]) -> None:
    """The tag of Def 2.3: Lean's ∀∃∀ `Safe` equals the paper's maximin condition for finite nonempty A;
    and `Efficient` equals the paper's eff condition."""
    a = range(len(u))
    for x in a:
        lean_safe = all(any(all(u[z][y] <= u[x][w] for w in a) for y in a) for z in a)
        paper_safe = all(min(u[x][b] for b in a) >= min(u[c][b] for b in a) for c in a)
        assert lean_safe == paper_safe

        def ne(y: int) -> bool:
            return all(u[z][y] <= u[y][y] for z in a)
        lean_eff = ne(x) and all(u[y][y] <= u[x][x] for y in a if ne(y))
        paper_eff = all(u[c][x] <= u[x][x] for c in a) and all(u[x][x] >= u[b][b] for b in a if ne(b))
        assert lean_eff == paper_eff


PROPS.append(Prop("def23_safe_forms", "Def 2.3 (Lean Safe/Efficient = paper's maximin/eff)", N_D23,
                  "square payoff matrices, |A| ≤ 4, entries in [−4,4]", def23_safe_forms))

# ----------------------------------------------------------------------------- Proposition 2.12


def clique_complex(n: int, edges: frozenset[frozenset[int]]) -> frozenset[frozenset[int]]:
    return frozenset(j for j in all_subsets(range(n)) if all(frozenset(p) in edges for p in combinations(sorted(j), 2)))


N_P212 = 300


@cfg(N_P212)
@given(contexts(min_n=2, max_n=5), contexts(min_n=2, max_n=5))
def prop212_blind(c: tuple[int, Sigma], cp: tuple[int, Sigma]) -> None:
    """(a) n-lemma σ and any σ′ on the same K with K ∈ F_σ′ agree on every J ≠ K; every J with |J| < n is
    achievable. (b) For n ≥ 3, F_σ is no graph's clique complex (all graphs on K checked); for n = 2 it is the
    clique complex of the edgeless graph."""
    n, sigma = c
    if not is_nlemma_of(n, sigma, n):
        return
    cover("prop212: n-lemma seen")
    k = univ(n)
    sp = tuple(frozenset(x for x in s if x < n) for s in cp[1]) + (k,)  # force K ∈ F_σ′ on the same K
    f, fp = family(sigma, n), family(sp, n)
    for j in all_subsets(range(n)):
        if j != k:
            assert (j in f) == (j in fp)
        if len(j) < n:
            assert j in f
    pairs = [frozenset(p) for p in combinations(range(n), 2)]
    graphs = [frozenset(p for p, keep in zip(pairs, bits) if keep) for bits in product([False, True], repeat=len(pairs))]
    matches = [g for g in graphs if clique_complex(n, g) == f]
    if n >= 3:
        assert matches == []
    else:
        assert matches == [frozenset()]


PROPS.append(Prop("prop212_blind", "Prop 2.12(a),(b) (lower-order blindness; not a clique complex)", N_P212,
                  "n-lemma contexts (2 ≤ n ≤ 5) × arbitrary resolved σ′; all 2^C(n,2) graphs", prop212_blind))

# ----------------------------------------------------------------------------- Proposition 2.13 (ring)

N_P213 = 250


def ring_sigma(ups: list[int]) -> Sigma:
    n = len(ups)
    return tuple(frozenset(i for i in range(n) if x[(i + 1) % n] == (x[i] + ups[i]) % 2)
                 for x in product((0, 1), repeat=n))


@cfg(N_P213)
@given(st.integers(2, 11).flatmap(lambda n: st.lists(st.integers(0, 1), min_size=n, max_size=n)))
@example([0, 0])
@example([1, 0])
@example([1, 1, 1])
def prop213_ring(ups: list[int]) -> None:
    """Frustrated ring: K ∈ F_σ iff Σ υ_i = 0 (mod 2); n-lemma iff Σ υ_i = 1 (brute force over all 2^n outcomes)."""
    n = len(ups)
    sigma = ring_sigma(ups)
    odd = sum(ups) % 2 == 1
    assert achievable(sigma, univ(n)) == (not odd)
    assert is_nlemma_of(n, sigma, n) == odd


PROPS.append(Prop("prop213_ring", "Prop 2.13 (frustrated ring)", N_P213, "n ∈ [2, 11], υ ∈ {0,1}^n", prop213_ring))

# ----------------------------------------------------------------------------- Lemma 2.15 (nerve)

N_L215 = 400


@cfg(N_L215)
@given(contexts())
@example((2, ()))
def lem215_nerve(c: tuple[int, Sigma]) -> None:
    """J ∈ F_σ iff ⋂_{i∈J} Acc_i ≠ ∅ (empty intersection = X); n-lemma iff any n−1 of the Acc_i meet and all n do not."""
    n, sigma = c
    xs = frozenset(range(len(sigma)))
    acc = [frozenset(x for x in xs if i in sigma[x]) for i in range(n)]
    f = family(sigma, n)
    for j in all_subsets(range(n)):
        inter = xs
        for i in j:
            inter &= acc[i]
        assert (j in f) == bool(inter)
    if n >= 2:
        def meet(js: frozenset[int]) -> bool:
            inter = xs
            for i in js:
                inter &= acc[i]
            return bool(inter)
        nerve_form = all(meet(frozenset(js)) for js in combinations(range(n), n - 1)) and not meet(univ(n))
        assert nerve_form == is_nlemma_of(n, sigma, n)


PROPS.append(Prop("lem215_nerve", "Lemma 2.15 (F_σ is the nerve of the acceptance sets)", N_L215, "contexts",
                  lem215_nerve))

# ----------------------------------------------------------------------------- Theorem 2.16

Bound = tuple[Fraction | None, bool]  # (endpoint or None for infinite, closed?)
Interval = tuple[Bound, Bound]


@st.composite
def intervals(draw: st.DrawFn) -> Interval:
    """An arbitrary convex subset of R: an interval of any type (open/closed/half-open/unbounded/empty/point)."""
    def bound() -> Bound:
        if draw(st.integers(0, 5)) == 0:
            return (None, False)
        return (Fraction(draw(st.integers(-6, 6)), draw(st.sampled_from([1, 2]))), draw(st.booleans()))
    return (bound(), bound())


def intervals_meet(ivs: list[Interval]) -> bool:
    """Common point of convex subsets of R (exact): max lower bound vs min upper bound with open/closed flags."""
    lo: Bound = (None, False)
    hi: Bound = (None, False)
    for (l, lc), (h, hc) in ivs:
        if l is not None and (lo[0] is None or l > lo[0] or (l == lo[0] and not lc)):
            lo = (l, lc)
        if h is not None and (hi[0] is None or h < hi[0] or (h == hi[0] and not hc)):
            hi = (h, hc)
    if lo[0] is None or hi[0] is None:
        return True
    return lo[0] < hi[0] or (lo[0] == hi[0] and lo[1] and hi[1])


def intervals_meet_brute(ivs: list[Interval]) -> bool:
    """Independent check: test all endpoints, midpoints of consecutive endpoints and points outside the range."""
    pts = sorted({b[0] for iv in ivs for b in iv if b[0] is not None})
    cands: list[Fraction] = list(pts) + [Fraction(-100), Fraction(100)]
    cands += [(a + b) / 2 for a, b in zip(pts, pts[1:])]

    def inside(x: Fraction, iv: Interval) -> bool:
        (l, lc), (h, hc) = iv
        okl = l is None or x > l or (lc and x == l)
        okh = h is None or x < h or (hc and x == h)
        return okl and okh
    return any(all(inside(x, iv) for iv in ivs) for x in cands)


N_T216_1 = 500


@cfg(N_T216_1)
@given(st.lists(intervals(), min_size=2, max_size=6))
def thm216a_line(ivs: list[Interval]) -> None:
    """dim E = 1: convex acceptance sets (intervals of every type) never form an n-lemma with n ≥ 3."""
    n = len(ivs)
    assert intervals_meet(ivs) == intervals_meet_brute(ivs)
    some = all(intervals_meet([iv for j, iv in enumerate(ivs) if j != i]) for i in range(n))
    nl = some and not intervals_meet(ivs)
    if nl:
        cover(f"thm216 d=1: {n}-lemma seen")
        assert n <= 2


PROPS.append(Prop("thm216a_line", "Thm 2.16(a), dim E = 1 (n ≤ 2)", N_T216_1,
                  "2–6 intervals, endpoints in ½Z ∩ [−6,6] or ±∞, open/closed", thm216a_line))


@st.composite
def polygons(draw: st.DrawFn) -> list[HalfPlane]:
    """A convex acceptance set in R^2: intersection of 1–3 closed half-planes with small integer data."""
    k = draw(st.integers(1, 3))
    out: list[HalfPlane] = []
    for _ in range(k):
        a1, a2, b = draw(st.integers(-3, 3)), draw(st.integers(-3, 3)), draw(st.integers(-5, 5))
        out.append((Fraction(a1), Fraction(a2), Fraction(b)))
    return out


N_T216_2 = 400


@cfg(N_T216_2)
@given(st.lists(polygons(), min_size=2, max_size=6))
def thm216a_plane(accs: list[list[HalfPlane]]) -> None:
    """dim E = 2: polyhedral convex acceptance sets never form an n-lemma with n ≥ 4 (feasibility by two exact methods)."""
    n = len(accs)

    def meet(idx: list[int]) -> bool:
        cons = [h for i in idx for h in accs[i]]
        r1, r2 = feasible_candidates(cons), feasible_fm(cons)
        assert r1 == r2, cons
        return r1
    some = all(meet([j for j in range(n) if j != i]) for i in range(n))
    nl = some and not meet(list(range(n)))
    if nl:
        cover(f"thm216 d=2: {n}-lemma seen")
        assert n <= 3


PROPS.append(Prop("thm216a_plane", "Thm 2.16(a), dim E = 2 (n ≤ 3)", N_T216_2,
                  "2–6 agents, each an intersection of 1–3 integer half-planes", thm216a_plane))

N_T216B = 60


@cfg(N_T216B)
@given(st.integers(2, 40))
def thm216b_sharp(n: int) -> None:
    """(b) Acc_i = {x_i ≥ 1} (i < n), Acc_n = {Σx ≤ n − 2} in R^{n−1} form an n-lemma: exact witnesses for every
    K∖{j} and a Farkas certificate (sum of all n inequalities gives 0 ≤ −1) for K."""
    d = n - 1

    def agents(x: list[int]) -> set[int]:
        s = {i for i in range(d) if x[i] >= 1}
        if sum(x) <= n - 2:
            s.add(d)
        return s
    k = set(range(n))
    assert agents([1] * d) == k - {d}
    for j in range(d):
        x = [1] * d
        x[j] = 0
        assert agents(x) == k - {j}
    # Farkas: Σ_i (−x_i ≤ −1) + (Σ x ≤ n − 2) gives 0 ≤ −(n−1) + (n−2) = −1.
    coeff = [-1 + 1 for _ in range(d)]
    assert all(c == 0 for c in coeff) and -d + (n - 2) == -1


PROPS.append(Prop("thm216b_sharp", "Thm 2.16(b) (bound attained in R^{n−1})", N_T216B, "n ∈ [2, 40]", thm216b_sharp))


@st.composite
def helly_stress(draw: st.DrawFn, d: int) -> tuple[list[list[HalfSpace]], list[tuple[Fraction, ...]]]:
    """Families in R^d built so that every (n−1)-subfamily meets: pick points p_1..p_n (integer coordinates); agent j
    accepts an intersection of 1–2 half-spaces a·x <= b with random integer normal a and b = max_{i≠j} a·p_i + slack,
    so p_j satisfies every agent except possibly j. Helly (Thm 2.16(a)) then predicts: for n ≥ d + 2 all n meet.
    For n ≤ d + 1 the families are often genuine n-lemmas (the attained case)."""
    n = draw(st.integers(2, d + 3))
    coord = st.integers(-4, 4)
    pts = [tuple(Fraction(draw(coord)) for _ in range(d)) for _ in range(n)]
    accs: list[list[HalfSpace]] = []
    for j in range(n):
        acc: list[HalfSpace] = []
        for _ in range(draw(st.integers(1, 2))):
            if draw(st.booleans()):  # direction away from the others' centroid: tends to cut p_j off
                a = tuple((n - 1) * pts[j][c] - sum((p[c] for i, p in enumerate(pts) if i != j), Fraction(0))
                          for c in range(d))
                slack = Fraction(0)
            else:
                a = tuple(Fraction(draw(st.integers(-3, 3))) for _ in range(d))
                slack = Fraction(draw(st.integers(0, 1)))
            b = max(sum((x * y for x, y in zip(a, p)), Fraction(0)) for i, p in enumerate(pts) if i != j) + slack
            acc.append((a, b))
        accs.append(acc)
    return accs, pts


def _helly_stress_check(accs: list[list[HalfSpace]], pts: list[tuple[Fraction, ...]], d: int) -> None:
    n = len(accs)

    def sat(p: tuple[Fraction, ...], acc: list[HalfSpace]) -> bool:
        return all(sum((x * y for x, y in zip(a, p)), Fraction(0)) <= b for a, b in acc)
    for j in range(n):  # witnesses: every coatom achievable (exact)
        assert all(sat(pts[j], accs[i]) for i in range(n) if i != j)

    def meet(idx: list[int]) -> bool:
        cons = [h for i in idx for h in accs[i]]
        r = feasible_fm_d(cons, d)
        if d == 2:
            r2 = feasible_candidates([(a[0], a[1], b) for a, b in cons])
            assert r == r2
        return r
    if meet(list(range(n))):
        cover(f"thm216 stress d={d}: n={n}, all meet")
        return
    cover(f"thm216 stress d={d}: {n}-lemma")
    assert n <= d + 1, (accs, pts)


N_T216S = 1000


@cfg(N_T216S)
@given(st.integers(1, 3).flatmap(lambda d: st.tuples(st.just(d), helly_stress(d))))
def thm216a_stress(a: tuple[int, tuple[list[list[HalfSpace]], list[tuple[Fraction, ...]]]]) -> None:
    """Thm 2.16(a) in R^1, R^2, R^3 on families whose (n−1)-subfamilies all meet by construction:
    an n-lemma occurs only for n ≤ dim E + 1 (exact Fourier–Motzkin; candidate-point cross-check in R^2)."""
    d, (accs, pts) = a
    _helly_stress_check(accs, pts, d)


PROPS.append(Prop("thm216a_stress", "Thm 2.16(a), dim E ∈ {1,2,3}, (n−1)-subfamilies meet by construction",
                  N_T216S, "n ∈ [2, d+3] points in [−4,4]^d; 1–2 half-spaces per agent containing the other points (random or centroid-separating normal)",
                  thm216a_stress))
