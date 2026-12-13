"""CrossHair (PEP 316) contracts for the check-script helpers of the n-lemmas paper.

Each `c_*` function feeds bounded symbolic inputs to one helper from the check scripts (imported through
helpers.py, never copied) and returns its output; the `post:` lines state the paper result the helper realises,
written with the independent specifications `spec_*` below (bit masks, no shared code with the helpers).
`pre:` lines bound the inputs so the analysis terminates. "No counterexample within the bound" is numerical-level
support only. Run: python3 run_crosshair.py (this directory). main() evaluates every contract on concrete inputs
that meet its preconditions (so no precondition is vacuous) and checks that loading the helpers printed nothing.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from itertools import combinations, product

import helpers as h

# ----------------------------------------------------------------------------- independent specifications


def spec_rows(ms: list[int], k: int) -> list[set[int]]:
    """σ(x) as a set, from the bit mask ms[x] over K = {0, ..., k-1}."""
    return [{i for i in range(k) if (m >> i) & 1} for m in ms]


def spec_ach(ms: list[int], j: int) -> bool:
    """J (bit mask) is σ-achievable: J ⊆ σ(x) for some x."""
    return any(j & ~m == 0 for m in ms)


def spec_family(ms: list[int], k: int) -> set[int]:
    return {j for j in range(1 << k) if spec_ach(ms, j)}


def spec_boundary(k: int) -> set[int]:
    """2^K ∖ {K}, the boundary of the simplex on K."""
    return set(range(1 << k)) - {(1 << k) - 1}


def spec_coatoms(k: int) -> set[int]:
    full = (1 << k) - 1
    return {full ^ (1 << i) for i in range(k)}


def spec_cond_c(ms: list[int], k: int) -> bool:
    """Lemma 2.5(c): σ(x) ≠ K for every x, and every coatom K ∖ {i} equals σ(x) for some x."""
    full = (1 << k) - 1
    return all(m != full for m in ms) and all(c in ms for c in spec_coatoms(k))


def spec_maximal(ms: list[int]) -> set[int]:
    """⊆-maximal elements of σ(X)."""
    return {m for m in ms if not any(m != w and m & ~w == 0 for w in ms)}


def spec_deficits_ok(ms: list[int], k: int) -> bool:
    """Corollary 2.6: every deficit K ∖ σ(x) is nonempty and each {i} is the deficit of some x."""
    full = (1 << k) - 1
    return all(full & ~m != 0 for m in ms) and all(any(full & ~m == 1 << i for m in ms) for i in range(k))


def spec_sigma_def23(u: list[list[int]], x: int) -> set[str]:
    """Definition 2.3, read off the text: eff iff (x, x) is a symmetric pure NE with the largest diagonal payoff among
    those; safe iff x is a pure maximin strategy."""
    n = len(u)
    out: set[str] = set()
    nash = [y for y in range(n) if all(u[c][y] <= u[y][y] for c in range(n))]
    if x in nash and all(u[x][x] >= u[b][b] for b in nash):
        out.add("eff")
    mins = [min(u[a]) for a in range(n)]
    if mins[x] == max(mins):
        out.add("safe")
    return out


def spec_dilemma(sig: list[set[str]]) -> bool:
    """Strategic dilemma read as Definition 2.2 with K = {eff, safe}: no strategy has both, some has each."""
    return (not any(s == {"eff", "safe"} for s in sig) and any("eff" in s for s in sig)
            and any("safe" in s for s in sig))


G9 = tuple[int, int, int, int, int, int, int, int, int]  # payoff entries u(a, b) = e[3a + b], a, b < 3


def spec_game(n: int, e: G9) -> list[list[int]]:
    """The n x n payoff matrix u(a, b) = e[3a + b] (n <= 3)."""
    return [[e[3 * a + b] for b in range(n)] for a in range(n)]


def spec_affine(u: list[list[int]], a: int, b: int) -> list[list[int]]:
    return [[a * v + b for v in row] for row in u]


def spec_popcount(v: int) -> int:
    return bin(v).count("1")


def spec_oy_axiom(s0: tuple[frozenset[int], frozenset[int], bool], s1: tuple[frozenset[int], frozenset[int], bool]) -> bool:
    """Generation axiom of Definition Oy.1 for one step."""
    o0, _, c0 = s0
    o1, r1, _ = s1
    return o0 <= o1 and (not c0 or any(o not in r1 for o in o1 - o0))


def spec_exh(s: tuple[frozenset[int], frozenset[int], bool]) -> bool:
    return s[0] <= s[1]


def spec_mask_set(m: int, width: int) -> frozenset[int]:
    return frozenset(i for i in range(width) if (m >> i) & 1)


def spec_oy_successors(obj: int, res: int, con: bool) -> set[tuple[frozenset[int], frozenset[int], bool]]:
    """Restricted successors of (obj, res, con) (bit masks): Obj' = Obj plus at most two objections in 0..9,
    Res ⊆ Res' ⊆ Obj', any flag; kept iff the generation axiom holds (spec_oy_axiom), not built into the enumeration."""
    o0, r0 = spec_mask_set(obj, 10), spec_mask_set(res, 10)
    free = [o for o in range(10) if o not in o0]
    out: set[tuple[frozenset[int], frozenset[int], bool]] = set()
    for size in range(3):
        for add in combinations(free, size):
            o1 = o0 | frozenset(add)
            rest = sorted(o1 - r0)
            for m in range(len(rest) + 1):
                for extra in combinations(rest, m):
                    for f in (False, True):
                        s1 = (o1, r0 | frozenset(extra), f)
                        if spec_oy_axiom((o0, r0, con), s1):
                            out.add(s1)
    return out


def spec_state(bits: int) -> tuple[int, ...]:
    """(S, D, H, g) from a 4-bit mask."""
    return ((bits >> 0) & 1, (bits >> 1) & 1, (bits >> 2) & 1, (bits >> 3) & 1)


def spec_thin_core(r: tuple[int, int], x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    """Isomorphism classes of Th_r as stated in the paper's thin-core results (Lean thin_core_*)."""
    one, grd = r
    s3x, s3y = x[0] + x[1] + x[2], y[0] + y[1] + y[2]
    if one == 0 and grd == 0:
        return x[3] == y[3]
    if one == 0:
        return x[3] == y[3] and (x[3] == 0 or s3x == s3y)
    return x == y or (s3x <= 2 and s3y <= 2 and x[3] == y[3] and (grd == 0 or x[3] == 0 or s3x == s3y))


def spec_hull_point2(p: list[tuple[int, int]], w: list[int]) -> tuple[Fraction, Fraction]:
    """sum_j w_j p_j / sum_j w_j in Q^2 (a point of the hull of the p_j with w_j > 0)."""
    tot = sum(w)
    return (Fraction(sum(wj * pj[0] for wj, pj in zip(w, p)), tot), Fraction(sum(wj * pj[1] for wj, pj in zip(w, p)), tot))


# ----------------------------------------------------------------------------- contracts: Section 2


def c_lemma25_py(ms: list[int], k: int) -> bool:
    """Lemma 2.5 on nlemma_z3.py_is_nlemma: (a) <-> (b) <-> (c), and the maximal elements under (a).

    pre: 1 <= k <= 3
    pre: len(ms) <= 4
    pre: all(0 <= m < (1 << k) for m in ms)
    post: __return__ == spec_cond_c(ms, k)
    post: __return__ == (spec_family(ms, k) == spec_boundary(k))
    post: (not __return__) or spec_maximal(ms) == spec_coatoms(k)
    """
    return h.py_is_nlemma(spec_rows(ms, k), k)


def c_lemma25_core(ms: list[int], k: int) -> bool:
    """Lemma 2.5 (a) <-> (b) on nl_core.is_nlemma and nl_core.family, and agreement with nlemma_z3.py_is_nlemma.

    pre: 1 <= k <= 3
    pre: len(ms) <= 4
    pre: all(0 <= m < (1 << k) for m in ms)
    post: __return__ == (h.core_family(tuple(frozenset(s) for s in spec_rows(ms, k)), k) == frozenset(frozenset(s) for s in spec_rows(sorted(spec_boundary(k)), k)))
    post: __return__ == h.py_is_nlemma(spec_rows(ms, k), k)
    """
    return h.core_is_nlemma(tuple(frozenset(s) for s in spec_rows(ms, k)), k)


def c_cor26(ms: list[int], k: int) -> bool:
    """Corollary 2.6 (deficits) on nlemma_z3.py_is_nlemma.

    pre: 1 <= k <= 3
    pre: len(ms) <= 4
    pre: all(0 <= m < (1 << k) for m in ms)
    post: (not __return__) or spec_deficits_ok(ms, k)
    """
    return h.py_is_nlemma(spec_rows(ms, k), k)


def c_prop28(ms: list[int], k: int, n: int) -> bool:
    """Proposition 2.8: if σ(x) = K for some x, the triple is not an n-lemma for any n (nl_core.is_nlemma_of).

    pre: 0 <= k <= 3
    pre: 1 <= len(ms) <= 4
    pre: all(0 <= m < (1 << k) for m in ms)
    pre: ((1 << k) - 1) in ms
    pre: -1 <= n <= 5
    post: not __return__
    """
    return h.core_is_nlemma_of(n, tuple(frozenset(s) for s in spec_rows(ms, k)), k) or h.py_is_nlemma(spec_rows(ms, k), k)


def c_prop213_ring(n: int, twist: int) -> tuple[bool, bool]:
    """Proposition 2.13 (frustrated ring) on agents_check.is_nlemma / agents_check.family: K ∈ F_σ iff Σ υ_i = 0
    (mod 2), and (X, K, σ) is an n-lemma iff Σ υ_i = 1 (mod 2).

    pre: 2 <= n <= 4
    pre: 0 <= twist < (1 << n)
    post: __return__[0] == (spec_popcount(twist) % 2 == 1)
    post: __return__[1] == (spec_popcount(twist) % 2 == 0)
    """
    ups = [(twist >> i) & 1 for i in range(n)]
    K = list(range(n))
    X = list(product((0, 1), repeat=n))

    def sig(x: tuple[int, ...]) -> set[int]:
        return {i for i in K if x[(i + 1) % n] == (x[i] + ups[i]) % 2}
    return h.agents_is_nlemma(X, K, sig), frozenset(K) in h.agents_family(X, K, sig)


# ----------------------------------------------------------------------------- contracts: Section 8 (games)


def c_def23_sigma(n: int, e: G9, x: int) -> set[str]:
    """Definition 2.3: games_z3.py_sigma agrees with σ_u read off the text.

    pre: 2 <= n <= 3
    pre: all(-4 <= v <= 4 for v in e)
    pre: 0 <= x < n
    post: __return__ == spec_sigma_def23(spec_game(n, e), x)
    """
    return h.py_sigma(spec_game(n, e), x)


def c_sec8_affine(n: int, e: G9, x: int, a: int, b: int) -> set[str]:
    """Section 8: σ_u is invariant under positive affine maps u -> a u + b (a > 0) of the payoffs.

    pre: 2 <= n <= 3
    pre: all(-4 <= v <= 4 for v in e)
    pre: 0 <= x < n
    pre: 1 <= a <= 5
    pre: -6 <= b <= 6
    post: __return__ == h.py_sigma(spec_game(n, e), x)
    """
    return h.py_sigma(spec_affine(spec_game(n, e), a, b), x)


def c_def23_dilemma(n: int, e: G9) -> bool:
    """Definition 2.3: the game is a strategic dilemma iff (A, {eff, safe}, σ_u) is a 2-lemma (nl_core.is_nlemma_of,
    eff = 0, safe = 1), i.e. no strategy is eff and safe, some is eff and some is safe.

    pre: 2 <= n <= 3
    pre: all(-4 <= v <= 4 for v in e)
    post: __return__ == spec_dilemma([spec_sigma_def23(spec_game(n, e), x) for x in range(n)])
    """
    code = {"eff": 0, "safe": 1}
    sig = tuple(frozenset(code[s] for s in h.py_sigma(spec_game(n, e), x)) for x in range(n))
    return h.core_is_nlemma_of(2, sig, 2)


def c_prop83(a: int, b: int) -> tuple[list[set[str]], list[set[str]]]:
    """Proposition 8.3(a),(b), under every positive affine change of payoffs: conformity game σ(Dissent) = {eff},
    σ(Conform) = {safe}; weakest link (games_z3.wl, Hare < Boar < Stag) σ(Hare) = {safe}, σ(Boar) = ∅, σ(Stag) = {eff};
    both strategic dilemmas.

    pre: 1 <= a <= 7
    pre: -9 <= b <= 9
    post: __return__ == ([{"eff"}, {"safe"}], [{"safe"}, set(), {"eff"}])
    post: spec_dilemma(__return__[0]) and spec_dilemma(__return__[1])
    """
    conf = spec_affine([[4, -3], [2, 1]], a, b)
    weak = spec_affine([[h.wl(p, q) for q in (1, 2, 3)] for p in (1, 2, 3)], a, b)
    return [h.py_sigma(conf, x) for x in range(2)], [h.py_sigma(weak, x) for x in range(3)]


# ----------------------------------------------------------------------------- contracts: Appendix C, Theorem 2.16


def c_propC3b(nc: int, quark: list[bool]) -> bool:
    """Proposition C.3(b) on appc_z3.py_minimal: with ch = 1 (quark) or -1 (antiquark) in Z/N_c, (K, R) is
    critically collectively feasible iff K is a quark-antiquark pair, N_c quarks or N_c antiquarks; so |K| <= N_c.

    pre: 2 <= nc <= 4
    pre: 1 <= len(quark) <= 5
    post: __return__ == ((len(quark) == 2 and quark[0] != quark[1]) or (len(quark) == nc and len(set(quark)) == 1))
    post: (not __return__) or len(quark) <= nc
    """
    return h.py_minimal((nc,), [((1 if q else nc - 1),) for q in quark])


def c_davenport_cyclic(nn: int, seq: list[int]) -> bool:
    """Appendix C (Davenport remark): in Z/N every minimal zero-sum sequence has length <= N (D(Z/N) = N).

    pre: 2 <= nn <= 4
    pre: 1 <= len(seq) <= 5
    pre: all(0 <= g < nn for g in seq)
    post: (not __return__) or len(seq) <= nn
    """
    return h.py_minimal((nn,), [(g,) for g in seq])


def c_helly216b_noK(n: int, num: list[int], den: int) -> list[bool]:
    """Theorem 2.16(b) on helly_z3.pacc216b: no point of Q^{n-1} lies in all n sets Acc_i (K is not achievable).

    pre: 2 <= n <= 5
    pre: len(num) == n - 1
    pre: all(-8 <= p <= 8 for p in num)
    pre: 1 <= den <= 4
    post: len(__return__) == n
    post: not all(__return__)
    """
    return h.pacc216b([Fraction(p, den) for p in num], n)


def c_helly216b_coatoms(n: int, j: int) -> list[bool]:
    """Theorem 2.16(b) on helly_z3.pacc216b: every coatom K ∖ {j} is achieved, by x = (1, ..., 1) with x_j = 0 for
    j < n - 1, and by x = (1, ..., 1) for j = n - 1 (index n - 1 is Acc_n).

    pre: 2 <= n <= 8
    pre: 0 <= j < n
    post: __return__ == [i != j for i in range(n)]
    """
    x = [Fraction(0) if c == j else Fraction(1) for c in range(n - 1)]
    return h.pacc216b(x, n)


def c_farkas_sound(px0: int, py0: int, px1: int, py1: int, px2: int, py2: int,
                   ya0: int, yb0: int, ya1: int, yb1: int, ya2: int, yb2: int, z0: int, z1: int, z2: int,
                   t0: int, t1: int, t2: int) -> bool:
    """Theorem 2.16(a) encoding (helly_z3.py_farkas, d = 2, n = 3): a certificate (F) rules out a common point of
    the hulls C_i = conv{p_j : j != i}; q_i = (t_i p_j + (3 - t_i) p_k) / 3 (j < k the two indices != i) is an
    arbitrary point of C_i on the grid of step 1/3.

    pre: -2 <= px0 <= 2 and -2 <= py0 <= 2 and -2 <= px1 <= 2 and -2 <= py1 <= 2 and -2 <= px2 <= 2 and -2 <= py2 <= 2
    pre: -2 <= ya0 <= 2 and -2 <= yb0 <= 2 and -2 <= ya1 <= 2 and -2 <= yb1 <= 2 and -2 <= ya2 <= 2 and -2 <= yb2 <= 2
    pre: -2 <= z0 <= 2 and -2 <= z1 <= 2 and -2 <= z2 <= 2
    pre: 0 <= t0 <= 3 and 0 <= t1 <= 3 and 0 <= t2 <= 3
    post: not (__return__ and spec_hull_point2([(px0, py0), (px1, py1), (px2, py2)], [0, t0, 3 - t0]) == spec_hull_point2([(px0, py0), (px1, py1), (px2, py2)], [t1, 0, 3 - t1]) == spec_hull_point2([(px0, py0), (px1, py1), (px2, py2)], [t2, 3 - t2, 0]))
    """
    P = [[Fraction(px0), Fraction(py0)], [Fraction(px1), Fraction(py1)], [Fraction(px2), Fraction(py2)]]
    Y = [[Fraction(ya0), Fraction(yb0)], [Fraction(ya1), Fraction(yb1)], [Fraction(ya2), Fraction(yb2)]]
    return h.py_farkas(P, Y, [Fraction(z0), Fraction(z1), Fraction(z2)])


# ----------------------------------------------------------------------------- contracts: Appendix Oy


def c_oy5_witness(k: int) -> bool:
    """Proposition Oy.5 (minyan) with oy_z3.py_minyan_witness: K ∈ R (|K| >= 10) and no nonempty proper subset of
    size r is a witness; critically collectively feasible iff |K| = 10.

    pre: 1 <= k <= 40
    post: __return__ == (k == 10)
    """
    return k >= 10 and not any(h.py_minyan_witness(list(range(r)), k) for r in range(1, k))


def c_oy5_crit(k: int) -> bool:
    """Proposition Oy.5 (minyan) on oy_check.crit: critical iff |K| = 10.

    pre: 1 <= k <= 60
    post: __return__ == (k == 10)
    """
    return h.crit(k)


def c_oy2_step(obj: int, res: int, con: bool) -> list[tuple[frozenset[int], frozenset[int], bool]]:
    """Definition Oy.1 / Proposition Oy.2 on oy_check.step_options (one step from Obj ⊆ {0, 1, 2}, the 54 states of oy_check's own exhaustive check): every option
    obeys the generation axiom, (a) Con_t -> not Exh_{t+1}, (b) |Obj_{t+1}| >= |Obj_t| + [Con_t]; and the options are
    exactly the restricted successors (Obj grows by <= 2 inside 0..9, Res ⊆ Res' ⊆ Obj') allowed by the axiom.

    pre: 0 <= obj < 8
    pre: 0 <= res < 8
    pre: res & ~obj == 0
    post: all(spec_oy_axiom((spec_mask_set(obj, 4), spec_mask_set(res, 4), con), s) for s in __return__)
    post: (not con) or not any(spec_exh(s) for s in __return__)
    post: all(len(s[0]) >= spec_popcount(obj) + int(con) for s in __return__)
    post: len(__return__) == len(set(__return__))
    post: set(__return__) == spec_oy_successors(obj, res, con)
    """
    return h.step_options(spec_mask_set(obj, 4), spec_mask_set(res, 4), con)


def c_oy2_run(obj: int, res: int, con: bool, picks: list[int]) -> list[tuple[frozenset[int], frozenset[int], bool]]:
    """Proposition Oy.2 (a), (b) and Corollary Oy.3 along a run of oy_check.step_options (choices `picks`).

    pre: 0 <= obj < 8
    pre: 0 <= res < 8
    pre: res & ~obj == 0
    pre: len(picks) <= 3
    pre: all(p >= 0 for p in picks)
    post: all((not __return__[t][2]) or not spec_exh(__return__[t + 1]) for t in range(len(__return__) - 1))
    post: all(len(__return__[t][0]) >= len(__return__[0][0]) + sum(1 for v in range(t) if __return__[v][2]) for t in range(len(__return__)))
    post: not any(__return__[t][2] and spec_exh(__return__[t]) and __return__[t + 1][2] and spec_exh(__return__[t + 1]) for t in range(len(__return__) - 1))
    """
    hist: list[tuple[frozenset[int], frozenset[int], bool]] = [(spec_mask_set(obj, 3), spec_mask_set(res, 3), con)]
    for p in picks:
        opts = h.step_options(*hist[-1])
        if not opts:
            break
        hist.append(opts[p % len(opts)])
    return hist


# ----------------------------------------------------------------------------- contracts: Section 5 (binary category)


def c_category_preorder(one: int, grd: int, a: int, b: int, c: int) -> tuple[bool, bool, bool]:
    """Definition of Th_r (o <= o' iff Path_r(o, o') nonempty) with Lean reach_iff (Path nonempty iff `spec`):
    check_category.spec must be a preorder, and its isomorphism classes are those of the thin-core results.

    pre: 0 <= one <= 1 and 0 <= grd <= 1
    pre: 0 <= a < 16 and 0 <= b < 16 and 0 <= c < 16
    post: __return__[0]
    post: (not (__return__[1] and h.category_spec((one, grd), spec_state(b), spec_state(c)))) or __return__[2]
    post: (__return__[1] and h.category_spec((one, grd), spec_state(b), spec_state(a))) == spec_thin_core((one, grd), spec_state(a), spec_state(b))
    """
    r = (one, grd)
    x, y, z = spec_state(a), spec_state(b), spec_state(c)
    return h.category_spec(r, x, x), h.category_spec(r, x, y), h.category_spec(r, x, z)


CONTRACTS: list[str] = [name for name in list(globals()) if name.startswith("c_")]


# ----------------------------------------------------------------------------- concrete smoke run


def main() -> None:
    """Evaluate each contract once on concrete inputs meeting its preconditions; check the postconditions by hand."""
    ok = bad = 0

    def chk(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok += cond
        bad += not cond
        if not cond:
            print("FAIL", name)

    chk("loading the helpers printed nothing", h.IMPORT_STDOUT == "")
    tri = [0b110, 0b101, 0b011]
    chk("c_lemma25_py on the 3-lemma", c_lemma25_py(tri, 3) and spec_cond_c(tri, 3))
    chk("c_lemma25_py on a non-n-lemma", not c_lemma25_py([0b111], 3))
    chk("c_lemma25_core on the 3-lemma", c_lemma25_core(tri, 3))
    chk("c_cor26 on the 3-lemma", c_cor26(tri, 3) and spec_deficits_ok(tri, 3))
    chk("c_prop28 with σ(x) = K", not c_prop28(tri + [0b111], 3, 3))
    chk("c_prop213_ring odd twist", c_prop213_ring(3, 0b001) == (True, False))
    chk("c_prop213_ring even twist", c_prop213_ring(4, 0b0011) == (False, True))
    conf: G9 = (4, -3, 0, 2, 1, 0, 0, 0, 0)
    chk("c_def23_sigma conformity Dissent", c_def23_sigma(2, conf, 0) == {"eff"} == spec_sigma_def23(spec_game(2, conf), 0))
    chk("c_sec8_affine conformity Conform", c_sec8_affine(2, conf, 1, 3, -2) == {"safe"})
    chk("c_def23_dilemma conformity", c_def23_dilemma(2, conf))
    chk("c_prop83 at a = 1, b = 0", c_prop83(1, 0) == ([{"eff"}, {"safe"}], [{"safe"}, set(), {"eff"}]))
    chk("c_propC3b three quarks in Z/3", c_propC3b(3, [True, True, True]))
    chk("c_propC3b quark-antiquark pair", c_propC3b(4, [True, False]))
    chk("c_davenport_cyclic (1, 1, 1) in Z/3", c_davenport_cyclic(3, [1, 1, 1]))
    chk("c_helly216b_noK", c_helly216b_noK(3, [1, 1], 1) == [True, True, False])
    chk("c_helly216b_coatoms", c_helly216b_coatoms(4, 1) == [True, False, True, True])
    # triangle (0,0), (1,0), (0,1) with certificate y = ((1,1), (-1,0), (0,-1)), z = (-1, 0, 0): (F) holds
    chk("c_farkas_sound on a valid certificate", c_farkas_sound(0, 0, 1, 0, 0, 1, 1, 1, -1, 0, 0, -1, -1, 0, 0, 1, 1, 1)
        and h.py_farkas([[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
                        [[Fraction(1), Fraction(1)], [Fraction(-1), Fraction(0)], [Fraction(0), Fraction(-1)]],
                        [Fraction(-1), Fraction(0), Fraction(0)]))
    chk("c_oy5_witness k = 10", c_oy5_witness(10) and not c_oy5_witness(11))
    chk("c_oy5_crit k = 10", c_oy5_crit(10) and not c_oy5_crit(9))
    st = c_oy2_step(0b11, 0b01, True)
    chk("c_oy2_step Con state: options exist and none is exhaustive", len(st) > 0 and not any(spec_exh(s) for s in st))
    run = c_oy2_run(0b11, 0b01, True, [5, 7, 11])
    chk("c_oy2_run produces a run of length 4", len(run) == 4)
    chk("c_category_preorder", c_category_preorder(0, 1, 0b0111, 0b0011, 0b1000)[0])
    chk("every contract is exercised above", len(CONTRACTS) == 19)
    print(f"PASS {ok} / FAIL {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
