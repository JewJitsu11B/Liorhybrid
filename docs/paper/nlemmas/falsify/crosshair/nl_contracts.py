"""CrossHair (PEP 316) contracts for the check-script helpers of the n-lemmas paper.

Each `c_*` function feeds bounded symbolic inputs to one helper from the check scripts (imported through
helpers.py, never copied) and returns its output; the `post:` lines state the paper result the helper realises,
written with the independent specifications `spec_*` below (bit masks, no shared code with the helpers).
`pre:` lines bound the inputs so the analysis terminates. "No counterexample within the bound" is numerical-level
support only. Run: python3 run_crosshair.py (this directory). main() evaluates every contract on concrete inputs
that meet its preconditions (so no precondition is vacuous) and checks that loading the helpers printed nothing.
"""
from __future__ import annotations

import hashlib
import inspect
import random
import sys
from collections.abc import Callable, Sequence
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


State4 = tuple[int, ...]
G9 = tuple[int, int, int, int, int, int, int, int, int]  # payoff entries u(a, b) = e[3a + b], a, b < 3
CONF_U: tuple[tuple[int, int], tuple[int, int]] = ((4, -3), (2, 1))  # Definition 8.2, rows Dissent, Conform
WL_LEVELS: tuple[int, int, int] = (1, 2, 3)  # Definition 8.1: Hare < Boar < Stag identified with 1, 2, 3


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
    conf = spec_affine([list(row) for row in CONF_U], a, b)
    weak = spec_affine([[h.wl(p, q) for q in WL_LEVELS] for p in WL_LEVELS], a, b)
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


# ----------------------------------------------------------------------------- concrete evaluation of the contracts

Args = tuple[object, ...]
Fn = Callable[..., object]


def conditions(fn: Fn, kind: str) -> list[str]:
    """The `pre:` or `post:` expressions of fn's docstring, in order."""
    return [ln.strip()[len(kind) + 1:].strip() for ln in (fn.__doc__ or "").splitlines()
            if ln.strip().startswith(kind + ":")]


def canon(v: object) -> str:
    """Order-independent text of a return value or argument (sets sorted), for the pinned digests."""
    if isinstance(v, (set, frozenset)):
        return "{" + ",".join(sorted(canon(e) for e in v)) + "}"
    if isinstance(v, list):
        return "[" + ",".join(canon(e) for e in v) + "]"
    if isinstance(v, tuple):
        return "(" + ",".join(canon(e) for e in v) + ")"
    return repr(v)


def evaluate(fn: Fn, args: Args) -> tuple[list[bool], list[bool], object]:
    """Call fn(*args) and evaluate every pre and post line of its docstring there, as CrossHair's PEP 316 reading does."""
    names = list(inspect.signature(fn).parameters)
    env: dict[str, object] = dict(globals())
    env.update(zip(names, args))
    pre = [eval(c, env) is True for c in conditions(fn, "pre")]  # noqa: S307 - the expressions are this file's own docstrings
    ret = fn(*args)
    env["__return__"] = ret
    post = [eval(c, env) is True for c in conditions(fn, "post")]  # noqa: S307
    return pre, post, ret


def run_cases(fn: Fn, cases: Sequence[Args]) -> tuple[int, int, int, int, str]:
    """(inputs, pre and post lines evaluated, inputs violating a pre line, inputs violating a post line, digest of all
    inputs and returns)."""
    lines = bad_pre = bad_post = 0
    dig = hashlib.sha256()
    for args in cases:
        pre, post, ret = evaluate(fn, args)
        lines += len(pre) + len(post)
        bad_pre += not all(pre)
        bad_post += not all(post)
        dig.update((canon(args) + "->" + canon(ret) + "\n").encode())
    return len(cases), lines, bad_pre, bad_post, dig.hexdigest()[:16]


def selftest_identity(k: int) -> int:
    """Test object for the evaluator (not a contract): the post line is false for every k != 0.

    pre: k >= 0
    post: __return__ == 0
    """
    return k


def lists(alphabet: Sequence[int], max_len: int) -> list[list[int]]:
    return [list(t) for n in range(max_len + 1) for t in product(alphabet, repeat=n)]


def domains(rng: random.Random) -> dict[str, Sequence[Args]]:
    """Concrete inputs inside each contract's preconditions: exhaustive where small, else drawn from rng."""
    sec2: list[Args] = [(ms, k) for k in (1, 2, 3) for ms in lists(range(1 << k), 3)]
    sec2 += [([rng.randrange(8) for _ in range(4)], 3) for _ in range(60)]
    games: list[tuple[int, G9]] = [(2, (a, b, 0, c, d, 0, 0, 0, 0)) for a, b, c, d in product((-1, 0, 1), repeat=4)]
    for _ in range(120):
        v = [rng.randint(-4, 4) for _ in range(9)]
        games.append((rng.choice((2, 3)), (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8])))
    stag: G9 = (2, 2, 2, 0, 3, 3, -2, 1, 4)  # Table 4
    games += [(2, (4, -3, 0, 2, 1, 0, 0, 0, 0)), (3, stag)]
    oy = [(o, r, c) for o in range(8) for r in range(8) if r & ~o == 0 for c in (False, True)]
    farkas: list[Args] = [tuple([0, 0, 1, 0, 0, 1, 1, 1, -1, 0, 0, -1, -1, 0, 0, t0, t1, t2])
                          for t0, t1, t2 in product(range(4), repeat=3)]
    farkas += [tuple([rng.randint(-2, 2) for _ in range(15)] + [rng.randint(0, 3) for _ in range(3)]) for _ in range(150)]
    return {
        "c_lemma25_py": sec2, "c_lemma25_core": sec2, "c_cor26": sec2,
        "c_prop28": [(ms, k, n) for k in (0, 1, 2, 3) for ms in lists(range(1 << k), 3) if ((1 << k) - 1) in ms
                     for n in range(-1, 6)],
        "c_prop213_ring": [(n, t) for n in (2, 3, 4) for t in range(1 << n)],
        "c_def23_sigma": [(n, e, x) for n, e in games for x in range(n)],
        "c_sec8_affine": [(n, e, x, rng.randint(1, 5), rng.randint(-6, 6)) for n, e in games for x in range(n)],
        "c_def23_dilemma": [(n, e) for n, e in games],
        "c_prop83": [(a, b) for a in range(1, 8) for b in range(-9, 10)],
        "c_propC3b": [(nc, [q == 1 for q in qs]) for nc in (2, 3, 4) for qs in lists((0, 1), 5) if qs],
        "c_davenport_cyclic": [(nn, s) for nn in (2, 3, 4) for s in lists(range(nn), 4) if s]
        + [(4, [rng.randrange(4) for _ in range(5)]) for _ in range(40)],
        "c_helly216b_noK": [(n, [rng.randint(-8, 8) for _ in range(n - 1)], rng.randint(1, 4)) for n in (2, 3, 4, 5)
                            for _ in range(60)] + [(3, [1, 1], 2), (2, [0], 1)],
        "c_helly216b_coatoms": [(n, j) for n in range(2, 9) for j in range(n)],
        "c_farkas_sound": farkas,
        "c_oy5_witness": [(k,) for k in range(1, 41)],
        "c_oy5_crit": [(k,) for k in range(1, 61)],
        "c_oy2_step": [(o, r, c) for o, r, c in oy],
        "c_oy2_run": [(o, r, c, [rng.randrange(40) for _ in range(rng.randint(0, 3))]) for o, r, c in oy for _ in range(3)],
        "c_category_preorder": [(one, grd, a, b, rng.randrange(16)) for one in (0, 1) for grd in (0, 1)
                                for a in range(16) for b in range(16)],
    }


# (number of inputs, digest of inputs and returns), recorded from the passing run; the post lines are checked anyway.
PINNED: dict[str, tuple[int, str]] = {
    "c_lemma25_py": (745, "8c5d48c78bf35fcb"),
    "c_lemma25_core": (745, "8c5d48c78bf35fcb"),
    "c_cor26": (745, "8c5d48c78bf35fcb"),
    "c_prop28": (1708, "76e6a92f4d5efc7f"),
    "c_prop213_ring": (28, "440a140e4e4065f1"),
    "c_def23_sigma": (474, "0d3eb22d430f6407"),
    "c_sec8_affine": (474, "db7857238789c5db"),
    "c_def23_dilemma": (203, "c3d0e03e4a4a7eeb"),
    "c_prop83": (133, "390c7ddaa68820d8"),
    "c_propC3b": (186, "b9cae0e4f7199d88"),
    "c_davenport_cyclic": (530, "232685f6e2eeac6a"),
    "c_helly216b_noK": (242, "bb0817d1a3ef3c32"),
    "c_helly216b_coatoms": (35, "979064a3810f85b0"),
    "c_farkas_sound": (214, "4484b42efb17b451"),
    "c_oy5_witness": (40, "3cd0302f91c0c03e"),
    "c_oy5_crit": (60, "bd2f120029a46d57"),
    "c_oy2_step": (54, "d35741fb078d00e4"),
    "c_oy2_run": (162, "0bba1182a54cc230"),
    "c_category_preorder": (1024, "6ef6ce1a4ec3f989"),

}


# ----------------------------------------------------------------------------- concrete smoke run


def classes(rel: Callable[[State4, State4], bool]) -> int:
    """Number of classes of an equivalence relation on {0,1}^4 (-1 if rel is not an equivalence relation)."""
    st = list(product((0, 1), repeat=4))
    if not all(rel(x, x) and all(rel(x, y) == rel(y, x) for y in st) for x in st):
        return -1
    if not all(rel(x, z) for x in st for y in st for z in st if rel(x, y) and rel(y, z)):
        return -1
    return len({frozenset(y for y in st if rel(x, y)) for x in st})


def main() -> None:
    """Spec values by hand, loader checks, then every pre and post line of every contract on concrete inputs."""
    ok = bad = 0

    def chk(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok += cond
        bad += not cond
        if not cond:
            print("FAIL", name)

    chk("loading the helpers printed nothing", h.IMPORT_STDOUT == "")
    # --- loader and type guards (helpers.py)
    chk("type guard rejects a helper of another signature (crit as wl)", not h.is_wl(h.crit))
    chk("type guard rejects a helper of another signature (wl as crit)", not h.is_crit(h.wl))
    chk("loaded defs keep their source provenance", h.crit.__module__ == "srcload_oy_check")
    chk("load_defs runs only imports and the named definitions",
        sorted(h.load_defs("category/check_category.py", ["State", "Regime", "s3", "spec"])) ==
        ["Callable", "Optional", "Regime", "State", "__builtins__", "__name__", "deque", "itertools", "s3", "spec"])
    try:
        h.load_defs("category/check_category.py", ["spec", "no_such_definition"])
        missing_raises = False
    except LookupError:
        missing_raises = True
    chk("load_defs raises LookupError for a missing definition", missing_raises)
    # --- the paper's games (Definition 8.2, Table 4)
    chk("conformity game is Definition 8.2", [list(r) for r in CONF_U] == [[4, -3], [2, 1]])
    chk("weakest-link payoffs are Table 4", [[h.wl(p, q) for q in WL_LEVELS] for p in WL_LEVELS] == [[2, 2, 2], [0, 3, 3], [-2, 1, 4]])
    # --- independent specifications, by hand
    tri = [0b110, 0b101, 0b011]
    chk("spec_rows", spec_rows([0b101, 0], 3) == [{0, 2}, set()])
    chk("spec_ach yes", spec_ach([0b110], 0b010))
    chk("spec_ach no", not spec_ach([0b110], 0b011))
    chk("spec_family of the 3-lemma is the boundary", spec_family(tri, 3) == set(range(7)))
    chk("spec_family of one point", spec_family([0b01], 2) == {0, 1})
    chk("spec_boundary", spec_boundary(2) == {0, 1, 2})
    chk("spec_coatoms", spec_coatoms(3) == {0b110, 0b101, 0b011})
    chk("spec_cond_c on the 3-lemma", spec_cond_c(tri, 3))
    chk("spec_cond_c without a coatom", not spec_cond_c(tri[:2], 3))
    chk("spec_cond_c with K achieved", not spec_cond_c(tri + [0b111], 3))
    chk("spec_maximal", spec_maximal([0b110, 0b100, 0b011]) == {0b110, 0b011})
    chk("spec_deficits_ok on the 3-lemma", spec_deficits_ok(tri, 3))
    chk("spec_deficits_ok with a non-singleton deficit", spec_deficits_ok(tri + [0b001], 3))
    chk("spec_deficits_ok without a coatom", not spec_deficits_ok(tri[:2], 3))
    chk("spec_deficits_ok with an empty deficit", not spec_deficits_ok(tri + [0b111], 3))
    wlg = spec_game(3, (2, 2, 2, 0, 3, 3, -2, 1, 4))
    chk("spec_sigma_def23 weakest link (Prop 8.3(b))", [spec_sigma_def23(wlg, x) for x in range(3)] == [{"safe"}, set(), {"eff"}])
    chk("spec_sigma_def23 conformity (Prop 8.3(a))",
        [spec_sigma_def23([[4, -3], [2, 1]], x) for x in range(2)] == [{"eff"}, {"safe"}])
    chk("spec_sigma_def23 eff and safe", spec_sigma_def23([[1, 0], [0, 0]], 0) == {"eff", "safe"})
    chk("spec_sigma_def23 neither", spec_sigma_def23([[0, 0], [1, 1]], 0) == set())
    chk("spec_dilemma yes", spec_dilemma([{"eff"}, {"safe"}]))
    chk("spec_dilemma: a strategy with both", not spec_dilemma([{"eff", "safe"}, {"safe"}]))
    chk("spec_dilemma: no safe strategy", not spec_dilemma([{"eff"}, set()]))
    chk("spec_dilemma: no eff strategy", not spec_dilemma([set(), {"safe"}]))
    chk("spec_game 3x3", spec_game(3, (1, 2, 3, 4, 5, 6, 7, 8, 9)) == [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    chk("spec_game 2x2", spec_game(2, (1, 2, 3, 4, 5, 6, 7, 8, 9)) == [[1, 2], [4, 5]])
    chk("spec_affine", spec_affine([[1, -2]], 3, 4) == [[7, -2]])
    chk("spec_popcount", [spec_popcount(v) for v in (0, 1, 0b1011)] == [0, 1, 3])
    e: frozenset[int] = frozenset()
    chk("spec_oy_axiom: no consensus, nothing new", spec_oy_axiom((e, e, False), (e, e, True)))
    chk("spec_oy_axiom: consensus needs a new objection", not spec_oy_axiom((e, e, True), (e, e, False)))
    chk("spec_oy_axiom: new unresolved objection", spec_oy_axiom((e, e, True), (frozenset({1}), e, False)))
    chk("spec_oy_axiom: new objection already resolved", not spec_oy_axiom((e, e, True), (frozenset({1}), frozenset({1}), False)))
    chk("spec_oy_axiom: objections never shrink", not spec_oy_axiom((frozenset({1}), e, False), (e, e, False)))
    chk("spec_exh yes", spec_exh((frozenset({1}), frozenset({1}), False)))
    chk("spec_exh no", not spec_exh((frozenset({1, 2}), frozenset({1}), True)))
    chk("spec_mask_set inverts the bit mask", all(sum(1 << i for i in spec_mask_set(m, 4)) == m for m in range(16)))
    chk("spec_mask_set truncates to the width", spec_mask_set(0b10110, 4) == {1, 2})
    # Obj' = 0, 1 or 2 new objections out of 10 (1 + 10 + 45), Res' any subset of Obj', 2 flags; after a consensus
    # some new objection stays unresolved: 2 * (10 * 1 + 45 * 3)
    chk("spec_oy_successors count without consensus", len(spec_oy_successors(0, 0, False)) == 2 * (1 + 10 * 2 + 45 * 4))
    chk("spec_oy_successors count after consensus", len(spec_oy_successors(0, 0, True)) == 2 * (10 * 1 + 45 * 3))
    chk("spec_state is a bijection onto {0,1}^4", sorted(spec_state(b) for b in range(16)) == sorted(product((0, 1), repeat=4)))
    chk("spec_state bit order (S, D, H, g)", spec_state(0b1001) == (1, 0, 0, 1))
    for r, n_cls in (((0, 0), 2), ((0, 1), 5), ((1, 0), 4), ((1, 1), 6)):  # paper, table of the category models
        def rel(x: State4, y: State4, r: tuple[int, int] = r) -> bool:
            return spec_thin_core(r, x, y)
        chk(f"spec_thin_core{r}: {n_cls} isomorphism classes", classes(rel) == n_cls)
    chk("spec_hull_point2", spec_hull_point2([(0, 0), (3, 0), (0, 3)], [0, 1, 2]) == (Fraction(1), Fraction(2)))
    # --- every contract, concretely
    table: dict[str, Fn] = {n: f for n, f in globals().items() if n.startswith("c_") and callable(f)}
    chk("every contract has concrete inputs", sorted(table) == sorted(CONTRACTS))
    chk("19 contracts", len(CONTRACTS) == 19)
    doms = domains(random.Random(20261214))
    chk("domains cover exactly the contracts", sorted(doms) == sorted(CONTRACTS))
    # the evaluator and the class counter on objects with known answers
    chk("evaluator counts lines and violations", run_cases(selftest_identity, [(0,), (2,), (-1,), (5,)])[:4] == (4, 8, 1, 3))
    chk("classes rejects a relation that is not reflexive", classes(lambda x, y: False) == -1)
    chk("classes rejects a relation that is not symmetric", classes(lambda x, y: x <= y) == -1)
    chk("classes rejects a relation that is not transitive", classes(lambda x, y: abs(sum(x) - sum(y)) <= 1) == -1)
    chk("classes of equality", classes(lambda x, y: x == y) == 16)
    for name in CONTRACTS:
        fn = table[name]
        n, lines, bad_pre, bad_post, dig = run_cases(fn, doms[name])
        n_lines = len([ln for ln in (fn.__doc__ or "").splitlines() if ln.strip().startswith(("pre:", "post:"))])
        chk(f"{name}: every pre and post line evaluated on every input", lines == n * n_lines > 0)
        chk(f"{name}: every input meets the pre lines", bad_pre == 0)
        chk(f"{name}: every post line holds", bad_post == 0)
        chk(f"{name}: {n} inputs, digest {dig} as pinned", PINNED.get(name) == (n, dig))
    print(f"PASS {ok} / FAIL {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
