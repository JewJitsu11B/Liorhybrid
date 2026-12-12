"""Shared definitions for the Hypothesis falsification suite of the n-lemmas paper.

Every definition mirrors the Lean source it names (defs/NLemma.lean, defs/Agents.lean, oy/Oy.lean) or,
where no Lean form exists, the exact wording of src/paper.py. All arithmetic is exact (int, Fraction).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

# ----------------------------------------------------------------------------- registry and settings

COVERAGE: Counter[str] = Counter()


def cover(key: str) -> None:
    """Record that a non-vacuous case of a property was exercised (reported by run_all.py)."""
    COVERAGE[key] += 1


@dataclass(frozen=True)
class Prop:
    name: str
    location: str
    max_examples: int
    strategy: str
    run: Callable[[], None]


def cfg(max_examples: int) -> settings:
    """Deterministic settings: derandomize=True, no example database, fixed max_examples."""
    return settings(
        max_examples=max_examples,
        derandomize=True,
        database=None,
        deadline=None,
        print_blob=False,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much],
    )


# ----------------------------------------------------------------------------- formal contexts (Definition 2.1)

Sigma = tuple[frozenset[int], ...]  # σ(x) for x = 0, ..., |X|-1 ; K = {0, ..., n-1}


def univ(n: int) -> frozenset[int]:
    return frozenset(range(n))


def achievable(sigma: Sigma, a: frozenset[int]) -> bool:
    """Lean `Achievable σ A := ∃ x, A ⊆ σ x`."""
    return any(a <= s for s in sigma)


def is_nlemma(sigma: Sigma, n: int) -> bool:
    """Lean `IsNLemma σ` (critical infeasibility) with D = Fin n."""
    k = univ(n)
    return (not achievable(sigma, k)) and all(achievable(sigma, k - {i}) for i in k)


def is_nlemma_of(m: int, sigma: Sigma, n: int) -> bool:
    """Lean `IsNLemmaOf m σ := 2 ≤ m ∧ card D = m ∧ IsNLemma σ` with D = Fin n."""
    return 2 <= m and n == m and is_nlemma(sigma, n)


def all_subsets(ground: Iterable[int]) -> list[frozenset[int]]:
    g = sorted(ground)
    return [frozenset(c) for r in range(len(g) + 1) for c in combinations(g, r)]


def family(sigma: Sigma, n: int) -> frozenset[frozenset[int]]:
    """F_σ = {J ⊆ K : J is σ-achievable}, computed by brute force over 2^K."""
    return frozenset(j for j in all_subsets(range(n)) if achievable(sigma, j))


def downset(sets: Iterable[frozenset[int]]) -> frozenset[frozenset[int]]:
    """Down-set of a collection, computed independently of `achievable` (by enumerating subsets of each set)."""
    out: set[frozenset[int]] = set()
    for s in sets:
        out.update(all_subsets(s))
    return frozenset(out)


@st.composite
def contexts(draw: st.DrawFn, min_n: int = 0, max_n: int = 6, max_x: int = 8) -> tuple[int, Sigma]:
    """Random formal context (n, σ): |K| = n, X = range(len σ).

    Three modes so that degenerate cases and n-lemmas both appear: arbitrary σ (including X = ∅, K = ∅,
    σ(x) = ∅, σ(x) = K, repeated rows); 'near' n-lemmas (a random subset of the coatoms plus random proper
    subsets, optionally plus K); and exact n-lemmas (all coatoms plus random proper subsets, shuffled).
    """
    n = draw(st.integers(min_n, max_n))
    k = list(range(n))
    subset: st.SearchStrategy[frozenset[int]] = (
        st.frozensets(st.sampled_from(k), max_size=n) if n > 0 else st.just(frozenset())
    )
    mode = draw(st.sampled_from(["arbitrary", "near", "nlemma"]))
    if mode == "arbitrary":
        rows = draw(st.lists(subset, max_size=max_x))
    else:
        full = univ(n)
        proper = subset.filter(lambda s: s != full)
        extra = draw(st.lists(proper, max_size=max(0, max_x - n)))
        if mode == "near":
            keep = draw(st.lists(st.booleans(), min_size=n, max_size=n))
            rows = [full - {i} for i in k if keep[i]] + extra
            if draw(st.booleans()):
                rows.append(full)
        else:
            rows = [full - {i} for i in k] + extra
        rows = draw(st.permutations(rows)) if rows else rows
    return n, tuple(rows)


# ----------------------------------------------------------------------------- exact convex feasibility

HalfPlane = tuple[Fraction, Fraction, Fraction]  # a1*x + a2*y <= b


def feasible_candidates(cons: Sequence[HalfPlane]) -> bool:
    """Closed half-planes in R^2 have a common point iff one of finitely many candidate points satisfies all.

    Candidates: the origin; on each boundary line its point nearest the origin; the intersection of each pair of
    boundary lines with independent normals. (Pointed nonempty polyhedra have a vertex; otherwise all nonzero
    normals are parallel and the problem is one-dimensional, solved at an endpoint.)
    """
    def ok(x: Fraction, y: Fraction) -> bool:
        return all(a1 * x + a2 * y <= b for a1, a2, b in cons)

    cands: list[tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))]
    nz = [c for c in cons if c[0] != 0 or c[1] != 0]
    for a1, a2, b in nz:
        q = a1 * a1 + a2 * a2
        cands.append((b * a1 / q, b * a2 / q))
    for (a1, a2, b), (c1, c2, d) in combinations(nz, 2):
        det = a1 * c2 - a2 * c1
        if det != 0:
            cands.append(((b * c2 - a2 * d) / det, (a1 * d - b * c1) / det))
    return any(ok(x, y) for x, y in cands)


def feasible_fm(cons: Sequence[HalfPlane]) -> bool:
    """Independent check: Fourier–Motzkin elimination of y, then of x (exact)."""
    pos = [c for c in cons if c[1] > 0]
    neg = [c for c in cons if c[1] < 0]
    one: list[tuple[Fraction, Fraction]] = [(c[0], c[2]) for c in cons if c[1] == 0]
    for a1, a2, b in pos:
        for c1, c2, d in neg:
            # (a1 x + a2 y <= b)/a2 and (c1 x + c2 y <= d)/(-c2): add to cancel y
            one.append((a1 / a2 + c1 / (-c2), b / a2 + d / (-c2)))
    lo: Fraction | None = None
    hi: Fraction | None = None
    for a, b in one:
        if a == 0:
            if b < 0:
                return False
        elif a > 0:
            v = b / a
            hi = v if hi is None or v < hi else hi
        else:
            v = b / a
            lo = v if lo is None or v > lo else lo
    return lo is None or hi is None or lo <= hi


# ----------------------------------------------------------------------------- exact linear algebra over Q

def rank_q(rows: Sequence[Sequence[Fraction | int]]) -> int:
    """Rank over Q by Gaussian elimination with Fractions."""
    m = [[Fraction(v) for v in r] for r in rows if any(v != 0 for v in r)]
    if not m:
        return 0
    ncol = len(m[0])
    rank = 0
    for c in range(ncol):
        piv = next((i for i in range(rank, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        pr = m[rank]
        for i in range(len(m)):
            if i != rank and m[i][c] != 0:
                f = m[i][c] / pr[c]
                m[i] = [x - f * y for x, y in zip(m[i], pr)]
        rank += 1
        if rank == len(m):
            break
    return rank


def rank_sparse(rows: Sequence[dict[int, int]]) -> int:
    """Rank over Q of a sparse integer matrix given as row dictionaries {column: value}."""
    pivots: dict[int, dict[int, Fraction]] = {}
    rank = 0
    for r in rows:
        v: dict[int, Fraction] = {c: Fraction(x) for c, x in r.items() if x != 0}
        while v:
            c = min(v)
            if c in pivots:
                p = pivots[c]
                f = v[c] / p[c]
                for cc, pv in p.items():
                    nv = v.get(cc, Fraction(0)) - f * pv
                    if nv == 0:
                        v.pop(cc, None)
                    else:
                        v[cc] = nv
            else:
                pivots[c] = v
                rank += 1
                break
    return rank


HalfSpace = tuple[tuple[Fraction, ...], Fraction]  # a·x <= b in R^d


def feasible_fm_d(cons: Sequence[HalfSpace], d: int) -> bool:
    """Exact Fourier–Motzkin feasibility of a·x <= b in R^d (closed half-spaces), eliminating the last coordinate."""
    cur: list[HalfSpace] = list(cons)
    for v in range(d - 1, -1, -1):
        pos = [c for c in cur if c[0][v] > 0]
        neg = [c for c in cur if c[0][v] < 0]
        nxt = [c for c in cur if c[0][v] == 0]
        for a, b in pos:
            for c, e in neg:
                p, q = a[v], -c[v]
                nxt.append((tuple(x / p + y / q for x, y in zip(a, c)), b / p + e / q))
        cur = nxt
    return all(b >= 0 for _, b in cur)
