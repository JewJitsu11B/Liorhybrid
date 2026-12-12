"""Sage second implementation: Davenport constants and critical zero-sum objects (Appendix C).

Paper locations checked (docs/paper/nlemmas/src/paper.py):
  After Prop. C.3 / Coda  Dav(Z/N) = N, attained by N equal charges 1.
  Proposition C.3(b)  with charges +1 (quark), -1 (antiquark) in Z/N_c, (K, R) is critically collectively feasible
                      iff K is a quark-antiquark pair, N_c quarks or N_c antiquarks; |K| <= N_c.
  Open question (App. C) ord(Zs_Y) = Dav(Y), and ord(Zs_{Y+Y'}) >= ord(Zs_Y) + ord(Zs_Y') - 1.
Dav(G) is computed by brute force from the definition (longest zero-sum-free sequence + 1) over Sage's
AdditiveAbelianGroup elements, and independently (small groups) as the longest minimal zero-sum sequence.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_davenport.py
"""
import itertools
import sys
from typing import Any

from sage.all import AdditiveAbelianGroup  # pyright: ignore[reportMissingImports]  # sage ships no stubs

PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


def table(invariants: list[int]) -> tuple[list[Any], list[list[int]], int]:
    """Elements of the abelian group with these invariants, its addition table (by index), index of 0."""
    G = AdditiveAbelianGroup(invariants)
    els = list(G)
    idx = {e: k for k, e in enumerate(els)}
    add = [[idx[a + b] for b in els] for a in els]
    return els, add, idx[G.zero()]


def longest_zero_sum_free(invariants: list[int]) -> int:
    """Max length of a sequence (multiset) over G with no nonempty zero-sum subsequence (DFS on subset sums)."""
    els, add, z = table(invariants)
    n = len(els)
    nonzero = [k for k in range(n) if k != z]
    best = 0

    def dfs(start: int, sums: frozenset[int], length: int) -> None:
        nonlocal best
        best = max(best, length)
        for p in range(start, len(nonzero)):
            g = nonzero[p]
            new = set(sums)
            new.add(g)
            for s in sums:
                new.add(add[s][g])
            if z in new:
                continue
            dfs(p, frozenset(new), length + 1)
    dfs(0, frozenset(), 0)
    return best


def longest_minimal_zero_sum(invariants: list[int], max_len: int) -> int:
    """Max length of a minimal zero-sum sequence (sum 0, no proper nonempty zero-sum subsequence), enumerated
    directly over multisets of length <= max_len."""
    els, add, z = table(invariants)
    n = len(els)
    best = 0
    for L in range(1, max_len + 1):
        for seq in itertools.combinations_with_replacement(range(n), L):
            tot = z
            for g in seq:
                tot = add[tot][g]
            if tot != z:
                continue
            minimal = True
            for r in range(1, L):
                for sub in itertools.combinations(range(L), r):
                    s = z
                    for i in sub:
                        s = add[s][seq[i]]
                    if s == z:
                        minimal = False
                        break
                if not minimal:
                    break
            if minimal:
                best = max(best, L)
    return best


def is_critical(charges: list[int], N: int) -> bool:
    """Definition C.1 with R = zero-sum subsets: K in R and no nonempty proper subset in R."""
    K = len(charges)
    if sum(charges) % N != 0:
        return False
    for r in range(1, K):
        for sub in itertools.combinations(range(K), r):
            if sum(charges[i] for i in sub) % N == 0:
                return False
    return True


def main() -> None:
    dav: dict[tuple[int, ...], int] = {}
    for N in range(1, 31):
        d = longest_zero_sum_free([N]) + 1
        dav[(N,)] = d
        check(d == N, f"Dav(Z/{N}) = {N} (brute force: {d})")
    # small non-cyclic groups; Olson: Dav(Z/a + Z/b) = a + b - 1 for a | b, Dav((Z/2)^r) = r + 1
    for inv, expect in [([2, 2], 3), ([2, 4], 5), ([3, 3], 5), ([2, 2, 2], 4), ([2, 6], 7), ([4, 4], 7),
                        ([2, 2, 2, 2], 5), ([3, 6], 8), ([2, 2, 4], 6)]:
        d = longest_zero_sum_free(inv) + 1
        dav[tuple(inv)] = d
        check(d == expect, f"Dav(Z/{inv}) = {expect} (brute force: {d})")
    # independent definition: longest minimal zero-sum sequence
    for inv in [[2], [3], [4], [5], [6], [2, 2], [2, 4], [3, 3], [2, 2, 2]]:
        m = longest_minimal_zero_sum(inv, dav[tuple(inv)] + 1)
        check(m == dav[tuple(inv)], f"Z/{inv}: longest minimal zero-sum = zero-sum-free + 1 = {dav[tuple(inv)]} (got {m})")
    # superadditivity ord(Y + Y') >= ord(Y) + ord(Y') - 1 on the computed groups
    pairs = [((2,), (2,), (2, 2)), ((2,), (4,), (2, 4)), ((3,), (3,), (3, 3)), ((2, 2), (2,), (2, 2, 2)),
             ((2,), (6,), (2, 6)), ((4,), (4,), (4, 4)), ((2,), (3,), (6,)), ((3,), (4,), (12,)), ((3,), (6,), (3, 6)),
             ((2, 2), (2, 2), (2, 2, 2, 2)), ((2, 2), (4,), (2, 2, 4))]
    for a, b, ab in pairs:
        check(dav[ab] >= dav[a] + dav[b] - 1, f"Dav({ab}) = {dav[ab]} >= Dav({a}) + Dav({b}) - 1")
    # attained by N equal charges 1
    for N in range(2, 9):
        check(is_critical([1] * N, N), f"N={N}: N charges 1 form a minimal zero-sum sequence")
    # Proposition C.3(b): classification for quark/antiquark charges
    for N in range(2, 7):
        bad: list[tuple[str, int, int]] = []
        n = 0
        for kp in range(0, 2 * N + 2):
            for km in range(0, 2 * N + 2 - kp):
                if kp + km == 0 or kp + km > 2 * N + 1:
                    continue
                n += 1
                crit = is_critical([1] * kp + [-1] * km, N)
                expect = (kp, km) in {(1, 1), (N, 0), (0, N)}
                if crit != expect:
                    bad.append(("class", kp, km))
                if crit and kp + km > N:
                    bad.append(("size", kp, km))
        check(not bad, f"N={N}: C.3(b) classification over {n} (k+, k-) with |K| <= 2N+1 (bad: {bad})")
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
