"""Independent exact checks for Section 2.1 (n-agent n-lemmas).

Ring (Prop 2.13), lower-order blindness and the flag complex (Prop 2.12), the nerve (Lemma 2.15),
Helly's bound and its sharpness (Theorem 2.16), and the interval-chain n-lemmas of Example 2.17. Exact arithmetic only (integers, Fractions,
Fourier-Motzkin elimination). Prints PASS/FAIL counts.
"""
from fractions import Fraction as Fr
from itertools import product, combinations
from collections.abc import Callable, Sequence
from typing import Optional, TypeVar
import random

T = TypeVar("T")
Piece = tuple[Optional[Fr], Optional[Fr]]  # closed interval (lo, hi); None = infinite

PASS = FAIL = 0
def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond: PASS += 1
    else:
        FAIL += 1; print("FAIL:", msg)

def family(X: Sequence[T], K: Sequence[int], sigma: Callable[[T], set[int]]) -> set[frozenset[int]]:
    """All achievable subsets J of K (as frozensets)."""
    F: set[frozenset[int]] = set()
    for r in range(len(K) + 1):
        for J in combinations(K, r):
            if any(set(J) <= sigma(x) for x in X): F.add(frozenset(J))
    return F

def is_nlemma(X: Sequence[T], K: Sequence[int], sigma: Callable[[T], set[int]]) -> bool:
    F = family(X, K, sigma); Kf = frozenset(K)
    return Kf not in F and all(Kf - {i} in F for i in Kf)

# ---- Ring (Proposition 2.13) and blindness (Proposition 2.12)
for n in range(2, 8):
    K: list[int] = list(range(n)); X: list[tuple[int, ...]] = list(product((0, 1), repeat=n))
    for ups in product((0, 1), repeat=n):
        def sig(x: tuple[int, ...]) -> set[int]:
            return {i for i in K if x[(i + 1) % n] == (x[i] + ups[i]) % 2}
        F = family(X, K, sig); full = frozenset(K)
        odd = sum(ups) % 2 == 1
        check(is_nlemma(X, K, sig) == odd, f"ring n={n} ups={ups}")
        check((full in F) == (not odd), f"ring resolvable n={n} ups={ups}")
        if odd:
            # every proper subset achievable: same as the full simplex below order n
            check(all(frozenset(J) in F for r in range(n) for J in combinations(K, r)), f"blind n={n}")
            if n >= 3:  # flag complex of the 1-skeleton is the full simplex, which contains K
                check(all(frozenset(p) in F for p in combinations(K, 2)) and full not in F, f"not flag n={n}")

# ---- Nerve (Lemma 2.15) on random data, including J = empty and X = empty
rng = random.Random(20261212)
for trial in range(400):
    nK = rng.randint(1, 4); nX = rng.randint(0, 5); K = list(range(nK)); Xn: list[int] = list(range(nX))
    Sn: dict[int, set[int]] = {x: {i for i in K if rng.random() < 0.6} for x in Xn}
    F = family(Xn, K, lambda x: Sn[x])
    for r in range(nK + 1):
        for J in combinations(K, r):
            inter = set(Xn)
            for i in J: inter &= {x for x in Xn if i in Sn[x]}
            check((frozenset(J) in F) == bool(inter), f"nerve trial {trial} J={J}")

# ---- Fourier-Motzkin feasibility of {a.x <= b} over Q (exact)
def feasible(cons_in: Sequence[tuple[Sequence[int], int]], nv: int) -> bool:
    cons: list[tuple[list[Fr], Fr]] = [(list(map(Fr, a)), Fr(b)) for a, b in cons_in]
    for v in range(nv):
        pos = [c for c in cons if c[0][v] > 0]; neg = [c for c in cons if c[0][v] < 0]
        zer = [c for c in cons if c[0][v] == 0]
        new = zer[:]
        for ap, bp in pos:
            for an, bn in neg:
                lp, ln = -an[v], ap[v]
                new.append(([lp * p + ln * q for p, q in zip(ap, an)], lp * bp + ln * bn))
        cons = new
    return all(b >= 0 for _, b in cons)

def sat(a: Sequence[int], b: int, x: Sequence[Fr]) -> bool: return sum(Fr(p) * q for p, q in zip(a, x)) <= b

# ---- Sharpness (Theorem 2.16(b)): d + 1 half-spaces in R^d
for d in range(1, 7):
    H: list[tuple[list[int], int]] = [([(-1 if k == j else 0) for k in range(d)], -1) for j in range(d)]  # x_j >= 1
    H.append(([1] * d, d - 1))                                              # sum <= d - 1
    # witnesses: erase the sum -> all ones; erase x_j >= 1 -> ones with x_j = 0
    ones: list[Fr] = [Fr(1)] * d
    check(all(sat(a, b, ones) for a, b in H[:d]), f"half d={d} erase none")
    for j in range(d):
        w = [Fr(0) if k == j else Fr(1) for k in range(d)]
        check(all(sat(a, b, w) for i, (a, b) in enumerate(H) if i != j), f"half d={d} erase {j}")
    # certificate: summing the d constraints x_j >= 1 with the last gives 0 <= -1
    check(sum(H[j][1] for j in range(d)) + H[d][1] == -1 and
          all(sum(H[j][0][k] for j in range(d)) + H[d][0][k] == 0 for k in range(d)), f"half d={d} cert")
    if d <= 4:
        check(not feasible(H, d), f"half d={d} FM infeasible")

# ---- Helly's bound (Theorem 2.16(a)) on random half-space families in R^1 and R^2
nontriv: dict[int, int] = {1: 0, 2: 0}; found_sharp: dict[int, int] = {1: 0, 2: 0}
for dim in (1, 2):
    for trial in range(3000):
        n = rng.randint(dim + 1, dim + 3)
        H = [([rng.randint(-3, 3) for _ in range(dim)], rng.randint(-3, 3)) for _ in range(n)]
        sub_ok = all(feasible([H[k] for k in range(n) if k != i], dim) for i in range(n))
        allf = feasible(H, dim)
        if sub_ok and not allf:   # an n-lemma: Helly says n <= dim + 1
            check(n <= dim + 1, f"Helly dim={dim} n={n} {H}")
            found_sharp[dim] += (n == dim + 1)
        if sub_ok and n >= dim + 2:
            nontriv[dim] += 1
            check(allf, f"Helly dim={dim} n={n}")
check(found_sharp[1] > 0 and found_sharp[2] > 0, "random n-lemmas with n = dim + 1 occur")

# ---- Blindness (Proposition 2.12) on random n-lemmas against random resolved data
for trial in range(300):
    n = rng.randint(2, 5); K = list(range(n)); full = frozenset(K)
    # random n-lemma: every coatom attained, plus random proper subsets
    S: list[frozenset[int]] = [full - {i} for i in K] + [frozenset(i for i in K if rng.random() < 0.5) - {rng.choice(K)} for _ in range(rng.randint(0, 4))]
    S2 = [frozenset(i for i in K if rng.random() < 0.5) for _ in range(rng.randint(0, 4))] + [full]
    rng.shuffle(S2)
    F1 = family(range(len(S)), K, lambda x: set(S[x])); F2 = family(range(len(S2)), K, lambda x: set(S2[x]))
    check(is_nlemma(range(len(S)), K, lambda x: set(S[x])), f"random n-lemma {trial}")
    check(all((frozenset(J) in F1) == (frozenset(J) in F2) for r in range(n) for J in combinations(K, r)), f"blind random {trial}")

# ---- Example 2.17: complements of an interval chain covering R give an n-lemma in R for every n
def acc_chain(n: int) -> list[list[Piece]]:
    """Acceptance sets as lists of closed pieces (lo, hi), None = infinite."""
    A: list[list[Piece]] = [[(Fr(16, 10), None)]]
    for k in range(2, n):
        A.append([(None, k - Fr(6, 10)), (k + Fr(6, 10), None)])
    A.append([(None, n - Fr(6, 10))])
    return A
def inside(x: Fr, pieces: list[Piece]) -> bool:
    return any((lo is None or lo <= x) and (hi is None or x <= hi) for lo, hi in pieces)
def common_point(fam: list[list[Piece]]) -> bool:
    cands: set[Fr] = {Fr(0)} | {e for P in fam for lo, hi in P for e in (lo, hi) if e is not None}
    return any(all(inside(x, P) for P in fam) for x in cands)
for n in range(2, 9):
    A = acc_chain(n)
    check(len(A) == n and all(len(P) <= 2 for P in A), f"chain shape n={n}")
    check(not common_point(A), f"chain all n={n}")
    for j in range(n):
        check(common_point([A[i] for i in range(n) if i != j]), f"chain drop {j} n={n}")
print("Helly hypothesis met (n >= dim+2):", nontriv, " random sharp n-lemmas found:", found_sharp)
print(f"PASS {PASS} / FAIL {FAIL}")
