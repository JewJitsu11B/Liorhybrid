"""Independent exact checks for Section 2.1 (n-agent n-lemmas).

Ring (Prop 2.13), lower-order blindness and the flag complex (Prop 2.12), the nerve (Lemma 2.14),
Helly's bound and its sharpness (Theorem 2.15). Exact arithmetic only (integers, Fractions,
Fourier-Motzkin elimination). Prints PASS/FAIL counts.
"""
from fractions import Fraction as Fr
from itertools import product, combinations
import random

PASS = FAIL = 0
def check(cond, msg):
    global PASS, FAIL
    if cond: PASS += 1
    else:
        FAIL += 1; print("FAIL:", msg)

def family(X, K, sigma):
    """All achievable subsets J of K (as frozensets)."""
    F = set()
    for r in range(len(K) + 1):
        for J in combinations(K, r):
            if any(set(J) <= sigma(x) for x in X): F.add(frozenset(J))
    return F

def is_nlemma(X, K, sigma):
    F = family(X, K, sigma); K = frozenset(K)
    return K not in F and all(K - {i} in F for i in K)

# ---- Ring (Proposition 2.13) and blindness (Proposition 2.12)
for n in range(2, 8):
    K = list(range(n)); X = list(product((0, 1), repeat=n))
    for ups in product((0, 1), repeat=n):
        sig = lambda x: {i for i in K if x[(i + 1) % n] == (x[i] + ups[i]) % 2}
        F = family(X, K, sig); full = frozenset(K)
        odd = sum(ups) % 2 == 1
        check(is_nlemma(X, K, sig) == odd, f"ring n={n} ups={ups}")
        check((full in F) == (not odd), f"ring resolvable n={n} ups={ups}")
        if odd:
            # every proper subset achievable: same as the full simplex below order n
            check(all(frozenset(J) in F for r in range(n) for J in combinations(K, r)), f"blind n={n}")
            if n >= 3:  # flag complex of the 1-skeleton is the full simplex, which contains K
                check(all(frozenset(p) in F for p in combinations(K, 2)) and full not in F, f"not flag n={n}")

# ---- Nerve (Lemma 2.14) on random data, including J = empty and X = empty
rng = random.Random(20261212)
for trial in range(400):
    nK = rng.randint(1, 4); nX = rng.randint(0, 5); K = list(range(nK)); X = list(range(nX))
    S = {x: {i for i in K if rng.random() < 0.6} for x in X}
    F = family(X, K, lambda x: S[x])
    for r in range(nK + 1):
        for J in combinations(K, r):
            inter = set(X)
            for i in J: inter &= {x for x in X if i in S[x]}
            check((frozenset(J) in F) == bool(inter), f"nerve trial {trial} J={J}")

# ---- Fourier-Motzkin feasibility of {a.x <= b} over Q (exact)
def feasible(cons, nv):
    cons = [(list(map(Fr, a)), Fr(b)) for a, b in cons]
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

def sat(a, b, x): return sum(Fr(p) * q for p, q in zip(a, x)) <= b

# ---- Sharpness (Theorem 2.15(b)): d + 1 half-spaces in R^d
for d in range(1, 7):
    H = [([(-1 if k == j else 0) for k in range(d)], -1) for j in range(d)]  # x_j >= 1
    H.append(([1] * d, d - 1))                                              # sum <= d - 1
    # witnesses: erase the sum -> all ones; erase x_j >= 1 -> ones with x_j = 0
    ones = [Fr(1)] * d
    check(all(sat(a, b, ones) for a, b in H[:d]), f"half d={d} erase none")
    for j in range(d):
        w = [Fr(0) if k == j else Fr(1) for k in range(d)]
        check(all(sat(a, b, w) for i, (a, b) in enumerate(H) if i != j), f"half d={d} erase {j}")
    # certificate: summing the d constraints x_j >= 1 with the last gives 0 <= -1
    check(sum(H[j][1] for j in range(d)) + H[d][1] == -1 and
          all(sum(H[j][0][k] for j in range(d)) + H[d][0][k] == 0 for k in range(d)), f"half d={d} cert")
    if d <= 4:
        check(not feasible(H, d), f"half d={d} FM infeasible")

# ---- Helly's bound (Theorem 2.15(a)) on random half-space families in R^1 and R^2
nontriv = {1: 0, 2: 0}; found_sharp = {1: 0, 2: 0}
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
print("Helly hypothesis met (n >= dim+2):", nontriv, " random sharp n-lemmas found:", found_sharp)
print(f"PASS {PASS} / FAIL {FAIL}")
