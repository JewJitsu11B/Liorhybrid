"""Independent exact checks for Appendix C (colour walkabout). Prints PASS/FAIL counts.

C.2/C.3: singlet multiplicities in fund^a (x) antifund^b of SU(N) by the Weyl integration formula
(exact constant terms of Laurent polynomials on the maximal torus); 3x3x3 = 1+8+8+10 dimensions;
minimal neutral clusters. C.4: joint exchange eigenspaces in (C^N)^(x3), N = 2, 3, 4 (exact ranks).
C.5: det(Psi Psi^dagger) = |det Psi|^2 = 6 |<eps|u v w>|^2, Cauchy-Binet, diagonal carriers.
"""
from itertools import product, combinations, permutations
from fractions import Fraction as Fr
from collections import defaultdict
from collections.abc import Iterable
import random
import sympy as sp
from sympy.combinatorics import Permutation

Laurent = dict[tuple[int, ...], int]   # exponent tuple -> integer coefficient
Constraint = tuple[tuple[int, int], int]   # (transposition, required sign)

PASS: int = 0
FAIL: int = 0
def check(c: bool, msg: str) -> None:
    global PASS, FAIL
    if c: PASS += 1
    else: FAIL += 1; print("FAIL:", msg)

# ---------- Laurent polynomials in N-1 torus variables (z_N = 1/(z_1...z_{N-1}))
def lmul(p: Laurent, q: Laurent) -> Laurent:
    r: defaultdict[tuple[int, ...], int] = defaultdict(int)
    for a, x in p.items():
        for b, y in q.items():
            r[tuple(i + j for i, j in zip(a, b))] += x * y
    return {k: v for k, v in r.items() if v}

def zvar(N: int, i: int, sign: int = 1) -> Laurent:
    """Monomial z_i^sign as an (N-1)-exponent tuple."""
    if i < N - 1:
        e = [0] * (N - 1); e[i] = sign; return {tuple(e): 1}
    return {tuple([-sign] * (N - 1)): 1}

def ladd(p: Laurent, q: Laurent) -> Laurent:
    r: defaultdict[tuple[int, ...], int] = defaultdict(int)
    for d in (p, q):
        for k, v in d.items(): r[k] += v
    return {k: v for k, v in r.items() if v}

def singlets(N: int, a: int, b: int) -> int:
    """Multiplicity of the trivial rep in fund^a (x) antifund^b of SU(N)."""
    chi: Laurent = {}; chib: Laurent = {}
    for i in range(N):
        chi = ladd(chi, zvar(N, i)); chib = ladd(chib, zvar(N, i, -1))
    p: Laurent = {tuple([0] * (N - 1)): 1}
    for _ in range(a): p = lmul(p, chi)
    for _ in range(b): p = lmul(p, chib)
    for i, j in combinations(range(N), 2):   # |Delta|^2 = prod (z_i - z_j)(1/z_i - 1/z_j)
        f = ladd(zvar(N, i), {k: -v for k, v in zvar(N, j).items()})
        g = ladd(zvar(N, i, -1), {k: -v for k, v in zvar(N, j, -1).items()})
        p = lmul(p, lmul(f, g))
    ct = p.get(tuple([0] * (N - 1)), 0)
    fact = 1
    for k in range(2, N + 1): fact *= k
    assert ct % fact == 0
    return ct // fact

# C.2: fundamentals only
for N in range(2, 6):
    for k in range(0, 2 * N + 1):
        m = singlets(N, k, 0)
        check((m > 0) == (k % N == 0), f"SU({N}) fund^{k}: {m}")
    check(singlets(N, N, 0) == 1, f"SU({N}) fund^N has exactly one singlet")
check(singlets(3, 6, 0) == 5, "SU(3) fund^6 has 5 singlets")
# C.3: quarks and antiquarks, singlet iff a = b mod N
for N in (2, 3, 4):
    for a in range(0, 8):
        for b in range(0, 8):
            if a + b > 7: continue
            m = singlets(N, a, b)
            check((m > 0) == ((a - b) % N == 0), f"SU({N}) {a} quarks {b} antiquarks: {m}")
# 3x3x3 = 1 + 8 + 8 + 10: dimension and singlet count
check(27 == 1 + 8 + 8 + 10 and singlets(3, 3, 0) == 1, "3x3x3 decomposition dims")
check(singlets(3, 3, 3) == 1**2 + 2**2 + 1**2 and 1 * 1 + 2 * 8 + 1 * 10 == 27, "3x3x3 = 1 + 2*8 + 10: dim End_SU(3) = sum of squared multiplicities")
# minimal neutral clusters by brute force on charges +-1 in Z/N
for N in range(2, 7):
    for n in range(1, 2 * N + 2):
        for qs in product((1, -1), repeat=n):
            def neutral(J: Iterable[int]) -> bool:
                return sum(qs[i] for i in J) % N == 0
            crit = neutral(range(n)) and all(not neutral(J) for r in range(1, n) for J in combinations(range(n), r))
            pattern = (n == 2 and sorted(qs) == [-1, 1]) or (n == N and len(set(qs)) == 1)
            if N == 2: pattern = pattern or (n == 2)
            check(crit == pattern, f"cluster N={N} {qs}")
            if crit: check(n <= N, f"cluster bound N={N} n={n}")
            # neutral (centre charge) agrees with the singlet criterion
            if n <= 6 and N <= 4:
                a = qs.count(1); b = qs.count(-1)
                check(neutral(range(n)) == (singlets(N, a, b) > 0), f"centre vs singlet N={N} {qs}")

# ---------- C.4: exchange parity in (C^N)^(x3)
def perm_matrix(N: int, sw: tuple[int, int]) -> sp.Matrix:
    d = N ** 3; P = sp.zeros(d, d)
    for idx in product(range(N), repeat=3):
        l = list(idx); l[sw[0]], l[sw[1]] = l[sw[1]], l[sw[0]]
        src = idx[0] * N * N + idx[1] * N + idx[2]; dst = l[0] * N * N + l[1] * N + l[2]
        P[dst, src] = 1
    return P
for N in (2, 3, 4):
    d = N ** 3; I = sp.eye(d)
    Ps = {sw: perm_matrix(N, sw) for sw in ((0, 1), (0, 2), (1, 2))}
    cons: list[Constraint] = [(sw, s) for sw in Ps for s in (1, -1)]
    def dim(J: tuple[Constraint, ...]) -> int:
        if not J: return d
        M = sp.Matrix.vstack(*[Ps[sw] - s * I for sw, s in J])
        return d - M.rank()
    dims = {J: dim(J) for r in range(0, 7) for J in combinations(cons, r)}
    # Proposition C.4: two constraints on distinct transpositions are compatible iff equal signs
    for (c1, c2) in combinations(cons, 2):
        if c1[0] != c2[0]:
            check((dims[(c1, c2)] > 0) == (c1[1] == c2[1] and (c1[1] == 1 or N >= 3)), f"pair N={N} {c1} {c2}")
    # pairwise compatible => all compatible, for every constraint set of size >= 3; hence no n-lemma
    npw = 0
    for J, v in dims.items():
        if len(J) >= 3:
            pw = all(dims[p] > 0 for p in combinations(J, 2))
            check((not pw) or v > 0, f"Helly number 2, N={N}, {J}")
            npw += bool(pw)
    check(npw > 0, f"Helly check is not vacuous: some constraint sets of size >= 3 are pairwise compatible, N={N}")
    if N == 3:
        A, B, C = ((0, 1), -1), ((1, 2), -1), ((0, 2), 1)
        fam = {frozenset(J) for r in range(4) for J in combinations((A, B, C), r) if dims[tuple(sorted(J, key=cons.index))] > 0}
        names = {A: "A", B: "B", C: "C"}
        got = sorted("".join(sorted(names[x] for x in J)) for J in fam)
        check(got == sorted(["", "A", "B", "C", "AB"]), f"A/B/C family {got}")
        check(dims[(((0, 1), -1), ((0, 2), -1), ((1, 2), -1))] == 1, "Lambda^3 C^3 is one-dimensional")

# ---------- C.5: determinant bridge (exact Gaussian rationals)
rng = random.Random(7)
def cols(M: sp.Matrix, c: tuple[int, ...]) -> sp.Matrix:
    """the submatrix M[:, c] of the columns listed in c"""
    sub = M[:, list(c)]
    assert isinstance(sub, sp.Matrix)
    return sub
def gz() -> sp.Expr: return sp.Rational(rng.randint(-5, 5), rng.randint(1, 4)) + sp.I * sp.Rational(rng.randint(-5, 5), rng.randint(1, 4))
eps: dict[tuple[int, ...], int] = {p: Permutation(list(p)).signature() for p in permutations(range(3))}
for t in range(40):
    Psi = sp.Matrix(3, 3, lambda i, j: gz())
    G = Psi * Psi.H
    dG = sp.expand(G.det()); dP = sp.expand(Psi.det())
    check(sp.simplify(dG - dP * sp.conjugate(dP)) == 0, "det G = |det Psi|^2")
    u, v, w = Psi.col(0), Psi.col(1), Psi.col(2)
    contr = sum(eps[p] * u[p[0]] * v[p[1]] * w[p[2]] for p in eps)       # eps_ijk u^i v^j w^k
    check(sp.simplify(contr - dP) == 0, "eps contraction = det")
    overlap = contr / sp.sqrt(6)                                         # <eps/sqrt6 | u v w>
    check(sp.simplify(sp.expand(overlap * sp.conjugate(overlap)) * 6 - dG) == 0, "det G = 6|overlap|^2")
for ell in (4, 5):
    for t in range(10):
        Psi = sp.Matrix(3, ell, lambda i, j: gz())
        dG = sp.expand((Psi * Psi.H).det())
        cb = sum(sp.expand(cols(Psi, c).det() * sp.conjugate(cols(Psi, c).det())) for c in combinations(range(ell), 3))
        check(sp.simplify(dG - cb) == 0, f"Cauchy-Binet ell={ell}")
for vv in product((0, 1), repeat=3):
    delta = [1 - x for x in vv]
    check((sp.diag(*delta).det() != 0) == (vv == (0, 0, 0)), f"diagonal carrier {vv}")

print(f"PASS {PASS} / FAIL {FAIL}")
