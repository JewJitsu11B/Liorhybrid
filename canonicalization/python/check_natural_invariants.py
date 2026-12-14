#!/usr/bin/env python3
"""Exact checks for test T3.5 (natural spectral invariants), see
canonicalization/natural_invariants.md and lean/CalChecks/NaturalInvariants.lean.

Everything is exact (sympy, entries in Q(i)). Morphisms are built as
    phi(X) = V (X ⊗ 1_k ⊕ 0_z) V^†
with exact unitaries V (Cayley transforms of Gaussian-rational Hermitian matrices, times
permutation-phase matrices). PSD inputs are X = W D W^† with W exact unitary and D a rational
nonnegative diagonal, so the eigenvalues with multiplicities are known exactly.

Checks:
  A. V, W exactly unitary; phi is a *-homomorphism (additive, multiplicative, star) on random inputs.
  B. (=>) phi preserves the SET of nonzero eigenvalues and the operator norm (largest eigenvalue),
     and multiplies every nonzero multiplicity by k (so the reduced multiplicity vector and the
     mean nonzero eigenvalue tr X / rank X are preserved).
  C. Witnesses: tr, det, e2, rank, purity change along explicit morphisms; purity and e2 and tr
     do NOT change along plus-zero (so plus-zero is not a witness for them).
  D. Counterexample to conjecture (a): diag(1,1,2) and diag(1,2,2) have the same set {1,2} of
     nonzero eigenvalues but different tr/rank (4/3 vs 5/3), a natural invariant; brute-force
     search finds no common target X ⊗ 1_k ⊕ 0 = Y ⊗ 1_k' ⊕ 0 (up to spectrum).
  E. Span (zigzag) for equal reduced multiplicities: X = psi(D) for an explicit injective psi.
  F. Zero morphism collapses naturality.
Exit code 0 iff every check passes.
"""
import random
import sys

import sympy as sp
from sympy import QQ_I
from sympy.polys.matrices import DomainMatrix

random.seed(20261214)
t = sp.symbols("t")
PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name)


# ---- exact matrices over Q(i) (sympy DomainMatrix over QQ_I)
def q(x, y=0):
    return QQ_I(sp.Rational(x), sp.Rational(y))


ZERO = q(0)
ONE = q(1)


def conj(a):
    return QQ_I(a.x, -a.y)


def mat(rows):
    n, m = len(rows), len(rows[0]) if rows else 0
    return DomainMatrix([[x if isinstance(x, type(ONE)) else q(x) for x in r] for r in rows], (n, m), QQ_I)


def eye(n):
    return mat([[ONE if i == j else ZERO for j in range(n)] for i in range(n)])


def zeros(n):
    return mat([[ZERO] * n for _ in range(n)])


def diag(*d):
    n = len(d)
    return mat([[q(d[i]) if i == j else ZERO for j in range(n)] for i in range(n)])


def dag(A):
    L = A.to_list()
    r, c = A.shape
    return mat([[conj(L[i][j]) for i in range(r)] for j in range(c)])


def is_zero(A):
    return all(x == ZERO for row in A.to_list() for x in row)


def eq(A, B):
    return A.shape == B.shape and is_zero(A - B)


def scal(c, A):
    return mat([[c * x for x in row] for row in A.to_list()])


def trace(A):
    L = A.to_list()
    return sum((L[i][i] for i in range(A.shape[0])), ZERO)


def kron_one(X, k):
    L = X.to_list()
    n = X.shape[0]
    N = n * k
    return mat([[L[i // k][j // k] if (i % k) == (j % k) else ZERO for j in range(N)] for i in range(N)])


def plus_zero(X, z):
    if z == 0:
        return X
    L = X.to_list()
    n = X.shape[0]
    N = n + z
    return mat([[L[i][j] if (i < n and j < n) else ZERO for j in range(N)] for i in range(N)])


def rand_gauss_rat(lo=-3, hi=3, den=(1, 2, 3)):
    return q(sp.Rational(random.randint(lo, hi), random.choice(den)),
             sp.Rational(random.randint(lo, hi), random.choice(den)))


def rand_herm(n):
    H = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        H[i][i] = q(sp.Rational(random.randint(-3, 3), random.choice((1, 2, 3))))
        for j in range(i + 1, n):
            z = rand_gauss_rat()
            H[i][j] = z
            H[j][i] = conj(z)
    return mat(H)


def cayley(n):
    """Exact unitary (1 - iH)(1 + iH)^{-1}, H Hermitian with Gaussian-rational entries."""
    H = rand_herm(n)
    iH = scal(QQ_I(0, 1), H)
    return (eye(n) - iH) * (eye(n) + iH).inv()


def perm_phase(n):
    p = list(range(n))
    random.shuffle(p)
    phases = [q(1), q(-1), q(0, 1), q(0, -1)]
    P = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        P[p[i]][i] = random.choice(phases)
    return mat(P)


def rand_unitary(n):
    return cayley(n) * perm_phase(n)


def phi(X, k, z, V):
    return V * plus_zero(kron_one(X, k), z) * dag(V)


def spectrum(X):
    """Exact eigenvalues with multiplicities: the characteristic polynomial has rational
    coefficients (X Hermitian over Q(i)) and is factored over Q by sympy."""
    cs = X.charpoly()
    assert all(c.y == 0 for c in cs), "charpoly not real"
    p = sp.Poly([sp.Rational(c.x) for c in cs], t)
    r = sp.roots(p)
    assert sum(r.values()) == X.shape[0], "charpoly did not split over Q"
    return dict(r)


def nonzero_set(spec):
    return frozenset(l for l in spec if l != 0)


def nonzero_mults(spec):
    return {l: v for l, v in spec.items() if l != 0}


def reduced(spec):
    m = nonzero_mults(spec)
    if not m:
        return ()
    g = 0
    for v in m.values():
        g = sp.igcd(g, v)
    return tuple(sorted((l, v // g) for l, v in m.items()))


def real(a):
    assert a.y == 0
    return sp.Rational(a.x)


def e2(X):
    return real((trace(X) ** 2 - trace(X * X)) / q(2))


def rank(X):
    return X.rank()


def mean_nonzero(X):
    r = rank(X)
    return real(trace(X)) / r if r else None


def psd_from(diag_entries):
    n = len(diag_entries)
    W = rand_unitary(n)
    return W * diag(*diag_entries) * dag(W), W


# ---------------------------------------------------------------- A, B: random morphisms
cases = [
    ([1, 1, 2], 2, 1),
    ([1, 2, 2], 1, 2),
    ([3, 0, 1], 2, 0),
    (["1/2", "1/2", 0], 1, 1),
    ([2, 5], 3, 0),
    ([0, 0], 2, 1),
    ([1, 2, 3], 1, 0),
    (["7/3", 1], 2, 2),
]
for _ in range(30):  # random cases: eigenvalue lists with repeats and zeros
    n = random.randint(1, 4)
    pool = [0, 1, 2, sp.Rational(1, 2), sp.Rational(5, 3)]
    cases.append(([random.choice(pool) for _ in range(n)], random.randint(1, 3), random.randint(0, 2)))
for entries, k, z in cases:
    n = len(entries)
    X, W = psd_from(entries)
    m = k * n + z
    V = rand_unitary(m)
    check(f"W unitary {entries}", is_zero(dag(W) * W - eye(n)))
    check(f"V unitary m={m}", is_zero(dag(V) * V - eye(m)))
    # *-hom on random (non-Hermitian) inputs
    A = mat([[rand_gauss_rat() for _ in range(n)] for _ in range(n)])
    B = mat([[rand_gauss_rat() for _ in range(n)] for _ in range(n)])
    c = rand_gauss_rat()
    check("phi additive", is_zero(phi(A + B, k, z, V) - phi(A, k, z, V) - phi(B, k, z, V)))
    check("phi linear", is_zero(phi(scal(c, A), k, z, V) - scal(c, phi(A, k, z, V))))
    check("phi multiplicative", is_zero(phi(A * B, k, z, V) - phi(A, k, z, V) * phi(B, k, z, V)))
    check("phi star", is_zero(phi(dag(A), k, z, V) - dag(phi(A, k, z, V))))
    check("phi injective on this X (phi(X) != 0 iff X != 0)",
          (not is_zero(phi(X, k, z, V))) == (not is_zero(X)))
    # spectra
    sX = spectrum(X)
    expected = {}
    for d in entries:
        expected[sp.Rational(d)] = expected.get(sp.Rational(d), 0) + 1
    check(f"spectrum of X known exactly {entries}", sX == expected)
    Y = phi(X, k, z, V)
    sY = spectrum(Y)
    check(f"nonzero eigenvalue SET preserved {entries} k={k} z={z}", nonzero_set(sX) == nonzero_set(sY))
    check("nonzero multiplicities scaled by k",
          all(sY.get(l, 0) == k * v for l, v in nonzero_mults(sX).items())
          and set(nonzero_mults(sY)) == set(nonzero_mults(sX)))
    check("reduced multiplicity vector preserved", reduced(sX) == reduced(sY))
    opn = lambda s: max(s) if s else 0
    check("operator norm (= spectral radius = max eigenvalue) preserved", opn(sX) == opn(sY))
    check("mean nonzero eigenvalue tr/rank preserved", mean_nonzero(X) == mean_nonzero(Y))
    check("phi(X) is PSD (eigenvalues >= 0, Hermitian)",
          all(l >= 0 for l in sY) and is_zero(Y - dag(Y)))

# ---------------------------------------------------------------- C: witnesses
X0 = diag(1, 2)
X0k = kron_one(X0, 2)
X0z = plus_zero(X0, 1)
tr = lambda M: real(trace(M))
det = lambda M: real(M.det())
check("tr witness: tr X0 = 3, tr(X0 ⊗ 1_2) = 6", tr(X0) == 3 and tr(X0k) == 6)
check("det witness (plus zero): 2 -> 0", det(X0) == 2 and det(X0z) == 0)
check("det witness (⊗1_2): 2 -> 4", det(X0k) == 4)
check("e2 witness (⊗1_2): 2 -> 13", e2(X0) == 2 and e2(X0k) == 13)
check("rank witness (⊗1_2): 2 -> 4", rank(X0) == 2 and rank(X0k) == 4)
pur = lambda M: tr(M * M) / tr(M) ** 2
check("purity witness (⊗1_2): 5/9 -> 5/18", pur(X0) == sp.Rational(5, 9) and pur(X0k) == sp.Rational(5, 18))
check("purity NOT changed by plus zero", pur(X0z) == pur(X0))
check("tr, e2, rank NOT changed by plus zero",
      tr(X0z) == tr(X0) and e2(X0z) == e2(X0) and rank(X0z) == rank(X0))
# the same witnesses after a random unitary (a generic morphism, not just the bare generator)
V4 = rand_unitary(4)
Z = phi(X0, 2, 0, V4)
check("witnesses survive unitary dressing: tr 6, det 4, e2 13, rank 4, purity 5/18",
      tr(Z) == 6 and det(Z) == 4 and e2(Z) == 13 and rank(Z) == 4 and pur(Z) == sp.Rational(5, 18))
# natural ones are unchanged along the same morphisms
check("opnorm, tr/rank, rank*purity unchanged along ⊗1_2 and ⊕0",
      max(spectrum(Z)) == max(spectrum(X0)) == max(spectrum(X0z)) == 2
      and mean_nonzero(Z) == mean_nonzero(X0) == mean_nonzero(X0z)
      and rank(Z) * pur(Z) == rank(X0) * pur(X0) == rank(X0z) * pur(X0z))

# ---------------------------------------------------------------- D: {1,1,2} vs {1,2,2}
X1 = diag(1, 1, 2)
Y1 = diag(1, 2, 2)
check("same set of nonzero eigenvalues {1,2}", nonzero_set(spectrum(X1)) == nonzero_set(spectrum(Y1)) == frozenset({1, 2}))
check("tr/rank separates them: 4/3 vs 5/3",
      mean_nonzero(X1) == sp.Rational(4, 3) and mean_nonzero(Y1) == sp.Rational(5, 3))
check("reduced multiplicities differ: (1:2,2:1) vs (1:1,2:2)", reduced(spectrum(X1)) != reduced(spectrum(Y1)))


def mults_after(mults, k):
    return {l: k * v for l, v in mults.items()}


# Every morphism out of a PSD matrix multiplies all nonzero multiplicities by one k >= 1
# (checked in B). A zigzag X1 ~ ... ~ Y1 would need a chain of nonzero-multiplicity vectors related
# by positive scalings, i.e. proportional vectors. Exhaustive search for a common target / source:
mX = {1: 2, 2: 1}
mY = {1: 1, 2: 2}
found = False
for k1 in range(1, 25):
    for k2 in range(1, 25):
        if mults_after(mX, k1) == mults_after(mY, k2):
            found = True
check("no common target X1⊗1_k1⊕0 ~ Y1⊗1_k2⊕0 for k1,k2 <= 24", not found)
found = False
for a in range(1, 13):
    for b in range(1, 13):
        for k1 in range(1, 13):
            for k2 in range(1, 13):
                # common source D with multiplicities (a,b) mapping to X1 (k1) and Y1 (k2)
                if (k1 * a, k1 * b) == (2, 1) and (k2 * a, k2 * b) == (1, 2):
                    found = True
check("no common source for X1, Y1 (search a,b,k <= 12)", not found)
# realise the generic failure concretely: X1 ⊗ 1_2 and Y1 ⊗ 1_2 ⊕ 0 have different spectra
s1 = spectrum(kron_one(X1, 2))
s2 = spectrum(kron_one(Y1, 2))
check("X1⊗1_2 and Y1⊗1_2: same nonzero set, different multiplicities",
      nonzero_set(s1) == nonzero_set(s2) and s1 != s2)

# ---------------------------------------------------------------- E: explicit span psi(D) = X
for entries, g, z in [([1, 2], 2, 0), ([1, 2], 2, 1), ([1, 1, 2], 1, 2), (["1/2", 3, 3], 3, 1)]:
    D = diag(*sorted(entries, key=lambda s: sp.Rational(s)))
    # X with multiplicities g * (multiplicities of D), plus z zeros, dressed by a unitary U
    n = g * D.shape[0] + z
    U = rand_unitary(n)
    target_diag = []
    for d in sorted(entries, key=lambda s: sp.Rational(s)):
        target_diag += [sp.Rational(d)] * g
    target_diag += [0] * z
    # D ⊗ 1_g is already diag(d_1 x g, d_2 x g, ...) because D is sorted: no permutation needed
    check(f"D⊗1_g ⊕ 0 equals the grouped diagonal {entries} g={g}",
          eq(plus_zero(kron_one(D, g), z), diag(*target_diag)))
    X = U * diag(*target_diag) * dag(U)
    check("psi(D) = X for psi = U(·⊗1_g ⊕ 0)U^†", is_zero(phi(D, g, z, U) - X))
    check("reduced(X) = reduced(D)", reduced(spectrum(X)) == reduced(spectrum(D)))
# the span connecting {1,1,2,2} (in M_4) and {1,2,0} (in M_3) through D = diag(1,2) in M_2
D = diag(1, 2)
A4 = phi(D, 2, 0, rand_unitary(4))
B3 = phi(D, 1, 1, rand_unitary(3))
check("span: diag(1,2) -> {1,1,2,2} and -> {1,2,0}",
      spectrum(A4) == {1: 2, 2: 2} and spectrum(B3) == {0: 1, 1: 1, 2: 1})

# ---------------------------------------------------------------- F: zero morphism collapse
Xa = diag(1, 2)
A = mat([[rand_gauss_rat() for _ in range(2)] for _ in range(2)])
B = mat([[rand_gauss_rat() for _ in range(2)] for _ in range(2)])
zero_map = lambda M: zeros(1)
check("zero map is a *-hom on samples",
      eq(zero_map(A * B), zero_map(A) * zero_map(B)) and eq(zero_map(dag(A)), dag(zero_map(A)))
      and eq(zero_map(A + B), zero_map(A) + zero_map(B)))
check("operator norm not natural along the zero map: 2 -> 0",
      max(spectrum(Xa)) == 2 and max(spectrum(zero_map(Xa))) == 0)
check("zero map sends diag(1,2) and diag(5) to the same point (forces f(diag(1,2)) = f(diag(5)))",
      eq(zero_map(Xa), zero_map(diag(5))))

print(f"PASS {PASS}  FAIL {FAIL}")
sys.exit(0 if FAIL == 0 else 1)
