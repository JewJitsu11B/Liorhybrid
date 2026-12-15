#!/usr/bin/env python3
"""Independent exact check of the mathematical claims on three posters.

Everything is built from scratch (Fractions / integers / sympy); nothing is read from a table.

Poster 1, "The Same Hexagram" (octonion row of the Freudenthal-Tits magic square):
* root systems of G2, F4, E6, E7, E8, E8xE8, D5 = so(10), A1, A2, C3 built from Cartan matrices by
  reflection closure of the simple roots: root counts 12, 48, 72, 126, 240, 480, 40 and dimensions;
* Tits dimensions 14 + 7 dim J3(A)_0 + dim Der J3(A) with dim J3(A)_0 = 3a+2 (from an explicit
  basis count) and Der J3(A) = so(3), su(3), sp(3), f4 (dims from their root systems);
* G2 weight multisets of the irreps 1, 7, 14, 27 by Freudenthal's formula; the per-position hexagram
  table (long tips, short inner, outer = 2 x short, origin, total) of every row, computed from
  (G2 irrep) x (commutant dim) and compared with the poster;
* Lambda^2 7 = 14+7, Lambda^3 7 = 1+7+27, Sym^2 7 = 1+27 (weight multisets, peeled into irreps);
* Cl(1,9) restricted to G2 = Lambda(V10), V10 = 7+3.1, gives 32.1 + 48.7 + 16.14 + 16.27 and
  6.32+6.96+6.16+160 = 1024;
* explicit real 32x32 integer gamma matrices (from octonion left multiplications) for Cl(1,9)
  (one generator squaring to +1, nine to -1) and for Cl(9,1); pairwise anticommutation; the 1024
  monomials are trace-orthogonal, tr(m_I m_J^T) = 32 delta_IJ, so they span M32(R); likewise
  Cl(0,8) = M16(R) (256 monomials);
* reality: -w0 = 1 for G2, F4, E7, E8, B4, D8 and not for E6, D5; the E6 27 is not self-dual;
  Frobenius-Schur sign (-1)^<lambda, 2 rho^vee> gives E7 56 quaternionic, Spin(16) half-spin 128
  real, Spin(9) 16 real; dims 56, 27, 128, 16 from the Weyl dimension formula.
Poster 2, "The Same Hexagram II":
* 2x2 magic square entries so(a+b) for a, b in {1,2,4,8}: dims from B_k / D_k root systems and the
  identity dim so(a)+dim so(b)+ab = dim so(a+b);
* so(n) restricted to G2 for n = 7..16, computed from the B_k / D_k roots pushed through the torus
  map e1,e2,e3 -> s1,s2,s3, rest -> 0, equals 14 + (n-6).7 + (n-7)(n-8)/2 .1 (also from Lambda^2 V_n),
  and the formula's dimension identity symbolically in n; per-position table of G2, so(9), so(10),
  so(12), so(16);
* three readings: Tits; so(9)+16, so(10)+u(1)+32, so(12)+sp(1)+64, so(16)+128 (spinor weights
  restricted to G2 and the total G2 content compared with the Tits decomposition); Rosenfeld plane
  dims dim G - dim H = 16, 32, 64, 128; tangent G2 content 2,4,8,16 x (1+7);
* Lorentzian strip: det Herm(2,A) = t^2 - x^2 - |z|^2 for A = C (direct), H (4x4 complex rep: the
  complex det is the square), O (explicit Cayley-Dickson octonions, z zbar = |z|^2); signature
  (1, dim A + 1) by exact inertia; E8(-24): 120+128 = 248, dim p - dim k = -24 with k = e7+su(2);
* octonions: Cayley-Dickson product is normed (symbolic), alternative (integer samples), and its
  support triples {i, j, i xor j} are the 7 Fano lines = triples of nonzero F2^3 vectors with sum 0.
Poster 3, "The Categorical Current Hypothesis":
* generalized Gell-Mann basis, tr lambda_a lambda_b = 2 delta; tr JJ^dagger = 2 sum |Z_a|^2 (n=2,3);
* Z = A e^{-H/tau} + B e^{iS/hbar} fills the closed unit disk (both inclusions, exact rational
  witnesses);
* naturality for J -> J+0, J -> J x I_m, c(J x K) = c(J) x c(K); gauge invariance, covariance;
* su(n) = su(n-1) + u(1) + m (symbolic dims, explicit bases for n = 3, 4);
* M2(C) = C x H (explicit real-algebra isomorphism); det = e2 = t^2-|x|^2; Herm+(2) = future cone;
* e2 = (n-1)/(2n)(tr X)^2 + kappa(iX0,iX0)/(4n), kappa(A,B) = 2n tr AB checked as the Killing form
  (n = 2, 3, 4); signature (1, n^2-1); explicit X in the e2 future cone that is not PSD (n = 3);
  J -> J+0 preserves tr, e2 but not det; dim_R Herm(n) = n^2.
Prints PASS=<n> FAIL=<m> and the POSTER ERRATA list; exit 0 iff FAIL=0."""
import random
import sys
from collections import Counter
from fractions import Fraction as Fr
from itertools import combinations, product

import numpy as np
import sympy as sp

PASS = FAIL = 0
ERRATA = []
BACKGROUND = []


def ok(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL {name}")


def claim(name, poster, computed, correct=None):
    """Compare a poster value with a computed one.  A mismatch is recorded as an erratum; the check
    then passes only if the hand-entered corrected value agrees with the computation."""
    if poster == computed:
        ok(name, True)
    else:
        ERRATA.append(f"{name}: poster says {poster}, correct is {computed}")
        ok(name + " (corrected statement)", correct is not None and correct == computed)


# =====================================================================================
# Root systems, Weyl group, Freudenthal
# =====================================================================================
class RootSystem:
    def __init__(self, gram, vecs=None):
        """gram[i][j] = (alpha_i, alpha_j) (Fractions); vecs = optional simple roots in R^k."""
        self.B = [[Fr(x) for x in row] for row in gram]
        r = self.r = len(gram)
        self.vecs = vecs
        self.A = [[2 * self.B[i][j] / self.B[i][i] for j in range(r)] for i in range(r)]
        for row in self.A:
            assert all(x.denominator == 1 for x in row)
        self.A = [[int(x) for x in row] for row in self.A]
        simple = [tuple(int(k == i) for k in range(r)) for i in range(r)]
        roots, frontier = set(simple), list(simple)
        while frontier:
            new = []
            for b in frontier:
                for i in range(r):
                    p = sum(b[j] * self.A[i][j] for j in range(r))
                    c = list(b)
                    c[i] -= p
                    c = tuple(c)
                    if c not in roots:
                        roots.add(c)
                        new.append(c)
            frontier = new
        self.roots = roots
        self.pos = [b for b in roots if all(x >= 0 for x in b)]
        Ai = sp.Matrix(self.A).inv()
        self.Ainv = [[Fr(int(sp.fraction(Ai[i, j])[0]), int(sp.fraction(Ai[i, j])[1]))
                      for j in range(r)] for i in range(r)]
        self.posD = [self.dyn(a) for a in self.pos]
        self.cache = {}

    def nroots(self):
        return len(self.roots)

    def dim(self):
        return len(self.roots) + self.r

    def rip(self, a, b):  # inner product of root-coordinate vectors
        return sum(a[i] * b[j] * self.B[i][j] for i in range(self.r) for j in range(self.r))

    def dyn(self, a):  # root coords -> Dynkin labels
        return tuple(sum(self.A[i][j] * a[j] for j in range(self.r)) for i in range(self.r))

    def tocoords(self, lam):  # Dynkin labels -> root coords (Fractions)
        return [sum(self.Ainv[i][j] * lam[j] for j in range(self.r)) for i in range(self.r)]

    def wip(self, l, m):
        return self.rip(self.tocoords(l), self.tocoords(m))

    def height(self, lam):
        return sum(self.tocoords(lam))

    def refl(self, i, lam):
        li = lam[i]
        return tuple(lam[j] - li * self.A[j][i] for j in range(self.r))

    def dominant(self, lam):
        lam = tuple(lam)
        while True:
            i = next((i for i in range(self.r) if lam[i] < 0), None)
            if i is None:
                return lam
            lam = self.refl(i, lam)

    def leq(self, mu, lam):  # lam - mu in N-span of simple roots
        c = self.tocoords(tuple(l - m for l, m in zip(lam, mu)))
        return all(x.denominator == 1 and x >= 0 for x in c)

    def weyl_dim(self, lam):
        rho = (1,) * self.r
        lr = tuple(l + 1 for l in lam)
        num = den = Fr(1)
        for a in self.posD:
            num *= self.wip(lr, a)
            den *= self.wip(rho, a)
        d = num / den
        assert d.denominator == 1
        return int(d)

    def char(self, lam):
        """Weight multiplicities of the irrep with highest weight lam (Freudenthal)."""
        lam = tuple(lam)
        if lam in self.cache:
            return self.cache[lam]
        r = self.r
        lr = tuple(l + 1 for l in lam)
        c0 = self.wip(lr, lr)
        simpleD = [tuple(self.A[j][i] for j in range(r)) for i in range(r)]
        mult = {lam: 1}
        layer, depth = [lam], 0
        while layer:
            depth += 1
            cand = sorted({tuple(m - s for m, s in zip(mu, sd)) for mu in layer for sd in simpleD})
            new = []
            for mu in cand:
                if mu in mult or not self.leq(self.dominant(mu), lam):
                    continue
                s = Fr(0)
                for a in self.posD:
                    for k in range(1, depth + 1):
                        nu = tuple(m + k * x for m, x in zip(mu, a))
                        if nu in mult:
                            s += mult[nu] * self.wip(nu, a)
                mr = tuple(m + 1 for m in mu)
                m = 2 * s / (c0 - self.wip(mr, mr))
                assert m.denominator == 1 and m > 0
                mult[mu] = int(m)
                new.append(mu)
            layer = new
        self.cache[lam] = Counter(mult)
        return self.cache[lam]

    def decompose(self, ch):
        """Peel a weight multiset into irreps: returns Counter {highest weight: multiplicity}."""
        ch = Counter({k: v for k, v in ch.items() if v})
        out = Counter()
        while ch:
            assert all(v > 0 for v in ch.values())
            hw = max(ch, key=self.height)
            assert all(x >= 0 for x in hw)
            m = ch[hw]
            out[hw] += m
            for w, v in self.char(hw).items():
                ch[w] -= m * v
                if ch[w] == 0:
                    del ch[w]
        return out

    def w0_is_minus_one(self):
        r = self.r
        M = sp.eye(r)
        v = (1,) * r
        while True:
            i = next((i for i in range(r) if v[i] > 0), None)
            if i is None:
                break
            v = self.refl(i, v)
            S = sp.eye(r)
            for j in range(r):
                S[j, i] -= self.A[j][i]
            M = S * M
        assert v == (-1,) * r
        return M == -sp.eye(r), M

    def fs_exponent(self, lam):  # <lam, 2 rho^vee>
        t = Fr(0)
        lc = self.tocoords(lam)
        for a in self.pos:
            t += 2 * self.rip(lc, a) / self.rip(a, a)
        assert t.denominator == 1
        return int(t)

    def fundamental_of_dim(self, d):
        return [tuple(int(k == i) for k in range(self.r)) for i in range(self.r)
                if self.weyl_dim(tuple(int(k == i) for k in range(self.r))) == d]


def gram_from_vecs(vecs):
    return [[sum(Fr(a) * b for a, b in zip(u, v)) for v in vecs] for u in vecs]


def classical(kind, k):
    if kind == "A":
        vecs = [[int(j == i) - int(j == i + 1) for j in range(k + 1)] for i in range(k)]
    else:
        vecs = [[int(j == i) - int(j == i + 1) for j in range(k)] for i in range(k - 1)]
        last = {"B": [int(j == k - 1) for j in range(k)],
                "C": [2 * int(j == k - 1) for j in range(k)],
                "D": [int(j >= k - 2) for j in range(k)]}[kind]
        vecs.append(last)
    return RootSystem(gram_from_vecs(vecs), vecs)


def simply_laced(n, edges):
    g = [[Fr(2) if i == j else Fr(0) for j in range(n)] for i in range(n)]
    for i, j in edges:
        g[i][j] = g[j][i] = Fr(-1)
    return g


def E(n):
    edges = [(0, 2), (2, 3), (3, 4), (1, 3)] + [(i, i + 1) for i in range(4, n - 1)]
    return RootSystem(simply_laced(n, edges))


def block(*gs):
    n = sum(len(g) for g in gs)
    out = [[Fr(0)] * n for _ in range(n)]
    o = 0
    for g in gs:
        for i in range(len(g)):
            for j in range(len(g)):
                out[o + i][o + j] = Fr(g[i][j])
        o += len(g)
    return out


G2g = [[Fr(2), Fr(-3)], [Fr(-3), Fr(6)]]
F4g = [[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 1, Fr(-1, 2)], [0, 0, Fr(-1, 2), 1]]
G2, F4 = RootSystem(G2g), RootSystem(F4g)
E6, E7, E8 = E(6), E(7), E(8)
E8E8 = RootSystem(block(E8.B, E8.B))
A1, A2, C3 = classical("A", 1), classical("A", 2), classical("C", 3)


def so(n):
    return classical("B", (n - 1) // 2) if n % 2 else classical("D", n // 2)


SO = {n: so(n) for n in range(3, 17) if n != 4}

# ---------------- G2 data ----------------
lens = {a: G2.rip(a, a) for a in G2.roots}
LONG = {G2.dyn(a) for a in G2.roots if lens[a] == 6}
SHORT = {G2.dyn(a) for a in G2.roots if lens[a] == 2}
OUTER = {tuple(2 * x for x in s) for s in SHORT}
ZERO = (0, 0)
ok("G2 has 6 long and 6 short roots, ratio of squared lengths 3", len(LONG) == 6 == len(SHORT))
hw7 = next(s for s in SHORT if all(x >= 0 for x in s))
hw14 = next(s for s in LONG if all(x >= 0 for x in s))
hw27 = tuple(2 * x for x in hw7)
hw1 = (0, 0)
IRR = {hw1: 1, hw7: 7, hw14: 14, hw27: 27}
for hw, d in IRR.items():
    ok(f"G2 Weyl dim V({hw}) = {d}", G2.weyl_dim(hw) == d)
    ok(f"G2 Freudenthal multiset of {d} has size {d}", sum(G2.char(hw).values()) == d)
ok("G2 adjoint 14: weights = roots + 2 zeros",
   G2.char(hw14) == Counter({**{w: 1 for w in LONG | SHORT}, ZERO: 2}))


def chsum(*terms):  # terms: (hw, mult)
    c = Counter()
    for hw, m in terms:
        for w, v in G2.char(hw).items():
            c[w] += m * v
    return c


def named(dec):
    return {IRR.get(hw, ("?", hw)): m for hw, m in dec.items()}


def positions(ch, rank):
    """(long tips, short inner, outer, origin, total) of a G2 weight multiset."""
    out = []
    for S in (LONG, SHORT, OUTER):
        vals = {ch.get(w, 0) for w in S}
        assert len(vals) == 1, "not Weyl invariant"
        out.append(vals.pop())
    other = [w for w in ch if ch[w] and w not in LONG | SHORT | OUTER | {ZERO}]
    assert not other
    origin = ch.get(ZERO, 0) - rank
    total = 6 * out[0] + 6 * out[1] + 6 * out[2] + origin
    ok("total = sum of multiplicities - rank", total == sum(ch.values()) - rank)
    return tuple(out) + (origin, total)


# small exterior/symmetric powers of 7
W7 = [w for w, v in G2.char(hw7).items() for _ in range(v)]


def wsum(ws):
    return tuple(sum(c) for c in zip(*ws)) if ws else ZERO


L2 = Counter(wsum(c) for c in combinations(W7, 2))
L3 = Counter(wsum(c) for c in combinations(W7, 3))
S2 = Counter(wsum([W7[i], W7[j]]) for i in range(7) for j in range(i, 7))
ok("Lambda^2 7 = 14 + 7", named(G2.decompose(L2)) == {14: 1, 7: 1})
ok("Lambda^3 7 = 1 + 7 + 27", named(G2.decompose(L3)) == {1: 1, 7: 1, 27: 1})
ok("Sym^2 7 = 1 + 27", named(G2.decompose(S2)) == {1: 1, 27: 1})

# =====================================================================================
# POSTER 1
# =====================================================================================
for name, R, n in [("G2", G2, 12), ("F4", F4, 48), ("E6", E6, 72), ("E7", E7, 126), ("E8", E8, 240),
                   ("E8xE8", E8E8, 480), ("spin(1,9)=D5", SO[10], 40)]:
    claim(f"P1 root count {name}", n, R.nroots())
for name, R, d in [("F4", F4, 52), ("E6", E6, 78), ("E7", E7, 133), ("E8", E8, 248), ("E8xE8", E8E8, 496)]:
    claim(f"P1 dim {name}", d, R.dim())

ALG = [("R", 1, A1, "so(3)"), ("C", 2, A2, "su(3)"), ("H", 4, C3, "sp(3)"), ("O", 8, F4, "f4")]
TITS = {}
poster_J0 = {"R": 5, "C": 8, "H": 14, "O": 26}
poster_Der = {"R": 3, "C": 8, "H": 21, "O": 52}
poster_dims = {"R": 52, "C": 78, "H": 133, "O": 248}
groups = {"R": F4, "C": E6, "H": E7, "O": E8}
for A, a, D, dname in ALG:
    # explicit basis of J3(A): 3 real diagonal entries + 3 off-diagonal A-entries; trace kills 1
    basis = [("d", i, None) for i in range(3)] + [("o", p, k) for p in range(3) for k in range(a)]
    J0 = len(basis) - 1
    claim(f"P1 dim J3({A})_0", poster_J0[A], J0)
    claim(f"P1 dim Der J3({A}) = {dname}", poster_Der[A], D.dim())
    tits = 14 + 7 * J0 + D.dim()
    claim(f"P1 Tits dim 14+7*{J0}+{D.dim()}", poster_dims[A], tits)
    ok(f"P1 Tits dim equals root-system dim of {['F4','E6','E7','E8'][ALG.index((A,a,D,dname))]}",
       tits == groups[A].dim())
    TITS[A] = (J0, D.dim())

# per-position table
P1TABLE = {"G2": (1, 1, 0, 0, 12), "F4": (1, 6, 0, 6, 48), "E6": (1, 9, 0, 12, 72),
           "E7": (1, 15, 0, 30, 126), "E8": (1, 27, 0, 72, 240), "E8xE8": (2, 54, 0, 144, 480),
           "spin(1,9)": (1, 5, 0, 4, 40), "Cl(1,9)": (32, 96, 16, 160, 1024)}
rowch = {"G2": (chsum((hw14, 1)), G2)}
for A, R in zip("RCHO", ["F4", "E6", "E7", "E8"]):
    J0, Dd = TITS[A]
    rowch[R] = (chsum((hw14, 1), (hw1, Dd), (hw7, J0)), groups[A])
rowch["E8xE8"] = (rowch["E8"][0] + rowch["E8"][0], E8E8)
# spin(1,9): so(10) roots pushed to G2 (computed below, function defined here)
nz7 = [w for w in G2.char(hw7) if w != ZERO]
s1 = hw7
s2, s3 = next((u, v) for u in nz7 for v in nz7
              if u != v and tuple(a + b + c for a, b, c in zip(s1, u, v)) == ZERO)
ok("short roots s1+s2+s3 = 0 and {+-s_i} = weights of 7",
   set(nz7) == {s1, s2, s3} | {tuple(-x for x in s) for s in (s1, s2, s3)})
SVEC = [s1, s2, s3]


def restrict(v):
    """Vector in the SO(n) torus e-basis (Fractions) -> G2 weight, e1,e2,e3 -> s1,s2,s3, others -> 0."""
    out = [sum(Fr(v[i]) * SVEC[i][j] for i in range(min(3, len(v)))) for j in range(2)]
    assert all(x.denominator == 1 for x in out)
    return tuple(int(x) for x in out)


def so_adjoint_g2(n):
    R = SO[n]
    ch = Counter()
    for a in R.roots:
        ev = [sum(a[i] * R.vecs[i][j] for i in range(R.r)) for j in range(len(R.vecs[0]))]
        ch[restrict(ev)] += 1
    ch[ZERO] += R.r
    return ch, R


rowch["spin(1,9)"] = so_adjoint_g2(10)

# Clifford: Lambda(V10), V10 = 7 + 3.1
V10 = W7 + [ZERO] * 3
CL = Counter()
for k in range(11):
    for c in combinations(range(10), k):
        CL[wsum([V10[i] for i in c])] += 1
clroot = type("X", (), {"r": 0})()
rowch["Cl(1,9)"] = (CL, clroot)
claim("P1 Cl(1,9) restricted to G2", {1: 32, 7: 48, 14: 16, 27: 16}, named(G2.decompose(CL)))
for row, (ch, R) in rowch.items():
    claim(f"P1 per-position row {row}", P1TABLE[row], positions(ch, R.r))
ok("P1 6*32+6*96+6*16+160 = 1024 = 2^10 = |Lambda V10|", sum(CL.values()) == 1024 == 2 ** 10
   and 6 * 32 + 6 * 96 + 6 * 16 + 160 == sum(CL.values()))

# ---- octonions (Cayley-Dickson) ----


def conj(x):
    return [x[0]] + [-c for c in x[1:]]


def cd(x, y):
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return ([p - q for p, q in zip(cd(a, c), cd(conj(d), b))]
            + [p + q for p, q in zip(cd(d, a), cd(b, conj(c)))])


def unit(i, n=8):
    return [int(k == i) for k in range(n)]


TAB = {}
for i in range(8):
    for j in range(8):
        p = cd(unit(i), unit(j))
        nzk = [k for k in range(8) if p[k]]
        TAB[i, j] = (nzk, p)
ok("octonion basis product e_i e_j = +-e_(i xor j)",
   all(TAB[i, j][0] == [i ^ j] and abs(TAB[i, j][1][i ^ j]) == 1 for i in range(8) for j in range(8)))
xs, ys = sp.symbols("x0:8", real=True), sp.symbols("y0:8", real=True)
xy = cd(list(xs), list(ys))
ok("octonions normed: N(xy) = N(x)N(y) (symbolic)",
   sp.expand(sum(c ** 2 for c in xy) - sum(c ** 2 for c in xs) * sum(c ** 2 for c in ys)) == 0)
rng = random.Random(20261215)
alt = True
for _ in range(200):
    x = [rng.randint(-5, 5) for _ in range(8)]
    y = [rng.randint(-5, 5) for _ in range(8)]
    alt &= cd(x, cd(x, y)) == cd(cd(x, x), y) and cd(cd(y, x), x) == cd(y, cd(x, x))
ok("octonions alternative on 200 integer samples", alt)
nonassoc = any(cd(cd(unit(1), unit(2)), unit(4)) != cd(unit(1), cd(unit(2), unit(4))) for _ in [0])
ok("octonions not associative (e1 e2) e4 != e1 (e2 e4)", nonassoc)
# Fano
lines_oct = {frozenset((i, j, i ^ j)) for i in range(1, 8) for j in range(1, 8) if i != j}
pts = [v for v in product((0, 1), repeat=3) if any(v)]
lines_f2 = {frozenset(map(lambda v: v[0] * 4 + v[1] * 2 + v[2], t)) for t in combinations(pts, 3)
            if all((a + b + c) % 2 == 0 for a, b, c in zip(*t))}
ok("P2 Fano: 7 lines a+b+c = 0 in F2^3", len(lines_f2) == 7)
ok("P2 Fano lines = support triples of the octonion product", lines_f2 == lines_oct)
ok("P2 Fano: every point on 3 lines, every pair of points on exactly 1 line",
   all(sum(p in L for L in lines_f2) == 3 for p in range(1, 8))
   and all(sum({p, q} <= L for L in lines_f2) == 1 for p, q in combinations(range(1, 8), 2)))

# ---- Clifford gamma matrices ----
Lmat = []
for i in range(1, 8):
    M = np.zeros((8, 8), dtype=np.int64)
    for j in range(8):
        p = TAB[i, j][1]
        for k in range(8):
            M[k, j] = p[k]
    Lmat.append(M)
I8, I16 = np.eye(8, dtype=np.int64), np.eye(16, dtype=np.int64)
Z8 = np.zeros((8, 8), dtype=np.int64)
X2 = np.array([[0, 1], [1, 0]])
Zp = np.array([[1, 0], [0, -1]])
Ep = np.array([[0, 1], [-1, 0]])
I2 = np.eye(2, dtype=np.int64)
G08 = [np.block([[Z8, L], [L, Z8]]) for L in Lmat] + [np.block([[Z8, I8], [-I8, Z8]])]   # squares -1
G80 = [np.block([[Z8, L], [-L, Z8]]) for L in Lmat] + [np.block([[Z8, I8], [I8, Z8]])]  # squares +1
CL19 = [np.kron(I16, X2)] + [np.kron(g, Zp) for g in G08] + [np.kron(I16, Ep)]
CL91 = [np.kron(g, Zp) for g in G80] + [np.kron(I16, X2), np.kron(I16, Ep)]


def clifford_check(name, gens, signs, N):
    n = len(gens)
    Id = np.eye(N, dtype=np.int64)
    ok(f"{name}: squares {signs}", all(np.array_equal(g @ g, s * Id) for g, s in zip(gens, signs)))
    ok(f"{name}: pairwise anticommute",
       all(np.array_equal(gens[i] @ gens[j] + gens[j] @ gens[i], 0 * Id)
           for i in range(n) for j in range(i + 1, n)))
    mons = []
    for k in range(n + 1):
        for c in combinations(range(n), k):
            m = Id.copy()
            for i in c:
                m = m @ gens[i]
            mons.append(m.reshape(-1))
    Mf = np.array(mons, dtype=np.float64)
    Gm = Mf @ Mf.T
    ok(f"{name}: {len(mons)} monomials trace-orthogonal, tr(m_I m_J^T) = {N} delta (span M{N}(R))",
       len(mons) == N * N and np.array_equal(Gm, N * np.eye(len(mons))))


clifford_check("Cl(0,8) from octonions", G08, [-1] * 8, 16)
clifford_check("P1 Cl(1,9) (gamma_0^2=+1, nine -1)", CL19, [1] + [-1] * 9, 32)
clifford_check("P1 Cl(9,1) (nine +1, one -1)", CL91, [1] * 9 + [-1], 32)
ok("Cl(p,q) real matrix algebra case: p-q = -8, 8 both = 0 mod 8", (1 - 9) % 8 == 0 == (9 - 1) % 8)

# ---- reality ----
for name, R, expect in [("G2", G2, True), ("F4", F4, True), ("E7", E7, True), ("E8", E8, True),
                        ("B4", SO[9], True), ("D8", SO[16], True), ("E6", E6, False), ("D5", SO[10], False)]:
    ok(f"-w0 = 1 for {name} is {expect}", R.w0_is_minus_one()[0] == expect)
w56 = E7.fundamental_of_dim(56)
ok("E7 has exactly one fundamental of dim 56", len(w56) == 1)
claim("P1 E7 56 pseudoreal (FS exponent odd)", "pseudoreal",
      "pseudoreal" if E7.fs_exponent(w56[0]) % 2 else "real")
w27 = E6.fundamental_of_dim(27)
ok("E6 has two fundamentals of dim 27", len(w27) == 2)
isminus, M0 = E6.w0_is_minus_one()
mw = tuple(-x for x in (M0 * sp.Matrix(w27[0])))
claim("P1 E6 27 complex (dual -w0(lambda) != lambda)", "complex",
      "complex" if mw != w27[0] and mw == w27[1] else "self-dual")
spin128 = [w for w in SO[16].fundamental_of_dim(128)]
ok("D8 has two half-spin fundamentals of dim 128", len(spin128) == 2)
claim("P1 Spin(16) half-spin 128 real", "real",
      "real" if all(SO[16].fs_exponent(w) % 2 == 0 for w in spin128) else "quaternionic")
s16 = SO[9].fundamental_of_dim(16)
claim("P1 Spin(9) 16 real", "real", "real" if SO[9].fs_exponent(s16[0]) % 2 == 0 else "quaternionic")
BACKGROUND.append("P1: Frobenius-Schur sign formula (-1)^<lambda,2rho^vee> for self-dual irreps; "
                  "Cl(p,q) mod-8 classification beyond the two explicit cases; the G2 x commutant "
                  "subgroups and the Tits decompositions themselves (only dims/weights checked)")

# =====================================================================================
# POSTER 2
# =====================================================================================
dimso = {2: 1, **{n: R.dim() for n, R in SO.items()}, 4: 6}
D2 = RootSystem(gram_from_vecs([[1, -1], [1, 1]]))
ok("so(4) = D2 = A1+A1: 4 roots, dim 6", D2.nroots() == 4 and D2.dim() == 6)
ok("so(n) dims from B/D root systems = n(n-1)/2, n = 3..16",
   all(dimso[n] == n * (n - 1) // 2 for n in range(2, 17)))
P2SQ = {(1, 1): 2, (1, 2): 3, (1, 4): 5, (1, 8): 9, (2, 2): 4, (2, 4): 6, (2, 8): 10, (4, 4): 8,
        (4, 8): 12, (8, 8): 16}
for (a, b), n in P2SQ.items():
    claim(f"P2 L2({a},{b}) = so({n})", n, a + b)
    ok(f"P2 dim so({a})+so({b})+{a}*{b} = dim so({a+b})",
       (dimso[a] if a > 1 else 0) + (dimso[b] if b > 1 else 0) + a * b == dimso[a + b])
nn = sp.symbols("n")
ok("P2 14 + 7(n-6) + (n-7)(n-8)/2 = n(n-1)/2 (symbolic)",
   sp.expand(14 + 7 * (nn - 6) + (nn - 7) * (nn - 8) / 2 - nn * (nn - 1) / 2) == 0)
for n in range(7, 17):
    ch, R = so_adjoint_g2(n)
    formula = {14: 1, 7: n - 6, 1: (n - 7) * (n - 8) // 2}
    formula = {k: v for k, v in formula.items() if v}
    ok(f"P2 so({n}) roots restricted to G2 = 14 + {n-6}.7 + {(n-7)*(n-8)//2}.1",
       named(G2.decompose(ch)) == formula)
    Vn = W7 + [ZERO] * (n - 7)
    ok(f"P2 Lambda^2 V_{n} weights = so({n}) restricted roots + rank zeros",
       Counter(wsum(c) for c in combinations(Vn, 2)) == ch)
P2TABLE = {7: None, 9: (1, 4, 2, 32), 10: (1, 5, 4, 40), 12: (1, 7, 12, 60), 16: (1, 11, 40, 112)}
claim("P2 per-position G2", (1, 1, 0, 12), tuple(positions(chsum((hw14, 1)), 2)[i] for i in (0, 1, 3, 4)))
for n in (9, 10, 12, 16):
    claim(f"P2 root count so({n})", P2TABLE[n][3], SO[n].nroots())
    ch, R = so_adjoint_g2(n)
    p = positions(ch, R.r)
    ok(f"P2 so({n}) has no outer (2x short) weights", p[2] == 0)
    claim(f"P2 per-position so({n})", P2TABLE[n], (p[0], p[1], p[3], p[4]))


def spinor_g2(n, chirality=None):
    k = n // 2
    ch = Counter()
    for sg in product((1, -1), repeat=k):
        if chirality is not None and sg.count(-1) % 2 != chirality:
            continue
        ch[restrict([Fr(s, 2) for s in sg])] += 1
    return ch


# orthogonal + spinor readings; total G2 content vs Tits
reading = {
    "F4": (9, [(spinor_g2(9), 1)], 0, 36 + 16),
    "E6": (10, [(spinor_g2(10, 0), 1), (spinor_g2(10, 1), 1)], 1, 45 + 32 + 1),
    "E7": (12, [(spinor_g2(12, 0), 2)], 3, 66 + 64 + 3),
    "E8": (16, [(spinor_g2(16, 0), 1)], 0, 120 + 128),
}
TAN = {"F4": 2, "E6": 4, "E7": 8, "E8": 16}
for G, (n, spins, extra, pdim) in reading.items():
    adj, _ = so_adjoint_g2(n)
    sp_ch = Counter()
    for c, m in spins:
        for w, v in c.items():
            sp_ch[w] += m * v
    tot = adj + sp_ch
    tot[ZERO] += extra
    claim(f"P2 orthogonal+spinor dim {G}", pdim, sum(tot.values()))
    ok(f"P2 {G}: so({n})+spinor G2 content = Tits G2 content", tot == rowch[G][0])
    sdim = sum(sp_ch.values())
    claim(f"P2 tangent G2 content of {G}/H", {1: TAN[G], 7: TAN[G]}, named(G2.decompose(sp_ch)))
    BIG = {"F4": F4, "E6": E6, "E7": E7, "E8": E8}[G]
    hdim = SO[n].dim() + {"F4": 0, "E6": 1, "E7": A1.dim(), "E8": 0}[G]
    claim(f"P2 Rosenfeld dim {G} - dim H", 2 * 8 * {"F4": 1, "E6": 2, "E7": 4, "E8": 8}[G], BIG.dim() - hdim)
    ok(f"P2 Rosenfeld tangent = spinor part, dim {sdim}", BIG.dim() - hdim == sdim)
    claim(f"P2 Clifford rank for {G}", {"F4": 9, "E6": 10, "E7": 12, "E8": 16}[G],
          next(m for m in range(3, 17) if m * (m - 1) // 2 == SO[n].dim()))
for n, d in [(9, 16), (10, 16), (12, 32), (16, 128)]:
    ok(f"spinor of so({n}) has dim {d} (Weyl dim formula)", d in
       [SO[n].weyl_dim(w) for w in [tuple(int(k == i) for k in range(SO[n].r)) for i in range(SO[n].r)]])
BACKGROUND.append("P2: identification L2(A,B) = so(a+b) (only the table and dims are checked); "
                  "existence of Spin(9) < F4, Spin(10)U(1) < E6, Spin(12)Sp(1) < E7, Spin(16) < E8 "
                  "and the so(n)+spinor brackets (only G2 content and dims are checked); "
                  "the real form E8(-24) and so(12,4) < E8(-24)")

# Lorentzian strip
t, x = sp.symbols("t x", real=True)
z = sp.symbols("z0:8", real=True)


def inertia(M):
    M = [[Fr(int(sp.fraction(v)[0]), int(sp.fraction(v)[1])) for v in row] for row in M]
    n = len(M)
    pos = neg = 0
    active = list(range(n))
    while active:
        piv = next((i for i in active if M[i][i] != 0), None)
        if piv is None:
            pr = next(((i, j) for i in active for j in active if i < j and M[i][j] != 0), None)
            if pr is None:
                break
            i, j = pr
            for k in range(n):
                M[i][k] += M[j][k]
            for k in range(n):
                M[k][i] += M[k][j]
            piv = i
        p = M[piv][piv]
        pos, neg = (pos + 1, neg) if p > 0 else (pos, neg + 1)
        active.remove(piv)
        fs = {a: M[a][piv] / p for a in active}
        for a in active:
            for k in range(n):
                M[a][k] -= fs[a] * M[piv][k]
        for a in active:
            for k in range(n):
                M[k][a] -= fs[a] * M[k][piv]
    return pos, neg


def quad_signature(expr, vars_):
    H = sp.hessian(expr, vars_) / 2
    return inertia(H.tolist())


q2 = t ** 2 - x ** 2
zC = z[0] + sp.I * z[1]
detC = sp.Matrix([[t + x, zC], [sp.conjugate(zC), t - x]]).det()
ok("P2 det Herm(2,C) = t^2-x^2-|z|^2", sp.expand(detC - (q2 - z[0] ** 2 - z[1] ** 2)) == 0)
claim("P2 Herm(2,C) signature", (1, 3), quad_signature(sp.expand(detC), [t, x, z[0], z[1]]))


def qmat(a, b, c, d):
    return sp.Matrix([[a + b * sp.I, c + d * sp.I], [-c + d * sp.I, a - b * sp.I]])


Qz = qmat(*z[:4])
Qzbar = qmat(z[0], -z[1], -z[2], -z[3])
ok("quaternion rep: qbar maps to conjugate transpose", sp.simplify(Qzbar - Qz.H) == sp.zeros(2))
MH = sp.BlockMatrix([[(t + x) * sp.eye(2), Qz], [Qzbar, (t - x) * sp.eye(2)]]).as_explicit()
qH = q2 - sum(v ** 2 for v in z[:4])
ok("P2 det Herm(2,H) via C^4 rep = (t^2-x^2-|q|^2)^2", sp.expand(MH.det() - qH ** 2) == 0)
claim("P2 Herm(2,H) signature", (1, 5), quad_signature(qH, [t, x, *z[:4]]))
zz = cd(list(z), conj(list(z)))
nz = sum(v ** 2 for v in z)
ok("P2 octonion z zbar = |z|^2 (real part) and imaginary parts vanish",
   sp.expand(zz[0] - nz) == 0 and all(sp.expand(c) == 0 for c in zz[1:]))
detO = sp.expand((t + x) * (t - x) - zz[0])
claim("P2 Herm(2,O) signature (det = ac - z zbar)", (1, 9), quad_signature(detO, [t, x, *z]))
# E8(-24)
k_dim = E7.dim() + A1.dim()
claim("P2 E8(-24) dim k = e7+su(2)", 136, k_dim)
claim("P2 E8(-24) character dim p - dim k", -24, (E8.dim() - k_dim) - k_dim)
claim("P2 E8 = so(12,4)+128 dims", 248, SO[16].dim() + 128)
kso = SO[12].dim() + D2.dim()
ok("P2 so(12,4): compact part so(12)+so(4) = 72, so 128 must split 64+64 to give k = 136",
   kso == 72 and k_dim - kso == 64 and (E8.dim() - k_dim) - (SO[16].dim() - kso) == 64)

# =====================================================================================
# POSTER 3
# =====================================================================================


def gellmann(n):
    out = []
    for j in range(n):
        for k in range(j + 1, n):
            S = sp.zeros(n)
            S[j, k] = S[k, j] = 1
            Aa = sp.zeros(n)
            Aa[j, k], Aa[k, j] = -sp.I, sp.I
            out += [S, Aa]
    for l in range(1, n):
        D = sp.zeros(n)
        for j in range(l):
            D[j, j] = 1
        D[l, l] = -l
        out.append(sp.sqrt(sp.Rational(2, l * (l + 1))) * D)
    return out


for n in (2, 3):
    lam = gellmann(n)
    ok(f"P3 n={n}: {n*n-1} Gell-Mann, Hermitian traceless, tr l_a l_b = 2 delta",
       len(lam) == n * n - 1 and all(L.H == L and L.trace() == 0 for L in lam)
       and all(sp.simplify((lam[a] * lam[b]).trace() - 2 * (a == b)) == 0
               for a in range(len(lam)) for b in range(len(lam))))
    es = [sp.sqrt(sp.Rational(2, n)) * sp.eye(n)] + [sp.I * L for L in lam]
    re_ = sp.symbols(f"u0:{n*n}", real=True)
    im_ = sp.symbols(f"v0:{n*n}", real=True)
    J = sum(((re_[a] + sp.I * im_[a]) * es[a] for a in range(n * n)), sp.zeros(n))
    trX = sp.expand((J * J.H).trace())
    claim(f"P3 tr X = 2 sum|Z_a|^2 (n={n})", 0,
          sp.simplify(trX - 2 * sum(re_[a] ** 2 + im_[a] ** 2 for a in range(n * n))))

# Z fills the closed unit disk
Zin = True
for _ in range(300):
    Aq = Fr(rng.randint(0, 20), 20)
    r_ = Fr(rng.randint(1, 30), 30)                 # e^{-H/tau} in (0,1]
    tq = Fr(rng.randint(-50, 50), 7)
    u = (Fr(1) - tq * tq) / (1 + tq * tq), 2 * tq / (1 + tq * tq)   # rational point of unit circle
    assert u[0] ** 2 + u[1] ** 2 == 1
    Zr, Zi = Aq * r_ + (1 - Aq) * u[0], (1 - Aq) * u[1]
    Zin &= Zr * Zr + Zi * Zi <= 1
ok("P3 Z = A r + (1-A) u with r in (0,1], |u| = 1 lies in the closed disk (300 rational samples)", Zin)
Zonto = True
samples = [(Fr(0), Fr(0)), (Fr(1), Fr(0)), (Fr(-1), Fr(0)), (Fr(3, 5), Fr(4, 5))]
while len(samples) < 400:
    w = (Fr(rng.randint(-40, 40), 40), Fr(rng.randint(-40, 40), 40))
    if w[0] ** 2 + w[1] ** 2 <= 1:
        samples.append(w)
for wr, wi in samples:
    if (wr, wi) == (1, 0):
        Aq, u = Fr(1), (Fr(1), Fr(0))           # A = 1, H = 0
    else:
        dr, di = wr - 1, wi
        s = -2 * dr / (dr * dr + di * di)       # 1 + s d is the second intersection of the chord
        u = (1 + s * dr, s * di)
        Aq = 1 - 1 / s
    Zonto &= (u[0] ** 2 + u[1] ** 2 == 1 and 0 <= Aq <= 1
              and Aq + (1 - Aq) * u[0] == wr and (1 - Aq) * u[1] == wi)
ok("P3 every rational point of the closed disk is A.1 + (1-A)u with H = 0 (400 points incl. 0, 1, -1, boundary)",
   Zonto)
BACKGROUND.append("P3: Z-disk statement for real (non-rational) points rests on the chord argument "
                  "(|Z| <= A e^{-H/tau} + B <= 1; conversely w = A + (1-A)u with u the second "
                  "intersection of the chord from 1 through w, A = 1 - 1/s, s >= 1 iff |w| <= 1), "
                  "assuming tau > 0, S/hbar real")

# naturality, gauge
jr = sp.symbols("j0:8", real=True)
kr = sp.symbols("k0:8", real=True)
Jg = sp.Matrix(2, 2, [jr[2 * i] + sp.I * jr[2 * i + 1] for i in range(4)])
Kg = sp.Matrix(2, 2, [kr[2 * i] + sp.I * kr[2 * i + 1] for i in range(4)])
Xg = Jg * Jg.H


def dsum0(M, m=1):
    out = sp.zeros(M.rows + m)
    out[:M.rows, :M.cols] = M
    return out


def zero(M):
    return sp.expand(M) == sp.zeros(*M.shape)


ok("P3 naturality J -> J+0", zero(dsum0(Jg) * dsum0(Jg).H - dsum0(Xg)))
from sympy.physics.quantum import TensorProduct as TP  # noqa: E402
ok("P3 naturality J -> J x I_3", zero(TP(Jg, sp.eye(3)) * TP(Jg, sp.eye(3)).H - TP(Xg, sp.eye(3))))
ok("P3 c(J x K) = c(J) x c(K)", zero(TP(Jg, Kg) * TP(Jg, Kg).H - TP(Xg, Kg * Kg.H)))
Kah = sp.Matrix([[sp.I, 1 + sp.I], [-1 + sp.I, 2 * sp.I]])
ok("Cayley seed is anti-Hermitian", Kah.H == -Kah)
U = (sp.eye(2) - Kah) * (sp.eye(2) + Kah).inv()
ok("Cayley transform U is unitary (exact, Gaussian rationals)", zero(U * U.H - sp.eye(2)))
ok("P3 gauge invariance X(JU) = X(J)", zero((Jg * U) * (Jg * U).H - Xg))
ok("P3 covariance X(GJ) = G X G^dagger (generic G)", zero((Kg * Jg) * (Kg * Jg).H - Kg * Xg * Kg.H))

# su(n) = su(n-1) + u(1) + m
claim("P3 n^2-1 = (n^2-2n) + 1 + 2(n-1)", 0, sp.expand((nn ** 2 - 2 * nn) + 1 + 2 * (nn - 1) - (nn ** 2 - 1)))
ok("P3 dim su(n-1) = (n-1)^2-1 = n^2-2n", sp.expand((nn - 1) ** 2 - 1 - (nn ** 2 - 2 * nn)) == 0)


def realvec(M):
    return [sp.re(v) for v in M] + [sp.im(v) for v in M]


for n in (3, 4):
    sub = [sp.I * dsum0(L) for L in gellmann(n - 1)]
    u1 = sp.I * sp.diag(*([1] * (n - 1) + [-(n - 1)]))
    m = []
    for k in range(n - 1):
        E1 = sp.zeros(n)
        E1[k, n - 1], E1[n - 1, k] = 1, -1
        E2 = sp.zeros(n)
        E2[k, n - 1] = E2[n - 1, k] = sp.I
        m += [E1, E2]
    allb = sub + [u1] + m
    rank = sp.Matrix([realvec(M) for M in allb]).rank()
    ok(f"P3 su({n}) = su({n-1}) + u(1) + m: bases {len(sub)}+1+{len(m)}, all in su({n}), rank {n*n-1}",
       len(m) == 2 * (n - 1) and rank == n * n - 1 and all(M.H == -M and M.trace() == 0 for M in allb))
    ok(f"P3 n={n}: [u(1), su(n-1)] = 0, [u(1), m] in m nonzero",
       all(zero(u1 * S - S * u1) for S in sub)
       and sp.Matrix([realvec(M) for M in m + [u1 * mm - mm * u1 for mm in m]]).rank() == len(m))

# M2(C) = C x H
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
rho = [sp.eye(2)] + [-sp.I * s for s in sig]
qmul = {}   # quaternion table from the defining relations via the Cayley-Dickson product
for a in range(4):
    for b in range(4):
        qmul[a, b] = cd(unit(a, 4), unit(b, 4))
ok("rho is a homomorphism H -> M2(C) (all 16 basis products)",
   all(zero(rho[a] * rho[b] - sum((c * rho[k] for k, c in enumerate(qmul[a, b])), sp.zeros(2)))
       for a in range(4) for b in range(4)))
img = [rho[a] for a in range(4)] + [sp.I * rho[a] for a in range(4)]
claim("P3 C x H -> M2(C) bijective (real rank of 8 images)", 8, sp.Matrix([realvec(M) for M in img]).rank())
tx = sp.symbols("t1:4", real=True)
X2 = t * sp.eye(2) + sum((tx[i] * sig[i] for i in range(3)), sp.zeros(2))
xx = sum(v ** 2 for v in tx)
e2_2 = X2[0, 0] * X2[1, 1] - X2[0, 1] * X2[1, 0]
ok("P3 det X2 = t^2 - |x|^2 = e2(X2)", sp.expand(X2.det() - (t ** 2 - xx)) == 0
   and sp.expand(e2_2 - X2.det()) == 0)
lamb = sp.symbols("lamb")
ok("P3 char poly of X2 = (lamb - t)^2 - |x|^2, eigenvalues t +- |x|",
   sp.expand(X2.charpoly(lamb).as_expr() - ((lamb - t) ** 2 - xx)) == 0)
fut = True
for _ in range(300):
    tt = Fr(rng.randint(-10, 10), 3)
    v = [Fr(rng.randint(-10, 10), 3) for _ in range(3)]
    n2 = sum(c * c for c in v)
    psd = tt >= 0 and tt * tt - n2 >= 0           # min eigenvalue t - |x| >= 0
    cone = tt >= 0 and tt * tt >= n2
    Xm = sp.Matrix(t * sp.eye(2) + sum((tx[i] * sig[i] for i in range(3)), sp.zeros(2))).subs(
        {t: tt, tx[0]: v[0], tx[1]: v[1], tx[2]: v[2]})
    # independent PSD test: all principal minors >= 0
    pm = Xm[0, 0] >= 0 and Xm[1, 1] >= 0 and Xm.det() >= 0
    fut &= psd == cone == pm
ok("P3 Herm+(2) = closed future cone (300 rational samples, principal-minor PSD test)", fut)


def herm_basis(n):
    B = []
    for j in range(n):
        D = sp.zeros(n)
        D[j, j] = 1
        B.append(D)
    for j in range(n):
        for k in range(j + 1, n):
            S = sp.zeros(n)
            S[j, k] = S[k, j] = 1
            T = sp.zeros(n)
            T[j, k], T[k, j] = sp.I, -sp.I
            B += [S, T]
    return B


def e2(M):
    n = M.rows
    return sum(M[i, i] * M[j, j] - M[i, j] * M[j, i] for i in range(n) for j in range(i + 1, n))


for n in (1, 2, 3, 4, 5):
    Bh = herm_basis(n)
    claim(f"P3 dim_R Herm({n}) = n^2", n * n,
          sp.Matrix([realvec(M) for M in Bh]).rank() if all(M.H == M for M in Bh) else -1)


def killing_check(n):
    basis = [sp.I * L for L in gellmann(n)]

    def coords(M):
        return [sp.nsimplify(sp.expand((M * (-bb)).trace() / 2)) for bb in basis]
    ad = []
    for Xb in basis:
        cols = [coords(Xb * Yb - Yb * Xb) for Yb in basis]
        ad.append(sp.Matrix(cols).T)
    good = True
    for a in range(len(basis)):
        for b in range(a, len(basis)):
            good &= sp.simplify((ad[a] * ad[b]).trace() - 2 * n * (basis[a] * basis[b]).trace()) == 0
    return good


for n in (2, 3, 4):
    ok(f"P3 Killing form of su({n}) = 2n tr(AB) (from ad matrices)", killing_check(n))
    Bh = herm_basis(n)
    us = sp.symbols(f"w0:{n*n}", real=True)
    Xs = sum((us[i] * Bh[i] for i in range(n * n)), sp.zeros(n))
    T = Xs.trace()
    X0 = Xs - T / n * sp.eye(n)
    kap = 2 * n * ((sp.I * X0) * (sp.I * X0)).trace()
    form = sp.Rational(n - 1, 2 * n) * T ** 2 + kap / (4 * n)
    E2 = sp.expand(e2(Xs))
    claim(f"P3 e2 = (n-1)/(2n)(trX)^2 + kappa(iX0,iX0)/(4n), n={n}", 0, sp.expand(E2 - form))
    claim(f"P3 e2 signature on Herm({n})", (1, n * n - 1), quad_signature(E2, list(us)))
Xc = sp.diag(1, 1, sp.Rational(-1, 4))
ok("P3 n=3: X = diag(1,1,-1/4) has tr X > 0, e2(X) = 1/2 > 0 but eigenvalue -1/4 < 0 (not PSD)",
   Xc.trace() > 0 and e2(Xc) == sp.Rational(1, 2) and min(Xc.eigenvals()) < 0)
ok("P3 PSD => in e2 future cone (diag(a,b,c), a,b,c >= 0 rational samples)",
   all(e2(sp.diag(*d)) >= 0 and sum(d) >= 0 for d in
       [[Fr(rng.randint(0, 9), 4) for _ in range(3)] for _ in range(100)]))
X3 = dsum0(Xg)
ok("P3 J -> J+0 preserves tr and e2", sp.expand(X3.trace() - Xg.trace()) == 0
   and sp.expand(e2(X3) - e2(Xg)) == 0)
claim("P3 J -> J+0 does not preserve det (det(X+0) = 0 vs det X generic)", True,
      sp.expand(X3.det()) == 0 and sp.expand(Xg.det()) != 0)
claim("P3 closure space Herm(2) real dim", 4, sp.Matrix([realvec(M) for M in herm_basis(2)]).rank())
BACKGROUND.append("P3: the remark that the e2 identity holds for every n (it is stated for n >= 3; "
                  "checked here for n = 2, 3, 4, and it is an identity e2 = (T^2 - tr X^2)/2 in general)")

print(f"PASS={PASS} FAIL={FAIL}")
print("POSTER ERRATA:" + ("" if ERRATA else " none"))
for e in ERRATA:
    print("POSTER ERRATA: " + e)
for b in BACKGROUND:
    print("BACKGROUND (not computed): " + b)
sys.exit(0 if FAIL == 0 else 1)
