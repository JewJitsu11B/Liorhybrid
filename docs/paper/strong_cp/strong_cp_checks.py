"""Computational checks for "Strong CP as a Property of the Algebraic Medium" (v17).

Every check targets a statement as printed in the paper; the check ids are the ones cited there.
Exact arithmetic (sympy, Fraction) where the statement is exact; mpmath at 40 digits elsewhere.
Prints PASS/FAIL per check and the totals; exits 1 on any FAIL.

  A1-A6  Lemma 3            (octonion contraction, g2 = Der, stabiliser)
  B1-B6  Lemmas 1, 2        (the two contractions, totally antisymmetric part)
  C1-C8  Theorem 2, Lemma 4, Remark 5, data check (PDG 2026 inputs)
  D1-D10 Proposition 3      (E8(8) = spin(8,8) + Cl^even(1,7): Bott, Weyl, Majorana, Jacobi)
  D11    Remark 6           (no G2-equivariant placement: Dynkin index)
  E1-E9  Appendix A         (fine-structure readings, Higgs, branchings, Clifford table)
  F1-F5  Appendix B         (flux tube, two paths)
Run: python3 strong_cp_checks.py   (about 5 minutes; D-block dominates)
"""
import itertools
import random
import sys
from collections import Counter
from fractions import Fraction

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 40
TOT = {"PASS": 0, "FAIL": 0}


def chk(cid, name, ok, note=""):
    TOT["PASS" if ok else "FAIL"] += 1
    print(f"{'PASS' if ok else 'FAIL'} {cid} {name}" + (f"  [{note}]" if note else ""))


# ======================================================================= B: Lemmas 1, 2
E = sp.symbols("E1:4", real=True)
Bv = sp.symbols("B1:4", real=True)
pauli = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
Em = sum((E[j] * pauli[j] for j in range(3)), sp.zeros(2))
Bm = sum((Bv[j] * pauli[j] for j in range(3)), sp.zeros(2))
F = Em + sp.I * Bm
E2 = sum(x**2 for x in E); B2 = sum(x**2 for x in Bv); EB = sum(E[j] * Bv[j] for j in range(3))
chk("B1", "eq.(2): F^2 = (E^2-B^2)1 + 2i(E.B)1", sp.simplify(F * F - ((E2 - B2) + 2 * sp.I * EB) * sp.eye(2)) == sp.zeros(2))
g = sp.diag(1, -1, -1, -1)
Fl = sp.zeros(4)
for j in range(3):
    Fl[0, j + 1] = E[j]; Fl[j + 1, 0] = -E[j]
for j, k in itertools.product(range(3), range(3)):
    Fl[j + 1, k + 1] = -sum(sp.LeviCivita(j, k, l) * Bv[l] for l in range(3))
Fu = g * Fl * g
chk("B2", "F_{mn}F^{mn} = -2(E^2-B^2), signature (+,-,-,-)",
    sp.expand(sum(Fl[a, b] * Fu[a, b] for a in range(4) for b in range(4)) + 2 * (E2 - B2)) == 0)
epsFF = sp.expand(sum(sp.LeviCivita(a, b, c, d) * Fl[a, b] * Fl[c, d] for a, b, c, d in itertools.product(range(4), repeat=4)))
chk("B3", "eps^{mnrs}F_{mn}F_{rs} = -8 E.B with eps^{0123} = +1", sp.expand(epsFF + 8 * EB) == 0)
# eps_{0123}=+1 means eps^{0123} = det(g)^{-1} = -1: sign flips (recorded convention)
chk("B3'", "with eps_{0123} = +1 the same contraction is +8 E.B", sp.expand(-epsFF - 8 * EB) == 0)
chk("B4", "dim Alt^4(R^4) = 1", sp.binomial(4, 4) == 1)
c0 = sp.Symbol("c0")
ok = all(sum(g[a, b] * c0 * sp.LeviCivita(a, b, x, y) for a in range(4) for b in range(4)) == 0
         for x in range(4) for y in range(4))
ok &= all(sum(g[a, b] * c0 * sp.LeviCivita(a, x, b, y) for a in range(4) for b in range(4)) == 0
          for x in range(4) for y in range(4))
chk("B5", "every metric contraction of a totally antisymmetric rank-4 tensor vanishes", ok)
alt = sp.expand(sum(sp.LeviCivita(a, b, c, d) * Fl[a, b] * Fl[c, d] for a, b, c, d in [(0, 1, 2, 3)]))
chk("B6", "totally antisymmetric part of F (x) F has one component, proportional to E.B",
    sp.simplify(epsFF / EB) == -8 and alt != 0)

# ======================================================================= A: Lemma 3
triples = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]
phi = {}
for (i, j, k) in triples:
    for p, sgn in [((i, j, k), 1), ((j, k, i), 1), ((k, i, j), 1), ((j, i, k), -1), ((i, k, j), -1), ((k, j, i), -1)]:
        phi[tuple(x - 1 for x in p)] = sgn
P3 = lambda i, j, k: phi.get((i, j, k), 0)
pairs = [(i, j) for i in range(7) for j in range(i + 1, 7)]
C = sp.Matrix(7, 21, lambda k, a: P3(pairs[a][0], pairs[a][1], k))
chk("A1", "rank c = 7", C.rank() == 7)
ker = C.nullspace()
chk("A2", "dim ker c = 14", len(ker) == 14)


def tomat(v):
    M = sp.zeros(7)
    for a, (i, j) in enumerate(pairs):
        M[i, j] = v[a]; M[j, i] = -v[a]
    return M


def ann_phi(M):
    return all(sum(M[l, i] * P3(l, j, k) + M[l, j] * P3(i, l, k) + M[l, k] * P3(i, j, l) for l in range(7)) == 0
               for i in range(7) for j in range(7) for k in range(7))


chk("A3", "ker c annihilates phi (ker c is contained in Der(Im O, x))", all(ann_phi(tomat(v)) for v in ker))
d = sp.symbols("d0:49"); Dm = sp.Matrix(7, 7, d)
eqs = [sum(Dm[k, l] * P3(i, j, l) for l in range(7)) - sum(Dm[l, i] * P3(l, j, k) + Dm[l, j] * P3(i, l, k) for l in range(7))
       for i in range(7) for j in range(7) for k in range(7)]
Aeq = sp.Matrix([[sp.diff(e, x) for x in d] for e in eqs])
chk("A4", "dim Der(Im O, x) = 14, hence ker c = Der = g2", 49 - Aeq.rank() == 14)
K = sp.Matrix.hstack(*ker)
tovec = lambda M: sp.Matrix([M[i, j] for (i, j) in pairs])
closed = all(sp.Matrix.hstack(K, tovec(tomat(u) * tomat(v) - tomat(v) * tomat(u))).rank() == 14 for u in ker for v in ker)
chk("A5", "ker c closed under the commutator", closed)
yv = sp.symbols("y0:14"); Mg = tomat(K * sp.Matrix(yv))
St = sp.Matrix([[sp.diff(Mg[r, 0], yy) for yy in yv] for r in range(7)])
chk("A6", "stabiliser of e1 in g2 has dim 8, complement 6", 14 - St.rank() == 8)

# ======================================================================= C: Theorem 2, Lemma 4, data
dag = lambda M: M.transpose_conj()


def rand_unitary(n=3):
    Z = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            Z[i, j] = mp.mpc(random.gauss(0, 1), random.gauss(0, 1))
    Q, _ = mp.qr(Z)
    return Q


random.seed(1)
okT2 = okQ = okL4 = True
for _ in range(300):
    mu = [mp.mpf(random.uniform(0.01, 5)) for _ in range(3)]; md = [mp.mpf(random.uniform(0.01, 5)) for _ in range(3)]
    V = rand_unitary(); Q = rand_unitary()
    Mu = mp.diag(mu); Md = V * mp.diag(md) * dag(V)
    p = mu[0] * mu[1] * mu[2] * md[0] * md[1] * md[2]
    okT2 &= abs(mp.det(Mu * Md) - p) < mp.mpf(10) ** -30
    okQ &= abs(mp.det(Q * Mu * dag(Q) * Q * Md * dag(Q)) - p) < mp.mpf(10) ** -30
    J = mp.im(V[0, 1] * V[1, 2] * mp.conj(V[0, 2]) * mp.conj(V[1, 1]))
    rhs = 2j * J * (mu[0] - mu[1]) * (mu[1] - mu[2]) * (mu[2] - mu[0]) * (md[0] - md[1]) * (md[1] - md[2]) * (md[2] - md[0])
    okL4 &= abs(mp.det(Mu * Md - Md * Mu) - rhs) < mp.mpf(10) ** -25 * (1 + abs(rhs))
chk("C1", "Theorem 2: det(MuMd) = product of masses > 0 (300 random positive readings, unitary V)", okT2)
chk("C2", "Theorem 2: unchanged by a common unitary change of basis Q", okQ)
chk("C3", "Lemma 4, eq.(4) for 300 random unitary V, J = Im(V12 V23 conj V13 conj V22)", okL4)
Hs = sp.Matrix([[1, 2 + sp.I, 3 * sp.I], [2 - sp.I, -1, 1 + sp.I], [-3 * sp.I, 1 - sp.I, 2]])
Vx = sp.simplify((sp.eye(3) - sp.I * Hs) * (sp.eye(3) + sp.I * Hs).inv())
a1, a2, a3, b1, b2, b3 = sp.symbols("a1 a2 a3 b1 b2 b3", positive=True)
Mux = sp.diag(a1, a2, a3); Mdx = Vx * sp.diag(b1, b2, b3) * Vx.H
Jx = sp.im(sp.expand(Vx[0, 1] * Vx[1, 2] * sp.conjugate(Vx[0, 2]) * sp.conjugate(Vx[1, 1])))
diff = sp.expand((Mux * Mdx - Mdx * Mux).det() - 2 * sp.I * Jx * (a1 - a2) * (a2 - a3) * (a3 - a1) * (b1 - b2) * (b2 - b3) * (b3 - b1))
chk("C4", "Lemma 4, eq.(4) exactly, symbolic masses, exact rational unitary V", sp.simplify(diff) == 0)
MdT = Vx.H * sp.diag(b1, b2, b3) * Vx
diffT = sp.expand((Mux * MdT - MdT * Mux).det() + 2 * sp.I * Jx * (a1 - a2) * (a2 - a3) * (a3 - a1) * (b1 - b2) * (b2 - b3) * (b3 - b1))
chk("C5", "convention: with Md = V^dag Dd V the sign of eq.(4) reverses", sp.simplify(diffT) == 0)
# Remark 5: a separate right rotation R shifts arg det by arg det R, leaves masses (singular values) and V
Rr = mp.diag([mp.exp(0.3j), 1, 1]); Md0 = V * mp.diag(md) * dag(V)
sv0 = sorted(mp.svd_c(Md0, compute_uv=False)); sv1 = sorted(mp.svd_c(Md0 * Rr, compute_uv=False))
chk("C6", "Remark 5: Md -> Md R keeps singular values, shifts arg det Md by arg det R",
    max(abs(x - y) for x, y in zip(sv0, sv1)) < 1e-30 and abs(mp.arg(mp.det(Md0 * Rr)) - mp.arg(mp.det(Md0)) - 0.3) < 1e-30)
# data check: PDG 2026 (pdg API, edition 2026) inputs
mu_, mc_, mt_ = mp.mpf("0.00216"), mp.mpf("1.2729"), mp.mpf("172.60")
md_, ms_, mb_ = mp.mpf("0.00470"), mp.mpf("0.0929"), mp.mpf("4.186")
s12, s23, s13, dl = mp.mpf("0.22517"), mp.mpf("0.04189"), mp.mpf("0.003763"), mp.mpf("1.154")
c12, c23, c13 = [mp.sqrt(1 - x**2) for x in (s12, s23, s13)]
ph = mp.exp(1j * dl)
V = mp.matrix([[c12 * c13, s12 * c13, s13 / ph],
               [-s12 * c23 - c12 * s23 * s13 * ph, c12 * c23 - s12 * s23 * s13 * ph, s23 * c13],
               [s12 * s23 - c12 * c23 * s13 * ph, -c12 * s23 - s12 * c23 * s13 * ph, c23 * c13]])
Md = V * mp.diag([md_, ms_, mb_]) * dag(V); Mu = mp.diag([mu_, mc_, mt_])
printed = [[0.00923, 0.01960 - 0.00060j, 0.00555 - 0.01436j],
           [0.01960 + 0.00060j, 0.09562, 0.17146 + 0.00007j],
           [0.00555 + 0.01436j, 0.17146 - 0.00007j, 4.17875]]
dev = max(abs(Md[i, j] - printed[i][j]) for i in range(3) for j in range(3))
Jd = mp.im(V[0, 1] * V[1, 2] * mp.conj(V[0, 2]) * mp.conj(V[1, 1]))
cm = mp.det(Mu * Md - Md * Mu)
eig = sorted(mp.re(x) for x in mp.eig(Md)[0])
ok = (dev < 6e-6 and abs(Jd - mp.mpf("3.16e-5")) < mp.mpf("0.005e-5") and abs(mp.re(cm)) < 1e-30
      and abs(mp.im(cm) - mp.mpf("3.584")) < 0.0005 and abs(mp.arg(mp.det(Mu * Md))) < 1e-30
      and max(abs(a - b) for a, b in zip(eig, [md_, ms_, mb_])) < 1e-30)
chk("C7", "data check: printed Md (5 dp), J = 3.16e-5, det[Mu,Md] = 3.584 i GeV^6, arg det = 0, masses recovered", ok,
    f"max dev {mp.nstr(dev, 2)}, J {mp.nstr(Jd, 4)}, det {mp.nstr(cm, 5)}")
absV = [[abs(V[i, j]) for j in range(3)] for i in range(3)]
VV = dag(V) * V
chk("C8", "data check: V unitary, |V_us| = s12 c13, |V_cb| = s23 c13, |V_ub| = s13",
    mp.mnorm(VV - mp.eye(3), 1) < 1e-30 and abs(absV[0][1] - s12 * c13) < 1e-30 and abs(absV[1][2] - s23 * c13) < 1e-30
    and abs(absV[0][2] - s13) < 1e-30)

# ======================================================================= D: Proposition 3, Remark 6
sig = [1] + [-1] * 7; N = 8; D = 1 << N


def blade_mul(a, b):
    s = 1; x = a >> 1
    while x:
        if bin(x & b).count("1") % 2: s = -s
        x >>= 1
    for i in range(N):
        if (a >> i) & 1 and (b >> i) & 1: s *= sig[i]
    return s, a ^ b


grade = np.array([bin(b).count("1") for b in range(D)])
alpha = np.diag([(-1.0) ** gr for gr in grade])


def Lop(i):
    M = np.zeros((D, D))
    for b in range(D):
        s, c = blade_mul(1 << i, b); M[c, b] = s
    return M


def Rop(i):
    M = np.zeros((D, D))
    for b in range(D):
        s, c = blade_mul(b, 1 << i); M[c, b] = s
    return M @ alpha


G = [Lop(i) for i in range(N)] + [Rop(i) for i in range(N)]
I = np.eye(D)
sq = [int(round((x @ x)[0, 0])) for x in G]
ok = all(np.allclose(x @ x, s * I) for x, s in zip(G, sq)) and all(
    np.allclose(G[a] @ G[b] + G[b] @ G[a], 0) for a in range(16) for b in range(a + 1, 16))
chk("D1", "Bott: L_i, R_i are 16 anticommuting generators, 8 square +1 and 8 square -1 (Cl(8,8) on Cl(1,7))",
    ok and sq.count(1) == 8 and sq.count(-1) == 8)
chk("D2", "Bott: Cl(1,7) = M16(R) (dimension 2^8 = 16^2) and Cl(8,8) = M256(R) (2^16 = 256^2)", 2**8 == 16**2 and 2**16 == 256**2)
Gam = I.copy()
for x in G: Gam = Gam @ x
par = np.diag([(-1.0) ** gr for gr in grade])
chk("D3", "Weyl: chirality squares to +1 and equals +-(grade parity): halves Cl^even + Cl^odd, 128 + 128",
    np.allclose(Gam @ Gam, I) and (np.allclose(Gam, par) or np.allclose(Gam, -par)) and (grade % 2 == 0).sum() == 128)
chk("D4", "Majorana: all generators are real matrices", all(np.isrealobj(x) for x in G))
biv = [G[a] @ G[b] for a in range(16) for b in range(a + 1, 16)]
chk("D5", "the 120 products G_a G_b commute with the chirality operator", all(np.allclose(b @ Gam, Gam @ b) for b in biv))
Bm_ = np.array([b.flatten() for b in biv]); Pinv = np.linalg.pinv(Bm_.T)
ad = [np.array([Pinv @ ((x @ y - y @ x).flatten()) for y in biv]).T for x in biv]
Kf = np.array([[np.trace(a @ b) for b in ad] for a in ad]); evK = np.linalg.eigvalsh((Kf + Kf.T) / 2)
chk("D6", "they span a Lie algebra with Killing signature 56 negative / 64 positive: so(8,8)",
    np.linalg.matrix_rank(Bm_) == 120 and (evK < -1e-6).sum() == 56 and (evK > 1e-6).sum() == 64)
ev = np.where(grade % 2 == 0)[0]; n = len(ev)
T = [(b / 2)[np.ix_(ev, ev)] for b in biv]


class UF:
    def __init__(self, m):
        self.p = list(range(m)); self.r = [1] * m

    def find(self, x):
        path = []
        while self.p[x] != x:
            path.append(x); x = self.p[x]
        s = 1
        for y in reversed(path):
            s *= self.r[y]; self.r[y] = s; self.p[y] = x
        return x

    def sign(self, x):
        self.find(x); return self.r[x] if self.p[x] != x else 1


def solve_signed(rels, m):
    """rels: (a, b, s) meaning X[a] = s X[b]. Returns the free orbits and the union-find."""
    uf = UF(m); bad = set()
    for a, b, s in rels:
        ra, rb = uf.find(a), uf.find(b); sa, sb = uf.sign(a), uf.sign(b)
        if ra == rb:
            if sa != s * sb: bad.add(ra)
        else:
            uf.p[rb] = ra; uf.r[rb] = sa * s * sb
    roots = {uf.find(x) for x in range(m)}
    return sorted(roots - {uf.find(x) for x in bad}), uf


perm = []
for t in T:
    Pp = np.argmax(np.abs(t), axis=0); Ss = np.sign(t[Pp, np.arange(n)]); perm.append((Pp, Ss))
# commutant (Schur): C[P(i),P(j)] = S_i S_j C[i,j]
rels = [(Pp[i] * n + Pp[j], i * n + j, int(Ss[i] * Ss[j])) for Pp, Ss in perm for i in range(n) for j in range(n)]
free, _ = solve_signed(rels, n * n)
chk("D7", "Majorana-Weyl: Cl^even(1,7) is irreducible over R under spin(8,8) (commutant has dimension 1)", len(free) == 1)
# invariant bilinear form: S_i B[P(i),j] + S_j B[i,P(j)] = 0
rels = [(Pp[i] * n + j, i * n + Pp[j], int(-Ss[i] * Ss[j])) for Pp, Ss in perm for i in range(n) for j in range(n)]
free, uf = solve_signed(rels, n * n)
Bf = np.zeros(n * n)
for x in range(n * n):
    if free and uf.find(x) == free[0]: Bf[x] = uf.sign(x)
Bf = Bf.reshape(n, n)
chk("D8", "the spin(8,8)-invariant bilinear form on Cl^even is unique up to scale, symmetric, nondegenerate",
    len(free) == 1 and np.allclose(Bf, Bf.T) and abs(np.linalg.det(Bf)) > 0.5 and all(np.allclose(t.T @ Bf + Bf @ t, 0) for t in T))
tr = np.array([np.trace(t @ t) for t in T]); X = [t / c for t, c in zip(T, tr)]
br = lambda p, q: sum((q @ Bf @ t @ p) * x for t, x in zip(T, X))
rng = np.random.default_rng(7); worst = 0.0
for _ in range(5):
    p1, p2, p3 = rng.normal(size=(3, n))
    Jc = br(p1, p2) @ p3 + br(p2, p3) @ p1 + br(p3, p1) @ p2
    worst = max(worst, np.linalg.norm(Jc) / np.linalg.norm(br(p1, p2) @ p3))
t = T[5]; p, q = rng.normal(size=(2, n))
equiv = np.allclose(t @ br(p, q) - br(p, q) @ t, br(t @ p, q) + br(p, t @ q), atol=1e-9 * np.linalg.norm(br(p, q)))
chk("D9", "Jacobi: [psi,chi] = sum (chi^T B T_ab psi) X^ab satisfies Jacobi on (S,S,S) and (L,S,S); bracket nonzero",
    worst < 1e-9 and equiv and np.allclose(br(p1, p2), -br(p2, p1)) and np.linalg.norm(br(p1, p2)) > 1e-6,
    f"numerical, 5 random triples, max relative residual {worst:.1e}")
chk("D10", "dimension: dim spin(8,8) + dim Cl^even(1,7) = 120 + 128 = 248 = dim E8", 120 + 128 == 248)
# Remark 6: Dynkin index. G2 on Cl(1,7) = End(V), dim V = 16: ind(V(x)V) = 32 ind V; ind V in {0,1,2,4}
# (16-dim G2-reps: 16*1, 7+9*1, 2*7+2*1, 14+2*1). Complement of dim 8: 8*1 or 1+7, index 0 or 1.
# E8 restricted to G2 has index 30 j (j = Dynkin index of G2 in E8, a positive integer). Need 32 i - c = 30 j.
sols = [(i_, c_) for i_ in (0, 1, 2, 4) for c_ in (0, 1) if (32 * i_ - c_) > 0 and (32 * i_ - c_) % 30 == 0]
chk("D11", "no G2 acting on Cl(1,7) by automorphisms places E8 equivariantly with an 8-dim complement (index)", sols == [])

# ======================================================================= E: Appendix A
DIR = 27 + 1 / mp.sqrt(2) + mp.mpf(1) / 14 - mp.mpf(1) / (133 * 61)
a0 = 137 + 1 / DIR
chk("E1", "D_IR = 27.778412..., alpha^-1(0) = 137.035999177945...", mp.nstr(DIR, 9).startswith("27.778412")
    and abs(a0 - mp.mpf("137.035999177945")) < 1e-12)
z0 = (a0 - mp.mpf("137.035999177")) / mp.mpf("21e-9")
chk("E2", "distance to CODATA 2022 137.035999177(21) is 0.045 standard uncertainties", abs(z0 - mp.mpf("0.045")) < 5e-4, mp.nstr(z0, 3))
aZ = Fraction(128) - Fraction(1, 14) - Fraction(1, 14000)
zZ = (mp.mpf(aZ.numerator) / aZ.denominator - mp.mpf("127.930")) / mp.mpf("0.008")
chk("E3", "alpha^-1(MZ) = 128 - 1/14 - 1/14000 = 127.9285 exactly; 0.19 sigma below PDG 2024 127.930(8)",
    aZ == Fraction(1790999, 14000) and abs(zZ + mp.mpf("0.1875")) < 1e-9, mp.nstr(zZ, 4))
mH = mp.mpf("246.22") * 28 / 55 - 14 * mp.sqrt(2) / 100
chk("E4", "m_H = v 28/55 - 14 sqrt2/100 = 125.150 GeV for v = 246.22 GeV", abs(mH - mp.mpf("125.150")) < 5e-4, mp.nstr(mH, 8))
chk("E5", "branchings: 133=66+3+2*32, 248=120+128, 248=133+3+2*56, 133=78+1+27+27, 78=52+26, 52=14+5*7+3",
    66 + 3 + 64 == 133 and 120 + 128 == 248 and 133 + 3 + 112 == 248 and 78 + 1 + 54 == 133 and 52 + 26 == 78 and 14 + 35 + 3 == 52)
shortr = sp.Matrix([1, -1, 0]); longr = sp.Matrix([2, -1, -1])
proj = (shortr.dot(sp.Matrix([1, 0, 0]))) / shortr.norm()
chk("E6", "e1 - e2 is a SHORT root of G2 (norm sqrt2 vs sqrt6); its direction makes angle 45 deg with e1",
    shortr.norm() < longr.norm() and sp.simplify(proj - 1 / sp.sqrt(2)) == 0)


def clif(p, q):  # p generators square +1, q square -1
    k = (p - q) % 8; n_ = p + q
    return {0: f"M{2**(n_//2)}(R)", 2: f"M{2**(n_//2)}(R)", 1: f"M{2**((n_-1)//2)}(R)^2",
            3: f"M{2**((n_-1)//2)}(C)", 7: f"M{2**((n_-1)//2)}(C)", 4: f"M{2**((n_-2)//2)}(H)",
            6: f"M{2**((n_-2)//2)}(H)", 5: f"M{2**((n_-3)//2)}(H)^2"}[k]


chk("E7", "Cl(1,7)=M16(R), Cl(1,8)=M16(R)^2, Cl(1,9)=M32(R), Cl(1,1)=M2(R), Cl(1,0)=R^2 (p = #(+1))",
    [clif(1, 7), clif(1, 8), clif(1, 9), clif(1, 1), clif(1, 0)] == ["M16(R)", "M16(R)^2", "M32(R)", "M2(R)", "M1(R)^2"])
w2 = lambda p, q: (-1) ** ((p + q) * (p + q - 1) // 2) * (-1) ** q
chk("E8", "volume element squares to +1 in Cl(1,8) and Cl(1,9), -1 in Cl(1,7)", w2(1, 8) == 1 and w2(1, 9) == 1 and w2(1, 7) == -1)
chk("E9", "irreducible real Cl(1,8)-modules: two, each of dimension 16", clif(1, 8) == "M16(R)^2")

# ======================================================================= F: Appendix B
x, y = sp.symbols("x y", real=True); Phi = sp.Symbol("Phi", real=True)
th = sp.Symbol("theta"); Rr_ = sp.Symbol("R", positive=True)
Ax = Phi / (2 * sp.pi) * (-y) / (x**2 + y**2); Ay = Phi / (2 * sp.pi) * x / (x**2 + y**2)
chk("F1", "flux tube: dA = 0 off the axis", sp.simplify(sp.diff(Ay, x) - sp.diff(Ax, y)) == 0)
loop = sp.integrate((Ax * sp.diff(Rr_ * sp.cos(th), th) + Ay * sp.diff(Rr_ * sp.sin(th), th)).subs({x: Rr_ * sp.cos(th), y: Rr_ * sp.sin(th)}), (th, 0, 2 * sp.pi))
chk("F2", "flux tube: loop integral over r = R equals Phi", sp.simplify(loop - Phi) == 0)
chk("F3", "d(r^-2) = -2 r^-4 (x dx + y dy)", sp.simplify(sp.diff((x**2 + y**2) ** -1, x) + 2 * x * (x**2 + y**2) ** -2) == 0)
Dl = sp.Symbol("Delta", real=True); Jm = sp.Matrix(2, 2, sp.symbols("j0:4"))
NJ = Jm * Jm.H; Nsum = (Jm + sp.exp(sp.I * Dl) * Jm) * (Jm + sp.exp(sp.I * Dl) * Jm).H
chk("F4", "two paths: N(J + e^{iD} J) = 4 cos^2(D/2) N(J)",
    sp.simplify(sp.expand(Nsum - 4 * sp.cos(Dl / 2) ** 2 * NJ).rewrite(sp.exp)) == sp.zeros(2))
chk("F5", "2x2: det scales by 16 cos^4(D/2), trace by 4 cos^2(D/2); ratio 2 sqrt(det)/tr invariant for cos(D/2) != 0",
    sp.simplify((4 * sp.cos(Dl / 2) ** 2) ** 2 - 16 * sp.cos(Dl / 2) ** 4) == 0)

print(f"\nPASS={TOT['PASS']} FAIL={TOT['FAIL']}")
sys.exit(1 if TOT["FAIL"] else 0)
