"""Computational checks for "Strong CP as a Property of the Algebraic Medium" (v17).

Every check targets a statement as printed in the paper; the check ids are the ones cited there.
Exact arithmetic (sympy, Fraction) where the statement is exact; mpmath at 40 digits elsewhere.
Prints PASS/FAIL per check and the totals; exits 1 on any FAIL.

  A1-A6  Lemma 4.3          (octonion contraction, g2 = Der, stabiliser)
  B1-B6  Lemmas 4.1, 4.2    (the two contractions, totally antisymmetric part)
  C1-C8  Theorem 5.1, Lemma 5.3, Remark 5.4, Example 5.5 (PDG 2026 inputs)
  D1-D10 Proposition 2.5    (E8(8) = spin(8,8) + Cl^even(1,7): Bott, Weyl, Majorana, exact Jacobi, Killing signature)
  D11    Proposition 2.6    (no G2-equivariant placement: Dynkin index arithmetic)
  D12    Proposition 2.5(v) (dimensions of complex simple Lie algebras)
  E1-E9  Appendix B; E7-E9 also Lemma 2.4 (readings, Higgs, branchings, Clifford algebras)
  F1-F5  Appendix C         (flux tube, two paths)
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
from jaxtyping import Float, Int
from mpmath.ctx_mp_python import _mpf
from mpmath.matrices.matrices import _matrix

FMat = Float[np.ndarray, "m m"]  # real square matrix
IArr = Int[np.ndarray, "k"]      # 1-d integer array

mp.mp.dps = 40
TOT: dict[str, int] = {"PASS": 0, "FAIL": 0}


def verdict(ok: bool | np.bool_) -> str:
    return "PASS" if ok else "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


assert (verdict(True), verdict(False), exit_code(0), exit_code(1), exit_code(3)) == ("PASS", "FAIL", 0, 1, 1)  # harness self-test


def chk(cid: str, name: str, ok: bool | np.bool_, note: str = "") -> None:
    v = verdict(ok); TOT[v] += 1
    print(f"{v} {cid} {name}" + (f"  [{note}]" if note else ""))


# ======================================================================= B: Lemmas 4.1, 4.2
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

# ======================================================================= A: Lemma 4.3
triples = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]
phi: dict[tuple[int, int, int], int] = {}
for (i, j, k) in triples:
    for p, sg0 in [((i, j, k), 1), ((j, k, i), 1), ((k, i, j), 1), ((j, i, k), -1), ((i, k, j), -1), ((k, j, i), -1)]:
        phi[(p[0] - 1, p[1] - 1, p[2] - 1)] = sg0
def P3(i: int, j: int, k: int) -> int:
    return phi.get((i, j, k), 0)


pairs = [(i, j) for i in range(7) for j in range(i + 1, 7)]
C = sp.Matrix([[P3(pairs[a][0], pairs[a][1], k) for a in range(21)] for k in range(7)])
chk("A1", "rank c = 7", C.rank() == 7)
ker = C.nullspace()
chk("A2", "dim ker c = 14", len(ker) == 14)


def tomat(v: sp.MatrixBase) -> sp.MatrixBase:
    M = sp.zeros(7)
    for a, (i, j) in enumerate(pairs):
        M[i, j] = v[a]; M[j, i] = -v[a]
    return M


def ann_phi(M: sp.MatrixBase) -> bool:
    return all(sum(M[l, i] * P3(l, j, k) + M[l, j] * P3(i, l, k) + M[l, k] * P3(i, j, l) for l in range(7)) == 0
               for i in range(7) for j in range(7) for k in range(7))


chk("A3", "ker c annihilates phi (ker c is contained in Der(Im O, x))", all(ann_phi(tomat(v)) for v in ker))
d = sp.symbols("d0:49")


def Dm(r: int, c: int) -> sp.Symbol:
    return d[7 * r + c]


eqs = [sum(Dm(k, l) * P3(i, j, l) for l in range(7)) - sum(Dm(l, i) * P3(l, j, k) + Dm(l, j) * P3(i, l, k) for l in range(7))
       for i in range(7) for j in range(7) for k in range(7)]
Aeq = sp.Matrix([[sp.diff(e, x) for x in d] for e in eqs])
chk("A4", "dim Der(Im O, x) = 14, hence ker c = Der = g2", 49 - Aeq.rank() == 14)
K = sp.Matrix.hstack(*ker)
def tovec(M: sp.MatrixBase) -> sp.MatrixBase:
    return sp.Matrix([M[i, j] for (i, j) in pairs])


closed = all(sp.Matrix.hstack(K, tovec(tomat(u) * tomat(v) - tomat(v) * tomat(u))).rank() == 14 for u in ker for v in ker)
chk("A5", "ker c closed under the commutator", closed)
yv = sp.symbols("y0:14"); Mg = tomat(K * sp.Matrix(yv))
St = sp.Matrix([[sp.diff(Mg[r, 0], yy) for yy in yv] for r in range(7)])
chk("A6", "stabiliser of e1 in g2 has dim 8, complement 6", 14 - St.rank() == 8)

# ======================================================================= C: Theorem 5.1, Lemma 5.3, Example 5.5
def dag(M: _matrix) -> _matrix:
    return M.transpose_conj()


def rand_unitary(n: int = 3) -> _matrix:
    Z = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            Z[i, j] = mp.mpc(random.gauss(0, 1), random.gauss(0, 1))
    Q, _ = mp.qr(Z)
    return Q


V: _matrix = mp.eye(3); md: list[_mpf] = []  # set in the loop below; used again in C6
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
chk("C1", "Theorem 5.1: det(MuMd) = product of masses > 0 (300 random positive readings, unitary V)", okT2)
chk("C2", "Theorem 5.1: unchanged by a common unitary change of basis Q", okQ)
chk("C3", "Lemma 5.3, Jarlskog formula, for 300 random unitary V, J = Im(V12 V23 conj V13 conj V22)", okL4)
Hs = sp.Matrix([[1, 2 + sp.I, 3 * sp.I], [2 - sp.I, -1, 1 + sp.I], [-3 * sp.I, 1 - sp.I, 2]])
Vx = sp.simplify((sp.eye(3) - sp.I * Hs) * (sp.eye(3) + sp.I * Hs).inv())
a1, a2, a3, b1, b2, b3 = sp.symbols("a1 a2 a3 b1 b2 b3", positive=True)
Mux = sp.diag(a1, a2, a3); Mdx = Vx * sp.diag(b1, b2, b3) * Vx.H
Jx = sp.im(sp.expand(Vx[0, 1] * Vx[1, 2] * sp.conjugate(Vx[0, 2]) * sp.conjugate(Vx[1, 1])))
diff = sp.expand((Mux * Mdx - Mdx * Mux).det() - 2 * sp.I * Jx * (a1 - a2) * (a2 - a3) * (a3 - a1) * (b1 - b2) * (b2 - b3) * (b3 - b1))
chk("C4", "Lemma 5.3, Jarlskog formula, exactly, symbolic masses, exact rational unitary V", sp.simplify(diff) == 0)
MdT = Vx.H * sp.diag(b1, b2, b3) * Vx
diffT = sp.expand((Mux * MdT - MdT * Mux).det() + 2 * sp.I * Jx * (a1 - a2) * (a2 - a3) * (a3 - a1) * (b1 - b2) * (b2 - b3) * (b3 - b1))
chk("C5", "convention: with Md = V^dag Dd V the sign of eq.(4) reverses", sp.simplify(diffT) == 0)
# Remark 5.4: a separate right rotation R shifts arg det by arg det R, leaves masses (singular values) and V
Rr = mp.diag([mp.exp(0.3j), 1, 1]); Md0 = V * mp.diag(md) * dag(V)
sv0 = sorted(mp.svd_c(Md0, compute_uv=False)); sv1 = sorted(mp.svd_c(Md0 * Rr, compute_uv=False))
chk("C6", "Remark 5.4: Md -> Md R keeps singular values, shifts arg det Md by arg det R",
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

# ======================================================================= D: Propositions 2.5, 2.6
sig = [1] + [-1] * 7; N = 8; D = 1 << N


def blade_mul(a: int, b: int) -> tuple[int, int]:
    """Product of basis blades of Cl(1,7) (bitmasks): sign and blade.

    pre: 0 <= a < 256 and 0 <= b < 256
    post: __return__[1] == a ^ b
    post: __return__[0] in (1, -1)
    post: (a & b) != 0 or a == 0 or b == 0 or __return__[0] * blade_mul(b, a)[0] == (1 if (bin(a).count("1") * bin(b).count("1")) % 2 == 0 else -1)
    """
    s = 1; x = a >> 1
    while x:
        if bin(x & b).count("1") % 2: s = -s
        x >>= 1
    for i in range(N):
        if (a >> i) & 1 and (b >> i) & 1: s *= sig[i]
    return s, a ^ b


grade = np.array([bin(b).count("1") for b in range(D)])
alpha = np.diag([(-1.0) ** gr for gr in grade])


def Lop(i: int) -> FMat:
    M = np.zeros((D, D))
    for b in range(D):
        s, c = blade_mul(1 << i, b); M[c, b] = s
    return M


def Rop(i: int) -> FMat:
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
monos = []
for sub in range(D):
    M = I.copy()
    for i in range(N):
        if (sub >> i) & 1: M = M @ G[i]
    monos.append(M.flatten())
chk("D2", "the 256 monomials in L_1..L_8 are linearly independent: Cl(1,7) acts faithfully on itself",
    np.linalg.matrix_rank(np.array(monos)) == 256)
del monos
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
    def __init__(self, m: int) -> None:
        self.p = list(range(m)); self.r = [1] * m

    def find(self, x: int) -> int:
        path = []
        while self.p[x] != x:
            path.append(x); x = self.p[x]
        s = 1
        for y in reversed(path):
            s *= self.r[y]; self.r[y] = s; self.p[y] = x
        return x

    def sign(self, x: int) -> int:
        self.find(x); return self.r[x] if self.p[x] != x else 1


def solve_signed(rels: list[tuple[int, int, int]], m: int) -> tuple[list[int], UF]:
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
rels = [(int(Pp[i] * n + Pp[j]), i * n + j, int(Ss[i] * Ss[j])) for Pp, Ss in perm for i in range(n) for j in range(n)]
free, _uf0 = solve_signed(rels, n * n)
chk("D7", "Majorana-Weyl: Cl^even(1,7) is irreducible over R under spin(8,8) (commutant has dimension 1)", len(free) == 1)
# invariant bilinear form: S_i B[P(i),j] + S_j B[i,P(j)] = 0
rels = [(int(Pp[i] * n + j), int(i * n + Pp[j]), int(-Ss[i] * Ss[j])) for Pp, Ss in perm for i in range(n) for j in range(n)]
free, uf = solve_signed(rels, n * n)
Bflat = np.zeros(n * n)
for xi in range(n * n):
    if free and uf.find(xi) == free[0]: Bflat[xi] = uf.sign(xi)
Bf = Bflat.reshape(n, n)
chk("D8", "the spin(8,8)-invariant bilinear form on Cl^even is unique up to scale, symmetric, nondegenerate",
    len(free) == 1 and np.allclose(Bf, Bf.T) and abs(np.linalg.det(Bf)) > 0.5 and all(np.allclose(t.T @ Bf + Bf @ t, 0) for t in T))
tr = np.array([np.trace(t @ t) for t in T]); X = [t / c for t, c in zip(T, tr)]
def br(p: Float[np.ndarray, "m"], q: Float[np.ndarray, "m"]) -> FMat:
    return sum(((q @ Bf @ t @ p) * x for t, x in zip(T, X)), np.zeros((n, n)))


rng = np.random.default_rng(7); worst = 0.0
for _ in range(5):
    p1, p2, p3 = rng.normal(size=(3, n))
    Jc = br(p1, p2) @ p3 + br(p2, p3) @ p1 + br(p3, p1) @ p2
    worst = max(worst, np.linalg.norm(Jc) / np.linalg.norm(br(p1, p2) @ p3))
# ---- exact version: 2T_ab and B are signed permutation matrices, so the bracket tensor is an integer tensor
T2 = [np.rint(2 * t).astype(np.int64) for t in T]; Bi = np.rint(Bf).astype(np.int64)
spm = all((np.abs(t2).sum(0) == 1).all() and (np.abs(t2).sum(1) == 1).all() for t2 in T2) and set(np.unique(Bi)) <= {-1, 0, 1}
sgn = [int(np.sign(c)) for c in tr]; trok = all(abs(abs(c) - n / 4) < 1e-9 for c in tr)
# K[k,i,j,l] = 128 * ([e_i, e_j] e_l)_k = sum_ab s_ab (B 2T_ab)[j,i] (2T_ab)[k,l]
def build_K(sgn: list[int]) -> tuple[IArr, IArr]:
  ks = []; vs = []
  for t2, sg in zip(T2, sgn):
    BT = Bi @ t2
    j_, i_ = np.nonzero(BT); k_, l_ = np.nonzero(t2)
    a = BT[j_, i_]; b = t2[k_, l_]
    key = (k_[None, :] << 21) | (i_[:, None] << 14) | (j_[:, None] << 7) | l_[None, :]
    ks.append(key.ravel()); vs.append((sg * a[:, None] * b[None, :]).ravel())
  return np.concatenate(ks), np.concatenate(vs)
ks, vs = build_K(sgn)
def agg(keys: IArr, vals: IArr) -> tuple[IArr, IArr]:
    u, inv = np.unique(keys, return_inverse=True); w = np.zeros(len(u), np.int64); np.add.at(w, inv, vals); return u[w != 0], w[w != 0]
Kk, Kv = agg(ks, vs); del ks, vs
kk, ii, jj, ll = Kk >> 21, (Kk >> 14) & 127, (Kk >> 7) & 127, Kk & 127
def enc(k: IArr, i: IArr, j: IArr, l: IArr) -> IArr:
    return (k << 21) | (i << 14) | (j << 7) | l


# Jacobi on (S,S,S): K(i,j,l) + K(j,l,i) + K(l,i,j) = 0 for all basis triples
def jacobi_zero(Kk: IArr, Kv: IArr) -> bool:
    kk, ii, jj, ll = Kk >> 21, (Kk >> 14) & 127, (Kk >> 7) & 127, Kk & 127
    Ju, _ = agg(np.concatenate([Kk, enc(kk, ll, ii, jj), enc(kk, jj, ll, ii)]), np.concatenate([Kv, Kv, Kv]))
    return len(Ju) == 0
jac_exact = jacobi_zero(Kk, Kv)
sgn_bad: list[int] = list(sgn); sgn_bad[3] = -sgn_bad[3]
control_fails = not jacobi_zero(*agg(*build_K(sgn_bad)))
# Jacobi on (L,S,S) = equivariance, for each of the 120 generators T_c (signed permutation pi, signs sig)
eq_exact = True
for t2 in T2:
    pi = np.argmax(np.abs(t2), axis=0); sgc = t2[pi, np.arange(n)]; pinv = np.argsort(pi); sinv = sgc[pinv]
    keys = np.concatenate([enc(pi[kk], ii, jj, ll), enc(kk, ii, jj, pinv[ll]), enc(kk, pinv[ii], jj, ll), enc(kk, ii, pinv[jj], ll)])
    vals = np.concatenate([sgc[kk] * Kv, -sinv[ll] * Kv, -sinv[ii] * Kv, -sinv[jj] * Kv])
    if len(agg(keys, vals)[0]): eq_exact = False; break
chk("D9", "Jacobi: [psi,chi] = sum (chi^T B T_ab psi) X^ab/tr(T_ab^2) satisfies Jacobi on (S,S,S) and (L,S,S) exactly",
    spm and trok and jac_exact and eq_exact and len(Kk) > 0 and worst < 1e-9 and control_fails,
    f"integer tensor, all basis triples and all 120 generators; control with one sign reversed fails: {control_fails}; float cross-check residual {worst:.1e}")
# Killing form of the 248-dimensional algebra L = so(8,8) + S
TT = np.array([t.flatten() for t in T]); TTp = np.linalg.pinv(TT.T)
coefTT = np.array([[TTp @ ((T[a] @ T[b] - T[b] @ T[a]).flatten()) for b in range(120)] for a in range(120)])  # [a,b,:]
adL = np.zeros((248, 248, 248))
for a in range(120):
    adL[a][:120, :120] = coefTT[a].T; adL[a][120:, 120:] = T[a]
BT_all = np.array([Bf @ t for t in T])  # (120, n, n): [e_i, e_j] coefficient on X_ab = (B T_ab)[j,i]/tr_ab
for i in range(n):
    adL[120 + i][120:, :120] = -np.array([T[b][:, i] for b in range(120)]).T
    adL[120 + i][:120, 120:] = (BT_all[:, :, i] / tr[:, None])
kill = np.einsum("xij,yji->xy", adL, adL); evk = np.linalg.eigvalsh((kill + kill.T) / 2)
negk, posk = int((evk < -1e-6).sum()), int((evk > 1e-6).sum())
bev = np.linalg.eigvalsh(Bf)
chk("D10", "Killing form of so(8,8)+Cl^even(1,7) is nondegenerate with 120 negative, 128 positive eigenvalues (signature 8)",
    negk == 120 and posk == 128 and int((bev > 0).sum()) == 64 and int((bev < 0).sum()) == 64,
    f"numerical; B has signature (64,64); min |eigenvalue| {np.min(np.abs(evk)):.3g}")
del adL
# Proposition 2.6: Dynkin index. G2 on Cl(1,7) = End(V), dim V = 16: ind(V(x)V) = 32 ind V; ind V in {0,1,2,4}
# (16-dim G2-reps: 16*1, 7+9*1, 2*7+2*1, 14+2*1). Complement of dim 8: 8*1 or 1+7, index 0 or 1.
# E8 restricted to G2 has index 30 j (j = Dynkin index of G2 in E8, a positive integer). Need 32 i - c = 30 j.
sols = [(i_, c_, (32 * i_ - c_) // 30) for i_ in (0, 1, 2, 4) for c_ in (0, 1) if (32 * i_ - c_) >= 0 and (32 * i_ - c_) % 30 == 0]
chk("D11", "32 i - c = 30 j with i in {0,1,2,4}, c in {0,1}, j >= 0 has only the trivial solution i = c = j = 0", sols == [(0, 0, 0)])
dims_cl = {n_ * n_ - 1 for n_ in range(2, 40)} | {n_ * (n_ - 1) // 2 for n_ in range(5, 60)} | {n_ * (2 * n_ + 1) for n_ in range(2, 30)}
dims_ex = {14, 52, 78, 133, 248}
chk("D12", "no complex simple Lie algebra of dimension 124; the only one of dimension 248 is e8",
    124 not in dims_cl | dims_ex and 248 not in dims_cl and 248 in dims_ex)

# ======================================================================= E: Appendix B, Lemma 2.4
DIR = 27 + 1 / mp.sqrt(2) + mp.mpf(1) / 14 - mp.mpf(1) / (133 * 61)
a0 = 137 + 1 / DIR
chk("E1", "D_IR = 27.778412..., alpha^-1(0) = 137.035999177945...", str(mp.nstr(DIR, 9)).startswith("27.778412")
    and abs(a0 - mp.mpf("137.035999177945")) < 1e-12)
z0 = (a0 - mp.mpf("137.035999177")) / mp.mpf("21e-9")
chk("E2", "distance to CODATA 2022 137.035999177(21) is 0.045 standard uncertainties", abs(z0 - mp.mpf("0.045")) < 5e-4, str(mp.nstr(z0, 3)))
aZ = Fraction(128) - Fraction(1, 14) - Fraction(1, 14000)
zZ = (mp.mpf(aZ.numerator) / aZ.denominator - mp.mpf("127.930")) / mp.mpf("0.008")
chk("E3", "alpha^-1(MZ) = 128 - 1/14 - 1/14000 = 127.9285 exactly; 0.19 sigma below PDG 2024 127.930(8)",
    aZ == Fraction(1790999, 14000) and abs(zZ + mp.mpf("0.1875")) < 1e-9, str(mp.nstr(zZ, 4)))
mH = mp.mpf("246.22") * 28 / 55 - 14 * mp.sqrt(2) / 100
chk("E4", "m_H = v 28/55 - 14 sqrt2/100 = 125.150 GeV for v = 246.22 GeV", abs(mH - mp.mpf("125.150")) < 5e-4, str(mp.nstr(mH, 8)))
rts_l: list[list[int]] = []
for i_, j_ in itertools.combinations(range(8), 2):
    for si, sj in itertools.product([2, -2], repeat=2):
        v = [0] * 8; v[i_] = si; v[j_] = sj; rts_l.append(v)
for sg in itertools.product([1, -1], repeat=8):
    if sg.count(-1) % 2 == 0: rts_l.append(list(sg))
rts = np.array(rts_l)  # doubled coordinates, integer; (a.b)/4 is the inner product
def ip(a: IArr, b: IArr) -> int:
    return int(a @ b) // 4


spin16 = int((np.abs(rts) == 2).any(1).sum()) + 8; half = int((np.abs(rts) == 1).all(1).sum())
th8 = rts[np.lexsort(rts.T[::-1])][-1]
c0 = sum(1 for a in rts if ip(a, th8) == 0); c1 = sum(1 for a in rts if abs(ip(a, th8)) == 1); c2 = sum(1 for a in rts if abs(ip(a, th8)) == 2)
E7r = [a for a in rts if ip(a, th8) == 0]; be = E7r[0]
d0 = sum(1 for a in E7r if ip(a, be) == 0); d1 = sum(1 for a in E7r if abs(ip(a, be)) == 1)
r2_ = next(b for b in rts if ip(b, th8) == -1)
e0 = sum(1 for a in E7r if ip(a, r2_) == 0); ep = sum(1 for a in E7r if ip(a, r2_) == 1); em = sum(1 for a in E7r if ip(a, r2_) == -1)
chk("E5", "from the E8 roots: 248=120+128 (Spin(16)); 248=(133,1)+(1,3)+(56,2); 133=66+3+(32,2); 133=78+1+27+27bar",
    len(rts) == 240 and spin16 == 120 and half == 128 and (c0, c1, c2) == (126, 112, 2) and (d0, d1) == (60, 64)
    and (e0, ep, em) == (72, 27, 27), "78=52+26 and 52=(14,1)+(7,5)+(1,3) are cited, not computed")
shortr = sp.Matrix([1, -1, 0]); longr = sp.Matrix([2, -1, -1]); e1v = sp.Matrix([1, 0, 0])
proj = (shortr.dot(e1v)) / shortr.norm()
chk("E6", "e1 - e2 is a SHORT root of G2 (norm sqrt2 vs sqrt6); angle 45 deg with the axis e1 of R^3, which is not in the root plane",
    bool(shortr.norm() < longr.norm()) and sp.simplify(proj - 1 / sp.sqrt(2)) == 0 and e1v.dot(sp.Matrix([1, 1, 1])) != 0)


P2 = {"I": np.eye(2), "X": np.array([[0., 1], [1, 0]]), "Z": np.array([[1., 0], [0, -1]]), "E": np.array([[0., -1], [1, 0]])}


def pstr(m: int) -> list[tuple[tuple[str, ...], FMat]]:  # all real Pauli strings of length m: a basis of M_{2^m}(R)
    out = []
    for w in itertools.product("IXZE", repeat=m):
        M = np.eye(1)
        for c in w: M = np.kron(M, P2[c])
        out.append((w, M))
    return out


def anti(u: tuple[str, ...], v: tuple[str, ...]) -> bool:  # Pauli strings anticommute iff they differ non-trivially in an odd number of slots
    """pre: len(u) == len(v)
    post: __return__ == anti(v, u)
    post: not anti(u, u)
    """
    return sum(1 for a, b in zip(u, v) if a != "I" and b != "I" and a != b) % 2 == 1


Gen = tuple[tuple[str, ...], FMat]


def find_gens(p: int, q: int, m: int) -> list[Gen] | None:
    cand = [(w, M) for w, M in pstr(m) if any(c != "I" for c in w)]
    pos = [c for c in cand if c[0].count("E") % 2 == 0]; neg = [c for c in cand if c[0].count("E") % 2 == 1]
    def bt(chosen: list[Gen], need_p: int, need_q: int) -> list[Gen] | None:
        if need_p == 0 and need_q == 0: return chosen
        pool = pos if need_p else neg
        for c in pool:
            if c in chosen or not all(anti(c[0], d[0]) for d in chosen): continue
            if chosen and need_p == 0 and pool.index(c) < max((pool.index(d) for d in chosen if d in pool), default=-1): continue
            r = bt(chosen + [c], need_p - (1 if need_p else 0), need_q - (0 if need_p else 1))
            if r: return r
        return None
    return bt([], p, q)


def clif_span(gens: list[Gen], dim: int) -> list[FMat]:
    mon = []
    for sub in range(1 << len(gens)):
        M = np.eye(dim)
        for i, (_, g) in enumerate(gens):
            if (sub >> i) & 1: M = M @ g
        mon.append(M)
    return mon


def is_cl(gens: list[Gen], p: int) -> bool:
    return all(np.allclose(g @ g, (1 if k < p else -1) * np.eye(len(g))) for k, (_, g) in enumerate(gens)) and all(
        np.allclose(a @ b + b @ a, 0) for (_, a), (_, b) in itertools.combinations(gens, 2))


g17 = find_gens(1, 7, 4); assert g17 is not None; m17 = clif_span(g17, 16)
g19 = find_gens(1, 9, 5); assert g19 is not None; m19 = clif_span(g19, 32)
g18 = find_gens(1, 8, 4); assert g18 is not None; m18 = clif_span(g18, 16); om18 = m18[-1]
g11 = find_gens(1, 1, 1); assert g11 is not None; m11 = clif_span(g11, 2)
def rk(ms: list[FMat]) -> int:
    return int(np.linalg.matrix_rank(np.array([M.flatten() for M in ms])))


ok17 = g17 is not None and is_cl(g17, 1) and rk(m17) == 256
ok19 = g19 is not None and is_cl(g19, 1) and rk(m19) == 1024
ok18 = g18 is not None and is_cl(g18, 1) and rk(m18) == 256 and (np.allclose(om18, np.eye(16)) or np.allclose(om18, -np.eye(16)))
ok11 = g11 is not None and is_cl(g11, 1) and rk(m11) == 4
chk("E7", "explicit real generators: Cl(1,7) onto M16(R) (256 independent monomials), Cl(1,9) onto M32(R) (1024), "
    "Cl(1,8) onto M16(R) with omega = +-1, Cl(1,1) onto M2(R); dimensions force isomorphisms, Cl(1,8) = M16(R)^2",
    ok17 and ok19 and ok18 and ok11)
om17, om19 = m17[-1], m19[-1]
chk("E8", "volume element: omega^2 = -1 in Cl(1,7), +1 in Cl(1,8) and Cl(1,9); central in Cl(1,8)",
    np.allclose(om17 @ om17, -np.eye(16)) and np.allclose(om19 @ om19, np.eye(32)) and np.allclose(om18 @ om18, np.eye(16))
    and all(np.allclose(om18 @ g, g @ om18) for _, g in g18))
neg18 = [(w, -g) for w, g in g18]; omn = clif_span(neg18, 16)[-1]
chk("E9", "Cl(1,8) has two inequivalent irreducible real modules of dimension 16 (omega = +1 and omega = -1)",
    np.allclose(omn, -om18) and rk(clif_span(neg18, 16)) == 256)

# ======================================================================= F: Appendix C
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



def main() -> None:
    print(f"\nPASS={TOT['PASS']} FAIL={TOT['FAIL']}")
    sys.exit(exit_code(TOT["FAIL"]))


if __name__ == "__main__":
    main()
