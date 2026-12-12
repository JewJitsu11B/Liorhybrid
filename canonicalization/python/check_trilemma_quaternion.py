"""Exact SymPy checks for the trilemma crash-course sheet: the One-State Trilemma, the source current
J = sum_a Z_a e_a in the quaternion basis, and its embedding into the SU(3) carrier of the trilemma.

Conventions (paper "Critical Infeasibility", Sections 2-3, 7 and Appendix C; the Clifford edition):
  K = {S, D, H} = {1, 2, 3}; a carrier is Psi in C^{3 x l}, closure G = Psi Psi^dagger, state G / tr G.
  Quaternion basis e_0 = 1, e_j = -i sigma_j; the source current is J = sum_{a=0}^{3} Z_a e_a, Z_a in C.
Output: PASS|FAIL <label> <text>; exit status 1 on any FAIL.
"""
import itertools
import sys
from typing import cast

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


I = sp.I
one2, Z2 = sp.eye(2), sp.zeros(2)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
e = [one2] + [-I * s for s in sig]

# --- the trilemma (Example 2.4, Lemma 2.5, Definition 3.1)
K = (1, 2, 3)
sigma = {"minority rule": {2, 3}, "non-democracy": {1, 3}, "expulsion": {1, 2}}
F = {frozenset(J) for x in sigma.values() for r in range(4) for J in itertools.combinations(sorted(x), r)}
proper = {frozenset(J) for r in range(3) for J in itertools.combinations(K, r)}
check("T1", "poster: no alternative satisfies {S,D,H}; every pair is satisfied; F = boundary of the triangle",
      frozenset(K) not in F and F == proper)
F2 = F | {frozenset(K)}
check("T2", "adding 'two states' with sigma = K fills the triangle: no longer a trilemma", frozenset(K) in F2)

cube = list(itertools.product((0, 1), repeat=3))
layers = [sum(1 for v in cube if 3 - sum(v) == n) for n in range(4)]
check("T3", "deficit number N = 3 - |v| grades the cube 1 + 3 + 3 + 1", layers == [1, 3, 3, 1])

# --- inertia: rank of the diagonal closure is the deficit number (Proposition 3.12)
check("T4", "diagonal carrier G_v = diag(1 - v): rank G_v = N(v) for all 8 vertices; G_(1,1,1) = 0",
      all(sp.diag(*[1 - x for x in v]).rank() == 3 - sum(v) for v in cube)
      and sp.diag(0, 0, 0) == sp.zeros(3))

# --- SU(3) on closures: spectrum kept, Born weights only permuted by the Weyl group (Proposition 3.8)
th = sp.symbols("theta", real=True)
h = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
w = sp.diag(sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6))
hw = sp.simplify(h * w * h.H)
check("T5", "an SU(3) rotation keeps tr and spectrum of a state but moves its Born weights",
      sp.simplify(hw.trace() - 1) == 0 and sp.simplify(hw.det() - w.det()) == 0
      and sp.simplify(hw[0, 0] - w[0, 0]) != 0)
P = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
check("T6", "a permutation matrix (Weyl group S3, det 1 here) permutes the Born weights",
      P.det() == 1 and sorted((P * w * P.T)[i, i] for i in range(3)) == sorted(w[i, i] for i in range(3)))

# --- the source current lives in the biquaternions C (x) H = M_2(C) = Cl(3,0)
check("T7", "e_j = -i sigma_j are quaternion units: e_j^2 = -1, e_1 e_2 = e_3, e_2 e_3 = e_1, e_3 e_1 = e_2",
      all(e[j] * e[j] == -one2 for j in (1, 2, 3)) and e[1] * e[2] == e[3] and e[2] * e[3] == e[1]
      and e[3] * e[1] == e[2])
x = sp.symbols("x0:4", real=True)
y = sp.symbols("y0:4", real=True)
Z = [x[a] + I * y[a] for a in range(4)]
J = sp.zeros(2)
for a in range(4):
    J += Z[a] * e[a]
M = sp.Matrix(2, 2, sp.symbols("m0:4"))
coef = [sp.simplify((M * b.inv()).trace() / 2) for b in e]
check("T8", "{e_a} is a complex basis of M_2(C): every 2x2 complex matrix is sum_a Z_a e_a",
      sp.simplify(M - sum((coef[a] * e[a] for a in range(4)), Z2)) == Z2)
C = sp.expand(J * J.H)
t = sp.simplify(C.trace() / 2)
xv = [sp.simplify(sp.re(sp.expand((C * s).trace() / 2))) for s in sig]
check("T9", "closure J J^dagger = t + x.sigma with t = sum_a |Z_a|^2 (Born part)",
      sp.simplify(t - sum(x[a]**2 + y[a]**2 for a in range(4))) == 0
      and sp.simplify(C - (t * one2 + sum((xv[j] * sig[j] for j in range(3)), Z2))) == Z2)
NJ = sp.expand(sum(Z[a]**2 for a in range(4)))
check("T10", "det J = sum_a Z_a^2, so t^2 - |x|^2 = det J J^dagger = |sum_a Z_a^2|^2 >= 0: the future light cone",
      sp.expand(J.det() - NJ) == 0
      and sp.simplify(t**2 - sum(c**2 for c in xv) - sp.expand(NJ * sp.conjugate(NJ))) == 0)
q = sp.symbols("q0:4", real=True)
Q = sp.Matrix(sum((q[a] * e[a] for a in range(4)), Z2))
check("T11", "real quaternions q = sum q_a e_a: Q Q^dagger = |q|^2 1 and det Q = |q|^2, so unit quaternions are SU(2)",
      sp.expand(Q * Q.H - sum(c**2 for c in q) * one2) == Z2 and sp.expand(cast(sp.Expr, Q.det()) - sp.Add(*[c**2 for c in q])) == 0)

# --- embedding a source current into the trilemma carrier along an edge {i, j}
def embed(A: sp.Matrix, i: int, j: int) -> sp.Matrix:
    E = sp.zeros(3, 2)
    E[i, 0] = 1
    E[j, 1] = 1
    return E * A        # rows i, j of a 3 x 2 carrier; the third desideratum's row is zero


ok_edges = True
for i, j in ((0, 1), (0, 2), (1, 2)):
    Psi = embed(J, i, j)
    G = sp.expand(Psi * Psi.H)
    k = 3 - i - j
    ok_edges &= (sp.expand(G[[i, j], [i, j]] - C) == Z2 and all(G[k, m] == 0 for m in range(3)))
check("T12", "rows {i, j} of a 3x2 carrier are a source current: the closure is J J^dagger in the {i, j} block, "
      "zero in the third row and column (a face of the PSD cone of Herm(3))", ok_edges)

U = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
ok_su2 = True
for i, j in ((0, 1), (0, 2), (1, 2)):
    H3 = sp.eye(3)
    H3[i, i], H3[i, j], H3[j, i], H3[j, j] = U[0, 0], U[0, 1], U[1, 0], U[1, 1]
    ok_su2 &= sp.simplify(H3 * H3.H - sp.eye(3)) == sp.zeros(3) and sp.simplify(H3.det() - 1) == 0
check("T13", "SU(2) acting on rows {i, j} sits in SU(3) for each of the three edges (I-, U-, V-spin)", ok_su2)

lam = [sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]), sp.Matrix([[0, -I, 0], [I, 0, 0], [0, 0, 0]]),
       sp.Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]])]
comm = [lam[a] * lam[b] - lam[b] * lam[a] for a, b in ((0, 1), (1, 2), (2, 0))]
check("T14", "Gell-Mann lambda_1, lambda_2, lambda_3 obey the Pauli algebra [l_a, l_b] = 2i eps_abc l_c (the S-D edge)",
      comm[0] == 2 * I * lam[2] and comm[1] == 2 * I * lam[0] and comm[2] == 2 * I * lam[1])

# --- the determinant bridge and the colour singlet (Appendix C)
Psi3 = sp.Matrix(3, 3, [sp.Symbol(f"p{r}{c}") for r in range(3) for c in range(3)])
eps = {(a, b, c): sp.LeviCivita(a, b, c) for a in range(3) for b in range(3) for c in range(3)}
amp = sum(eps[k] * Psi3[k[0], 0] * Psi3[k[1], 1] * Psi3[k[2], 2] for k in eps) / sp.sqrt(6)
check("T15", "det Psi = sqrt(6) <eps_hat | Psi_1 (x) Psi_2 (x) Psi_3>, so det G = 6 |singlet overlap|^2",
      sp.expand(Psi3.det() - sp.sqrt(6) * amp) == 0)
check("T16", "diagonal carriers: det G_v != 0 iff v = (0,0,0), the only vertex with a singlet overlap",
      [v for v in cube if sp.diag(*[1 - c for c in v]).det() != 0] == [(0, 0, 0)])

# --- the source current's channels: decay and phase branches, purity (Clifford edition, purity row)
xs = sp.symbols("x0:4", real=True)
ys = sp.symbols("y0:4", real=True)
Zs = [xs[a] + I * ys[a] for a in range(4)]
tt = sum(sp.expand(z * sp.conjugate(z)) for z in Zs)
NJ = sp.expand(sum(z**2 for z in Zs))
lag = 4 * sum(sp.im(sp.expand(Zs[a] * sp.conjugate(Zs[b]))) ** 2 for a in range(4) for b in range(a + 1, 4))
check("T17", "Lagrange: (sum |Z_a|^2)^2 - |sum Z_a^2|^2 = 4 sum_{a<b} (Im Z_a conj Z_b)^2, so "
      "v^2 = 1 - |sum Z_a^2|^2 / t^2 = 4 sum_{a<b} (Im Z_a conj Z_b)^2 / t^2", sp.expand(tt**2 - NJ * sp.conjugate(NJ) - lag) == 0)
Jz = sp.Matrix(sum((Zs[a] * e[a] for a in range(4)), Z2))
Cz = (Jz * Jz.H).applyfunc(sp.expand)
xv = [sp.expand((Cz * sg).trace() / 2) for sg in sig]
check("T18", "v = |x| / t is the Bloch radius of the closure J J^dagger = t + x.sigma: |x|^2 = t^2 - |sum Z_a^2|^2",
      sp.expand(sum(c**2 for c in xv) - (tt**2 - NJ * sp.conjugate(NJ))) == 0)
Jr = sp.Matrix(sum((xs[a] * e[a] for a in range(4)), Z2))
check("T19", "Boltzmann branch alone (real Z_a): J J^dagger = (sum Z_a^2) 1, so x = 0 and v = 0, maximally mixed",
      sp.expand(Jr * Jr.H - sum(c**2 for c in xs) * one2) == Z2)
Jn = e[0] + sp.exp(I * sp.pi / 2) * e[1]          # B_0 = B_1 = 1, S_1 - S_0 = pi/2 (hbar_eff = 1)
Cn = (Jn * Jn.H).applyfunc(sp.simplify)
check("T20", "phase branch: sum Z_a^2 = 0 (here Z = (1, i, 0, 0)) gives a null J, rank-1 closure, v = 1",
      sp.simplify(1 + sp.exp(I * sp.pi / 2) ** 2) == 0 and Cn.rank() == 1 and sp.simplify(Cn.trace()) == 4)
alpha = sp.Integer(2)
check("T21", "at alpha = 2 the fractional phase is theta = alpha pi / 2 = pi and e^{i theta} = -1, flipping the phase branch",
      sp.exp(I * alpha * sp.pi / 2) == -1)

print(("ALL PASS" if bad == 0 else f"{bad} FAILED"), flush=True)
sys.exit(1 if bad else 0)
