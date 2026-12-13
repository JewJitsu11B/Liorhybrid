"""Independent sympy checks for the PhysLean bridge files (physlean/Bridge*.lean).

Each check re-derives a bridged statement from the textbook/PhysLean definitions with exact
arithmetic and prints PASS/FAIL.
"""
import itertools
from collections.abc import Sequence

import sympy as sp

ok: int = 0
bad: int = 0


def chk(name: str, cond: object) -> None:
    global ok, bad
    c = bool(cond)
    print(("PASS " if c else "FAIL ") + name)
    ok += c
    bad += (not c)


def entry(M: sp.MatrixBase, i: int, j: int) -> sp.Expr:
    e = M[i, j]
    assert isinstance(e, sp.Expr)
    return e


I = sp.I
s0 = sp.eye(2)
s1 = sp.Matrix([[0, 1], [1, 0]])
s2 = sp.Matrix([[0, -I], [I, 0]])
s3 = sp.Matrix([[1, 0], [0, -1]])
sig = [s0, s1, s2, s3]                      # PhysLean pauliMatrix (inl 0, inr 0, inr 1, inr 2)
eta = sp.diag(1, -1, -1, -1)                # PhysLean minkowskiMatrix, signature (+,-,-,-)
z = sp.symbols('z0:4', real=True)


def H(v: Sequence[sp.Expr]) -> sp.MatrixBase:                                   # paper's G(zeta) = LinAlg2.herm2
    return sp.Matrix([[v[0] + v[3], v[1] - I * v[2]], [v[1] + I * v[2], v[0] - v[3]]])


def contra(A: sp.MatrixBase) -> list[sp.Expr]:                              # coordinates in pauliBasis (sigma_mu)
    return [sp.simplify((sig[m] * A).trace() / 2) for m in range(4)]


def cov(A: sp.MatrixBase) -> list[sp.Expr]:                                 # coordinates in pauliBasis' (eta_mu mu sigma_mu)
    return [sp.simplify(eta[m, m] * (sig[m] * A).trace() / 2) for m in range(4)]


G = H(z)
chk("H_eq_sum_pauliMatrix: G(z) = sum z_mu sigma_mu", sp.simplify(G - sum((z[m] * sig[m] for m in range(4)), sp.zeros(2))) == sp.zeros(2))
chk("pauliBasis_repr_H: contravariant coords = z", contra(G) == list(z))
chk("pauliBasis'_repr_H: covariant coords = eta z", cov(G) == list(eta * sp.Matrix(z)))
chk("H_det: det G = <z,z>_m = z0^2 - |z|^2", sp.expand(G.det() - (z[0]**2 - z[1]**2 - z[2]**2 - z[3]**2)) == 0)
chk("eta is the Minkowski form of det: det G = z^T eta z, signature (+,-,-,-)", sp.expand(G.det() - (sp.Matrix(z).T * eta * sp.Matrix(z))[0, 0]) == 0)
chk("H_trace: tr G = 2 z0", sp.simplify(G.trace() - 2 * z[0]) == 0)

# PSD <-> closed future cone, PD <-> open cone, null boundary: exhaustive over a rational grid
grid = [sp.Rational(k, 2) for k in range(-4, 5)]
okc = okd = okn = True
n4 = n4psd = n4null = 0
for v in itertools.product(grid, repeat=4):
    A = H(v)
    evd = A.eigenvals()
    assert isinstance(evd, dict)
    ev = list(evd.keys())
    psd = all(sp.re(e) >= 0 for e in ev)
    pd = all(sp.re(e) > 0 for e in ev)
    m = v[0]**2 - v[1]**2 - v[2]**2 - v[3]**2
    follows = (m > 0 and v[0] > 0) or (m == 0 and v[0] >= 0)     # PhysLean causallyFollows 0 v
    interior = m > 0 and v[0] > 0                                  # interiorFutureLightCone 0
    boundary = m == 0 and v[0] >= 0                                # futureLightConeBoundary 0
    okc &= (psd == follows)
    okd &= (pd == interior)
    n4 += 1; n4psd += psd; n4null += (m == 0)
    if psd:
        okn &= ((A.det() == 0 and A != sp.zeros(2)) == (boundary and any(x != 0 for x in v)))
chk("H_posSemidef_iff_causallyFollows (9^4 rational grid)", okc)
chk("H_posDef_iff_interiorFutureLightCone (9^4 rational grid)", okd)
chk("H_null_iff_futureLightConeBoundary (9^4 rational grid)", okn)
chk("light-cone grid has 9^4 points with PSD, non-PSD and null cases", n4 == 9**4 and 0 < n4psd < 9**4 and n4null > 1)

# Bloch ball: z0 = 1/2, PSD <-> |z| <= 1/2
okb = True
nb = nin = 0
for v in itertools.product([sp.Rational(k, 4) for k in range(-3, 4)], repeat=3):
    A = H((sp.Rational(1, 2),) + v)
    psd = all(sp.re(e) >= 0 for e in A.eigenvals())
    okb &= (psd == (v[0]**2 + v[1]**2 + v[2]**2 <= sp.Rational(1, 4)))
    nb += 1; nin += psd
chk("bloch_ball_spatialPart (7^3 grid)", okb)
chk("Bloch grid has 7^3 points on both sides of the sphere", nb == 343 and 0 < nin < 343)

# Boost convention: PhysLean toLorentzGroup M = matrix of A -> M A M^dag in pauliBasis'
a = sp.symbols('alpha', real=True)
t = sp.exp(a / 2)
M = sp.diag(t, 1 / t)
Lam = sp.zeros(4)
for nu in range(4):
    img = M * (eta[nu, nu] * sig[nu]) * M.H
    c = cov(img)
    for mu in range(4):
        Lam[mu, nu] = sp.simplify(c[mu])
cosh, sinh = sp.cosh(a), sp.sinh(a)
chk("PhysLean Lambda_00 = cosh a", sp.simplify((Lam[0, 0] - cosh).rewrite(sp.exp)) == 0)
chk("PhysLean Lambda_03 = -sinh a  (boostAxis_apply: -((t^2 - t^-2)/2))", sp.simplify((Lam[0, 3] + sinh).rewrite(sp.exp)) == 0)
B = eta * Lam * eta
chk("paper's matrix eta Lambda eta has (0,3) = +sinh a", sp.simplify((B[0, 3] - sinh).rewrite(sp.exp)) == 0)
lhs = M * G * M.H
rhs = H((B * sp.Matrix(z)).flat())
chk("boost_convention: h G(z) h^dag = G(eta Lambda eta z)", sp.simplify((lhs - rhs).applyfunc(lambda e: e.rewrite(sp.exp))) == sp.zeros(2))
rhs_bad = H((Lam * sp.Matrix(z)).flat())
chk("... and NOT G(Lambda z) (convention mismatch is real)", sp.simplify((lhs - rhs_bad).applyfunc(lambda e: e.rewrite(sp.exp))) != sp.zeros(2))

# Gell-Mann: PhysLean generalized construction for N = 3 vs the paper's list (su3_closure.py)
def E(j: int, k: int) -> sp.MatrixBase:
    m = sp.zeros(3); m[j, k] = 1; return m


phys: dict[tuple[str | int, ...], sp.MatrixBase] = {}
pairs = [(0, 1), (0, 2), (1, 2)]
for (j, k) in pairs:
    phys[('s', j, k)] = E(j, k) + E(k, j)
    phys[('a', j, k)] = -I * E(j, k) + I * E(k, j)
for l in range(2):
    n = l + 1
    prof = [1 if m < n else (-n if m == n else 0) for m in range(3)]
    phys[('d', l)] = sp.sqrt(sp.Rational(2, n * (n + 1))) * sp.diag(*prof)
L = [sp.zeros(3) for _ in range(8)]
L[0][0, 1] = L[0][1, 0] = 1; L[1][0, 1] = -I; L[1][1, 0] = I; L[2][0, 0] = 1; L[2][1, 1] = -1
L[3][0, 2] = L[3][2, 0] = 1; L[4][0, 2] = -I; L[4][2, 0] = I; L[5][1, 2] = L[5][2, 1] = 1
L[6][1, 2] = -I; L[6][2, 1] = I; L[7] = sp.diag(1, 1, -2) / sp.sqrt(3)
idx: list[tuple[str | int, ...]] = [('s', 0, 1), ('a', 0, 1), ('d', 0), ('s', 0, 2), ('a', 0, 2), ('s', 1, 2), ('a', 1, 2), ('d', 1)]
chk("idx bijective onto PhysLean labels (8 distinct of 8)", len(set(idx)) == 8 == len(phys))
chk("physlean_gellMann_eq_paper (all 8)", all(sp.simplify(phys[idx[a_]] - L[a_]) == sp.zeros(3) for a_ in range(8)))
chk("paperL_trace_mul: tr(l_a l_b) = 2 delta_ab", all(sp.simplify((L[p] * L[q]).trace() - (2 if p == q else 0)) == 0 for p in range(8) for q in range(8)))
I3 = sp.eye(3)
chk("prop39: I/3 + l8/sqrt3 = diag(2/3,2/3,-1/3)", sp.simplify(I3 / 3 + L[7] / sp.sqrt(3) - sp.diag(sp.Rational(2, 3), sp.Rational(2, 3), -sp.Rational(1, 3))) == sp.zeros(3))
chk("prop39: I/3 - l8/sqrt3 = diag(0,0,1) = |e3><e3|", sp.simplify(I3 / 3 - L[7] / sp.sqrt(3) - sp.Matrix([0, 0, 1]) * sp.Matrix([[0, 0, 1]])) == sp.zeros(3))
chk("PhysLean bracket i[l1,l2] = -2 l3, physics [l1,l2] = 2i l3",
    sp.simplify(I * (L[0] * L[1] - L[1] * L[0]) + 2 * L[2]) == sp.zeros(3) and sp.simplify(L[0] * L[1] - L[1] * L[0] - 2 * I * L[2]) == sp.zeros(3))

# Clifford Cl(3,0) -> M2(C): Q30 = PhysLean form, generators square to Q, pre(M) is a preimage
v = sp.symbols('v0:3', real=True)
pv = v[0] * s1 + v[1] * s2 + v[2] * s3
chk("pauliMap_sq: (v.sigma)^2 = (v0^2+v1^2+v2^2) 1 (= PhysLean form)", sp.expand(pv * pv - (v[0]**2 + v[1]**2 + v[2]**2) * s0) == sp.zeros(2))
ps = s1 * s2 * s3
chk("pseudoscalar sigma1 sigma2 sigma3 = i 1", ps == I * s0)
mr = sp.symbols('m0:8', real=True)
Mg = sp.Matrix([[mr[0] + I * mr[1], mr[2] + I * mr[3]], [mr[4] + I * mr[5], mr[6] + I * mr[7]]])
m00, m01, m10, m11 = entry(Mg, 0, 0), entry(Mg, 0, 1), entry(Mg, 1, 0), entry(Mg, 1, 1)
a0 = (m00 + m11) / 2; a1 = (m01 + m10) / 2
a2 = I * (m01 - m10) / 2; a3 = (m00 - m11) / 2
re, im = sp.re, sp.im
img = (re(a0) * s0 + im(a0) * ps + re(a1) * s1 + im(a1) * ps * s1 + re(a2) * s2 + im(a2) * ps * s2
       + re(a3) * s3 + im(a3) * ps * s3)
chk("cl30Hom_surjective: image of pre(M) is M (generic M)", sp.simplify(img - Mg) == sp.zeros(2))
basis8 = [s0, ps, s1, ps * s1, s2, ps * s2, s3, ps * s3]
vecs = sp.Matrix([[x for e in b for x in (re(e), im(e))] for b in basis8])
chk("8 images R-linearly independent (dim Cl(3,0) = dim_R M2(C) = 8, so injective)", vecs.rank() == 8)

# QuantumInfo: pure state of normalised ket and uniform state
p = sp.symbols('p0:3', real=True); q = sp.symbols('q0:3', real=True)
psi = sp.Matrix([p[k] + I * q[k] for k in range(3)])
S = sum(p[k]**2 + q[k]**2 for k in range(3))
rS = sp.sqrt(S)                       # real, so conj(psi_j / rS) = conj(psi_j) / rS
pure = (psi / rS) * (psi.H / rS)
Gc = psi * psi.H
chk("pure_normalize_eq_closure_state: pure(normalize psi) = psi psi^dag / tr", sp.simplify(pure - Gc / Gc.trace()) == sp.zeros(3))
chk("... tr(psi psi^dag) = sum |psi_x|^2", sp.simplify(Gc.trace() - S) == 0)
chk("... Born weights |psi_i|^2 / ||psi||^2", all(sp.simplify(pure[k, k] - (p[k]**2 + q[k]**2) / S) == 0 for k in range(3)))
chk("uniform_eq_third: diag(1/card) = I/3", sp.diag(*[sp.Rational(1, 3)] * 3) == I3 / 3)
rho_plus = I3 / 3 + L[7] / sp.sqrt(3)
evp = rho_plus.eigenvals()
assert isinstance(evp, dict)
chk("prop39_states: I/3 + l8/sqrt3 has trace 1 and eigenvalue -1/3 < 0, so it is not PSD (not an MState)",
    sp.simplify(rho_plus.trace() - 1) == 0 and min(sp.nsimplify(e) for e in evp) == sp.Rational(-1, 3))

print(f"PASS {ok} / FAIL {bad}")
