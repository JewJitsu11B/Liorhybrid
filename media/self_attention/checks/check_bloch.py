"""Exact SymPy checks for chapter 6 (the Bloch ball and how it transforms); exits non-zero on any failure.

The closure X = J J^dagger = t 1 + x.sigma; its unit-trace normalization rho = X / (2t) = (1 + v.sigma)/2,
v = x / t. G in SL(2,C) acts by X -> G X G^dagger; U in U(2) acts on the carrier by J -> J U^dagger.
"""
import sys

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


I = sp.I
one = sp.eye(2)
s = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]


def herm(t: sp.Expr, v: list[sp.Expr]) -> sp.Matrix:
    return t * one + v[0] * s[0] + v[1] * s[1] + v[2] * s[2]


def coords(m: sp.Matrix) -> list[sp.Expr]:
    return [sp.simplify(sp.re(sp.expand((m * b).trace() / 2))) for b in [one] + s]


# B1: the closure lies in the closed future cone
p = sp.symbols("p0:8", real=True)
J = sp.Matrix([[p[0] + I * p[1], p[2] + I * p[3]], [p[4] + I * p[5], p[6] + I * p[7]]])
t, x1, x2, x3 = coords(J * J.H)
check("B1", "J J^dagger = t + x.sigma with t^2 - |x|^2 = |det J|^2 >= 0 and t >= 0",
      sp.simplify(t**2 - x1**2 - x2**2 - x3**2 - sp.expand(J.det() * sp.conjugate(J.det()))) == 0
      and sp.simplify(t - sp.Add(*[q**2 for q in p]) / 2) == 0)

# B2: purity of the normalized closure
v = sp.symbols("v1:4", real=True)
rho = herm(sp.Rational(1, 2), [q / 2 for q in v])
vsq = v[0]**2 + v[1]**2 + v[2]**2
check("B2", "rho = (1 + v.sigma)/2 has unit trace and purity tr rho^2 = (1 + |v|^2)/2",
      sp.simplify(sp.S(sp.Matrix(rho).trace()) - 1) == 0 and sp.simplify(sp.Matrix(rho * rho).trace() - (1 + vsq) / 2) == 0)

check("B2b", "det rho = (1 - |v|^2)/4: the surface |v| = 1 is rank one (pure), the inside full rank (mixed)",
      sp.simplify(rho.det() - (1 - vsq) / 4) == 0)

# B3: rotors turn v rigidly and keep t
th = sp.symbols("theta", real=True)
R = sp.cos(th / 2) * one - I * sp.sin(th / 2) * s[2]
tr_, a1, a2, a3 = coords(R * herm(sp.Integer(1), list(v)) * R.H)
check("B3", "a rotor about z keeps t and |v| and turns (v1, v2) by theta",
      sp.simplify(tr_ - 1) == 0 and sp.simplify((a1**2 + a2**2 + a3**2 - vsq).rewrite(sp.exp)) == 0
      and sp.simplify(a3 - v[2]) == 0
      and sp.simplify((a1 - (sp.cos(th) * v[0] - sp.sin(th) * v[1])).rewrite(sp.exp)) == 0)

# B4: a boost along z is relativistic velocity addition on the ball
eta = sp.symbols("eta", real=True)
B = sp.cosh(eta / 2) * one + sp.sinh(eta / 2) * s[2]
tb, b1, b2, b3 = coords(B * herm(sp.Integer(1), list(v)) * B.H)
beta = sp.tanh(eta)
gamma = sp.cosh(eta)
check("B4", "boost: t' = cosh(eta) (1 + beta v3), v3' = (v3 + beta)/(1 + beta v3), "
      "v_perp' = v_perp / (gamma (1 + beta v3)), beta = tanh eta",
      sp.simplify((tb - gamma * (1 + beta * v[2])).rewrite(sp.exp)) == 0
      and sp.simplify((b3 / tb - (v[2] + beta) / (1 + beta * v[2])).rewrite(sp.exp)) == 0
      and sp.simplify((b1 / tb - v[0] / (gamma * (1 + beta * v[2]))).rewrite(sp.exp)) == 0
      and sp.simplify((b2 / tb - v[1] / (gamma * (1 + beta * v[2]))).rewrite(sp.exp)) == 0)

check("B4b", "the boost moves the center: v = 0 goes to v = (0, 0, beta)",
      sp.simplify((b3 / tb).subs({v[0]: 0, v[1]: 0, v[2]: 0}) - beta) == 0
      and (b1 / tb).subs({v[0]: 0, v[1]: 0, v[2]: 0}) == 0)

# B5: the surface is invariant; the inside stays inside
vp2 = sp.simplify(((b1**2 + b2**2 + b3**2) / tb**2).rewrite(sp.exp))
check("B5", "1 - |v'|^2 = (1 - |v|^2) / (gamma^2 (1 + beta v3)^2): pure stays pure, mixed stays mixed",
      sp.simplify((1 - vp2 - (1 - vsq) / (gamma**2 * (1 + beta * v[2])**2)).rewrite(sp.exp)) == 0)

check("B5b", "purity is not boost-invariant: the center (purity 1/2) boosts to purity (1 + beta^2)/2",
      sp.simplify((vp2.subs({v[0]: 0, v[1]: 0, v[2]: 0}) - beta**2).rewrite(sp.exp)) == 0)

# B6: on pure states the SL(2,C) action is the Mobius transform of z = psi2 / psi1
a, b, c, d = sp.symbols("a b c d")
z = sp.symbols("z")
G = sp.Matrix([[a, b], [c, d]])
psi = sp.Matrix([1, z])
gpsi = G * psi
check("B6", "G psi has ratio (c + d z)/(a + b z): G acts on the sphere of pure states by a Mobius transform",
      sp.simplify(gpsi[1] / gpsi[0] - (c + d * z) / (a + b * z)) == 0)

zr, zi = sp.symbols("z_r z_i", real=True)
zz = zr + I * zi
P = sp.Matrix([1, zz]) * sp.Matrix([1, zz]).H
tp, p1, p2, p3 = coords(P)
n2 = zr**2 + zi**2
check("B6b", "psi psi^dagger with psi = (1, z) has unit Bloch vector, the inverse stereographic image of z",
      sp.simplify((p1**2 + p2**2 + p3**2) / tp**2 - 1) == 0
      and sp.simplify(p1 / tp - 2 * zr / (1 + n2)) == 0 and sp.simplify(p2 / tp - 2 * zi / (1 + n2)) == 0
      and sp.simplify(p3 / tp - (1 - n2) / (1 + n2)) == 0)

# B7: the right action is invisible to the closure
al, be, ga, de = sp.symbols("alpha beta_u gamma_u delta", real=True)
U = sp.Matrix(sp.exp(I * al) * sp.Matrix([[sp.exp(I * be) * sp.cos(ga), sp.exp(I * de) * sp.sin(ga)],
                                [-sp.exp(-I * de) * sp.sin(ga), sp.exp(-I * be) * sp.cos(ga)]]))
check("B7", "U is unitary and J U^dagger (J U^dagger)^dagger = J J^dagger",
      sp.simplify(U * U.H - one) == sp.zeros(2)
      and sp.simplify(sp.expand((J * U.H) * (J * U.H).H - J * J.H)) == sp.zeros(2))

print(("ALL PASS" if bad == 0 else f"{bad} FAILED"), flush=True)
sys.exit(1 if bad else 0)
