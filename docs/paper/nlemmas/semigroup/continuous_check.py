"""Continuous (partial) trilemma model: exact sympy + numerical numpy checks.
Run: python3 -I continuous_check.py
Model (y_i = 1 - x_i, Y = y_0+y_1+y_2, guard factor G = 1-g if enforced else 1):
  two-state:            x_i' = k G y_i,                 g' = -p g   (P on; p=0 if P off)
  one-state (B1, rate):  x_i' = k G y_i (2 - sum x)      (rates vanish on the face)
  one-state (B2, proj):  x' = Proj_{tangent cone of {sum x <= 2}} (k G y)
"""
from collections.abc import Sequence

import numpy as np
import sympy as sp
from jaxtyping import Float

Vec4 = Float[np.ndarray, "4"]   # state z = (x0, x1, x2, g)

PASS: int = 0
FAIL: int = 0
def check(c: bool | np.bool_, msg: str) -> None:
    global PASS, FAIL
    if c: PASS += 1; print("ok  ", msg)
    else: FAIL += 1; print("FAIL", msg)

t, s_, k, p, g0 = sp.symbols('t s k p g0', positive=True)
x = sp.symbols('x0:3', real=True); g = sp.Symbol('g', real=True)
y = [1 - xi for xi in x]
# ---------------- exact: vector fields
XR_two = [k*(1-g)*yi for yi in y]
XR_one = [k*(1-g)*yi*(2 - sum(x)) for yi in y]
XP = -p*g
coords = list(x) + [g]
def field(fx: Sequence[sp.Expr | int], fg: sp.Expr | int) -> list[sp.Expr | int]: return list(fx) + [fg]
def lie(A: list[sp.Expr | int], B: list[sp.Expr | int]) -> list[sp.Expr]:  # [A,B] = DB.A - DA.B
    return [sp.simplify(sp.sympify(sum(sp.diff(B[j], coords[i])*A[i] - sp.diff(A[j], coords[i])*B[i]
                            for i in range(4)))) for j in range(4)]
A = field([0, 0, 0], XP); B = field(XR_two, 0)
br = lie(A, B)
print("Lie bracket [X_P, X_R] (two-state, guard):", br)
check(all(sp.simplify(br[i] - p*k*g*y[i]) == 0 for i in range(3)) and br[3] == 0,
      "[X_P,X_R] = p k g (1-x_i) d/dx_i (nonzero iff g>0 and x_i<1)")
Bfree = field([k*yi for yi in y], 0)
check(all(sp.simplify(c) == 0 for c in lie(A, Bfree)), "guard ignored: [X_P,X_R]=0 (flows commute)")
check(all(sp.simplify(Bfree[i] - XR_two[i].subs(g, 0)) == 0 for i in range(3)), "guard-ignored field = k y_i (Gamma = 1)")

# ---------------- exact: Lyapunov / monotonicity
V = sum(y) + g
dV = sp.simplify(sp.sympify(sum(sp.diff(V, c)*f for c, f in zip(coords, field(XR_two, XP)))))
check(sp.simplify(dV - (-(k*(1-g)*sum(y)) - p*g)) == 0,
      "two-state: dV/dt = -k(1-g)sum(1-x_i) - p g <= 0 for V = sum(1-x_i)+g")
# one-state B1: ratio invariance
ratio = y[0]/y[1]
dr = sp.simplify(sp.sympify(sum(sp.diff(ratio, c)*f for c, f in zip(coords, field(XR_one, XP)))))
check(dr == 0, "B1: y_i/y_j is a first integral -> limit point depends on initial ratios")
Ys = sp.Symbol('Y', positive=True)
# dY/dt = -k(1-g) Y (Y-1); Lyapunov W = Y-1 >= 0 on feasible set
dY = sp.simplify(sp.sympify(sum(sp.diff(sum(y), c)*f for c, f in zip(coords, field(XR_one, XP)))))
check(sp.simplify(dY - (-k*(1-g)*sum(y)*(sum(y) - 1))) == 0, "B1: dY/dt = -k(1-g) Y (Y-1), Y=3-sum x")
# exact limit of B1: x_i(inf) = 1 - y_i(0)/Y(0)
a = sp.symbols('a0:3', positive=True)  # initial y_i
lim = [1 - ai/sum(a) for ai in a]
check(sp.simplify(sp.sympify(sum(lim) - 2)) == 0, "B1 limit lies on face sum x = 2")
sym_lim = [sp.simplify(l.subs({a[1]: a[0], a[2]: a[0]})) for l in lim]
check(sym_lim == [sp.Rational(2, 3)]*3, "B1 symmetric start -> barycenter (2/3,2/3,2/3)")
sol = sp.solve([sp.Eq(lim[0], sp.Rational(2, 3)), sp.Eq(lim[1], sp.Rational(2, 3))], [a[1], a[2]], dict=True)
check(sol == [{a[1]: a[0], a[2]: a[0]}], "B1 barycenter selected IFF y_0(0)=y_1(0)=y_2(0)")
# B2 projection: on face, tangent projection of v_i = kG y_i is kG (y_i - mean y)
G = 1 - g
vB2 = [k*G*yi - k*G*sum(y)/3 for yi in y]          # tangent projection of v on the face
d_diff = sp.simplify(-(vB2[0] - vB2[1]))           # d(y0-y1)/dt = -(x0' - x1')
check(sp.simplify(d_diff + k*G*(y[0] - y[1])) == 0,
      "B2 on face: d(y_i-y_j)/dt = -k(1-g)(y_i-y_j) -> barycenter for ALL starts")
check(sp.simplify(sp.sympify(sum(vB2))) == 0, "B2 projected field is tangent to the face")
check(sp.simplify(d_diff + k*(1 - g)*(y[0] - y[1])) == 0 and
      all(sp.simplify(vB2[i] - (XR_two[i] - sum(XR_two)/3)) == 0 for i in range(3)),
      "B2 field = tangential part of the two-state resolution field k(1-g)y (Definition 5.7)")
y0 = sp.Symbol('y0', positive=True)
tstar = sp.solve(sp.Eq(y0*sp.exp(-k*t), sp.Rational(1, 3)), t)
check(len(tstar) == 1 and sp.simplify(tstar[0] - sp.log(3*y0)/k) == 0, "B2: (a,a,a) reaches barycenter in finite time ln(3(1-a))/k -> time-t map non-injective")
# finite-time ordering: P for time t then R for time s, vs reverse (two-state, guard)
y_PR = sp.Symbol('yi')*sp.exp(-k*s_*(1 - g0*sp.exp(-p*t)))
y_RP = sp.Symbol('yi')*sp.exp(-k*s_*(1 - g0))
D = sp.simplify(y_RP - y_PR)
print("Delta x_i = x_i(P then R) - x_i(R then P) =", D)
check(sp.simplify(sp.series(D.subs({s_: sp.Symbol('e')*s_, t: sp.Symbol('e')*t}), sp.Symbol('e'), 0, 3).removeO()
                  - sp.Symbol('yi')*k*p*g0*s_*t*sp.Symbol('e')**2) == 0,
      "small-time: Delta = (k p g y_i) s t + O(3) = bracket magnitude * s t")

# ---------------- numerics
def rhs(z: Vec4, model: str, guard: bool, pon: bool, kk: float = 1.0, pp: float = 1.0) -> Vec4:
    xx, gg = z[:3], z[3]
    G = (1 - gg) if guard else 1.0
    v = kk*G*(1 - xx)
    if model == 'B1': v = v*(2 - xx.sum())
    if model == 'B2' and xx.sum() >= 2 - 1e-12 and v.sum() > 0: v = v - v.mean()
    return np.concatenate([v, [-pp*gg if pon else 0.0]])
def integrate(z0: Vec4, model: str, guard: bool, pon: bool, T: int | float, h: float = 1e-3) -> Vec4:
    z = np.array(z0, float)
    for _ in range(int(T/h)):
        k1 = rhs(z, model, guard, pon); k2 = rhs(z + h/2*k1, model, guard, pon)
        k3 = rhs(z + h/2*k2, model, guard, pon); k4 = rhs(z + h*k3, model, guard, pon)
        z = z + h/6*(k1 + 2*k2 + 2*k3 + k4)
        if model == 'B2' and z[:3].sum() > 2:  # Euclidean projection back onto the half-space
            z[:3] -= (z[:3].sum() - 2)/3
    return z
rng = np.random.default_rng(0)
starts: list[Vec4] = []
while len(starts) < 6:
    xx = rng.uniform(0, 1, 3)
    if xx.sum() < 1.8: starts.append(np.concatenate([xx, [1.0]]))
starts.append(np.array([0.1, 0.1, 0.1, 1.0]))
for z0 in starts:
    zt = integrate(z0, 'two', True, True, 30)
    check(np.allclose(zt, [1, 1, 1, 0], atol=1e-6), f"two-state+guard+P from {np.round(z0,2)} -> (1,1,1,0)")
    zs = integrate(z0, 'two', True, False, 5)
    check(np.allclose(zs, z0), "two-state+guard, P off, g=1: frozen (every state fixed)")
    y0v = 1 - z0[:3]
    zb = integrate(z0, 'B1', True, True, 60)
    check(np.allclose(zb[:3], 1 - y0v/y0v.sum(), atol=1e-5), f"B1 limit = 1 - y0/sum(y0): {np.round(zb[:3],4)}")
    zp = integrate(z0, 'B2', True, True, 60)
    check(np.allclose(zp[:3], 2/3, atol=1e-4), f"B2 limit = barycenter: {np.round(zp[:3],4)}")
# Prop 5.8(b): in Model II the shares eta = y/sum(y) are constant until the face sum x = 2 is reached
for zq0 in (np.array([0.5, 0.6, 0.7, 1.0]), np.array([0.1, 0.4, 0.2, 0.5])):
    zq = integrate(zq0, 'B2', True, True, 0.5)
    ya, yb = 1 - zq0[:3], 1 - zq[:3]
    check(zq[:3].sum() < 2 - 1e-3 and np.allclose(ya/ya.sum(), yb/yb.sum(), atol=1e-9), "B2: shares constant before the face is hit")
# ordering numerics vs exact formula
z0 = np.array([0.2, 0.3, 0.1, 0.9]); T1 = T2 = 1.0
def flowP(z: Vec4, T: float) -> Vec4: return np.concatenate([z[:3], [z[3]*np.exp(-T)]])
def flowR(z: Vec4, T: float) -> Vec4: return integrate(z, 'two', True, False, T)
PR = flowR(flowP(z0, T1), T2); RP = flowP(flowR(z0, T2), T1)
exact = (1 - z0[:3])*(np.exp(-T2*(1 - z0[3])) - np.exp(-T2*(1 - z0[3]*np.exp(-T1))))
print("P-then-R x:", PR[:3], " R-then-P x:", RP[:3], " diff:", PR[:3] - RP[:3], " exact:", exact)
check(np.allclose(PR[:3] - RP[:3], exact, atol=1e-8), "finite-time commutator matches exact formula")
check(np.all(PR[:3] > RP[:3]), "P-first strictly dominates coordinatewise when g>0")
print(f"PASS={PASS} FAIL={FAIL}")
