"""Independent check of the Bloch-ball remark after Proposition 3.13 (exact sympy arithmetic).

G(z) = [[z0+z3, z1-i z2], [z1+i z2, z0-z3]].  Checks: tr G = 2 z0; at z0 = 1/2, G is PSD iff
|z|^2 <= 1/4 and rank one iff |z|^2 = 1/4; poles, centre, apex; the boost fixes the poles and
acts on w = a/b as w -> e^alpha w.  Prints PASS/FAIL counts."""
import random
import sympy as sp

PASS: int = 0
FAIL: int = 0
def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond: PASS += 1
    else: FAIL += 1; print("FAIL:", msg)

I = sp.I
def G(z0: sp.Expr | int, z1: sp.Expr | int, z2: sp.Expr | int, z3: sp.Expr | int) -> sp.Matrix:
    return sp.Matrix([[z0 + z3, z1 - I * z2], [z1 + I * z2, z0 - z3]])
def psd(M: sp.Matrix) -> bool:
    return all(sp.re(ev) >= 0 for ev in M.eigenvals())

# symbolic: trace and eigenvalues z0 ± |z|
z0, z1, z2, z3 = sp.symbols("z0 z1 z2 z3", real=True)
M = G(z0, z1, z2, z3)
check(sp.simplify(M.trace() - 2 * z0) == 0, "trace = 2 z0")
r = sp.sqrt(z1**2 + z2**2 + z3**2)
check(sp.simplify(sum(M.eigenvals(multiple=True)) - 2 * z0) == 0, "eigenvalue sum")
check(sp.simplify(sp.prod(M.eigenvals(multiple=True)) - (z0**2 - r**2)) == 0, "eigenvalue product = z0^2 - |z|^2")

# exact rational sampling of the trace-one slice
rnd = random.Random(20261212)
qs = [sp.Rational(k, 8) for k in range(-6, 7)]
n_in = n_on = 0
for _ in range(400):
    a, b, c = (rnd.choice(qs) for _ in range(3))
    N = G(sp.Rational(1, 2), a, b, c)
    s = a**2 + b**2 + c**2
    check(psd(N) == (s <= sp.Rational(1, 4)), f"ball at {(a, b, c)}")
    if s <= sp.Rational(1, 4):
        n_in += 1
        check((N.rank() == 1) == (s == sp.Rational(1, 4)), f"sphere at {(a, b, c)}")
        n_on += (s == sp.Rational(1, 4))
# include exact sphere points
for (a, b, c) in [(0, 0, sp.Rational(1, 2)), (sp.Rational(3, 10), sp.Rational(2, 5), 0), (sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 3))]:
    N = G(sp.Rational(1, 2), a, b, c)
    check(a**2 + b**2 + c**2 == sp.Rational(1, 4) and psd(N) and N.rank() == 1, f"exact sphere point {(a, b, c)}")

# poles, centre, apex
h = sp.Rational(1, 2)
check(G(h, 0, 0, h) == sp.Matrix([[1, 0], [0, 0]]), "north pole = diag(1,0)")
check(G(h, 0, 0, -h) == sp.Matrix([[0, 0], [0, 1]]), "south pole = diag(0,1)")
check(G(h, 0, 0, 0) == sp.eye(2) / 2, "centre = I/2")
check(G(1, 0, 0, 0) / G(1, 0, 0, 0).trace() == sp.eye(2) / 2, "G = I (N = 2) normalises to I/2")
apex_pts: list[tuple[sp.Expr | int, ...]] = [tuple(rnd.choice(qs) for _ in range(3)) for _ in range(50)]
apex_pts.append((0, 0, 0))  # the apex itself is always evaluated (random draws rarely hit it)
for (a, b, c) in apex_pts:
    N = G(0, a, b, c)
    check(psd(N) == (a == b == c == 0), f"apex: trace-0 PSD only at 0, {(a, b, c)}")
# the apex itself: (0,0,0,0) is PSD, is the zero matrix and has trace 0 (so G/tr G is undefined: no state)
apex = G(0, 0, 0, 0)
check(psd(apex) and apex == sp.zeros(2) and apex.trace() == 0, "apex (0,0,0,0): PSD, G = 0, tr G = 0")
# and symbolically: at z0 = 0 the eigenvalues are ±|z|, so PSD forces |z| = 0
lam = sp.Symbol("lam")
check(sp.expand(G(0, z1, z2, z3).charpoly("lam").as_expr() - (lam**2 - r**2)) == 0, "z0 = 0: char. poly lam^2 - |z|^2, eigenvalues ±|z|")

# boost: fixes poles, dilation on w = a/b, and agrees with congruence on pure states
al = sp.symbols("alpha", real=True)
B = sp.diag(sp.exp(al / 2), sp.exp(-al / 2))
check(B * sp.Matrix([1, 0]) == sp.exp(al / 2) * sp.Matrix([1, 0]), "boost fixes north pole")
check(B * sp.Matrix([0, 1]) == sp.exp(-al / 2) * sp.Matrix([0, 1]), "boost fixes south pole")
a_, b_ = sp.symbols("a b")
v = B * sp.Matrix([a_, b_])
check(sp.simplify(v[0] / v[1] - sp.exp(al) * a_ / b_) == 0, "dilation w -> e^alpha w")
psi = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5) * I])
lhs = B * (psi * psi.H) * B.H
rhs = (B * psi) * (B * psi).H
check(sp.simplify(lhs - rhs) == sp.zeros(2), "congruence of a pure closure = closure of boosted amplitudes")

print(f"points inside ball {n_in}, on sphere {n_on}")
print(f"PASS {PASS} / FAIL {FAIL}")
raise SystemExit(1 if FAIL else 0)
