"""Independent exact check of CalChecks/Reversion.lean (sympy). Prints PASS/FAIL counts."""
import sympy as sp, itertools, random
I = sp.I; Id = sp.eye(2)
sx = sp.Matrix([[0, 1], [1, 0]]); sy = sp.Matrix([[0, -I], [I, 0]]); sz = sp.Matrix([[1, 0], [0, -1]])
dag = lambda M: M.conjugate().T
z = lambda M: sp.expand(M.applyfunc(lambda t: sp.expand_complex(t))) == sp.zeros(2)
P = F = 0
def chk(n, c):
    global P, F
    c = bool(c); P += c; F += (not c); print(("PASS " if c else "FAIL ") + n)
random.seed(1)
R = lambda: sp.Rational(random.randint(-9, 9), random.randint(1, 5))
for name, gens, sq, rev in [("Cl30", [sx, sy, sz], [1, 1, 1], dag),
                            ("Cl12", [sx, I*sy, I*sz], [1, -1, -1], lambda M: sx*dag(M)*sx)]:
    Q = lambda v: sum(sq[i]*v[i]**2 for i in range(3))
    vec = lambda v: sum((v[i]*gens[i] for i in range(3)), sp.zeros(2))
    chk(f"{name}: generator relations", all(z(gens[i]*gens[j]+gens[j]*gens[i]-2*(sq[i] if i == j else 0)*Id) for i in range(3) for j in range(3)))
    # reversion fixes vectors and is an anti-automorphism
    A = sp.Matrix(2, 2, lambda i, j: R()+I*R()); B = sp.Matrix(2, 2, lambda i, j: R()+I*R())
    chk(f"{name}: rev anti-multiplicative", z(rev(A*B)-rev(B)*rev(A)))
    chk(f"{name}: rev fixes vectors", all(z(rev(g)-g) for g in gens))
    # blade lemma with NON-orthogonal random vectors, k = 1..4
    for k in range(1, 5):
        vs = [[R() for _ in range(3)] for _ in range(k)]
        Bl = Id
        for v in vs: Bl = Bl*vec(v)
        chk(f"{name}: blade_mul_reverse k={k}", z(Bl*rev(Bl)-sp.prod([Q(v) for v in vs])*Id))
# Cl30: rev = dagger, Re tr(X X^dag) >= 0
X = sp.Matrix(2, 2, lambda i, j: R()+I*R())
chk("Cl30: Re tr(X X^dag) = sum|X_ij|^2", sp.simplify((X*dag(X)).trace() - sum(abs(t)**2 for t in X)) == 0)
# Cl12: e2 rev e2 = -1, a Hermitian H with H^2 = -1 is impossible (trace argument)
e2 = I*sy
chk("Cl12: e2 rev e2 = -1", z(e2*sx*dag(e2)*sx + Id))
a, b, c, d = sp.symbols('a b c d', real=True)
H = sp.Matrix([[a, c+I*d], [c-I*d, b]])
chk("Hermitian H: tr(H H^dag) = a^2+b^2+2c^2+2d^2 >= 0", sp.expand((H*dag(H)).trace() - (a**2+b**2+2*c**2+2*d**2)) == 0)
# boost
t = sp.symbols('t', real=True)
b31 = (I*sz)*sx
chk("Cl12: (e3 e1)^2 = 1", z(b31*b31 - Id))
Bt = sp.cosh(t)*Id + sp.sinh(t)*b31
Ex = (Bt*sx*dag(Bt)*sx - Id).applyfunc(lambda u: sp.simplify(u.rewrite(sp.exp)))
chk("Cl12: B_t rev B_t = 1", Ex == sp.zeros(2))
chk("Cl12: (B_t)_00 = cosh t", sp.simplify(Bt[0, 0] - sp.cosh(t)) == 0)
J = sp.Matrix(2, 2, lambda i, j: R()+I*R())
Cv = (J*Bt)*sx*dag(J*Bt)*sx - J*sx*dag(J)*sx
chk("Cl12: closure_invariant under J -> J B_t", Cv.applyfunc(lambda u: sp.simplify(u.rewrite(sp.exp))) == sp.zeros(2))
print(f"\n{P} PASS / {F} FAIL")
