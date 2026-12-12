"""Independent exact (sympy) checks for LinAlg.lean / LinAlg2.lean items not covered by
su3_closure.py or inertia_check.py: Prop 3.5 witnesses, Prop 3.8(c),(d) witnesses, Prop 3.12(d)
face transitivity, Lemma 4.4. Prints PASS/FAIL counts."""
import itertools
import random

import sympy as sp

P = F = 0


def chk(name, cond):
    global P, F
    print(("PASS " if cond else "FAIL ") + name)
    if cond:
        P += 1
    else:
        F += 1


r2 = sp.sqrt(2)
s = 1 / r2
I3 = sp.eye(3)

# ---- Prop 3.5 ----
R = sp.Matrix([[s, s, 0], [s, -s, 0], [0, 0, -1]])
a = sp.Matrix([s, s, 0])
b = sp.Matrix([s, -s, 0])
mu = lambda v: [sp.simplify(sp.Abs(x) ** 2) for x in v]
chk("3.5 R in SO(3): R R^T = I", sp.simplify(R * R.T - I3) == sp.zeros(3))
chk("3.5 R in SO(3): det R = 1", sp.simplify(R.det()) == 1)
chk("3.5 a, b unit", sp.simplify(a.dot(a)) == 1 and sp.simplify(b.dot(b)) == 1)
chk("3.5 mu(a) = mu(b)", mu(a) == mu(b))
chk("3.5 R a = e1", sp.simplify(R * a) == sp.Matrix([1, 0, 0]))
chk("3.5 R b = e2", sp.simplify(R * b) == sp.Matrix([0, 1, 0]))
chk("3.5 R in SU(3) (as complex): R R^H = I", sp.simplify(R * R.H - I3) == sp.zeros(3))
p = sp.symbols("p0:3", real=True)
# (iv): sum p_i(1-p_i) = sum p - sum p^2, so = 0 on the constraint set
chk("3.5(iv) identity sum p(1-p) = sum p - sum p^2",
    sp.expand(sum(x * (1 - x) for x in p) - (sum(p) - sum(x ** 2 for x in p))) == 0)
sols = sp.solve([p[0] * (1 - p[0]), p[1] * (1 - p[1]), p[2] * (1 - p[2]), sum(p) - 1], p, dict=True)
chk("3.5(iv) solutions are exactly e1, e2, e3",
    sorted(tuple(d[x] for x in p) for d in sols) == [(0, 0, 1), (0, 1, 0), (1, 0, 0)])

# ---- Prop 3.8(c) ----
G0 = sp.diag(1, 0, 0)
chk("3.8(c) (R G0 R^H)_11 = 1/2 != 1", sp.simplify((R * G0 * R.H)[0, 0]) == sp.Rational(1, 2))
for perm in itertools.permutations(range(3)):
    Pm = sp.zeros(3)
    for i in range(3):
        Pm[i, perm[i]] = 1          # (1).submatrix σ id : row i = e_{σ i}
    sg = sp.combinatorics.Permutation(list(perm)).signature()
    W = sg * Pm
    g = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"g{i}{j}"))
    ok = (W * W.H == I3) and W.det() == 1 and all(
        sp.expand((W * g * W.H)[i, i] - g[perm[i], perm[i]]) == 0 for i in range(3))
    chk(f"3.8(c) sign*P_sigma in SU(3), permutes diagonal, sigma={perm}", ok)

# ---- Prop 3.8(d) ----
D = sp.diag(1, sp.I, -sp.I)
Pc = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
chk("3.8(d) diag(1,i,-i) in SU(3)", sp.simplify(D * D.H) == I3 and sp.simplify(D.det()) == 1)
chk("3.8(d) cyclic permutation in SU(3)", Pc * Pc.H == I3 and Pc.det() == 1)
X = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"x{i}{j}"))
eqs = list(D * X - X * D) + list(Pc * X - X * Pc)
sol = sp.solve(eqs, list(X), dict=True)[0]
Xs = X.subs(sol)
chk("3.8(d) commutant of {D, P} is scalar", sp.simplify(Xs - Xs[0, 0] * I3) == sp.zeros(3))

# ---- Prop 3.12(d): face transitivity, exact rationals ----
random.seed(1)
for trial in range(30):
    zero = random.choice([[], [0], [1], [2], [0, 1], [1, 2], [0, 2]])
    def rnd():
        v = [0 if i in zero else sp.Rational(random.randint(1, 9)) for i in range(3)]
        t = sum(v)
        return [x / t for x in v]
    w, w2 = rnd(), rnd()
    h = [1 if w[i] == 0 else sp.sqrt(w2[i] / w[i]) for i in range(3)]
    den = sum(h[j] ** 2 * w[j] for j in range(3))
    img = [sp.simplify(h[i] ** 2 * w[i] / den) for i in range(3)]
    chk(f"3.12(d) face transitivity trial {trial}", img == w2 and all(x > 0 for x in h))

# ---- Lemma 4.4 ----
for perm in itertools.permutations(range(3)):
    B = sp.zeros(3)
    for j in range(3):
        B[perm[j], j] = 1
    chk(f"4.4 permutation {perm} is stochastic with nonneg inverse",
        all(x >= 0 for x in B.inv()) and all(sum(B[:, j]) == 1 for j in range(3)))
bad = 0
for trial in range(200):
    B = sp.Matrix(3, 3, lambda i, j: sp.Rational(random.randint(0, 4)))
    for j in range(3):
        c = sum(B[:, j])
        if c == 0:
            B[j, j] = 1
            c = 1
        B[:, j] = B[:, j] / c
    if B.det() == 0:
        continue
    isperm = all(x in (0, 1) for x in B)
    nonneg_inv = all(x >= 0 for x in B.inv())
    if nonneg_inv and not isperm:
        bad += 1
chk("4.4 random rational stochastic B: nonneg inverse only for permutations (200 samples)", bad == 0)
t = sp.symbols("t", positive=True)
gens = [sp.Matrix([[-1, 1, 0], [1, -1, 0], [0, 0, 0]]),
        sp.Matrix([[-1, 0, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Matrix([[-2, 1, 0], [1, -1, 1], [1, 0, -1]])]
for k, Q in enumerate(gens):
    assert all(sum(Q[:, j]) == 0 for j in range(3))
    E = sp.simplify((-t * Q).exp())
    # some entry is negative at t = 1/2, 1, 3 (exact evaluation)
    neg = all(any(sp.N(x.subs(t, tv), 50) < 0 for x in E) for tv in (sp.Rational(1, 2), 1, 3))
    cols = all(sp.simplify(sum(E[:, j]) - 1) == 0 for j in range(3))
    chk(f"4.4 exp(-tQ) for generator {k}: column sums 1 and a negative entry", neg and cols)

print(f"PASS={P} FAIL={F}")
