"""Independent exact (sympy) checks for LinAlg.lean / LinAlg2.lean items not covered by
su3_closure.py or inertia_check.py: Prop 3.5 witnesses, Prop 3.8(c),(d) witnesses, Prop 3.12(d)
face transitivity, Lemma 4.4. Prints PASS/FAIL counts."""
import itertools
import random

import sympy as sp
from sympy.combinatorics import Permutation
from sympy.logic.boolalg import Boolean

P: int = 0
F: int = 0


def mdet(M: sp.MatrixBase) -> sp.Expr:
    """det M, checked to be a scalar expression"""
    d = M.det()
    assert isinstance(d, sp.Expr)
    return d


def entry(M: sp.MatrixBase, i: int, j: int) -> sp.Expr:
    """the scalar entry M[i, j]"""
    x = M[i, j]
    assert isinstance(x, sp.Expr)
    return x


def entries(M: sp.MatrixBase) -> list[sp.Expr]:
    """the entries of M in row-major order (the order of iteration over M)"""
    out: list[sp.Expr] = []
    for x in M.flat():
        assert isinstance(x, sp.Expr)
        out.append(x)
    return out


def chk(name: str, cond: bool | Boolean) -> None:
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
def mu(v: sp.Matrix) -> list[sp.Expr]:
    return [sp.simplify(sp.Abs(x) ** 2) for x in v]
chk("3.5 R in SO(3): R R^T = I", sp.simplify(R * R.T - I3) == sp.zeros(3))
chk("3.5 R in SO(3): det R = 1", sp.simplify(mdet(R)) == 1)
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
    sg = Permutation(list(perm)).signature()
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
eqs = (D * X - X * D).flat() + (Pc * X - X * Pc).flat()
sol = sp.solve(eqs, X.flat(), dict=True)[0]
Xs = X.subs(sol)
chk("3.8(d) commutant of {D, P} is scalar", sp.simplify(Xs - Xs[0, 0] * I3) == sp.zeros(3))

# ---- Prop 3.12(d): face transitivity, exact rationals ----
random.seed(1)
for trial in range(30):
    zero = random.choice([[], [0], [1], [2], [0, 1], [1, 2], [0, 2]])
    def rnd() -> list[sp.Expr]:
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
        all(x >= 0 for x in entries(B.inv())) and all(sum(B.col(j)) == 1 for j in range(3)))
bad = 0
for trial in range(200):
    B = sp.Matrix(3, 3, lambda i, j: sp.Rational(random.randint(0, 4)))
    for j in range(3):
        c = sum(B.col(j))
        if c == 0:
            B[j, j] = 1
            c = 1
        B[:, j] = B.col(j) / c
    if B.det() == 0:
        continue
    isperm = all(x in (0, 1) for x in B)
    nonneg_inv = all(x >= 0 for x in entries(B.inv()))
    if nonneg_inv and not isperm:
        bad += 1
chk("4.4 random rational stochastic B: nonneg inverse only for permutations (200 samples)", bad == 0)
t = sp.symbols("t", positive=True)
gens = [sp.Matrix([[-1, 1, 0], [1, -1, 0], [0, 0, 0]]),
        sp.Matrix([[-1, 0, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Matrix([[-2, 1, 0], [1, -1, 1], [1, 0, -1]])]
for k, Q in enumerate(gens):
    assert all(sum(Q.col(j)) == 0 for j in range(3))
    E = sp.simplify((-t * Q).exp())
    # some entry is negative at t = 1/2, 1, 3 (exact evaluation)
    neg = all(any(sp.N(x.subs(t, tv), 50) < 0 for x in E) for tv in (sp.Rational(1, 2), 1, 3))
    cols = all(sp.simplify(sp.sympify(sum(E.col(j)) - 1)) == 0 for j in range(3))
    chk(f"4.4 exp(-tQ) for generator {k}: column sums 1 and a negative entry", neg and cols)

# ---- audit additions ----
# Prop 3.5: 1 - mu maps the simplex onto the face sum v = 2 (exact rational samples)
for trial in range(10):
    wq: list[sp.Expr | int] = [sp.Rational(random.randint(0, 9)) for _ in range(3)]
    if sum(wq) == 0:
        wq[0] = 1
    d = [x / sum(wq) for x in wq]
    v = [1 - x for x in d]
    chk(f"3.5 1-mu lands in face, trial {trial}", sum(v) == 2 and all(0 <= x <= 1 for x in v))
# Prop 3.5: projective invariance of |psi_i|^2/||psi||^2 (symbolic lambda)
lam = sp.symbols("lam", nonzero=True)
psi = sp.Matrix([1 + 2 * sp.I, sp.Rational(1, 3), -sp.I])
def nrm(u: sp.Matrix) -> list[sp.Expr]: return [sp.simplify(sp.Abs(x) ** 2 / sum(sp.Abs(y) ** 2 for y in u)) for x in u]
chk("3.5 muP invariant under psi -> lam*psi", nrm(lam * psi) == nrm(psi))
# Prop 3.8(c), paper convention (P_pi)_{pi(j), j} = 1
for perm in itertools.permutations(range(3)):
    Pm = sp.zeros(3)
    for j in range(3):
        Pm[perm[j], j] = 1
    inv = [perm.index(i) for i in range(3)]
    sg = Permutation(list(perm)).signature()
    g = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"g{i}{j}"))
    W = sg * Pm
    ok = W * W.H == I3 and W.det() == 1 and all(
        sp.expand((Pm * g * Pm.H)[i, i] - g[inv[i], inv[i]]) == 0 for i in range(3))
    chk(f"3.8(c) paper convention, pi={perm}", ok)
# Prop 3.13(a) dilemma clause
def herm2(z0: sp.Expr | int, z1: sp.Expr | int, z2: sp.Expr | int, z3: sp.Expr | int) -> sp.Matrix:
    return sp.Matrix([[z0 + z3, z1 - sp.I * z2], [z1 + sp.I * z2, z0 - z3]])
for vtx in itertools.product([0, 1], repeat=2):
    dlt = [1 - x for x in vtx]
    N = sum(dlt)
    z = [sp.Rational(dlt[0] + dlt[1], 2), 0, 0, sp.Rational(dlt[0] - dlt[1], 2)]
    sq = sp.sqrt(z[1] ** 2 + z[2] ** 2 + z[3] ** 2)
    good = herm2(*z) == sp.diag(*dlt) and (
        (N == 2 and sq < z[0]) or (N == 1 and sq == z[0] and z[0] > 0) or (N == 0 and all(x == 0 for x in z)))
    chk(f"3.13(a) dilemma vertex {vtx}, N={N}", good)
# Prop 3.13(b): M herm2(zeta) M^H = herm2(Lambda' zeta), Lambda' = eta Lambda eta proper orthochronous
sig = [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
eta = sp.diag(1, -1, -1, -1)
for trial in range(5):
    a, b, c = [sp.Rational(random.randint(-5, 5), random.randint(1, 4)) + sp.I * sp.Rational(random.randint(-5, 5), random.randint(1, 4)) for _ in range(3)]
    if a == 0:
        a = 1
    M = sp.Matrix([[a, b], [c, (1 + b * c) / a]])
    assert sp.simplify(mdet(M)) == 1
    # coordinates in the paper basis: zeta_mu = tr(sigma_mu G)/2
    Lp = sp.Matrix(4, 4, lambda m, n: sp.simplify(sp.re(sp.expand((sig[m] * M * sig[n] * M.H).trace() / 2))))
    zeta = sp.Matrix(sp.symbols("w0:4", real=True))
    lhs = M * herm2(*entries(zeta)) * M.H
    rhs = herm2(*(Lp * zeta))
    lorentz = sp.simplify(Lp.T * eta * Lp - eta) == sp.zeros(4)
    chk(f"3.13(b) M G(zeta) M^H = G(Lambda' zeta), Lambda' Lorentz, det 1, Lambda'_00 >= 1, trial {trial}",
        sp.simplify(sp.expand(lhs - rhs)) == sp.zeros(2) and lorentz and sp.simplify(mdet(Lp)) == 1 and entry(Lp, 0, 0) >= 1)
# Lemma 4.4 last clause: exp(sQ) exp(tQ) = exp((s+t)Q)
s_, t_ = sp.symbols("s t", positive=True)
Q = sp.Matrix([[-1, 1, 0], [1, -1, 0], [0, 0, 0]])
chk("4.4 semigroup law exp(sQ)exp(tQ)=exp((s+t)Q)",
    sp.simplify((s_ * Q).exp() * (t_ * Q).exp() - ((s_ + t_) * Q).exp()) == sp.zeros(3))
# Q must be a nonzero Markov generator in the paper's convention (Lemma 4.4: off-diagonal >= 0, COLUMNS sum to 0)
chk("4.4 Q is a generator: Q != 0, off-diagonal entries >= 0",
    Q != sp.zeros(3) and all(entry(Q, i, j) >= 0 for i in range(3) for j in range(3) if i != j))
chk("4.4 Q is a generator: column sums 1^T Q = 0", sp.ones(1, 3) * Q == sp.zeros(1, 3))
# pin exp(tQ): E(t) below is derived by hand (Q has eigenvalues 0, 0, -2); it is the unique solution of
# E' = QE, E(0) = I, which is checked directly, and it is compared with sympy's matrix exponential
em = sp.exp(-2 * t_)
E = sp.Matrix([[(1 + em) / 2, (1 - em) / 2, 0], [(1 - em) / 2, (1 + em) / 2, 0], [0, 0, 1]])
chk("4.4 E(t) solves E' = QE, E(0) = I", sp.simplify(E.diff(t_) - Q * E) == sp.zeros(3) and E.subs(t_, 0) == sp.eye(3))
chk("4.4 exp(tQ) = E(t) (sympy matrix exponential agrees)", sp.simplify((t_ * Q).exp() - E) == sp.zeros(3))
# sign facts in terms of w = e^{2t} - 1, which is > 0 exactly when t > 0
w_ = sp.Symbol("w", positive=True)
Ew = E.subs(sp.exp(-2 * t_), 1 / (1 + w_))
chk("4.4 exp(tQ) stochastic: column sums 1, entries >= 0 for t > 0",
    sp.simplify(sp.ones(1, 3) * E - sp.ones(1, 3)) == sp.zeros(1, 3) and all(sp.simplify(x).is_nonnegative is True for x in entries(Ew)))
Einv = E.subs(t_, -t_)
neg01 = sp.simplify(entry(Einv, 0, 1).subs(sp.exp(2 * t_), 1 + w_))
chk("4.4 exp(-tQ) = E(-t) inverts E(t) and has the negative entry (1 - e^{2t})/2 = -w/2 < 0 for t > 0",
    sp.simplify(Einv * E - sp.eye(3)) == sp.zeros(3) and sp.simplify(entry(Einv, 0, 1) - (1 - sp.exp(2 * t_)) / 2) == 0
    and neg01 == -w_ / 2 and neg01.is_negative is True)

print(f"PASS={P} FAIL={F}")
raise SystemExit(1 if F else 0)
