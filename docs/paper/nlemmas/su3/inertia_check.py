"""Checks for Section 3.2 (inertia, light cone) and Proposition 7.5 (signature (3,3)). Prints PASS/FAIL counts."""
import itertools
from collections.abc import Sequence
import numpy as np
import sympy as sp
from jaxtyping import Complex, Float

rng = np.random.default_rng(0)
P: int = 0
F: int = 0


def ok(cond: bool | np.bool_, label: str) -> None:
    global P, F
    if cond:
        P += 1
    else:
        F += 1
        print("FAIL", label)


def inertia(G: Complex[np.ndarray, "n n"], tol: float = 1e-9) -> tuple[int, int, int]:
    w = np.linalg.eigvalsh(G)
    return (int((w > tol).sum()), int((w < -tol).sum()), int((abs(w) <= tol).sum()))


def crand(*s: int) -> Complex[np.ndarray, "*dims"]:
    return rng.normal(size=s) + 1j * rng.normal(size=s)


# Prop 3.12(a),(b): diag deficit encoding has inertia (N,0,3-N), invariant under GL(3,C) congruence
for v in itertools.product([0, 1], repeat=3):
    d = 1 - np.array(v)
    G = np.diag(d).astype(complex)
    N = int(d.sum())
    ok(inertia(G) == (N, 0, 3 - N), f"inertia {v}")
    for _ in range(40):
        A = crand(3, 3)
        ok(inertia(A @ G @ A.conj().T) == (N, 0, 3 - N), f"congruence {v}")

# Prop 3.12(c): GL(3,C) is transitive on PSD matrices of each rank r (exact congruence to diag(I_r, 0))
for r in range(4):
    for _ in range(40):
        Psi = crand(3, r)
        G = Psi @ Psi.conj().T
        w, U = np.linalg.eigh(G)
        pos = w > 1e-9
        scale = np.where(pos, 1 / np.sqrt(np.where(pos, w, 1)), 1.0)
        A = np.diag(scale) @ U.conj().T
        T = A @ G @ A.conj().T
        ok(pos.sum() == r and abs(np.linalg.det(A)) > 1e-9 and np.allclose(T, np.diag(pos.astype(float))), f"transitive r={r}")

# Prop 3.12(d): positive diagonal congruence preserves the support of the Born weights and is
# transitive on each open face of the simplex
for supp in [s for s in itertools.product([0, 1], repeat=3) if sum(s) > 0]:
    m = np.array(supp, bool)
    for _ in range(30):
        p = np.zeros(3); p[m] = rng.dirichlet(np.ones(m.sum()))
        q = np.zeros(3); q[m] = rng.dirichlet(np.ones(m.sum()))
        a = rng.uniform(0.1, 5, 3)
        Gp = np.diag(a) @ np.diag(p) @ np.diag(a)
        ok(np.array_equal(np.diag(Gp) > 0, m), f"support {supp}")
        b = np.ones(3); b[m] = np.sqrt(q[m] / p[m])
        Gq = np.diag(b) @ np.diag(p) @ np.diag(b)
        ok(np.allclose(np.diag(Gq) / np.trace(Gq), q), f"face transitive {supp}")

# Prop 3.13(a): det on Herm(2) is the Minkowski form; PSD cone = future light cone; rank 1 = null
t, x, y, z = sp.symbols("t x y z", real=True)
H = sp.Matrix([[t + z, x - sp.I * y], [x + sp.I * y, t - z]])
ok(sp.expand(H.det() - (t**2 - x**2 - y**2 - z**2)) == 0, "Minkowski det")
for _ in range(400):
    t0, xv = rng.normal(), rng.normal(size=3)
    G = np.array([[t0 + xv[2], xv[0] - 1j * xv[1]], [xv[0] + 1j * xv[1], t0 - xv[2]]])
    ok((inertia(G)[1] == 0) == (t0 >= np.linalg.norm(xv)), "PSD iff future cone")
for _ in range(100):
    p = crand(2)
    G = np.outer(p, p.conj())
    t0 = np.trace(G).real / 2
    xv = np.array([G[0, 1].real, -G[0, 1].imag, (G[0, 0] - G[1, 1]).real / 2])
    ok(np.isclose(t0, np.linalg.norm(xv)) and t0 > 0, "rank one is null")

# Prop 3.13(b): SL(2,C) congruence preserves det and the cone
for _ in range(100):
    A = crand(2, 2); A /= np.sqrt(np.linalg.det(A))
    Psi = crand(2, 1 + _ % 2); G = Psi @ Psi.conj().T   # rank 1 (null boundary) and rank 2 (interior)
    G2 = A @ G @ A.conj().T
    ok(np.isclose(np.linalg.det(G2), np.linalg.det(G)) and inertia(G2)[1] == 0, "SL2C")

# Prop 3.13(c): the boost diag(e^{eta/2}, e^{-eta/2}) adds 2*eta to the log-odds of the Born weights
for _ in range(100):
    eta = rng.normal()
    B = np.diag([np.exp(eta / 2), np.exp(-eta / 2)])
    Psi = crand(2, 3); G = Psi @ Psi.conj().T
    G2 = B @ G @ B.T
    def lo(M: Complex[np.ndarray, "2 2"]) -> float:
        return np.log(M[0, 0].real / M[1, 1].real)
    ok(np.isclose(lo(G2) - lo(G), 2 * eta), "log-odds")
    # and it is a Lorentz boost of rapidity eta along the z axis
    t1, z1 = (G[0, 0] + G[1, 1]).real / 2, (G[0, 0] - G[1, 1]).real / 2
    t2, z2 = (G2[0, 0] + G2[1, 1]).real / 2, (G2[0, 0] - G2[1, 1]).real / 2
    ok(np.isclose(t2, np.cosh(eta) * t1 + np.sinh(eta) * z1) and np.isclose(z2, np.sinh(eta) * t1 + np.cosh(eta) * z1), "boost")

# Remark 3.14: det on Herm(3) is a homogeneous cubic, preserved by SL(3,C) congruence
a = sp.symbols("a0:9", real=True)
H3 = sp.Matrix([[a[0], a[3] + sp.I * a[4], a[5] + sp.I * a[6]],
                [a[3] - sp.I * a[4], a[1], a[7] + sp.I * a[8]],
                [a[5] - sp.I * a[6], a[7] - sp.I * a[8], a[2]]])
d3 = sp.expand(H3.det())
ok(H3 == H3.H and H3.reshape(9, 1).jacobian(a).rank() == 9, "H3 parametrises Herm(3) (Hermitian, 9 real parameters)")
ok(sp.Poly(d3, *a).is_homogeneous and sp.Poly(d3, *a).total_degree() == 3, "cubic")
for _ in range(100):
    A = crand(3, 3); A /= np.linalg.det(A) ** (1 / 3)
    Psi = crand(3, 3); G = Psi @ Psi.conj().T
    ok(np.isclose(np.linalg.det(A @ G @ A.conj().T), np.linalg.det(G)), "SL3C det")

# Proposition 7.5: B(a,b) = tr(ab+ba)/16 on span{c_i, c_i^dagger} has signature (3,3); e_i, f_i orthonormal +1/-1
Z = np.diag([1.0, -1.0]); I2 = np.eye(2); s = np.array([[0.0, 1.0], [0.0, 0.0]])  # annihilation on one mode
def kron(*m: Float[np.ndarray, "2 2"]) -> Float[np.ndarray, "n n"]:
    out = np.eye(1)
    for k in m:
        out = np.kron(out, k)
    return out
c = [kron(s, I2, I2), kron(Z, s, I2), kron(Z, Z, s)]  # Jordan-Wigner
ops = c + [m.T for m in c]
Bm = np.array([[np.trace(p @ q + q @ p) / 16 for q in ops] for p in ops])
w = np.linalg.eigvalsh(Bm)
Ue = np.hstack([np.eye(3), np.eye(3)]); Uf = np.hstack([-np.eye(3), np.eye(3)])   # e_i = c_i + c_i^T, f_i = c_i^T - c_i in the basis ops
ok(np.allclose(Ue @ Bm @ Ue.T, np.eye(3)) and np.allclose(Uf @ Bm @ Uf.T, -np.eye(3)) and np.allclose(Ue @ Bm @ Uf.T, 0),
   "e_i, f_i orthonormal for B with signs +1, -1")
ok((int((w > 1e-12).sum()), int((w < -1e-12).sum())) == (3, 3), "signature (3,3)")
for i in range(3):
    e = c[i].T + c[i]; f = c[i].T - c[i]
    ok(np.allclose(e @ e, np.eye(8)) and np.allclose(f @ f, -np.eye(8)), "e^2=1, f^2=-1")
    for j in range(3):
        ok(np.allclose(c[i] @ c[j].T + c[j].T @ c[i], (i == j) * np.eye(8)), "CAR")

# Proposition 7.5, Klein correspondence: SL(4,R) on Lambda^2 R^4 preserves the wedge pairing, signature (3,3), kernel +-1
import itertools, sympy as _sp
pairs = list(itertools.combinations(range(4), 2))
def perm_sign(t: Sequence[int]) -> int:
    t = list(t); sgn = 1
    for a in range(len(t)):
        for b in range(a + 1, len(t)):
            if t[a] > t[b]: sgn = -sgn
    return sgn
Wq = _sp.Matrix(6, 6, lambda a, b: 0 if len(set(pairs[a] + pairs[b])) < 4 else perm_sign(pairs[a] + pairs[b]))
ev = Wq.eigenvals()
assert isinstance(ev, dict)
ok((sum(m for e, m in ev.items() if e > 0), sum(m for e, m in ev.items() if e < 0)) == (3, 3), "wedge pairing signature (3,3)")
def lam2(g: _sp.Matrix) -> _sp.Matrix:
    def ent(i: int, j: int) -> _sp.Expr:  # the scalar entry g[i, j]
        x = g[i, j]
        assert isinstance(x, _sp.Expr)
        return x
    return _sp.Matrix(6, 6, lambda a, b: ent(pairs[a][0], pairs[b][0]) * ent(pairs[a][1], pairs[b][1])
                      - ent(pairs[a][0], pairs[b][1]) * ent(pairs[a][1], pairs[b][0]))
rng2 = np.random.default_rng(7)
for _ in range(20):
    g = _sp.Matrix(4, 4, lambda i, j: _sp.Integer(int(rng2.integers(-3, 4))))
    if g.det() == 0: continue
    g = g * _sp.diag(1, 1, 1, _sp.Rational(1, 1) / g.det())  # det g = 1
    L = lam2(g)
    ok(_sp.simplify(L.T * Wq * L - Wq) == _sp.zeros(6, 6), "SL(4) preserves wedge pairing")
ok(lam2(-_sp.eye(4)) == _sp.eye(6), "-1 acts trivially on Lambda^2")

print(f"PASS={P} FAIL={F}")
