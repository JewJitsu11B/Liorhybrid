"""Certified inertia for Section 3.2 (Propositions 3.12, 3.13, Remark/Proposition 3.15) and Proposition 7.5.

su3/inertia_check.py counts eigenvalue signs with numpy.linalg.eigvalsh and a tolerance. Here every inertia is
certified twice, without floating point:
  (1) exactly: the characteristic polynomial is computed over Q (fmpq_mat.charpoly); a Hermitian matrix
      G = X + iY is replaced by its realification [[X, -Y], [Y, X]] (real symmetric, same eigenvalues, each
      doubled; ring homomorphism with A^dagger -> A^T). Its characteristic polynomial has only real roots, so
      Descartes' rule of signs is exact: #positive = sign changes of p(x), #negative = sign changes of p(-x),
      #zero = order of vanishing at 0.
  (2) by certified root isolation in Arb: fmpz_poly.complex_roots returns disjoint certified enclosures with
      multiplicities; the sign of each nonzero root is decided by a rigorous ball comparison.
  (3) for nonsingular matrices with squarefree characteristic polynomial, also by acb_mat.eig (certified
      enclosures of simple eigenvalues), whose real parts are sign-certified.
Equalities (determinant identities, odds ratios) are checked in exact rational / Gaussian-integer arithmetic.
Random matrices have small Gaussian-integer entries from a seeded generator.
Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import itertools
import random
import sys
from typing import cast

import sympy as sp
from flint import acb, acb_mat, fmpq, fmpq_mat, fmpq_poly, fmpz_poly

Inertia = tuple[int, int, int]
IntMat = list[list[int]]

PASSES: int = 0
FAILS: int = 0


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
    else:
        FAILS += 1
        print("FAIL", label)


def sign_changes(cs: list[fmpq]) -> int:
    nz = [c for c in cs if c != 0]
    return sum(1 for a, b in zip(nz, nz[1:]) if (a > 0) != (b > 0))


def inertia_descartes(p: fmpq_poly) -> Inertia:
    cs: list[fmpq] = list(p.coeffs())                     # low degree first
    zero = next(k for k, c in enumerate(cs) if c != 0)
    pos = sign_changes(cs)
    neg = sign_changes([c if k % 2 == 0 else -c for k, c in enumerate(cs)])
    return (pos, neg, zero)


def inertia_arb(p: fmpq_poly) -> Inertia | None:
    """Certified root isolation; None if some nonzero root's sign is not decided (never expected)."""
    q: fmpz_poly = p.numer()
    raw = cast(object, q.complex_roots())                  # stub says list[acb]; runtime is list[(acb, int)]
    assert isinstance(raw, list)
    pos = neg = zero = 0
    for item in cast(list[object], raw):
        assert isinstance(item, tuple) and len(item) == 2
        r, mult = item[0], item[1]
        assert isinstance(r, acb) and isinstance(mult, int)
        if r == 0:                                         # exact zero root (factor x)
            zero += mult
        elif r.real > 0:
            pos += mult
        elif r.real < 0:
            neg += mult
        else:
            return None
    return (pos, neg, zero)


def realify(re: IntMat, im: IntMat) -> fmpq_mat:
    n = len(re)
    m = fmpq_mat(2 * n, 2 * n)
    for i in range(n):
        for j in range(n):
            m[i, j] = re[i][j]
            m[i, j + n] = -im[i][j]
            m[i + n, j] = im[i][j]
            m[i + n, j + n] = re[i][j]
    return m


def herm_inertia(R: fmpq_mat) -> tuple[Inertia, Inertia | None]:
    """Inertia of the Hermitian matrix whose realification is R, by Descartes and by Arb root isolation."""
    p = R.charpoly()
    d = inertia_descartes(p)
    a = inertia_arb(p)
    assert all(x % 2 == 0 for x in d)
    half_d: Inertia = (d[0] // 2, d[1] // 2, d[2] // 2)
    half_a: Inertia | None = None if a is None else (a[0] // 2, a[1] // 2, a[2] // 2)
    return half_d, half_a


def complex_block(R: fmpq_mat, n: int) -> acb_mat:
    m = acb_mat(n, n)
    for i in range(n):
        for j in range(n):
            m[i, j] = acb(R[i, j], R[i + n, j])
    return m


def eig_inertia(R: fmpq_mat, n: int) -> Inertia | None:
    """acb_mat.eig on the n x n complex matrix; only for squarefree charpoly and det != 0 (all eigenvalues simple, nonzero)."""
    p = complex_block(R, n)
    ev = p.eig()
    pos = sum(1 for e in ev if e.real > 0)
    neg = sum(1 for e in ev if e.real < 0)
    return (pos, neg, 0) if pos + neg == n else None


def squarefree_nonsingular(R: fmpq_mat, n: int) -> bool:
    """Realification charpoly is p^2; test p squarefree via the n x n complex charpoly's square root degree."""
    pr = R.charpoly().numer()
    g = pr.gcd(pr.derivative())
    return g.degree() == n and R.det() != 0                 # p^2 has gcd(p^2, 2pp') = p exactly when p squarefree


def sdet(M: sp.MatrixBase) -> sp.Expr:
    d = M.det()
    assert isinstance(d, sp.Expr)
    return d


def rand_gauss(rng: random.Random, rows: int, cols: int, lo: int = -3, hi: int = 3) -> tuple[IntMat, IntMat]:
    return ([[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)],
            [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)])


def rect_realify(re: IntMat, im: IntMat) -> fmpq_mat:
    r, c = len(re), len(re[0])
    m = fmpq_mat(2 * r, 2 * c)
    for i in range(r):
        for j in range(c):
            m[i, j] = re[i][j]
            m[i, j + c] = -im[i][j]
            m[i + r, j] = im[i][j]
            m[i + r, j + c] = re[i][j]
    return m


def main() -> None:
    rng = random.Random(20261212)
    n_eig = 0
    # Proposition 3.12(a), (b): In(G_v) = (N(v), 0, 3 - N(v)), invariant under every invertible congruence
    for v in itertools.product([0, 1], repeat=3):
        d = [1 - x for x in v]
        N = sum(d)
        Gv = realify([[d[i] if i == j else 0 for j in range(3)] for i in range(3)], [[0] * 3 for _ in range(3)])
        ex, ar = herm_inertia(Gv)
        check(ex == (N, 0, 3 - N) and ar == ex, f"3.12(a) In(G_{v}) = ({N},0,{3 - N})")
        done = 0
        while done < 25:
            re, im = rand_gauss(rng, 3, 3)
            A = realify(re, im)
            if A.det() == 0:
                continue
            done += 1
            G2 = A * Gv * A.transpose()
            ex2, ar2 = herm_inertia(G2)
            check(ex2 == (N, 0, 3 - N) and ar2 == ex2, f"3.12(b) congruence keeps In(G_{v})")
    # Proposition 3.12(c): G = Psi Psi^dagger with Psi in C^{3 x r} of rank r lies in rank stratum r: In = (r, 0, 3 - r)
    for r in range(4):
        done = 0
        while done < 25:
            if r == 0:
                G = fmpq_mat(6, 6)
            else:
                re, im = rand_gauss(rng, 3, r)
                Psi = rect_realify(re, im)
                if Psi.rank() != 2 * r:
                    continue
                G = Psi * Psi.transpose()
            done += 1
            ex, ar = herm_inertia(G)
            ok = ex == (r, 0, 3 - r) and ar == ex
            if r == 3 and squarefree_nonsingular(G, 3):
                n_eig += 1
                ok = ok and eig_inertia(G, 3) == ex
            check(ok, f"3.12(c) rank-{r} closure has inertia ({r},0,{3 - r})")
    # Generic Hermitian 3x3 (indefinite): the three methods agree
    for _ in range(60):
        re, im = rand_gauss(rng, 3, 3, -5, 5)
        for i in range(3):
            im[i][i] = 0
            for j in range(i):
                re[i][j] = re[j][i]
                im[i][j] = -im[j][i]
        H = realify(re, im)
        ex, ar = herm_inertia(H)
        ok = ar == ex and sum(ex) == 3
        if squarefree_nonsingular(H, 3):
            n_eig += 1
            ok = ok and eig_inertia(H, 3) == ex
        check(ok, "generic Hermitian: Descartes = Arb isolation (= acb_mat.eig when simple)")
    check(n_eig > 50, f"acb_mat.eig cross-check ran on {n_eig} matrices")
    # Proposition 3.13(a): Herm(2) with coordinates zeta; PSD iff zeta0 >= |zeta|; rank one is null
    vals = [fmpq(k, 2) for k in range(-4, 5)]
    for z0, z1, z2, z3 in itertools.product(vals, vals, [fmpq(0), fmpq(1, 2), fmpq(-3, 2)], vals):
        Rm = fmpq_mat(4, 4)
        hre: list[list[fmpq]] = [[z0 + z3, z1], [z1, z0 - z3]]
        him: list[list[fmpq]] = [[fmpq(0), -z2], [z2, fmpq(0)]]
        for i in range(2):
            for j in range(2):
                Rm[i, j] = hre[i][j]
                Rm[i, j + 2] = -him[i][j]
                Rm[i + 2, j] = him[i][j]
                Rm[i + 2, j + 2] = hre[i][j]
        ex, ar = herm_inertia(Rm)
        psd = ex[1] == 0
        cone = z0 >= 0 and z0 * z0 >= z1 * z1 + z2 * z2 + z3 * z3
        null = z0 > 0 and z0 * z0 == z1 * z1 + z2 * z2 + z3 * z3
        check(ar == ex and psd == cone and ((ex == (1, 0, 1)) == null), "3.13(a) PSD iff future cone; rank one iff nonzero null")
    # Proposition 3.13(b): SL(2,C) congruence preserves det (exact, Gaussian rationals via sympy)
    I = sp.I
    for _ in range(40):
        a = sp.Integer(rng.choice([1, 2, -1, 3])) + I * rng.randint(-2, 2)
        b = sp.Integer(rng.randint(-3, 3)) + I * rng.randint(-3, 3)
        c = sp.Integer(rng.randint(-3, 3)) + I * rng.randint(-3, 3)
        A2 = sp.Matrix([[a, b], [c, (1 + b * c) / a]])
        P = sp.Matrix(2, 2, lambda i, j: sp.Integer(rng.randint(-3, 3)) + I * rng.randint(-3, 3))
        G = P * P.H
        check(sp.simplify(sdet(A2) - 1) == 0 and sp.simplify(sdet(A2 * G * A2.H) - sdet(G)) == 0, "3.13(b) SL(2,C) preserves det")
    # Proposition 3.13(c): boost diag(lam, 1/lam), lam > 0 rational: odds G11/G22 multiplied by lam^4 (exact);
    # with lam = e^{alpha/2} this is the log-odds shift 2*alpha, and (t, z) transforms by the rapidity-alpha boost (symbolic).
    for _ in range(40):
        lam = sp.Rational(rng.randint(1, 9), rng.randint(1, 9))
        P = sp.Matrix(2, 3, lambda i, j: sp.Integer(rng.randint(-3, 3)) + I * rng.randint(-3, 3))
        G = P * P.H
        if G[0, 0] == 0 or G[1, 1] == 0:
            continue
        B = sp.diag(lam, 1 / lam)
        G2 = B * G * B.H
        check(sp.simplify(G2[0, 0] / G2[1, 1] - lam**4 * G[0, 0] / G[1, 1]) == 0, "3.13(c) odds ratio scales by lam^4")
    al, t1, z1s = sp.symbols("alpha t z", real=True)
    g11, g22 = t1 + z1s, t1 - z1s
    n11, n22 = sp.exp(al) * g11, sp.exp(-al) * g22
    check(sp.expand(((n11 + n22) / 2 - (sp.cosh(al) * t1 + sp.sinh(al) * z1s)).rewrite(sp.exp)) == 0
          and sp.expand(((n11 - n22) / 2 - (sp.sinh(al) * t1 + sp.cosh(al) * z1s)).rewrite(sp.exp)) == 0, "3.13(c) rapidity-alpha boost of (t, z)")
    # Proposition 3.15: det(h G h^dagger) = |det h|^2 det G on Herm(3), exact
    for _ in range(30):
        h = sp.Matrix(3, 3, lambda i, j: sp.Integer(rng.randint(-2, 2)) + I * rng.randint(-2, 2))
        P = sp.Matrix(3, 3, lambda i, j: sp.Integer(rng.randint(-2, 2)) + I * rng.randint(-2, 2))
        G = P * P.H
        dh = sdet(h)
        check(sp.expand(sdet(h * G * h.H) - dh * sp.conjugate(dh) * sdet(G)) == 0, "3.15 det(hGh^dagger) = |det h|^2 det G")
    # Proposition 7.5: anticommutator Gram matrix on span{c_i, c_i^dagger} (Jordan-Wigner, exact integers) and wedge pairing
    Z = sp.diag(1, -1)
    I2 = sp.eye(2)
    s = sp.Matrix([[0, 1], [0, 0]])
    def kron3(x: sp.Matrix, y: sp.Matrix, z: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(sp.kronecker_product(x, y, z))
    cs = [kron3(s, I2, I2), kron3(Z, s, I2), kron3(Z, Z, s)]
    ops = cs + [m.T for m in cs]
    I8 = sp.eye(8)
    car = all((cs[i] * cs[j].T + cs[j].T * cs[i]) == (I8 if i == j else sp.zeros(8, 8))
              and (cs[i] * cs[j] + cs[j] * cs[i]) == sp.zeros(8, 8) for i in range(3) for j in range(3))
    check(car, "7.2(a)/7.5 CAR: {c_i, c_j^dagger} = [i=j], {c_i, c_j} = 0 (exact)")
    sq = all((cs[i].T + cs[i]) ** 2 == I8 and (cs[i].T - cs[i]) ** 2 == -I8 for i in range(3))
    check(sq, "7.5 e_i^2 = 1, ebar_i^2 = -1 (exact)")
    Bm = fmpq_mat(6, 6)
    for i, p in enumerate(ops):
        for j, q in enumerate(ops):
            tr = (p * q + q * p).trace()
            assert isinstance(tr, sp.Integer)
            Bm[i, j] = fmpq(int(tr), 16)                   # (1/2){T,T'} = scalar * I_8, scalar = tr/16
    pB = Bm.charpoly()
    exB = inertia_descartes(pB)
    arB = inertia_arb(pB)
    check(exB == (3, 3, 0) and arB == exB, f"7.5 anticommutator form has signature (3,3): Descartes {exB}, Arb {arB}")
    pairs = list(itertools.combinations(range(4), 2))
    def psign(t: tuple[int, ...]) -> int:
        return -1 if sum(1 for a2 in range(4) for b2 in range(a2 + 1, 4) if t[a2] > t[b2]) % 2 else 1
    W = fmpq_mat(6, 6)
    for i, pa in enumerate(pairs):
        for j, pb in enumerate(pairs):
            W[i, j] = 0 if len(set(pa + pb)) < 4 else psign(pa + pb)
    pW = W.charpoly()
    exW = inertia_descartes(pW)
    arW = inertia_arb(pW)
    check(exW == (3, 3, 0) and arW == exW, f"7.5 wedge pairing on Lambda^2 R^4 has signature (3,3): Descartes {exW}, Arb {arW}")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
