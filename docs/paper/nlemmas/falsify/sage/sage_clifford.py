"""Sage second implementation: exterior/Clifford structure of Section 7 (Propositions 7.2, 7.3, 7.5).

Paper locations checked (docs/paper/nlemmas/src/paper.py):
  Definition 7.1 / Prop. 7.2  c_i^dagger = e_i ^ ., c_i = e_i _| . on Lambda(R^3) with sgn(i, Z); CAR; c^dagger = c^T;
                              e^_i = left Clifford multiplication by e_i (compared with Sage's CliffordAlgebra);
                              e^_i^2 = 1 with support Z -> Z /\\ {i}; nu_i idempotent, sum nu_i = N.
  Proposition 7.3(a)          Cl(3,3) relations; image of Cl(3,3) -> End(Lambda R^3) = Mat_8(R) has dim 64, so it is an
                              isomorphism (Sage CliffordAlgebra of diag(1,1,1,-1,-1,-1) has dim 64; map checked to be an
                              algebra homomorphism on all 64 x 64 basis products).
  Proposition 7.3(b)          dim Cl(3,0) = 8, Cl(3,0) = Mat_2(C) (explicit Pauli homomorphism, bijective; centre = C);
                              left multiplication by Cl(3,0) spans 8 dims containing no c_i or c_i^dagger.
  Proposition 7.3(c)          e^_K central in Cl(3,0), e^_K^2 = -1, support Z -> K \\ Z; not central in Cl(3,3).
  Proposition 7.5             the form 1/2{T, T'} on span(c_i, c_i^dagger) is scalar-valued, nondegenerate, signature (3,3).
Sign convention: Sage's CliffordAlgebra(Q) has v^2 = Q(v), the paper's Cl(n+, n-) convention.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_clifford.py
"""
import itertools
import sys
from typing import Any

from sage.all import (  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    QQ, QQbar, CliffordAlgebra, DiagonalQuadraticForm, QuadraticForm, matrix,
)

PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


K3 = [0, 1, 2]
BLADES: list[tuple[int, ...]] = [Z for k in range(4) for Z in itertools.combinations(K3, k)]
BIDX: dict[tuple[int, ...], int] = {Z: k for k, Z in enumerate(BLADES)}


def sgn(i: int, Z: tuple[int, ...]) -> int:
    return int((-1) ** sum(1 for j in Z if j < i))


def cdag(i: int) -> Any:
    M = matrix(QQ, 8, 8)
    for Z in BLADES:
        if i not in Z:
            M[BIDX[tuple(sorted(Z + (i,)))], BIDX[Z]] = sgn(i, Z)
    return M


def c(i: int) -> Any:
    M = matrix(QQ, 8, 8)
    for Z in BLADES:
        if i in Z:
            M[BIDX[tuple(j for j in Z if j != i)], BIDX[Z]] = sgn(i, Z)
    return M


def support(M: Any) -> dict[tuple[int, ...], tuple[int, ...]]:
    out = {}
    for Z in BLADES:
        col = M.column(BIDX[Z])
        nz = [k for k in range(8) if col[k] != 0]
        if len(nz) == 1:
            out[Z] = BLADES[nz[0]]
    return out


def main() -> None:
    I8 = matrix.identity(QQ, 8)
    Z8 = matrix(QQ, 8, 8)
    cs = [c(i) for i in K3]
    cds = [cdag(i) for i in K3]
    eh = [cds[i] + cs[i] for i in K3]
    eb = [cds[i] - cs[i] for i in K3]
    # Proposition 7.2(a)
    for i, j in itertools.product(K3, repeat=2):
        check(cs[i] * cs[j] + cs[j] * cs[i] == Z8, f"{{c_{i}, c_{j}}} = 0")
        check(cds[i] * cds[j] + cds[j] * cds[i] == Z8, f"{{c+_{i}, c+_{j}}} = 0")
        check(cs[i] * cds[j] + cds[j] * cs[i] == (I8 if i == j else Z8), f"{{c_{i}, c+_{j}}} = [i = j]")
    check(all(cds[i] == cs[i].transpose() for i in K3), "c_i^dagger = c_i^T")
    # Proposition 7.2(b), (d)
    check(all(eh[i] ** 2 == I8 for i in K3), "e^_i^2 = 1")
    check(all(support(eh[i]) == {Z: tuple(sorted(set(Z) ^ {i})) for Z in BLADES} for i in K3), "support of e^_i is the flip")
    nus = [cds[i] * cs[i] for i in K3]
    check(all(n * n == n for n in nus), "nu_i idempotent")
    check(sum(nus) == matrix.diagonal(QQ, [len(Z) for Z in BLADES]), "sum nu_i = N on blades")
    # e^_i is left Clifford multiplication by e_i in Sage's Cl(3,0), blade e_Z <-> e_{i1}...e_{iN}
    C3 = CliffordAlgebra(DiagonalQuadraticForm(QQ, [1, 1, 1]))
    g3 = C3.gens()
    def cl_blade(C: Any, gens: Any, Z: tuple[int, ...]) -> Any:
        x = C.one()
        for j in Z:
            x = x * gens[j]
        return x
    lm_ok = True
    for i in K3:
        for Z in BLADES:
            y = g3[i] * cl_blade(C3, g3, Z)
            target = sum(eh[i][BIDX[W], BIDX[Z]] * cl_blade(C3, g3, W) for W in BLADES)
            if y != target:
                lm_ok = False
    check(lm_ok, "e^_i = left multiplication by e_i in Sage's CliffordAlgebra(x^2+y^2+z^2)")
    check(C3.dimension() == 8, "dim Cl(3,0) = 8")
    check(all(g ** 2 == C3.one() for g in g3), "Sage Cl(3,0) generators square to +1")
    # Cl(3,0) = Mat_2(C): Pauli homomorphism, checked on all basis products, bijective onto real dim 8
    K = QQbar
    i_ = K(-1).sqrt()
    pauli = [matrix(K, [[0, 1], [1, 0]]), matrix(K, [[0, -i_], [i_, 0]]), matrix(K, [[1, 0], [0, -1]])]
    def phi3(Z: tuple[int, ...]) -> Any:
        M = matrix.identity(K, 2)
        for j in Z:
            M = M * pauli[j]
        return M
    keys = list(C3.basis().keys())
    blade_of_key = {k: tuple(sorted(int(t) for t in k)) for k in keys}
    hom_ok = True
    for k1, k2 in itertools.product(keys, repeat=2):
        prod = C3.basis()[k1] * C3.basis()[k2]
        rhs = sum((cf * phi3(blade_of_key[k]) for k, cf in prod.monomial_coefficients().items()), matrix(K, 2, 2))
        if phi3(blade_of_key[k1]) * phi3(blade_of_key[k2]) != rhs:
            hom_ok = False
    check(hom_ok, "Pauli map Cl(3,0) -> Mat_2(C) is an algebra homomorphism (64 basis products)")
    realvecs = []
    for Z in BLADES:
        M = phi3(Z)
        realvecs.append([QQ(x.real()) for x in M.list()] + [QQ(x.imag()) for x in M.list()])
    check(matrix(QQ, realvecs).rank() == 8, "Pauli images are R-independent: Cl(3,0) = Mat_2(C) (real dim 8)")
    cb = C3.center_basis()
    pseudo = g3[0] * g3[1] * g3[2]
    check(len(cb) == 2 and pseudo in [x for x in cb] and pseudo ** 2 == -C3.one(), "centre of Cl(3,0) = span(1, e_K), e_K^2 = -1 (= C)")
    # even subalgebra is the quaternions: e01, e12, e02 anticommute and square to -1 (C (x) H with the centre)
    q = [g3[0] * g3[1], g3[1] * g3[2], g3[0] * g3[2]]
    check(all(x ** 2 == -C3.one() for x in q) and all(q[a] * q[b] == -q[b] * q[a] for a, b in itertools.combinations(range(3), 2)),
          "even part of Cl(3,0) contains quaternion units")
    # Proposition 7.3(a): Cl(3,3)
    for i, j in itertools.product(K3, repeat=2):
        check(eh[i] * eh[j] + eh[j] * eh[i] == (2 * I8 if i == j else Z8), f"e^{i}e^{j} + e^{j}e^{i} = 2[i=j]")
        check(eb[i] * eb[j] + eb[j] * eb[i] == (-2 * I8 if i == j else Z8), f"e-{i}e-{j} + e-{j}e-{i} = -2[i=j]")
        check(eh[i] * eb[j] + eb[j] * eh[i] == Z8, f"e^{i}e-{j} + e-{j}e^{i} = 0")
    C6 = CliffordAlgebra(DiagonalQuadraticForm(QQ, [1, 1, 1, -1, -1, -1]))
    g6 = C6.gens()
    check(C6.dimension() == 64, "dim Cl(3,3) = 64 (Sage)")
    gm = eh + eb
    def phi6(key: Any) -> Any:
        M = I8
        for t in sorted(int(x) for x in key):
            M = M * gm[t]
        return M
    keys6 = list(C6.basis().keys())
    imgs = {k: phi6(k) for k in keys6}
    hom6 = True
    for k1, k2 in itertools.product(keys6, repeat=2):
        prod = C6.basis()[k1] * C6.basis()[k2]
        rhs = sum((cf * imgs[k] for k, cf in prod.monomial_coefficients().items()), Z8)
        if imgs[k1] * imgs[k2] != rhs:
            hom6 = False
    check(hom6, "e^, e- define an algebra homomorphism Cl(3,3) -> Mat_8(R) (4096 basis products)")
    rank = matrix(QQ, [imgs[k].list() for k in keys6]).rank()
    check(rank == 64, f"image of Cl(3,3) has dimension 64 (got {rank}): Cl(3,3) = Mat_8(R)")
    check(len(C6.center_basis()) == 1, "Cl(3,3) is central (centre = R), consistent with Mat_8(R)")
    # Proposition 7.3(b)
    span30 = [phi6(k) for k in keys6 if all(int(t) < 3 for t in k)]
    r30 = matrix(QQ, [m.list() for m in span30]).rank()
    check(len(span30) == 8 and r30 == 8, "left multiplication by Cl(3,0) spans 8 dimensions")
    for i in K3:
        for T, nm in ((cs[i], "c"), (cds[i], "c+")):
            check(matrix(QQ, [m.list() for m in span30] + [T.list()]).rank() == 9, f"{nm}_{i} not in the Cl(3,0) span")
        check(cs[i] == (eh[i] - eb[i]) / 2, f"c_{i} = (e^_{i} - e-_{i})/2")
    # Proposition 7.3(c)
    eK = eh[0] * eh[1] * eh[2]
    check(all(eK * e == e * eK for e in eh), "e^_K central in Cl(3,0)")
    check(eK ** 2 == -I8, "e^_K^2 = -1")
    check(support(eK) == {Z: tuple(x for x in K3 if x not in Z) for Z in BLADES}, "support of e^_K is Z -> K \\ Z")
    check(all(eK * e == -e * eK for e in eb), "e^_K anticommutes with every e-_j (not central in Cl(3,3))")
    # Proposition 7.5
    ops = cs + cds
    gram = matrix(QQ, 6, 6)
    scalar_ok = True
    for a, b in itertools.product(range(6), repeat=2):
        A = (ops[a] * ops[b] + ops[b] * ops[a]) / 2
        if A != A[0, 0] * I8:
            scalar_ok = False
        gram[a, b] = A[0, 0]
    check(scalar_ok, "1/2{T, T'} is scalar on the six operators")
    check(matrix(QQ, [o.list() for o in ops]).rank() == 6, "the six operators are linearly independent")
    check(gram.det() != 0, "the form is nondegenerate")
    ev = gram.charpoly().roots(QQbar)
    pos = sum(m for r, m in ev if r > 0)
    neg = sum(m for r, m in ev if r < 0)
    check((pos, neg) == (3, 3), f"signature (3,3) (got {(pos, neg)})")
    check(QuadraticForm(QQ, 2 * gram).signature_vector() == (3, 3, 0), "Sage QuadraticForm signature vector (3,3,0)")
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
