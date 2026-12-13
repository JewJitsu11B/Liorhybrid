"""Exact Killing-form signature of L = spin(8,8) + Cl^even(1,7) (Proposition 2.5, check D10 of strong_cp_checks.py).

strong_cp_checks.py computes the Killing signature in floating point. Here every structure constant is an exact
rational, the Killing form is an exact integer matrix (scaled by a positive constant, which does not change the
signature), and the signature is read off the characteristic polynomial computed by python-flint (FLINT fmpz_mat):
a real symmetric matrix has only real eigenvalues, so by Descartes' rule of signs the number of positive eigenvalues
equals the number of sign changes in the coefficients of chi(x), and the number of negative ones those of chi(-x).

  K1  the 120 generators P_ab = 2 T_ab (restrictions of G_a G_b to Cl^even) are integer signed-permutation matrices with
      Gram matrix 128 I (mutually orthogonal), so [T_a, T_b] = sum_c k_abc T_c with k_abc = <[P_a,P_b],P_c>/256
  K2  the reconstruction [P_a, P_b] = 2 sum_c k_abc P_c holds exactly for all 120^2 pairs
  K3  the invariant form B on Cl^even (T^t B + B T = 0 for all T) is an integer matrix, unique up to scale
  K4  the scaled Killing form 64^2 K is an integer symmetric matrix
  K5  chi_K has nonzero constant term (K nondegenerate) and exactly 128 positive and 120 negative roots: signature 8,
      the split form E8(8)
  K6  control: the same computation on spin(8,8) alone gives 64 positive and 56 negative (so(8,8): dim k = 56)
Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
from __future__ import annotations

import sys

import numpy as np
from flint import fmpz_mat, fmpz_poly
from jaxtyping import Int

IMat = Int[np.ndarray, "r c"]
N = 8
D = 1 << N
SIG = [1] + [-1] * 7
PASSES: list[int] = [0]
FAILS: list[int] = [0]


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def selftest() -> None:
    """Unit test of the harness (silent): a false check is counted and reported as FAIL, and fails the run."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)


def check(ok: bool, label: str) -> None:
    print(tally(ok), label)


def blade_mul(a: int, b: int) -> tuple[int, int]:
    s = 1
    x = a >> 1
    while x:
        if bin(x & b).count("1") % 2:
            s = -s
        x >>= 1
    for i in range(N):
        if (a >> i) & 1 and (b >> i) & 1:
            s *= SIG[i]
    return s, a ^ b


GRADE = np.array([bin(b).count("1") for b in range(D)])
ALPHA = np.diag([(-1) ** int(g) for g in GRADE]).astype(np.int64)


def lop(i: int) -> IMat:
    M = np.zeros((D, D), np.int64)
    for b in range(D):
        s, c = blade_mul(1 << i, b)
        M[c, b] = s
    return M


def rop(i: int) -> IMat:
    M = np.zeros((D, D), np.int64)
    for b in range(D):
        s, c = blade_mul(b, 1 << i)
        M[c, b] = s
    return M @ ALPHA


class UF:
    """Union-find with signs: x = r[x] * parent."""

    def __init__(self, m: int) -> None:
        self.p = list(range(m))
        self.r = [1] * m

    def find(self, x: int) -> int:
        path: list[int] = []
        while self.p[x] != x:
            path.append(x)
            x = self.p[x]
        s = 1
        for y in reversed(path):
            s *= self.r[y]
            self.r[y] = s
            self.p[y] = x
        return x

    def sign(self, x: int) -> int:
        self.find(x)
        return self.r[x] if self.p[x] != x else 1


def invariant_form(P: list[IMat], n: int) -> tuple[IMat, int]:
    """Integer B with P^t B + B P = 0 for every signed permutation P; returns B and the number of free orbits."""
    uf = UF(n * n)
    bad: set[int] = set()
    for t in P:
        pp = np.argmax(np.abs(t), axis=0)
        ss = t[pp, np.arange(n)]
        for i in range(n):
            for j in range(n):
                a, b, s = int(pp[i]) * n + j, i * n + int(pp[j]), int(-ss[i] * ss[j])
                ra, rb = uf.find(a), uf.find(b)
                sa, sb = uf.sign(a), uf.sign(b)
                if ra == rb:
                    if sa != s * sb:
                        bad.add(ra)
                else:
                    uf.p[rb] = ra
                    uf.r[rb] = sa * s * sb
    roots = {uf.find(x) for x in range(n * n)}
    free = sorted(roots - {uf.find(x) for x in bad})
    B = np.zeros(n * n, np.int64)
    if free:
        for x in range(n * n):
            if uf.find(x) == free[0]:
                B[x] = uf.sign(x)
    return B.reshape(n, n), len(free)


def signature(K: IMat) -> tuple[int, int, int]:
    """(#positive, #negative, #zero) eigenvalues of an integer symmetric matrix, via chi and Descartes' rule."""
    chi = fmpz_mat([[int(x) for x in row] for row in K]).charpoly()
    co = [int(c) for c in chi.coeffs()]          # ascending
    zero = next(k for k, c in enumerate(co) if c != 0)

    def changes(cs: list[int]) -> int:
        nz = [c for c in cs if c != 0]
        return sum(1 for a, b in zip(nz, nz[1:]) if (a > 0) != (b > 0))

    pos = changes(co)
    neg = changes([c * (-1) ** k for k, c in enumerate(co)])
    return pos, neg, zero


def main() -> None:
    selftest()
    G = [lop(i) for i in range(N)] + [rop(i) for i in range(N)]
    ev = np.where(GRADE % 2 == 0)[0]
    n = len(ev)
    P = [(G[a] @ G[b])[np.ix_(ev, ev)] for a in range(16) for b in range(a + 1, 16)]
    A = np.array([p.flatten() for p in P])
    gram = A @ A.T
    spm = all((np.abs(p).sum(0) == 1).all() and (np.abs(p).sum(1) == 1).all() for p in P)
    check(spm and bool((gram == 128 * np.eye(120, dtype=np.int64)).all()), "K1 the 120 P_ab are signed permutations with Gram matrix 128 I")
    # [P_a, P_b] = 2 sum_c k_abc P_c, k_abc = <[P_a,P_b], P_c> / 256; store 256 k (integer)
    k256 = np.zeros((120, 120, 120), np.int64)
    recon = True
    for a in range(120):
        for b in range(120):
            cm = (P[a] @ P[b] - P[b] @ P[a]).flatten()
            proj = A @ cm                              # = 256 k_abc
            k256[a, b] = proj
            # 2 sum_c k P_c = sum_c (proj/128) P_c
            if (proj % 128 != 0).any() or not ((A.T @ (proj // 128)) == cm).all():
                recon = False
    check(recon, "K2 [P_a, P_b] = 2 sum_c k_abc P_c exactly for all 14400 pairs (k_abc in Z/2)")
    B, nfree = invariant_form(P, n)
    inv = all(((p.T @ B + B @ p) == 0).all() for p in P)
    check(nfree == 1 and inv and bool((B == B.T).all()) and set(np.unique(B).tolist()) <= {-1, 0, 1},
          "K3 the invariant form B is integer, symmetric and unique up to scale")
    # traces tr(T_b^2) = tr(P_b^2)/4 = +-32
    trP2 = np.array([int(np.trace(p @ p)) for p in P])
    check(set((trP2 // 4).tolist()) <= {32, -32} and bool((trP2 % 4 == 0).all()), "K4a tr(T_ab^2) = +-32")
    # scaled ad matrices, 64 * ad (integer): basis T_0..T_119, e_0..e_127
    dim = 120 + n
    ad = np.zeros((dim, dim, dim), np.int64)
    for a in range(120):
        ad[a][:120, :120] = (64 * k256[a].T) // 256        # 64 k_abc at [c, b]
        ad[a][120:, 120:] = 32 * P[a]                       # 64 T_a
    trT = trP2 // 4
    BP = np.array([B @ p for p in P])                        # B P_b
    for i in range(n):
        ad[120 + i][120:, :120] = -32 * np.array([P[b][:, i] for b in range(120)]).T          # -64 T_b e_i
        # [e_i, e_j] = sum_b (B T_b)[j,i]/tr_b T_b = sum_b (B P_b)[j,i]/(2 tr_b) T_b ; times 64: 32 (B P_b)[j,i]/tr_b
        ad[120 + i][:120, 120:] = (32 * BP[:, :, i]) // trT[:, None]
    exact = bool(((64 * k256) % 256 == 0).all()) and all(bool(((32 * BP[:, :, i]) % trT[:, None] == 0).all()) for i in range(n))
    K = np.einsum("xij,yji->xy", ad, ad)
    check(exact and bool((K == K.T).all()), "K4 64^2 K is an exact integer symmetric 248 x 248 matrix")
    pos, neg, zero = signature(K)
    check(zero == 0 and (pos, neg) == (128, 120), f"K5 Killing form: {pos} positive, {neg} negative, {zero} zero eigenvalues (signature 8: E8(8))")
    Kso = np.einsum("xij,yji->xy", ad[:120, :120, :120], ad[:120, :120, :120])
    p2, n2, z2 = signature(Kso)
    check(z2 == 0 and (p2, n2) == (64, 56), f"K6 control, so(8,8) alone: {p2} positive, {n2} negative")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
