"""Sage second implementation: SU(N) representation theory of Proposition 3.4 and Appendix C.

Paper locations checked (docs/paper/nlemmas/src/paper.py):
  Proposition 3.4  Lambda^. C^3 = 1 + 3 + 3* + 1 as SU(3)-representations.
  After Prop. C.2  3 x 3 = 6 + 3*, 3 x 3 x 3 = 1 + 8 + 8 + 10, 3 contains no singlet; (3 x 3* = 8 + 1 for the meson).
  Proposition C.2(c) N^{(x)k} has an invariant iff N | k; for k = N the invariants are a line (N <= 6, k <= 2N).
  Proposition C.3(a) N^{(x)a} (x) N*^{(x)b} has a singlet iff a = b (mod N) (N <= 5, a + b <= 9, 8, 7, 6).
  After Prop. C.3  the adjoint 8 has centre charge 0 and no singlet.
  Proposition C.4(c) on (C^N)^{(x)3}, two constraints on distinct transpositions are compatible iff both
                   symmetric, or both antisymmetric and N >= 3 (N = 2, 3, 4, 5; exact linear algebra).
Uses WeylCharacterRing (Freudenthal multiplicities / Brauer-Klimyk), independent of the Weyl-integration
check su3/colour_check.py.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_su3.py
"""
import itertools
import sys
from typing import Any

from sage.all import QQ, WeylCharacterRing, matrix  # pyright: ignore[reportMissingImports]  # sage ships no stubs

PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


def ring(N: int) -> Any:
    return WeylCharacterRing(['A', N - 1], style="coroots")


def fund(R: Any, k: int) -> Any:
    """Irreducible character with highest weight the k-th fundamental weight; k = 0 gives the trivial one.
    (Built from weights, not R(1, 0, ...), since R(1) would be the integer 1 for A1.)"""
    if k == 0:
        return R.one()
    return R(R.space().fundamental_weights()[k])


def singlets(chi: Any, R: Any) -> int:
    """Multiplicity of the trivial representation in chi."""
    key = list(R.one().monomial_coefficients().keys())[0]
    return int(chi.monomial_coefficients().get(key, 0))


def su3_decompositions() -> None:
    A2 = ring(3)
    f, fb, one = A2(1, 0), A2(0, 1), A2(0, 0)
    check(f.degree() == 3 and fb.degree() == 3 and f.dual() == fb, "3* is the dual of 3")
    check(f * f == A2(2, 0) + fb and A2(2, 0).degree() == 6, "3 x 3 = 6 + 3*")
    check(f * fb == A2(1, 1) + one and A2(1, 1).degree() == 8, "3 x 3* = 8 + 1")
    check(f ** 3 == one + 2 * A2(1, 1) + A2(3, 0) and A2(3, 0).degree() == 10, "3 x 3 x 3 = 1 + 8 + 8 + 10")
    check(singlets(f, A2) == 0 and singlets(f * f, A2) == 0 and singlets(f ** 3, A2) == 1,
          "3 and 3 x 3 contain no singlet; 3 x 3 x 3 exactly one")
    ext = [f.exterior_power(k) if k > 0 else one for k in range(4)]
    check(ext == [one, f, fb, one], f"Lambda^k C^3 = 1, 3, 3*, 1 (got {ext})")
    # adjoint: centre charge (triality) lambda1 + 2 lambda2 = 0 mod 3, but no singlet; 8 x 8 has one
    adj = A2(1, 1)
    check((1 + 2 * 1) % 3 == 0 and singlets(adj, A2) == 0, "8 has centre charge 0 and no singlet")
    check(singlets(adj * adj, A2) == 1, "8 x 8 contains exactly one singlet")
    # centre charge = triality also from the weights of 8: every weight of 8 lies in the root lattice
    wts = adj.weight_multiplicities()
    check(all(sum(x for x in w.to_vector()) % 3 == 0 for w in wts), "all weights of 8 have zero triality")


def fundamentals() -> None:
    for N in range(2, 7):
        R = ring(N)
        f = fund(R, 1)
        chi = fund(R, 0)
        for k in range(1, 2 * N + 1):
            chi = chi * f
            m = singlets(chi, R)
            check((m > 0) == (k % N == 0), f"N={N}, k={k}: invariant iff N | k (mult {m})")
            if k == N:
                check(m == 1, f"N={N}: invariants of N^(x)N form a line (mult {m})")
        check(f.exterior_power(N) == fund(R, 0), f"N={N}: Lambda^N C^N is the trivial line (epsilon)")


def quarks_antiquarks() -> None:
    bound = {2: 9, 3: 9, 4: 8, 5: 7}
    for N, total in bound.items():
        R = ring(N)
        q = fund(R, 1)
        qb = fund(R, N - 1)
        check(q.dual() == qb, f"N={N}: antifundamental is the dual")
        pw_q = [fund(R, 0)]
        for _ in range(total):
            pw_q.append(pw_q[-1] * q)
        pw_b = [fund(R, 0)]
        for _ in range(total):
            pw_b.append(pw_b[-1] * qb)
        bad = []
        n = 0
        for a in range(total + 1):
            for b in range(total + 1 - a):
                if a + b == 0:
                    continue
                m = singlets(pw_q[a] * pw_b[b], R)
                n += 1
                if (m > 0) != ((a - b) % N == 0):
                    bad.append((a, b, m))
        check(not bad, f"N={N}: singlet iff a = b mod N for {n} pairs with a + b <= {total} (bad: {bad})")


def exchange_parity() -> None:
    """Proposition C.4(c): joint eigenspaces of two distinct slot transpositions on (C^N)^{(x)3}."""
    for N in range(2, 6):
        basis = list(itertools.product(range(N), repeat=3))
        idx = {b: k for k, b in enumerate(basis)}
        D = len(basis)

        def slot_perm(i: int, j: int) -> Any:
            M = matrix(QQ, D, D, sparse=True)
            for b in basis:
                c = list(b)
                c[i], c[j] = c[j], c[i]
                M[idx[tuple(c)], idx[b]] = 1
            return M
        T = {(0, 1): slot_perm(0, 1), (1, 2): slot_perm(1, 2), (0, 2): slot_perm(0, 2)}
        I = matrix.identity(QQ, D, sparse=True)
        for t1, t2 in itertools.combinations(T, 2):
            for s1, s2 in itertools.product((1, -1), repeat=2):
                st = (T[t1] - s1 * I).stack(T[t2] - s2 * I)
                dim = D - st.rank()
                expect = (s1 == s2 == 1) or (s1 == s2 == -1 and N >= 3)
                check((dim > 0) == expect, f"N={N}, {t1}:{s1}, {t2}:{s2}: joint eigenspace dim {dim}")
                if s1 == s2 == -1 and N >= 3:
                    check(dim == N * (N - 1) * (N - 2) // 6, f"N={N}: antisymmetric joint space = Lambda^3 (dim {dim})")


def main() -> None:
    su3_decompositions()
    fundamentals()
    quarks_antiquarks()
    exchange_parity()
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
