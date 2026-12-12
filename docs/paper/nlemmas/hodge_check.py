"""Hodge Laplacians of the achievable family of an n-lemma (boundary of the simplex on K) and of its resolution
(the full simplex). Exact rational arithmetic (sympy). Prints PASS/FAIL counts."""
import itertools
import sympy as sp

P: int = 0
F: int = 0


def ok(c: bool, label: str) -> None:
    global P, F
    if c:
        P += 1
    else:
        F += 1
        print("FAIL", label)


def faces(n: int, full: bool) -> dict[int, list[tuple[int, ...]]]:
    K = range(n)
    top = n if full else n - 1
    return {k: [c for c in itertools.combinations(K, k + 1)] for k in range(top)}


def boundary(Fk: list[tuple[int, ...]], Fk1: list[tuple[int, ...]]) -> sp.Matrix:
    """Matrix of d: C_{k+1} -> C_k with the usual alternating signs."""
    idx: dict[tuple[int, ...], int] = {f: i for i, f in enumerate(Fk)}
    M = sp.zeros(len(Fk), len(Fk1))
    for j, s in enumerate(Fk1):
        for r in range(len(s)):
            M[idx[s[:r] + s[r + 1:]], j] = (-1) ** r
    return M


def betti_and_harmonic(n: int, full: bool) -> dict[int, tuple[int, sp.Matrix, sp.Matrix, sp.Matrix]]:
    Fs = faces(n, full)
    top = max(Fs)
    out: dict[int, tuple[int, sp.Matrix, sp.Matrix, sp.Matrix]] = {}
    for k in range(top + 1):
        d_k = boundary(Fs[k - 1], Fs[k]) if k >= 1 else sp.zeros(0, len(Fs[0]))
        d_k1 = boundary(Fs[k], Fs[k + 1]) if k + 1 <= top else sp.zeros(len(Fs[k]), 0)
        L = d_k.T * d_k + d_k1 * d_k1.T
        out[k] = (len(Fs[k]) - L.rank(), L, d_k, d_k1)
    return out


for n in range(2, 7):
    hollow = betti_and_harmonic(n, full=False)
    betti = {k: v[0] for k, v in hollow.items()}
    expect = {k: 0 for k in betti}
    if n == 2:
        expect[0] = 2                      # two points
    else:
        expect[0] = 1
        expect[n - 2] = 1                  # boundary of the simplex is an (n-2)-sphere
    ok(betti == expect, f"hollow n={n}: {betti}")
    solid = betti_and_harmonic(n, full=True)
    sb = {k: v[0] for k, v in solid.items()}
    ok(sb == {k: (1 if k == 0 else 0) for k in sb}, f"solid n={n}: {sb}")  # contractible: the hole is filled

# The trilemma (n = 3): the harmonic 1-cochain on the hollow triangle is the circulation around it.
h = betti_and_harmonic(3, full=False)
_, L1, d1, d2 = h[1]
edges = faces(3, False)[1]                 # (0,1), (0,2), (1,2)
circ = sp.Matrix([1, -1, 1])               # 0->1->2->0 in the oriented edge basis
ok(L1 * circ == sp.zeros(3, 1), "circulation is harmonic")
ok(bool(L1.nullspace()) and sp.Matrix.hstack(*L1.nullspace(), circ).rank() == 1, "harmonic space spanned by circulation")
print(f"PASS={P} FAIL={F}")
