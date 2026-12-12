"""Sage second implementation: homology and Hodge Laplacians of the hollow simplex (paragraph after Lemma 2.5).

Paper claims checked (docs/paper/nlemmas/src/paper.py, paragraph after Lemma 2.5; Proposition 2.12(b)):
  For n >= 3, the only nonzero reduced Betti number of the boundary of the (n-1)-simplex is beta~_{n-2} = 1, and the
  kernel of the Hodge Laplacian in degree n-2 is one-dimensional; for n = 3 it is spanned by the circulation around
  the hollow triangle. For the full simplex the kernel in degree n-2 is 0 (n >= 3). For n = 2 (two points) the
  unreduced degree-0 kernel drops from 2 to 1. Kernel dimensions of the Hodge Laplacians in all degrees equal the
  Betti numbers over Q. (b) for n >= 3, the hollow simplex is not the clique complex of its 1-skeleton.
Computed with Sage's SimplicialComplex (homology over QQ and ZZ, chain complex boundary maps) for n = 2..10.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_hodge.py
"""
import sys
from typing import Any

from sage.all import QQ, Graph, SimplicialComplex, matrix, vector  # pyright: ignore[reportMissingImports]  # sage ships no stubs

PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


def laplacian_kernels(X: Any) -> tuple[dict[int, int], dict[int, Any]]:
    """dim ker L_k for every degree k, L_k = d_{k+1} d_{k+1}^T + d_k^T d_k, from Sage's chain complex over QQ.
    Sage's chain complex has differentials of degree -1: d[k]: C_k -> C_{k-1}."""
    C = X.chain_complex(base_ring=QQ, augmented=False)
    dims = X.dimension()
    ker: dict[int, int] = {}
    vecs: dict[int, Any] = {}
    for k in range(0, dims + 1):
        nk = C.free_module_rank(k)
        dk = C.differential(k)        # C_k -> C_{k-1}
        dk1 = C.differential(k + 1)   # C_{k+1} -> C_k
        L = matrix(QQ, nk, nk)
        if dk1.ncols() > 0 and dk1.nrows() == nk:
            L += dk1 * dk1.transpose()
        if dk.nrows() > 0 and dk.ncols() == nk:
            L += dk.transpose() * dk
        K = L.right_kernel()
        ker[k] = int(K.dimension())
        vecs[k] = K
    return ker, vecs


def main() -> None:
    for n in range(2, 11):
        verts = list(range(n))
        full = SimplicialComplex([verts])
        hollow = SimplicialComplex([[v for v in verts if v != i] for i in verts])
        check(hollow.dimension() == n - 2 and len(hollow.facets()) == n, f"n={n}: boundary has n facets of dim n-2")
        # face count: all proper subsets (nonempty), i.e. F_sigma = 2^K \ {K}
        nfaces = sum(len(list(hollow.faces()[d])) for d in hollow.faces() if d >= 0)
        check(nfaces == 2 ** n - 2, f"n={n}: hollow simplex has 2^n - 2 nonempty faces")
        Hq = hollow.homology(base_ring=QQ, reduced=True)
        betti = {d: Hq[d].dimension() for d in Hq}
        expect = {d: (1 if d == n - 2 else 0) for d in betti}
        check(betti == expect, f"n={n}: reduced Betti numbers of the hollow simplex {betti}")
        Hz = hollow.homology(reduced=True)
        check(all(Hz[d].invariants() == ((0,) if d == n - 2 else ()) for d in Hz),
              f"n={n}: integral reduced homology is Z in degree n-2 only (no torsion)")
        Hfull = full.homology(base_ring=QQ, reduced=True)
        check(all(Hfull[d].dimension() == 0 for d in Hfull), f"n={n}: full simplex is acyclic")
        kh, vh = laplacian_kernels(hollow)
        kf, _ = laplacian_kernels(full)
        unred = hollow.homology(base_ring=QQ, reduced=False)
        check(all(kh[d] == unred[d].dimension() for d in kh), f"n={n}: dim ker L_k = unreduced Betti_k for all k (hollow)")
        if n >= 3:
            check(kh[n - 2] == 1, f"n={n}: dim ker L_(n-2)(hollow) = 1 (got {kh[n - 2]})")
            check(kf[n - 2] == 0, f"n={n}: dim ker L_(n-2)(full) = 0 (got {kf[n - 2]})")
            # Proposition 2.12(b): clique complex of the 1-skeleton is the full simplex, not the hollow one
            G = Graph(hollow.graph())
            cc = G.clique_complex()
            check(cc.dimension() == n - 1 and cc != hollow, f"n={n}: hollow simplex is not the clique complex of its 1-skeleton")
        else:
            check(kh[0] == 2 and kf[0] == 1, f"n=2: unreduced degree-0 kernel drops from 2 to 1 (got {kh[0]}, {kf[0]})")
        if n == 3:
            C = hollow.chain_complex(base_ring=QQ, augmented=False)
            edges = list(hollow.n_cells(1))
            v = vh[1].basis()[0]
            # circulation 0->1->2->0: +[0,1] + [1,2] - [0,2] in Sage's oriented edge basis (sorted vertices)
            circ = {(0, 1): 1, (1, 2): 1, (0, 2): -1}
            w = vector(QQ, [circ[tuple(e.tuple())] for e in edges])
            check(matrix([v, w]).rank() == 1, f"n=3: ker L1 spanned by the circulation around the triangle (got {v})")
            check(C.differential(1) * w == 0, "n=3: the circulation is a cycle")
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
