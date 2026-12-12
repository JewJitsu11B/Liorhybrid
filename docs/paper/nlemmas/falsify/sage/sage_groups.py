"""Sage/GAP second implementation: group orders, actions and stabilisers (Section 3).

Paper locations checked (docs/paper/nlemmas/src/paper.py):
  Definition 3.2  B3 = (Z/2)^3 x| S3 acting on {0,1}^3; |B3| = 48 = isometries of the Hamming cube.
  Proposition 3.3 Stab(R) = Stab(N) = Stab({N >= 1}) = S3 (f = 0); exactly 18 elements send a row to
                  (1,1,1), each with flip weight 1; in Sym(8), |Stab(R)| = 3!*5! = 720.
  Figure 1        S3-orbits on the cube are the N-layers 1 + 3 + 3 + 1.
  Proposition 3.4 As S3-modules: layer N=2 = triv + std, layer N=3 = triv, Lambda^2 C^3 = std + sgn,
                  Lambda^3 C^3 = sgn; (123) sends e1^e3 to -e1^e2.
  Proposition 3.8(c) Weyl group of SU(3) = S3 acting on Born weights by permutation matrices; monomial
                  elements of SU(3) modulo the diagonal torus form S3 (finite model: entries in mu_6).
Everything is rebuilt from the definitions; GAP (via libgap) does the group theory.
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python sage_groups.py
"""
import itertools
import sys
from typing import Any

# Sage has no type stubs; each import below carries one targeted ignore for that reason.
from sage.all import (  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    QQ, CyclotomicField, PolynomialRing, RootSystem, WeylGroup, graphs, libgap, matrix,
)

Vertex = tuple[int, int, int]
PASS: int = 0
FAIL: int = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


CUBE: list[Vertex] = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
IDX: dict[Vertex, int] = {v: k for k, v in enumerate(CUBE)}
PERMS: list[tuple[int, int, int]] = [(p[0], p[1], p[2]) for p in itertools.permutations(range(3))]  # tau as tuple: tau[j] = tau(j)
ROWS: list[Vertex] = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
TOP: Vertex = (1, 1, 1)


def inv(t: tuple[int, int, int]) -> tuple[int, int, int]:
    r = [0, 0, 0]
    for j in range(3):
        r[t[j]] = j
    return (r[0], r[1], r[2])


def act(f: Vertex, t: tuple[int, int, int], v: Vertex) -> Vertex:
    """(f, tau).v = v o tau^{-1} + f (mod 2), Definition 3.2."""
    ti = inv(t)
    w = [(v[ti[j]] + f[j]) % 2 for j in range(3)]
    return (w[0], w[1], w[2])


def N(v: Vertex) -> int:
    return 3 - sum(v)


def as_gap_perm(f: Vertex, t: tuple[int, int, int]) -> Any:
    """GAP permutation on points 1..8 (vertex k <-> point k+1)."""
    return libgap.PermList([IDX[act(f, t, v)] + 1 for v in CUBE])


def b3_checks() -> None:
    elems = [(f, t) for f in CUBE for t in PERMS]
    perms = {(f, t): as_gap_perm(f, t) for f, t in elems}
    check(len(set(str(p) for p in perms.values())) == 48, "B3 acts faithfully with 48 distinct permutations")
    # product rule of Definition 3.2 agrees with composition of the left action
    ok = True
    for (f, t), (f2, t2) in itertools.product(elems, repeat=2):
        ti = inv(t)
        f3l = [(f[j] + f2[ti[j]]) % 2 for j in range(3)]
        f3: Vertex = (f3l[0], f3l[1], f3l[2])
        t3l = [t[t2[j]] for j in range(3)]
        t3 = (t3l[0], t3l[1], t3l[2])
        for v in CUBE:
            if act(f3, t3, v) != act(f, t, act(f2, t2, v)):
                ok = False
    check(ok, "Definition 3.2 product rule = composition of actions (all 48^2 pairs, all vertices)")
    G = libgap.Group(list(perms.values()))
    check(int(G.Size()) == 48, "|B3| = 48 (GAP)")
    check(str(libgap.StructureDescription(G)) == "C2 x S4", "B3 = C2 x S4 (GAP StructureDescription)")
    # Hamming isometries, brute force over Sym(8), and Sage's automorphism group of the 3-cube graph
    def ham(a: Vertex, b: Vertex) -> int:
        return sum(x != y for x, y in zip(a, b))
    iso = 0
    gens_iso = []
    for p in itertools.permutations(range(8)):
        if all(ham(CUBE[p[i]], CUBE[p[j]]) == ham(CUBE[i], CUBE[j]) for i in range(8) for j in range(i + 1, 8)):
            iso += 1
            gens_iso.append(libgap.PermList([x + 1 for x in p]))
    check(iso == 48, f"brute force: Hamming isometries of the cube = 48 (got {iso})")
    check(libgap.Group(gens_iso) == G, "Hamming isometry group = B3 as permutation groups")
    Q3 = graphs.CubeGraph(3)
    check(int(Q3.automorphism_group().order()) == 48, "Sage: |Aut(Q3)| = 48")
    # stabilisers (Proposition 3.3)
    Rset = sorted(IDX[r] + 1 for r in ROWS)
    stabR = G.Stabilizer(libgap(Rset), libgap.OnSets)
    check(int(stabR.Size()) == 6, f"|Stab_B3(R)| = 6 (got {stabR.Size()})")
    S3sub = libgap.Group([perms[((0, 0, 0), t)] for t in PERMS])
    check(stabR == S3sub, "Stab_B3(R) = {f = 0}")
    stabN = [e for e in elems if all(N(act(e[0], e[1], v)) == N(v) for v in CUBE)]
    check(sorted(stabN) == sorted(((0, 0, 0), t) for t in PERMS), "Stab(N) = {f = 0} (6 elements)")
    ge1 = sorted(IDX[v] + 1 for v in CUBE if N(v) >= 1)
    stabG = G.Stabilizer(libgap(ge1), libgap.OnSets)
    check(stabG == S3sub, "Stab({N >= 1}) = {f = 0} (GAP)")
    check(int(G.Stabilizer(IDX[TOP] + 1).Size()) == 6, "|Stab_B3((1,1,1))| = 6")
    res = [e for e in elems if any(act(e[0], e[1], r) == TOP for r in ROWS)]
    check(len(res) == 18, f"exactly 18 elements send some row to (1,1,1) (got {len(res)})")
    check(all(sum(e[0]) == 1 for e in res), "each resolver has flip part of weight 1")
    S8 = libgap.SymmetricGroup(8)
    st8 = S8.Stabilizer(libgap(Rset), libgap.OnSets)
    check(int(st8.Size()) == 720 == 6 * 120, f"|Stab_Sym(8)(R)| = 3!*5! = 720 (got {st8.Size()})")
    # orbits
    orbs = [sorted(int(x) for x in o) for o in S3sub.Orbits(libgap(list(range(1, 9))))]
    layers = sorted(sorted(IDX[v] + 1 for v in CUBE if N(v) == k) for k in range(4))
    check(sorted(orbs) == layers, "S3-orbits on the cube = N-layers")
    check(sorted(len(o) for o in orbs) == [1, 1, 3, 3], "orbit sizes 1+3+3+1")
    check(len(G.Orbits(libgap(list(range(1, 9))))) == 1, "B3 is transitive on the 8 vertices")


def perm_matrix(t: tuple[int, int, int]) -> Any:
    """(P_tau)_{tau(j), j} = 1."""
    M = matrix(QQ, 3, 3)
    for j in range(3):
        M[t[j], j] = 1
    return M


def s3_modules() -> None:
    """Proposition 3.4: characters of the N-layers of V and of Lambda^k C^3 as S3-modules."""
    gS3 = libgap.SymmetricGroup(3)
    tbl = gS3.CharacterTable()
    irr = tbl.Irr()
    classes = tbl.ConjugacyClasses()
    reps = [c.Representative() for c in classes]
    sizes = [int(c.Size()) for c in classes]

    def tau_of(g: Any) -> tuple[int, int, int]:
        lst = [int(libgap.OnPoints(j + 1, g)) - 1 for j in range(3)]
        return (lst[0], lst[1], lst[2])

    def layer_trace(t: tuple[int, int, int], k: int) -> int:
        # permutation action of S3 on vertices with deficit number k: deficit set Z -> tau(Z)
        subs = [frozenset(s) for s in itertools.combinations(range(3), k)]
        return sum(1 for Z in subs if frozenset(t[i] for i in Z) == Z)

    def wedge_trace(t: tuple[int, int, int], k: int) -> Any:
        P = perm_matrix(t)
        subs = list(itertools.combinations(range(3), k))
        if k == 0:
            return QQ(1)
        # k-th compound matrix: (Lambda^k P)_{I,J} = det P[I,J]
        return sum(P.matrix_from_rows_and_columns(list(I), list(I)).det() for I in subs)

    def decompose(chi: list[Any]) -> list[int]:
        out = []
        for ir in irr:
            vals = [ir[i] for i in range(len(reps))]
            s = sum(sizes[i] * chi[i] * int(libgap.ComplexConjugate(vals[i])) for i in range(len(reps)))
            out.append(int(s) // 6)
        return out

    names = []
    for ir in irr:
        deg = int(ir[0])
        names.append("std" if deg == 2 else ("triv" if all(int(ir[i]) == 1 for i in range(len(reps))) else "sgn"))
    def label(mult: list[int]) -> list[str]:
        return sorted(n for n, m in zip(names, mult) for _ in range(m))
    lay2 = decompose([layer_trace(tau_of(g), 2) for g in reps])
    lay3 = decompose([layer_trace(tau_of(g), 3) for g in reps])
    w2 = decompose([int(wedge_trace(tau_of(g), 2)) for g in reps])
    w3 = decompose([int(wedge_trace(tau_of(g), 3)) for g in reps])
    check(label(lay2) == ["std", "triv"], f"layer N=2 = triv + std (got {label(lay2)})")
    check(label(lay3) == ["triv"], f"layer N=3 = triv (got {label(lay3)})")
    check(label(w2) == ["sgn", "std"], f"Lambda^2 C^3 = std + sgn (got {label(w2)})")
    check(label(w3) == ["sgn"], f"Lambda^3 C^3 = sgn (got {label(w3)})")
    # (123) on e1^e3 via the compound matrix: column for {0,2}
    t123 = (1, 2, 0)  # 1->2, 2->3, 3->1 (0-based)
    P = perm_matrix(t123)
    subs = list(itertools.combinations(range(3), 2))
    col = {I: P.matrix_from_rows_and_columns(list(I), [0, 2]).det() for I in subs}
    check(col == {(0, 1): -1, (0, 2): 0, (1, 2): 0}, f"(123): e1^e3 -> -e1^e2 (got {col})")


def weyl_checks() -> None:
    """Proposition 3.8(c)."""
    W = WeylGroup(RootSystem(['A', 2]).ambient_space())
    check(int(W.order()) == 6, "|W(A2)| = 6")
    mats = sorted(tuple(tuple(int(x) for x in row) for row in w.matrix().rows()) for w in W)
    pms = sorted(tuple(tuple(int(x) for x in row) for row in perm_matrix(t).rows()) for t in PERMS)
    check(mats == pms, "W(A2) acts on the ambient space R^3 exactly by the 6 permutation matrices")
    gW = libgap.Group([libgap(w.matrix()) for w in W.gens()])
    check(libgap.IdGroup(gW) == libgap.IdGroup(libgap.SymmetricGroup(3)), "W(A2) = S3 (IdGroup)")
    # finite model of the normaliser of the diagonal torus: monomial matrices in SU(3) with entries in mu_6
    K = CyclotomicField(6)
    z = K.gen()
    mu6 = [z ** k for k in range(6)]
    mono = []
    for t in PERMS:
        for d in itertools.product(mu6, repeat=3):
            M = matrix(K, 3, 3)
            for j in range(3):
                M[t[j], j] = d[j]
            if M.det() == 1:
                mono.append(M)
    gN = libgap.Group([libgap(M) for M in mono])
    gT = libgap.Group([libgap(M) for M in mono if M.is_diagonal()])
    check(int(gN.Size()) == len(mono), "monomial mu_6 matrices of det 1 form a group")
    quo = libgap.FactorGroup(gN, gT)
    check(libgap.IdGroup(quo) == libgap.IdGroup(libgap.SymmetricGroup(3)), "N/T = S3 for the mu_6 model")
    # each monomial h induces a permutation of Born weights: diag(h w h^dagger) depends only on diag(w)
    R = PolynomialRing(K, ["w%d%d" % (i, j) for i in range(3) for j in range(3)])
    Wm = matrix(R, 3, 3, R.gens())
    def dagger(M: Any) -> Any:
        return M.apply_map(lambda x: x.conjugate()).transpose()
    ok = True
    induced = set()
    for h in mono:
        D = (h.change_ring(R) * Wm * dagger(h).change_ring(R)).diagonal()
        for i in range(3):
            if not (D[i].is_monomial() and D[i].degree() == 1 and D[i].coefficients() == [1]):
                ok = False
            v = D[i].variables()[0]
            name = str(v)
            if name[1] != name[2]:
                ok = False
        induced.add(tuple(str(D[i]) for i in range(3)))
    check(ok, "every monomial h in the model sends w_ii to some w_jj with coefficient 1")
    check(len(induced) == 6, f"the induced maps on Born weights are 6 permutations (got {len(induced)})")
    # converse, on exact non-monomial samples: rational rotations (Cayley transforms) mix in off-diagonal w_jk
    Rq = PolynomialRing(QQ, ["w%d%d" % (i, j) for i in range(3) for j in range(3)])
    Wq = matrix(Rq, 3, 3, Rq.gens())
    bad = 0
    count = 0
    for a, b, c in itertools.product([0, 1, 2, -1], repeat=3):
        if (a, b, c) == (0, 0, 0):
            continue
        A = matrix(QQ, [[0, a, b], [-a, 0, c], [-b, -c, 0]])
        I3 = matrix.identity(QQ, 3)
        O = (I3 - A) * (I3 + A).inverse()
        if sum(1 for x in O.list() if x != 0) == 3:
            continue  # monomial: skip
        count += 1
        D = (O.change_ring(Rq) * Wq * O.transpose().change_ring(Rq)).diagonal()
        offdiag = any(str(v)[1] != str(v)[2] for d in D for v in d.variables())
        if not offdiag:
            bad += 1
    check(count > 0 and bad == 0, f"{count} non-monomial rational rotations: none induces a map on Born weights")


def main() -> None:
    b3_checks()
    s3_modules()
    weyl_checks()
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
