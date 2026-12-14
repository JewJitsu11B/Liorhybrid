"""First fundamental theorem for right U(n) on M_n(C), and uniqueness of the closure (T2.1, T2.2).  Labels F1--F9, exact.

Setting.  J in M_n(C) with entries z_ij; w_ij stands for conj(z_ij) and is treated as an independent variable.
U(n) acts on the right, J -> J U, so z -> z U and w -> w conj(U).  A polynomial has bidegree (a, b) if it has
degree a in z and degree b in w.  G = J J^dagger has entries G_ik = sum_j z_ij w_kj.

Infinitesimal action.  For U = 1 + tA with A in u(n) (A^dagger = -A):  dz = z A,  dw = w conj(A) = -w A^T.
The vector field is R-linear in A; its C-linear extension to u(n) (x) C = gl(n,C) on the basis E_pq is
        D_pq = sum_i ( z_ip d/dz_iq  -  w_iq d/dw_ip ).
U(n) is connected, so a polynomial is U(n)-invariant iff every V_A (A in u(n)) kills it, iff every D_pq kills it
(the D_pq are complex combinations of the V_A and conversely).

F1  derivation formula: for each A in a real basis of u(n), the vector field V_A read off from
    dz = zA, dw = w conj(A) equals sum_pq A_pq D_pq (exact Gaussian rationals), n = 2, 3.
F2  sign / index sanity: every G_ik is killed by every D_pq; z_11 w_12 is not.  Group level: for an exact
    rational unitary U (Cayley transform), G(JU) = G(J) identically, and z_11 w_12 is not invariant.
F3  no unbalanced invariants: the kernel of all D_pq in bidegree (2,0), (0,2), (1,0), (0,1) is 0 (n = 2, 3).
F4  containment: every degree-d monomial in the G_ik, expanded in z, w, is killed by every D_pq.
F5  FFT dimension count: dim ker{D_pq} in bidegree (d,d) = rank of the degree-d G-monomials
    = C(n^2+d-1, d)   for (n,d) in {(2,1),(2,2),(2,3),(3,1),(3,2),(3,3)}.
    With F4 this proves  ker{D_pq} restricted to bidegree (d,d) = C[G_ik]_d.
    The last equality is the second fundamental theorem cross-check: J has n >= n columns, so the G_ik have
    no relations and C[G]_d has the dimension of degree-d polynomials on Herm(n) (real dim n^2),
    the Zariski closure of {JJ^dagger} = Herm_+(n) (rank <= n is no restriction).
F6  mutants (each must be killed, i.e. the FFT claim must FAIL for it):
    M1 left-action derivations  L_pq = sum_j (z_pj d/dz_qj - w_qj d/dw_pj)  (invariants of J -> UJ);
    M2 sign flip on the w part  sum_i (z_ip d/dz_iq + w_iq d/dw_ip).
    M2 changes the dimension (kernel 0).  M1 does NOT change the dimension (J -> J^T swaps left and right, so its
    kernel is C[J^dagger J]_d of the same size); it is killed by the containment test F4 instead.  So the dimension
    count alone does not pin down the space: F4 + F5 together are the test.
F7  T2.2 over Herm(n): R-linear L: Herm(n) -> Herm(n) with L(XH + HX^dagger) = X L(H) + L(H) X^dagger for X in a
    real basis {E_pq, iE_pq} of gl(n,C): solution space has dimension 1, spanned by id.  n = 3, 4.
F8  T2.2 over M_n(C): C-linear L: M_n(C) -> M_n(C), same equation, real and imaginary parts split, unknowns real:
    real solution dimension 2 (L = lambda id, lambda in C); adding "L maps Herm(n) to Herm(n)" leaves dimension 1
    (lambda real).  n = 3, 4.
F9  mutant for T2.2: replacing X^dagger by X^T on the right gives a different solution dimension.

Proof of T2.2 (from F3, F5 at d = 1).  Let X(J) be a quadratic map (each entry a real-quadratic polynomial in
J, J-bar) with X(JU) = X(J) for U in U(n) and X(gJ) = g X(J) g^dagger for g in GL(n,C).  Each entry is a sum of
bidegree (2,0), (1,1), (0,2) parts, each separately invariant (the center e^{it} acts on bidegree (a,b) by
e^{i(a-b)t}); by F3 only (1,1) survives, and by F5 (d = 1) it is a linear form in the G_ik.  So X(J) = L(JJ^dagger)
with L C-linear on M_n(C), and L(gGg^dagger) = g L(G) g^dagger on Herm_+(n), which spans M_n(C) over C.  As a
representation of GL(n,C), M_n(C) = C^n (x) conj(C^n) is irreducible (it is the outer tensor product of two
irreducibles for the complexification gl(n) + gl(n)), so by Schur L = lambda id.  If X is Hermitian-valued,
lambda = tr X(J)/tr(JJ^dagger) is real.  Hence X = lambda J J^dagger.  F7, F8 check the Schur step exactly.

All linear algebra is exact over Q (fractions.Fraction); complex numbers are Gaussian rationals.
Exit code 0 iff every check passes."""
import itertools
import sys
import time
from fractions import Fraction
from math import comb

import sympy as sp

T0 = time.time()
RES = []


def check(label, ok, text):
    RES.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + " :: " + text, flush=True)


# ---------------------------------------------------------------- exact sparse rank over Q

def rank_rows(rows):
    """Rank of a list of sparse rows {col: Fraction}.  Echelon with pivot = min column."""
    piv = {}
    r = 0
    for row in rows:
        row = {c: Fraction(v) for c, v in row.items() if v != 0}
        while row:
            c = min(row)
            if c in piv:
                f = row[c]
                for cc, vv in piv[c].items():
                    nv = row.get(cc, 0) - f * vv
                    if nv == 0:
                        row.pop(cc, None)
                    else:
                        row[cc] = nv
            else:
                inv = 1 / row[c]
                piv[c] = {cc: vv * inv for cc, vv in row.items()}
                r += 1
                break
    return r


# ---------------------------------------------------------------- variables and derivations

def zv(n, i, j):
    return i * n + j


def wv(n, i, j):
    return n * n + i * n + j


def monomials(nvars, deg):
    """Exponent tuples of total degree deg in nvars variables."""
    out = []
    for c in itertools.combinations_with_replacement(range(nvars), deg):
        e = [0] * nvars
        for v in c:
            e[v] += 1
        out.append(tuple(e))
    return out


def bidegree_monomials(n, a, b):
    N = n * n
    zs = monomials(N, a)
    ws = monomials(N, b)
    return [z + w for z in zs for w in ws]


def apply_der(der, poly):
    """der: list of (coef, src, tgt) meaning coef * x_src d/dx_tgt.  poly: {exp tuple: coef}."""
    out = {}
    for m, c in poly.items():
        for (k, s, t) in der:
            e = m[t]
            if e == 0:
                continue
            mm = list(m)
            mm[t] -= 1
            mm[s] += 1
            mm = tuple(mm)
            out[mm] = out.get(mm, 0) + k * c * e
    return {m: c for m, c in out.items() if c != 0}


def right_ders(n):
    """D_pq = sum_i (z_ip d/dz_iq - w_iq d/dw_ip)."""
    D = {}
    for p in range(n):
        for q in range(n):
            D[(p, q)] = [(1, zv(n, i, p), zv(n, i, q)) for i in range(n)] + \
                        [(-1, wv(n, i, q), wv(n, i, p)) for i in range(n)]
    return D


def left_ders(n):
    """Mutant M1: L_pq = sum_j (z_pj d/dz_qj - w_qj d/dw_pj)  (left action J -> UJ)."""
    D = {}
    for p in range(n):
        for q in range(n):
            D[(p, q)] = [(1, zv(n, p, j), zv(n, q, j)) for j in range(n)] + \
                        [(-1, wv(n, q, j), wv(n, p, j)) for j in range(n)]
    return D


def flipped_ders(n):
    """Mutant M2: sign of the w part flipped."""
    D = {}
    for p in range(n):
        for q in range(n):
            D[(p, q)] = [(1, zv(n, i, p), zv(n, i, q)) for i in range(n)] + \
                        [(1, wv(n, i, q), wv(n, i, p)) for i in range(n)]
    return D


def kernel_dim(ders, cols):
    """dim of the common kernel of the derivations on span(cols).  Block-diagonalised exactly by connected
    components of the column graph (two columns joined if they hit a common row)."""
    idx = {m: k for k, m in enumerate(cols)}
    parent = list(range(len(cols)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rowmap = {}  # (der key, out monomial) -> {col: coef}
    for k, m in enumerate(cols):
        for dk, der in ders.items():
            img = apply_der(der, {m: 1})
            for mm, c in img.items():
                rowmap.setdefault((dk, mm), {})[k] = c
    for row in rowmap.values():
        ks = list(row)
        for k in ks[1:]:
            a, b = find(ks[0]), find(k)
            if a != b:
                parent[a] = b
    comp_rows = {}
    for row in rowmap.values():
        comp_rows.setdefault(find(next(iter(row))), []).append(row)
    comp_size = {}
    for k in range(len(cols)):
        r = find(k)
        comp_size[r] = comp_size.get(r, 0) + 1
    ker = 0
    for r, sz in comp_size.items():
        ker += sz - rank_rows(comp_rows.get(r, []))
    return ker


def poly_mul(p, q):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            m = tuple(a + b for a, b in zip(m1, m2))
            out[m] = out.get(m, 0) + c1 * c2
    return {m: c for m, c in out.items() if c != 0}


def G_entry(n, i, k):
    p = {}
    for j in range(n):
        e = [0] * (2 * n * n)
        e[zv(n, i, j)] += 1
        e[wv(n, k, j)] += 1
        p[tuple(e)] = 1
    return p


def G_monomials(n, d):
    pairs = [(i, k) for i in range(n) for k in range(n)]
    Gs = {pk: G_entry(n, *pk) for pk in pairs}
    out = []
    for c in itertools.combinations_with_replacement(pairs, d):
        p = {tuple([0] * (2 * n * n)): 1}
        for pk in c:
            p = poly_mul(p, Gs[pk])
        out.append(p)
    return out


def poly_rank(polys):
    keys = {}
    rows = []
    for p in polys:
        rows.append({keys.setdefault(m, len(keys)): c for m, c in p.items()})
    return rank_rows(rows)


# ---------------------------------------------------------------- Gaussian rationals

class GQ:
    __slots__ = ("re", "im")

    def __init__(self, re=0, im=0):
        self.re = Fraction(re)
        self.im = Fraction(im)

    def __add__(s, o):
        o = o if isinstance(o, GQ) else GQ(o)
        return GQ(s.re + o.re, s.im + o.im)

    __radd__ = __add__

    def __neg__(s):
        return GQ(-s.re, -s.im)

    def __sub__(s, o):
        return s + (-(o if isinstance(o, GQ) else GQ(o)))

    def __mul__(s, o):
        o = o if isinstance(o, GQ) else GQ(o)
        return GQ(s.re * o.re - s.im * o.im, s.re * o.im + s.im * o.re)

    __rmul__ = __mul__

    def conj(s):
        return GQ(s.re, -s.im)

    def iszero(s):
        return s.re == 0 and s.im == 0

    def __eq__(s, o):
        o = o if isinstance(o, GQ) else GQ(o)
        return s.re == o.re and s.im == o.im


def unit(n, p, q, c=GQ(1)):
    M = [[GQ() for _ in range(n)] for _ in range(n)]
    M[p][q] = c
    return M


def madd(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A))] for i in range(len(A))]


def msub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A))] for i in range(len(A))]


def mmul(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), GQ()) for j in range(n)] for i in range(n)]


def mdag(A):
    n = len(A)
    return [[A[j][i].conj() for j in range(n)] for i in range(n)]


def mT(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def un_basis(n):
    """Real basis of u(n)."""
    B = []
    for p in range(n):
        B.append(unit(n, p, p, GQ(0, 1)))
    for p in range(n):
        for q in range(p + 1, n):
            B.append(msub(unit(n, p, q), unit(n, q, p)))
            B.append(madd(unit(n, p, q, GQ(0, 1)), unit(n, q, p, GQ(0, 1))))
    return B


def gl_real_basis(n):
    return [unit(n, p, q, c) for p in range(n) for q in range(n) for c in (GQ(1), GQ(0, 1))]


# ================================================================ F1 derivation formula
for n in (2, 3):
    ok = True
    for A in un_basis(n):
        # skew-Hermitian check
        ok &= all((A[i][j] + A[j][i].conj()).iszero() for i in range(n) for j in range(n))
        # V_A: coefficient of x_src d/dx_tgt
        V = {}
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    if not A[k][j].iszero():
                        key = (zv(n, i, k), zv(n, i, j))
                        V[key] = V.get(key, GQ()) + A[k][j]
                        key = (wv(n, i, k), wv(n, i, j))
                        V[key] = V.get(key, GQ()) + A[k][j].conj()
        W = {}
        for (p, q), der in right_ders(n).items():
            if A[p][q].iszero():
                continue
            for (c, s, t) in der:
                W[(s, t)] = W.get((s, t), GQ()) + A[p][q] * c
        keys = set(V) | set(W)
        ok &= all(V.get(k, GQ()) == W.get(k, GQ()) for k in keys)
    check("F1", ok, "n=%d: V_A (dz = zA, dw = w conj A) = sum A_pq D_pq for all %d real basis elements of u(n)"
          % (n, n * n))

# ================================================================ F2 sign / index sanity
for n in (2, 3):
    D = right_ders(n)
    ok = all(apply_der(der, G_entry(n, i, k)) == {} for der in D.values() for i in range(n) for k in range(n))
    e = [0] * (2 * n * n)
    e[zv(n, 0, 0)] += 1
    e[wv(n, 0, 1)] += 1
    bad = {tuple(e): 1}
    nz = sum(1 for der in D.values() if apply_der(der, bad))
    check("F2", ok and nz > 0,
          "n=%d: all %d G_ik killed by all %d D_pq; z_11 w_12 not killed (%d of %d D_pq act nontrivially)"
          % (n, n * n, n * n, nz, n * n))

# group level, sympy, n = 2 and 3, Cayley unitary of a rational skew-Hermitian matrix
I = sp.I
for n in (2, 3):
    Z = sp.Matrix(n, n, lambda i, j: sp.Symbol("z%d%d" % (i, j)))
    Wm = sp.Matrix(n, n, lambda i, j: sp.Symbol("w%d%d" % (i, j)))
    vals = [sp.Rational(1, 2), sp.Rational(-2, 3), sp.Rational(3, 5), sp.Rational(1, 7), sp.Rational(-4, 3),
            sp.Rational(5, 2)]
    H = sp.zeros(n, n)
    t = 0
    for i in range(n):
        for j in range(i, n):
            if i == j:
                H[i, i] = vals[t % 6]
            else:
                H[i, j] = vals[t % 6] + I * vals[(t + 1) % 6]
                H[j, i] = sp.conjugate(H[i, j])
            t += 1
    A = I * H
    U = (sp.eye(n) - A) * (sp.eye(n) + A).inv()
    U = U.applyfunc(sp.simplify)
    unit_ok = (U * U.H - sp.eye(n)).applyfunc(sp.simplify) == sp.zeros(n, n)
    Zt = Z * U
    Wt = Wm * U.conjugate()
    G0 = Z * Wm.T
    G1 = Zt * Wt.T
    inv_ok = all(sp.expand(G1[i, k] - G0[i, k]) == 0 for i in range(n) for k in range(n))
    bad_ok = sp.expand(Zt[0, 0] * Wt[0, 1] - Z[0, 0] * Wm[0, 1]) != 0
    check("F2", unit_ok and inv_ok and bad_ok,
          "n=%d group level: U Cayley-unitary exactly; G(JU) = G(J); z_11 w_12 moved by U" % n)

# ================================================================ F3 unbalanced bidegrees
for n in (2, 3):
    D = right_ders(n)
    dims = {}
    for (a, b) in ((1, 0), (0, 1), (2, 0), (0, 2)):
        dims[(a, b)] = kernel_dim(D, bidegree_monomials(n, a, b))
    check("F3", all(v == 0 for v in dims.values()),
          "n=%d: invariant dims in bidegrees %s" % (n, ", ".join("(%d,%d)->%d" % (k + (v,)) for k, v in dims.items())))

# ================================================================ F4, F5 FFT
CASES = [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]
SUMMARY = []
for (n, d) in CASES:
    t1 = time.time()
    D = right_ders(n)
    Gm = G_monomials(n, d)
    contain = all(apply_der(der, p) == {} for p in Gm for der in D.values())
    check("F4", contain, "n=%d d=%d: all %d G-monomials killed by all %d D_pq" % (n, d, len(Gm), len(D)))
    cols = bidegree_monomials(n, d, d)
    kd = kernel_dim(D, cols)
    gr = poly_rank(Gm)
    expect = comb(n * n + d - 1, d)
    check("F5", kd == gr == expect,
          "n=%d d=%d: unknowns %d, dim ker{D_pq} = %d, rank C[G]_d = %d, expected C(n^2+d-1,d) = %d  [%.1fs]"
          % (n, d, len(cols), kd, gr, expect, time.time() - t1))
    SUMMARY.append((n, d, len(cols), kd, gr, expect))

# ================================================================ F6 mutants
for (n, d) in [(2, 1), (2, 2), (3, 1), (3, 2)]:
    Gm = G_monomials(n, d)
    gr = comb(n * n + d - 1, d)
    cols = bidegree_monomials(n, d, d)
    for name, ders in (("M1 left", left_ders(n)), ("M2 w-sign", flipped_ders(n))):
        kd = kernel_dim(ders, cols)
        contain = all(apply_der(der, p) == {} for p in Gm for der in ders.values())
        claim_holds = contain and kd == gr
        check("F6", not claim_holds,
              "n=%d d=%d mutant %s killed: dim ker = %d (vs %d), G-monomials contained in kernel: %s"
              % (n, d, name, kd, gr, contain))

# ================================================================ F7 T2.2 over Herm(n)


def herm_basis(n):
    B = []
    for r in range(n):
        B.append(unit(n, r, r))
    for r in range(n):
        for s in range(r + 1, n):
            B.append(madd(unit(n, r, s), unit(n, s, r)))
            B.append(madd(unit(n, r, s, GQ(0, 1)), unit(n, s, r, GQ(0, -1))))
    return B


def herm_coords(M):
    n = len(M)
    assert all((M[i][j] - M[j][i].conj()).iszero() for i in range(n) for j in range(n))
    c = [M[r][r].re for r in range(n)]
    for r in range(n):
        for s in range(r + 1, n):
            c += [M[r][s].re, M[r][s].im]
    return c


def t22_herm(n, mutant=False):
    B = herm_basis(n)
    N = len(B)

    def var(j, m):
        return j * N + m

    rows = []
    for X in gl_real_basis(n):
        Xr = mT(X) if mutant else mdag(X)
        nu = []
        for m in range(N):
            M = madd(mmul(X, B[m]), mmul(B[m], Xr))
            if mutant:
                # X H + H X^T need not be Hermitian; split into Hermitian coordinates of its Hermitian part and
                # anti-Hermitian part (the mutant equation is then imposed on both)
                nu.append(M)
            else:
                nu.append(herm_coords(M))
        for k in range(N):
            if not mutant:
                mu = nu[k]
                for l in range(N):
                    row = {}
                    for j in range(N):
                        if mu[j] != 0:
                            row[var(j, l)] = row.get(var(j, l), 0) + mu[j]
                    for m in range(N):
                        if nu[m][l] != 0:
                            row[var(k, m)] = row.get(var(k, m), 0) - nu[m][l]
                    rows.append(row)
            else:
                # L extended R-linearly to M_n(C) = Herm + i Herm; equation L(M_k) = sum_m t_km M_m entrywise
                Mk = nu[k]
                Hp = [[(Mk[i][j] + Mk[j][i].conj()) * GQ(Fraction(1, 2)) for j in range(n)] for i in range(n)]
                Ap = [[(Mk[i][j] - Mk[j][i].conj()) * GQ(0, Fraction(-1, 2)) for j in range(n)] for i in range(n)]
                mu1, mu2 = herm_coords(Hp), herm_coords(Ap)
                # L(Mk) = L(Hp) + i L(Ap): entry (a,b) real/imag as linear forms
                for a in range(n):
                    for b in range(n):
                        for part in ("re", "im"):
                            row = {}
                            for j in range(N):
                                for l in range(N):
                                    Hl = B[l][a][b]
                                    # mu1_j t_jl H_l + i mu2_j t_jl H_l
                                    v = GQ(mu1[j]) * Hl + GQ(0, mu2[j]) * Hl
                                    vv = getattr(v, part)
                                    if vv != 0:
                                        row[var(j, l)] = row.get(var(j, l), 0) + vv
                            for m in range(N):
                                vv = getattr(nu[m][a][b], part)
                                if vv != 0:
                                    row[var(k, m)] = row.get(var(k, m), 0) - vv
                            rows.append(row)
    nunk = N * N
    r = rank_rows(rows)
    # identity is a solution?
    ident = {var(j, j): 1 for j in range(N)}
    id_ok = all(sum(c * ident.get(v, 0) for v, c in row.items()) == 0 for row in rows)
    return nunk, nunk - r, id_ok


for n in (3, 4):
    t1 = time.time()
    nunk, nd, id_ok = t22_herm(n)
    check("F7", nd == 1 and id_ok,
          "n=%d: R-linear L on Herm(n), %d real unknowns: solution dim %d, id is a solution: %s  [%.1fs]"
          % (n, nunk, nd, id_ok, time.time() - t1))

# ================================================================ F8 T2.2 over M_n(C)


def t22_complex(n, herm=False, mutant=False):
    """Complex unknowns c_{rs,ab} = L(E_rs)_ab = x + i y; real unknowns x, y."""
    n2 = n * n

    def cv(r, s, a, b):
        return ((r * n + s) * n + a) * n + b

    def xv(c):
        return 2 * c

    def yv(c):
        return 2 * c + 1

    def L_of(M):
        """C-linear form of L(M): matrix of {complex var: GQ coef}."""
        out = [[{} for _ in range(n)] for _ in range(n)]
        for r in range(n):
            for s in range(n):
                g = M[r][s]
                if g.iszero():
                    continue
                for a in range(n):
                    for b in range(n):
                        out[a][b][cv(r, s, a, b)] = out[a][b].get(cv(r, s, a, b), GQ()) + g
        return out

    def split(form):
        re, im = {}, {}
        for c, al in form.items():
            # al * (x + i y) = (a x - b y) + i (b x + a y)
            for d_, v_ in ((re, {xv(c): al.re, yv(c): -al.im}), (im, {xv(c): al.im, yv(c): al.re})):
                for k, v in v_.items():
                    if v != 0:
                        d_[k] = d_.get(k, 0) + v
        return [re, im]

    rows = []
    for X in gl_real_basis(n):
        Xr = mT(X) if mutant else mdag(X)
        for r in range(n):
            for s in range(n):
                E = unit(n, r, s)
                lhs = L_of(madd(mmul(X, E), mmul(E, Xr)))
                LE = [[{cv(r, s, a, b): GQ(1)} for b in range(n)] for a in range(n)]
                for a in range(n):
                    for b in range(n):
                        f = dict(lhs[a][b])
                        for k in range(n):
                            # (X LE)_ab = X_ak LE_kb ; (LE Xr)_ab = LE_ak Xr_kb
                            if not X[a][k].iszero():
                                c = cv(r, s, k, b)
                                f[c] = f.get(c, GQ()) - X[a][k]
                            if not Xr[k][b].iszero():
                                c = cv(r, s, a, k)
                                f[c] = f.get(c, GQ()) - Xr[k][b]
                        rows += split(f)
    if herm:
        for H in herm_basis(n):
            LH = L_of(H)
            for a in range(n):
                for b in range(n):
                    re1, im1 = split(LH[a][b])
                    re2, im2 = split(LH[b][a])
                    # L(H)_ab - conj(L(H)_ba) = 0  <=>  re1 - re2 = 0 and im1 + im2 = 0
                    rre = dict(re1)
                    for k, v in re2.items():
                        rre[k] = rre.get(k, 0) - v
                    rim = dict(im1)
                    for k, v in im2.items():
                        rim[k] = rim.get(k, 0) + v
                    rows += [rre, rim]
    nunk = 2 * n2 * n2
    r = rank_rows(rows)
    ident = {}
    for r_ in range(n):
        for s in range(n):
            ident[xv(cv(r_, s, r_, s))] = 1
    id_ok = all(sum(c * ident.get(v, 0) for v, c in row.items()) == 0 for row in rows)
    return nunk, nunk - r, id_ok


for n in (3, 4):
    t1 = time.time()
    nunk, nd, id_ok = t22_complex(n)
    nunk2, ndh, id_ok2 = t22_complex(n, herm=True)
    check("F8", nd == 2 and ndh == 1 and id_ok and id_ok2,
          "n=%d: C-linear L on M_n(C), %d real unknowns: real solution dim %d (lambda in C); with Hermitian output: %d"
          " (lambda real); id a solution: %s  [%.1fs]" % (n, nunk, nd, ndh, id_ok and id_ok2, time.time() - t1))

# ================================================================ F9 mutant for T2.2
for n in (3,):
    _, ndm, _ = t22_complex(n, mutant=True)
    _, nd, _ = t22_complex(n)
    _, ndhm, idm = t22_herm(n, mutant=True)
    check("F9", ndm != nd and ndhm != 1,
          "n=%d: X^dagger -> X^T mutant: C-linear solution dim %d (vs %d), Herm-version solution dim %d (vs 1)"
          % (n, ndm, nd, ndhm))

print("\nSummary (n, d, unknowns, dim ker, rank C[G]_d, C(n^2+d-1,d)):")
for s in SUMMARY:
    print("  n=%d d=%d  unknowns %6d  ker %4d  rankG %4d  expected %4d" % s)
print("run time %.1fs" % (time.time() - T0))
print("\nPASS %d / FAIL %d" % (sum(RES), len(RES) - sum(RES)))
sys.exit(0 if all(RES) else 1)
