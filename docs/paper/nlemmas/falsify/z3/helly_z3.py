"""Z3 checks of Theorem 2.16 (Helly bound) and Example 2.17 (interval chains) of the n-lemmas paper.

Theorem 2.16(a), encoded exactly for small (d, n).  Suppose convex A_1..A_n in R^d form an n-lemma.  Pick
p_i in the intersection of the A_j, j != i (condition (iii)).  Then A_i contains C_i = conv{p_j : j != i}, and the
C_i also form an n-lemma (p_i lies in every C_j, j != i), so it suffices that the hull family always meets.
By Farkas' lemma the LP {q = sum_j mu^i_j p_j, mu^i >= 0, sum_j mu^i_j = 1 (all i)} is infeasible iff there are
y_i in R^d, z_i in R with
    sum_i y_i = 0,    y_i . p_j + z_i >= 0  (j != i),    sum_i z_i < 0.                          (F)
So "no n-lemma of convex sets in R^d" <=> (F) is unsatisfiable.  (F) is invariant under relabelling indices,
affine changes of p (y_i -> A^T y_i, z_i -> z_i + y_i.t) and positive scaling of (y, z).  Hence WLOG either
p_0 = 0, p_k = e_k (k = 1..d) and sum z = -1, or the points lie in an affine subspace of dimension d' < d, in
which case (F) restricts to a certificate in R^{d'} with the same n (project y_i onto the subspace's
direction space).  So for each target (d, n) we refute the normalised (F) for every d' <= d with the same n.

Theorem 2.16(b): the half-space family is an n-lemma (LRA); SAT witnesses re-checked with Fractions.
Example 2.17: the interval-chain family is an n-lemma (LRA); SAT witnesses re-checked with Fractions.
"""
from __future__ import annotations

from fractions import Fraction as Fr

import z3

from zcommon import A, B, Q, Tally, conj, disj, distinct, find, finish, imp, neg, prove, refute, rsum, rval


def farkas(d: int, n: int, normalise: bool, tag: str) -> tuple[list[z3.BoolRef], list[list[z3.ArithRef]],
                                                             list[list[z3.ArithRef]], list[z3.ArithRef]]:
    p = [[A(z3.Real(f"{tag}p{j}_{c}")) for c in range(d)] for j in range(n)]
    y = [[A(z3.Real(f"{tag}y{i}_{c}")) for c in range(d)] for i in range(n)]
    z = [A(z3.Real(f"{tag}z{i}")) for i in range(n)]
    cs: list[z3.BoolRef] = []
    if normalise:
        for j in range(min(d + 1, n)):
            for c in range(d):
                cs.append(B(p[j][c] == (1 if (j >= 1 and c == j - 1) else 0)))
    for c in range(d):
        cs.append(B(rsum([y[i][c] for i in range(n)]) == 0))
    for i in range(n):
        for j in range(n):
            if j != i:
                cs.append(B(A(rsum([A(y[i][c] * p[j][c]) for c in range(d)]) + z[i]) >= 0))
    cs.append(B(rsum(z) == -1) if normalise else B(rsum(z) < 0))
    return cs, p, y, z


def frac(m: z3.ModelRef, e: z3.ArithRef) -> Fr:
    a, b = rval(m, e)
    return Fr(a, b)


def py_farkas(P: list[list[Fr]], Y: list[list[Fr]], Z: list[Fr]) -> bool:
    """Exact check of (F): sum_i y_i = 0, y_i . p_j + z_i >= 0 (j != i), sum_i z_i < 0."""
    n, d = len(P), len(P[0])
    okc = all(sum((Y[i][c] for i in range(n)), Fr(0)) == 0 for c in range(d))
    okc = okc and all(sum((Y[i][c] * P[j][c] for c in range(d)), Fr(0)) + Z[i] >= 0
                      for i in range(n) for j in range(n) if j != i)
    return okc and sum(Z, Fr(0)) < 0


def acc216b(v: list[z3.ArithRef], n: int) -> list[z3.BoolRef]:
    """Theorem 2.16(b): Acc_i = {x_i >= 1} (i < n), Acc_n = {sum x <= n - 2} in R^{n-1}."""
    return [B(v[c] >= 1) for c in range(len(v))] + [B(rsum(v) <= n - 2)]


def pacc216b(X: list[Fr], n: int) -> list[bool]:
    return [X[c] >= 1 for c in range(len(X))] + [sum(X, Fr(0)) <= n - 2]


def main() -> None:
    t = Tally("helly_z3: Theorem 2.16, Example 2.17")

    # ---- controls of the Python verifiers (d = 1, n = 2: p = (0, 1), y = (1, -1), z = (-1, 0) is a certificate)
    P0, Y0, Z0 = [[Fr(0)], [Fr(1)]], [[Fr(1)], [Fr(-1)]], [Fr(-1), Fr(0)]
    t.check(all([py_farkas(P0, Y0, Z0),
                 not py_farkas(P0, [[Fr(1)], [Fr(0)]], Z0),            # sum y != 0
                 not py_farkas(P0, [[Fr(0)], [Fr(0)]], Z0),            # y_0 . p_1 + z_0 < 0
                 not py_farkas(P0, Y0, [Fr(0), Fr(0)]),                # sum z = 0
                 not py_farkas(P0, [[Fr(-1)], [Fr(1)]], [Fr(1), Fr(-2)])]),  # y_1 . p_0 + z_1 < 0
            "control: py_farkas")
    t.check(all([pacc216b([Fr(1), Fr(1)], 3) == [True, True, False], pacc216b([Fr(0), Fr(1)], 3) == [False, True, True],
                 pacc216b([Fr(1), Fr(0)], 3) == [True, False, True]]), "control: pacc216b")

    # ---- Theorem 2.16(a) on the bound: d = 1, n = 3..6 ; d = 2, n = 4, 5 (and the degenerate subcases d' < d)
    targets = [(1, 3), (1, 4), (1, 5), (1, 6), (2, 4), (2, 5)]
    done: dict[tuple[int, int], bool] = {}
    for d, n in targets:
        ok = True
        for dp in range(0, d + 1):
            if (dp, n) not in done:
                cs, _, _, _ = farkas(dp, n, True, f"H{dp}_{n}_")
                done[(dp, n)] = refute(t, f"Thm 2.16(a) normalised Farkas system (F) UNSAT, d'={dp}, n={n}", cs, 300000)
            ok = ok and done[(dp, n)]
        t.check(ok, f"Thm 2.16(a): no {n}-lemma of convex sets in R^{d}")

    # ---- sharpness in the hull form: for n = d + 1 the system (F) is SAT; certificate re-checked exactly
    for d in range(1, 4):
        n = d + 1
        cs, p, y, z = farkas(d, n, True, f"S{d}_")
        m = find(t, f"Thm 2.16 hull family with n = d + 1 = {n}", cs)
        if m is None:
            t.check(False, f"Thm 2.16 python: Farkas certificate, d={d}, n={n}: no witness")
        else:
            P = [[frac(m, p[j][c]) for c in range(d)] for j in range(n)]
            Y = [[frac(m, y[i][c]) for c in range(d)] for i in range(n)]
            Z = [frac(m, z[i]) for i in range(n)]
            t.check(all([len(P) == n, len(P[0]) == d, py_farkas(P, Y, Z)]),
                    f"Thm 2.16 python: exact Farkas certificate of an empty hull intersection, d={d}, n={n}")

    # ---- Theorem 2.16(b): Acc_i = {x_i >= 1} (i < n), Acc_n = {sum x <= n - 2} in R^{n-1}; n = 2..14
    for n in range(2, 15):
        d = n - 1
        x = [A(z3.Real(f"hb{n}_{c}")) for c in range(d)]
        acc = acc216b(x, n)
        prove(t, f"Thm 2.16(b) all n sets have no common point, n={n}", neg(conj(acc)))
        for j in range(n):
            m = find(t, f"Thm 2.16(b) coatom {j}, n={n}", [acc[i] for i in range(n) if i != j])
            if m is None:
                t.check(False, f"Thm 2.16(b) python coatom {j}, n={n}: no witness")
            else:
                X = [frac(m, x[c]) for c in range(d)]
                pacc = pacc216b(X, n)
                t.check(all([len(acc) == n, len(pacc) == n, all(pacc[i] for i in range(n) if i != j)]),
                        f"Thm 2.16(b) python coatom {j}, n={n}")
            # the proof's explicit witness: (1,...,1) for j = n; x_j = 0, others 1 otherwise
            W = [Fr(1)] * d
            if j < d:
                W[j] = Fr(0)
            pw = pacc216b(W, n)
            zw = [z3.is_true(z3.simplify(e)) for e in acc216b([Q(w.numerator, w.denominator) for w in W], n)]
            t.check(all([len(pw) == n, zw == pw, all(pw[i] for i in range(n) if i != j), not pw[j]]),
                    f"Thm 2.16(b) proof witness misses exactly agent {j}, n={n}")
    # convexity of the half-spaces (nonlinear: t x + (1 - t) y), n = 2..5
    for n in range(2, 6):
        d = n - 1
        xa = [A(z3.Real(f"cx{n}_{c}")) for c in range(d)]
        xb = [A(z3.Real(f"cy{n}_{c}")) for c in range(d)]
        lam = A(z3.Real(f"cl{n}"))
        t.check(all([len(xa) == n - 1, len(xb) == n - 1, distinct(xa + xb + [lam])]),
                f"Thm 2.16(b) convexity variables n={n}")
        mix = [A(A(lam * xa[c]) + A(A(1 - lam) * xb[c])) for c in range(d)]
        aa, ab, am = acc216b(xa, n), acc216b(xb, n), acc216b(mix, n)
        prove(t, f"Thm 2.16(b) each Acc_i convex, n={n}",
              imp(conj([B(lam >= 0), B(lam <= 1)]), conj([imp(conj([aa[i], ab[i]]), am[i]) for i in range(n)])))

    # ---- Example 2.17: Acc_1 = [1.6, inf), Acc_k = (-inf, k - 0.6] u [k + 0.6, inf) (1 < k < n),
    # Acc_n = (-inf, n - 0.6]; n = 2..24
    def acc217(n: int, xv: z3.ArithRef) -> list[z3.BoolRef]:
        out = [B(xv >= Q(8, 5))]
        for k in range(2, n):
            out.append(disj([B(xv <= A(k - Q(3, 5))), B(xv >= A(k + Q(3, 5)))]))
        out.append(B(xv <= A(n - Q(3, 5))))
        return out

    def pacc217(n: int, v: Fr) -> list[bool]:
        return [v >= Fr(8, 5)] + [v <= k - Fr(3, 5) or v >= k + Fr(3, 5) for k in range(2, n)] + [v <= n - Fr(3, 5)]
    for n in range(2, 25):
        xv = A(z3.Real(f"e217_{n}"))
        acc = acc217(n, xv)
        prove(t, f"Ex 2.17 no common point, n={n}", neg(conj(acc)))
        for j in range(n):
            m = find(t, f"Ex 2.17 coatom {j + 1}, n={n}", [acc[i] for i in range(n) if i != j])
            if m is None:
                t.check(False, f"Ex 2.17 python coatom {j + 1}, n={n}: no witness")
            else:
                pv = pacc217(n, frac(m, xv))
                t.check(all([len(pv) == n, len(acc) == n, all(pv[i] for i in range(n) if i != j)]),
                        f"Ex 2.17 python coatom {j + 1}, n={n}")
            pj = pacc217(n, Fr(j + 1))  # the proof's witness: the point j lies only in the j-th complement
            zj = [z3.is_true(z3.simplify(e)) for e in acc217(n, Q(j + 1, 1))]
            # the endpoints j + 1 -/+ 3/5 (8/5 for Acc_1, n - 3/5 for Acc_n) are pinned: closed, and the two
            # encodings agree there
            bnd = [Fr(5 * (j + 1) - 3, 5), Fr(5 * (j + 1) + 3, 5)]
            zb = [[z3.is_true(z3.simplify(e)) for e in acc217(n, Q(v.numerator, v.denominator))] for v in bnd]
            pb = [pacc217(n, v) for v in bnd]
            mid_closed = pb[0][j] and pb[1][j] if 0 < j < n - 1 else True
            closed = all([pacc217(n, Fr(8, 5))[0], pacc217(n, Fr(5 * n - 3, 5))[n - 1], mid_closed])
            t.check(all([zj == pj, all(pj[i] for i in range(n) if i != j), not pj[j], zb == pb, closed]),
                    f"Ex 2.17 proof witness {j + 1}, n={n} (Z3 and Python encodings agree on it)")
        # each Acc_i is a union of at most two intervals (by construction); 1 < k < n gives exactly two
    finish(t, 871)


if __name__ == "__main__":
    main()
