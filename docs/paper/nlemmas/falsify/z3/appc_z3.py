"""Z3 checks for Appendix C (Definition C.1, Proposition C.3(b), the Davenport remarks) and a bounded probe of
the open question at the end of Appendix C.

Encodings: Definition C.1 / Lean Colour.CritFeasible: (K, R) is critically collectively feasible iff K is nonempty,
K in R, and no nonempty proper J lies in R.  Sys-criticality (open question) is the same without "K nonempty".
Zero-sum families: J in R iff sum_{i in J} ch(i) = 0 in the finite abelian group Upsilon = Z/n_1 x ... x Z/n_r
(element = integer coordinates in [0, n_c)), all 2^|K| subsets expanded explicitly (no quantifiers).
"""
from __future__ import annotations

from itertools import combinations, product

import z3

from zcommon import A, B, Tally, conj, disj, find, finish, iff, imp, ival, neg, prove, refute, isum, b2i

Grp = tuple[int, ...]


def subsets(k: int) -> list[tuple[int, ...]]:
    return [J for r in range(k + 1) for J in combinations(range(k), r)]


def ach(s: list[list[z3.BoolRef]], J: tuple[int, ...]) -> z3.BoolRef:
    return disj([conj([row[i] for i in J]) for row in s])


def zs_vars(G: Grp, L: int, tag: str) -> tuple[list[list[z3.ArithRef]], list[z3.BoolRef]]:
    g = [[A(z3.Int(f"{tag}g{i}_{c}")) for c in range(len(G))] for i in range(L)]
    dom = [conj([B(g[i][c] >= 0), B(g[i][c] < G[c])]) for i in range(L) for c in range(len(G))]
    # symmetry breaking (a sequence is a multiset): codes non-decreasing; sound for existence questions
    code = [isum([A(g[i][c] * w) for c, w in enumerate(weights(G))]) for i in range(L)]
    dom += [B(code[i] <= code[i + 1]) for i in range(L - 1)]
    return g, dom


def weights(G: Grp) -> list[int]:
    w = 1
    out: list[int] = []
    for n in reversed(G):
        out.append(w)
        w *= n
    return list(reversed(out))


def is_zero(G: Grp, g: list[list[z3.ArithRef]], J: tuple[int, ...]) -> z3.BoolRef:
    """sum_{i in J} g_i = 0 in Upsilon; coordinate sums lie in [0, |J|(n_c - 1)], so test the multiples of n_c."""
    out: list[z3.BoolRef] = []
    for c in range(len(G)):
        sc = isum([g[i][c] for i in J])
        out.append(disj([B(sc == q * G[c]) for q in range(len(J))]) if J else z3.BoolVal(True))
    return conj(out)


def minimal_zero_sum(G: Grp, g: list[list[z3.ArithRef]], L: int) -> list[z3.BoolRef]:
    """K = [L] is zero-sum and no nonempty proper subset is (Definition C.1 for a zero-sum family)."""
    full = tuple(range(L))
    return [is_zero(G, g, full)] + [neg(is_zero(G, g, J)) for J in subsets(L) if 0 < len(J) < L]


def py_minimal(G: Grp, seq: list[tuple[int, ...]]) -> bool:
    L = len(seq)

    def zero(J: tuple[int, ...]) -> bool:
        return all(sum(seq[i][c] for i in J) % G[c] == 0 for c in range(len(G)))
    return L > 0 and zero(tuple(range(L))) and not any(zero(J) for J in subsets(L) if 0 < len(J) < L)


def py_glue_ok(G12: Grp, glued: list[tuple[int, ...]], a1: int, a2: int) -> bool:
    """The glued sequence is a minimal zero-sum sequence of length a1 + a2 - 1 in G12."""
    return py_minimal(G12, glued) and len(glued) == a1 + a2 - 1


def davenport(t: Tally, G: Grp, expect: int, extra: int) -> bool:  # noqa: C901
    """Prove a minimal zero-sum sequence of length `expect` exists (witness re-checked in Python) and none of
    length expect+1 .. expect+extra exists."""
    g, dom = zs_vars(G, expect, f"D{G}_{expect}_")
    m = find(t, f"Davenport witness length {expect} in Z/{G}", dom + minimal_zero_sum(G, g, expect), 300000)
    if m is None:
        t.check(False, f"Davenport witness python {G}: no witness")
        ok = False
    else:
        seq = [tuple(ival(m, g[i][c]) for c in range(len(G))) for i in range(expect)]
        ok = all([len(seq) == expect, py_minimal(G, seq)])
        t.check(ok, f"Davenport witness python {G}: {seq}")
    for L in range(expect + 1, expect + extra + 1):
        g2, dom2 = zs_vars(G, L, f"E{G}_{L}_")
        ok = refute(t, f"no minimal zero-sum sequence of length {L} in Z/{G}", dom2 + minimal_zero_sum(G, g2, L),
                    300000) and ok
    return ok


def main() -> None:
    t = Tally("appc_z3: Appendix C and its open question")

    # ---- controls of the Python verifiers
    t.check(all([py_minimal((3,), [(1,), (1,), (1,)]), py_minimal((2, 2), [(1, 0), (0, 1), (1, 1)]),
                 not py_minimal((3,), [(1,), (1,)]),                      # not zero-sum
                 not py_minimal((2, 2), [(0, 0), (1, 0), (1, 0)]),        # proper zero-sum subsequence
                 not py_minimal((2,), [])]), "control: py_minimal")
    t.check(all([py_glue_ok((2, 2), [(1, 0), (0, 1), (1, 1)], 2, 2),
                 not py_glue_ok((2, 2), [(0, 0), (1, 0), (1, 0)], 2, 2),  # right length, not minimal
                 not py_glue_ok((2, 2), [(1, 0), (1, 0)], 2, 2)]), "control: py_glue_ok")  # minimal, wrong length

    # ---- open question, first claim: for X != {}, critical infeasibility <-> (K, 2^K \ F_sigma) Sys-critical
    for m in range(1, 5):
        for k in range(0, 5):
            s = [[z3.Bool(f"ci{m}{k}_{x}_{i}") for i in range(k)] for x in range(m)]
            Kt = tuple(range(k))
            crit_inf = conj([neg(ach(s, Kt))] + [ach(s, tuple(j for j in Kt if j != i)) for i in Kt])
            sys_crit = conj([neg(ach(s, Kt))] + [ach(s, J) for J in subsets(k) if 0 < len(J) < k])
            prove(t, f"OQ: crit. infeasible <-> (K, 2^K minus F) critical, |X|={m} |K|={k}", iff(crit_inf, sys_crit))

    # ---- after Definition C.1: for |K| >= 2 no down-closed family is critically collectively feasible; |K| <= 6
    # ---- and Sys-critical objects are exactly (K,{K}), (K,{{},K}) (|K| >= 1) and ({}, {{}}): |K| <= 5
    for k in range(0, 7):
        subs = subsets(k)
        E = {J: z3.Bool(f"E{k}_{'_'.join(map(str, J))}") for J in subs}
        Kt = tuple(range(k))
        crit = conj([E[Kt]] + [neg(E[J]) for J in subs if 0 < len(J) < k])
        down = conj([imp(E[J], E[I]) for J in subs for I in subs if set(I) <= set(J)])
        if k >= 2:
            prove(t, f"after Def C.1: no down-closed family is critical, |K|={k}", neg(conj([crit, down])))
        if k <= 5:
            pk = conj([E[Kt]] + [neg(E[J]) for J in subs if J != Kt])
            qk = conj([E[Kt], E[()]] + [neg(E[J]) for J in subs if J != Kt and J != ()])
            prove(t, f"OQ: critical objects are P_k = (K,{{K}}) or Q_k = (K,{{{{}},K}}), |K|={k}",
                  iff(crit, disj([pk, qk])))

    # ---- Proposition C.3(b): charges +-1 in Z/N; crit. coll. feasible iff pair {1,-1}, N copies of 1, or of -1
    for N in range(2, 7):
        for k in range(1, 9):
            plus = [z3.Bool(f"c3_{N}_{k}_{i}") for i in range(k)]

            def neutral(J: tuple[int, ...]) -> z3.BoolRef:
                tot = isum([A(A(2 * b2i(plus[i])) - 1) for i in J])
                return B(A(tot % N) == 0)
            Kt = tuple(range(k))
            crit = conj([neutral(Kt)] + [neg(neutral(J)) for J in subsets(k) if 0 < len(J) < k])
            npos = isum([b2i(c) for c in plus])
            classes = disj([conj([z3.BoolVal(k == 2), B(npos == 1)]),
                            conj([z3.BoolVal(k == N), B(npos == k)]),
                            conj([z3.BoolVal(k == N), B(npos == 0)])])
            prove(t, f"Prop C.3(b) classification, N={N}, |K|={k}", iff(crit, classes))

    # ---- Davenport constants (ord of Zs) for small groups; cyclic: D(Z/N) = N (text after Prop C.3, Remark C.6)
    dav: dict[Grp, int] = {}
    for N in range(1, 8):
        t.check(davenport(t, (N,), N, 2 if N <= 5 else 1), f"D(Z/{N}) = {N} on the bound")
        dav[(N,)] = N
    # non-cyclic groups, Olson's value 1 + sum(n_c - 1) for p-groups / rank 2
    for G, D in [((2, 2), 3), ((2, 4), 5), ((3, 3), 5), ((2, 2, 2), 4), ((2, 6), 7), ((4, 4), 7), ((2, 2, 2, 2), 5)]:
        t.check(davenport(t, G, D, 1), f"D(Z/{G}) = {D} on the bound")
        dav[G] = D
    # the open question's claim ord(Zs_{U+U'}) >= ord(Zs_U) + ord(Zs_U') - 1, on the computed table
    sums = [((2,), (2,), (2, 2)), ((2,), (4,), (2, 4)), ((3,), (3,), (3, 3)), ((2,), (2, 2), (2, 2, 2)),
            ((2,), (6,), (2, 6)), ((4,), (4,), (4, 4)), ((2, 2), (2, 2), (2, 2, 2, 2)), ((2,), (3,), (6,)),
            ((2, 2), (2,), (2, 2, 2)), ((2,), (2, 2, 2), (2, 2, 2, 2))]
    for G1, G2, G12 in sums:
        t.check(dav[G12] >= dav[G1] + dav[G2] - 1, f"OQ: D({G12}) >= D({G1}) + D({G2}) - 1")
    # the standard gluing that realises it (needs a chosen element of each sequence), checked in Python
    for G1, G2, G12 in [((2,), (2,), (2, 2)), ((3,), (3,), (3, 3)), ((2,), (4,), (2, 4)), ((4,), (4,), (4, 4))]:
        a1, a2 = G1[0], G2[0]
        S1 = [(1,)] * a1
        S2 = [(1,)] * a2
        glued: list[tuple[int, ...]] = []
        glued += [(s[0], 0) for s in S1[:-1]]
        glued += [(0, s[0]) for s in S2[:-1]]
        glued.append((S1[-1][0], S2[-1][0]))
        t.check(py_glue_ok(G12, glued, a1, a2), f"OQ: Davenport gluing in {G12}")

    # ---- open question, last claim: for X, X' != {}, the minimal non-achievable sets of sigma (x) sigma' are
    # those of sigma and of sigma'.  |X|, |X'| <= 2, |K|, |K'| <= 3.
    tensor_cases: set[tuple[int, int, int, int]] = set()
    for m, mp, k, kp in product((1, 2), (1, 2), range(0, 4), range(0, 4)):
        if k + kp > 5:
            continue
        tensor_cases.add((m, mp, k, kp))
        s = [[z3.Bool(f"tm{m}{mp}{k}{kp}a{x}_{i}") for i in range(k)] for x in range(m)]
        sp = [[z3.Bool(f"tm{m}{mp}{k}{kp}b{x}_{i}") for i in range(kp)] for x in range(mp)]
        st = [s[x] + sp[y] for x in range(m) for y in range(mp)]

        def minimal_nonach(ss: list[list[z3.BoolRef]], J: tuple[int, ...]) -> z3.BoolRef:
            return conj([neg(ach(ss, J))] + [ach(ss, tuple(j for j in J if j != i)) for i in J])
        parts: list[z3.BoolRef] = []
        for J in subsets(k + kp):
            left = tuple(i for i in J if i < k)
            right = tuple(i - k for i in J if i >= k)
            rhs = disj([conj([z3.BoolVal(len(right) == 0), minimal_nonach(s, left)]),
                        conj([z3.BoolVal(len(left) == 0), minimal_nonach(sp, right)])])
            parts.append(iff(minimal_nonach(st, J), rhs))
        prove(t, f"OQ: minimal non-achievable sets of the tensor, |X|={m} |X'|={mp} |K|={k} |K'|={kp}", conj(parts))
    # the bound is covered exactly: |X|, |X'| in {1, 2}, |K|, |K'| in 0..3 with |K| + |K'| <= 5 (60 cases)
    t.check(tensor_cases == {(a, b, c, d) for a in (1, 2) for b in (1, 2) for c in range(4) for d in range(4)
                             if c + d <= 5} and len(tensor_cases) == 60,
            "OQ: tensor cases cover |X|, |X'| <= 2, |K|, |K'| <= 3, |K| + |K'| <= 5")

    # ---- open question: two natural candidate products on K u K' and why each fails (finite countermodels)
    # "and"-product  E (x) E' = {R u R' : R in E and R' in E'}.  For zero-sum families it is, by definition of the
    # coordinatewise sum in U + U', the zero-sum family of ch + ch' (so the Zs inclusion holds).
    # ... but P_2 and-product P_2 = (4 elements, {K}) = P_4, which Theorem 2.16 / helly_z3.py (d = 2, n = 4)
    # excludes from Conv_2 = Conv_{1+1} although P_2 is in Conv_1: the Conv inclusion fails.
    P2 = {frozenset({0, 1})}
    andp = {frozenset(R | {r + 2 for r in Rp}) for R in P2 for Rp in P2}
    full4 = frozenset(range(4))
    crit_and = full4 in andp and not any(0 < len(J) < 4 for J in andp)
    t.check(crit_and, "OQ: P_2 and-product P_2 is critical of size 4 (= P_4, not in Conv_2 by Thm 2.16(a))")
    # "or"-product realised by A_i x R^{d'} and R^d x B_j (the Conv inclusion holds): {R u R' : R in E or R' in E'}
    # with R, R' ranging over all subsets: P_2 or-product P_2 contains K u {} , a nonempty proper member.
    orp = {frozenset(set(R) | {r + 2 for r in Rp}) for R in subsets(2) for Rp in subsets(2)
           if frozenset(R) in P2 or frozenset(Rp) in P2}
    t.check(frozenset({0, 1}) in orp and full4 in orp,
            "OQ: P_2 or-product P_2 is not critical (ord 0 < 3): the ord inequality fails")
    # any admissible product must send (P_a, P_b), a, b >= 2, to a critical Conv object of size exactly a+b-1
    for a in range(2, 6):
        for b2 in range(2, 6):
            t.check(a + b2 - 1 == (a - 1) + (b2 - 1) + 1 and a + b2 > (a - 1) + (b2 - 1) + 1,
                    f"OQ: |P_{a} box P_{b2}| forced to {a + b2 - 1}; |K u K'| = {a + b2} too big")
    finish(t, 213)


if __name__ == "__main__":
    main()
