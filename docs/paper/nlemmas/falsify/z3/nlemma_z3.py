"""Z3 re-proof, over named finite bounds, of the finite claims of Section 2 of the n-lemmas paper.

Encoding (matches defs/NLemma.lean): a triple (X, K, sigma) with |X| = m, |K| = k is a Boolean matrix
s[x][i] <-> i in sigma(x).  Achievable J  <->  OR_x AND_{i in J} s[x][i]   (Lean: Achievable).
IsNLemma  <->  not Achievable(K) and for all i, Achievable(K \\ {i})    (Lean: IsNLemma).
IsNLemmaOf n  <->  2 <= n and |K| = n and IsNLemma.
Each claim is asserted negated; UNSAT proves it for every sigma within the bound.

Claims: Example 2.4 (+ two-state), Lemma 2.5 (a)<->(b)<->(c), Corollary 2.6, Proposition 2.8,
Proposition 2.10 (a), (b), Proposition 2.12 (a), (b), Proposition 2.13 (frustrated ring, bit-vector encoding).
"""
from __future__ import annotations

from itertools import combinations, product

import z3

from zcommon import Tally, conj, disj, finish, iff, imp, neg, prove, refute

Mat = list[list[z3.BoolRef]]


def mat(prefix: str, m: int, k: int) -> Mat:
    return [[z3.Bool(f"{prefix}_{x}_{i}") for i in range(k)] for x in range(m)]


def ach(s: Mat, J: tuple[int, ...] | list[int]) -> z3.BoolRef:
    return disj([conj([row[i] for i in J]) for row in s])


def is_nlemma(s: Mat, k: int) -> z3.BoolRef:
    K = list(range(k))
    return conj([neg(ach(s, K))] + [ach(s, [j for j in K if j != i]) for i in K])


def subsets(k: int) -> list[tuple[int, ...]]:
    return [J for r in range(k + 1) for J in combinations(range(k), r)]


def row_eq(row: list[z3.BoolRef], S: set[int]) -> z3.BoolRef:
    return conj([row[i] if i in S else neg(row[i]) for i in range(len(row))])


def py_is_nlemma(sig: list[set[int]], k: int) -> bool:
    K = set(range(k))
    a = lambda J: any(J <= s for s in sig)  # noqa: E731
    return (not a(K)) and all(a(K - {i}) for i in K)


def concrete(sig: list[set[int]], k: int, prefix: str) -> tuple[Mat, list[z3.BoolRef]]:
    s = mat(prefix, len(sig), k)
    fix = [s[x][i] if i in sig[x] else neg(s[x][i]) for x in range(len(sig)) for i in range(k)]
    return s, fix


def main() -> None:
    t = Tally("nlemma_z3: Section 2")

    # ---- Example 2.4: the poster (S=0, D=1, H=2); minority rule {D,H}, non-democracy {S,H}, expulsion {S,D}
    poster = [{1, 2}, {0, 2}, {0, 1}]
    s, fix = concrete(poster, 3, "poster")
    prove(t, "Ex 2.4 poster is a 3-lemma", imp(conj(fix), is_nlemma(s, 3)))
    t.check(py_is_nlemma(poster, 3), "Ex 2.4 python")
    s2, fix2 = concrete(poster + [{0, 1, 2}], 3, "two")
    prove(t, "Ex 2.4 adjoining two states (sigma = K) gives no n-lemma", imp(conj(fix2), neg(is_nlemma(s2, 3))))
    t.check(not py_is_nlemma(poster + [{0, 1, 2}], 3), "Ex 2.4 two-state python")

    # ---- Lemma 2.5, Corollary 2.6, Proposition 2.8 for all sigma with |X| <= 5, 1 <= |K| <= 5
    for m in range(0, 6):
        for k in range(1, 6):
            s = mat(f"L{m}_{k}", m, k)
            K = list(range(k))
            a = is_nlemma(s, k)
            b = conj([iff(ach(s, J), z3.BoolVal(len(J) != k)) for J in subsets(k)])
            c = conj([neg(row_eq(row, set(K))) for row in s]
                     + [disj([row_eq(row, set(K) - {i}) for row in s]) for i in K])
            prove(t, f"Lemma 2.5 (a)<->(b) m={m} k={k}", iff(a, b))
            prove(t, f"Lemma 2.5 (a)<->(c) m={m} k={k}", iff(a, c))
            maximal = conj([imp(a, disj([conj([imp(row[j], z3.BoolVal(j != i)) for j in K]) for i in K]))
                            for row in s])
            prove(t, f"Lemma 2.5 every sigma(x) lies under a coatom m={m} k={k}", maximal)
            cor = imp(a, conj([disj([neg(row[i]) for i in K]) for row in s]
                              + [disj([row_eq(row, set(K) - {i}) for row in s]) for i in K]))
            prove(t, f"Cor 2.6 m={m} k={k}", cor)
            top = disj([row_eq(row, set(K)) for row in s])
            prove(t, f"Prop 2.8 m={m} k={k}", imp(top, neg(a)))

    # ---- Proposition 2.10: tensor product, |X|,|X'| <= 3, |K|,|K'| <= 3
    for m, mp, k, kp in product(range(0, 4), range(0, 4), range(0, 4), range(0, 4)):
        if m * mp > 6 or k + kp > 5:
            continue
        s = mat(f"T{m}{mp}{k}{kp}a", m, k)
        sp = mat(f"T{m}{mp}{k}{kp}b", mp, kp)
        # sigma (x) sigma'(x, x') = sigma(x) disjoint-union sigma'(x'); index K' after K
        st: Mat = [s[x] + sp[y] for x in range(m) for y in range(mp)]
        parts = [iff(ach(st, list(J) + [k + j for j in Jp]), conj([ach(s, J), ach(sp, Jp)]))
                 for J in subsets(k) for Jp in subsets(kp)]
        prove(t, f"Prop 2.10(a) m={m} m'={mp} k={k} k'={kp}", conj(parts))
        if k >= 1 and kp >= 1:
            prove(t, f"Prop 2.10(b) m={m} m'={mp} k={k} k'={kp}",
                  imp(is_nlemma(sp, kp), neg(is_nlemma(st, k + kp))))

    # ---- Proposition 2.12 (a): n-lemma sigma vs any sigma' with K achievable; |X|,|X'| <= 4, n <= 4
    for m in range(1, 5):
        for n in range(2, 5):
            s = mat(f"B{m}{n}a", m, n)
            sp = mat(f"B{m}{n}b", m, n)
            K = list(range(n))
            prove(t, f"Prop 2.12(a) m=m'={m} n={n}",
                  imp(conj([is_nlemma(s, n), ach(sp, K)]),
                      conj([iff(ach(s, J), ach(sp, J)) for J in subsets(n) if len(J) < n])))
    # ---- Proposition 2.12 (b): for 3 <= n <= 7 no graph has clique complex equal to the boundary of the simplex
    for n in range(3, 8):
        edge: dict[tuple[int, int], z3.BoolRef] = {(i, j): z3.Bool(f"G{n}_{i}_{j}")
                                                   for i in range(n) for j in range(i + 1, n)}

        def in_clique(J: tuple[int, ...]) -> z3.BoolRef:
            return conj([edge[(i, j)] for i, j in combinations(J, 2)])
        boundary = conj([iff(in_clique(J), z3.BoolVal(len(J) < n)) for J in subsets(n)])
        prove(t, f"Prop 2.12(b) n={n}: no graph realises the hollow simplex", neg(boundary))

    # ---- Proposition 2.13: frustrated ring, 2 <= n <= 16, all twists v (universally quantified), Boolean encoding.
    # agent i satisfied iff x_{i+1} = x_i + v_i (mod 2).  The iff "n-lemma <-> sum odd" is split into prenex
    # exists-forall pieces (the solver is incomplete on the nested form):
    #   R1: for all v, (K achievable) <-> (sum v even)                     [first sentence of Prop 2.13]
    #   R2_j: for all v, (sum v odd) -> (K minus {j} achievable), each j
    # and then n-lemma = not achK and AND_j coat_j  <->  sum odd follows propositionally from R1 and all R2_j.
    for n in range(2, 17):
        vb = [z3.Bool(f"rv{n}_{i}") for i in range(n)]
        xb = [z3.Bool(f"rx{n}_{i}") for i in range(n)]
        sat: list[z3.BoolRef] = []
        for i in range(n):
            e = xb[(i + 1) % n] == z3.Xor(xb[i], vb[i])
            assert isinstance(e, z3.BoolRef)
            sat.append(e)
        par: z3.BoolRef = vb[0]
        for i in range(1, n):
            q = z3.Xor(par, vb[i])
            assert isinstance(q, z3.BoolRef)
            par = q
        # negation of R1, both directions: (odd and some x satisfies all) / (even and no x satisfies all)
        refute(t, f"Prop 2.13 sum odd -> K not achievable, n={n}", [par] + sat)
        refute(t, f"Prop 2.13 sum even -> K achievable, n={n}", [neg(par), z3.ForAll(xb, neg(conj(sat)))])
        coat_ok = 0
        for j in range(n):
            coat_ok += refute(t, f"Prop 2.13 sum odd -> K minus {{{j}}} achievable, n={n}",
                              [par, z3.ForAll(xb, neg(conj([sat[i] for i in range(n) if i != j])))])
        t.check(coat_ok == n, f"Prop 2.13 n-lemma iff sum odd (from R1 and R2_j), n={n}")
    # independent plain-Python enumeration, n <= 10
    for n in range(2, 11):
        X = list(product((0, 1), repeat=n))
        ok = True
        for ups in product((0, 1), repeat=n):
            sig = [{i for i in range(n) if xx[(i + 1) % n] == (xx[i] + ups[i]) % 2} for xx in X]
            ok = ok and (py_is_nlemma(sig, n) == (sum(ups) % 2 == 1))
        t.check(ok, f"Prop 2.13 python enumeration n={n}")

    finish(t)


if __name__ == "__main__":
    main()
