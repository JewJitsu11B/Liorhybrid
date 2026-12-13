"""Z3 checks for Appendix Oy: Proposition Oy.2, Corollary Oy.3, Example Oy.4 and Proposition Oy.5 (the minyan).

Encoding follows oy/Oy.lean: a state is (obj, res, con) with obj, res finite subsets of O and con a flag;
Exh <-> obj subset of res; Generates <-> for all t, obj_t subset of obj_{t+1} and
(con_t -> exists o in obj_{t+1}, o not in obj_t, o not in res_{t+1}).  Bounded: O = {0..N-1}, times 0..T.
(Res is not required to lie inside Obj, as in Lean.)  Minyan: CritFeasible(fun J => 10 <= |J|) <-> |K| = 10.
"""
from __future__ import annotations

import z3

from zcommon import A, B, Tally, b2i, bval, conj, disj, distinct, find, finish, iff, imp, is_unsat, isum, neg, prove, refute


def py_minyan_witness(sel: list[int], k: int) -> bool:
    """A nonempty proper subset of K = {0..k-1} with at least ten members."""
    return 10 <= len(sel) < k


def py_isolated(O: list[set[int]], R: list[set[int]], C: list[bool], N: int) -> bool:
    """Generates (Oy.lean) over times 0..len(O)-1, Con at time 1 and Exh at time 1."""
    okg = all(O[s] <= O[s + 1] and (not C[s] or any(o in O[s + 1] and o not in O[s] and o not in R[s + 1]
                                                   for o in range(N))) for s in range(len(O) - 1))
    return okg and C[1] and O[1] <= R[1]


def py_oy4(vv: list[bool], dd: list[tuple[int, int]], oo: set[int], rr: set[int]) -> bool:
    """Ex Oy.4: consensus, independence, exhaustiveness."""
    return len(set(vv)) == 1 and dd == [] and oo == rr and rr <= oo


def main() -> None:
    t = Tally("oy_z3: Appendix Oy")

    # ---- negative (and positive) controls of the Python verifiers
    t.check(all([py_minyan_witness(list(range(10)), 11), not py_minyan_witness(list(range(11)), 11),
                 not py_minyan_witness(list(range(9)), 11), not py_minyan_witness([], 11)]),
            "control: py_minyan_witness")
    e: set[int] = set()
    t.check(all([py_isolated([e, e, {0}], [e, e, e], [False, True, False], 1),            # valid
                 not py_isolated([e, e, {0}], [e, e, e], [False, False, False], 1),   # no Con at 1
                 not py_isolated([e, {0}, {0, 1}], [e, e, e], [False, True, False], 2),  # no Exh at 1
                 not py_isolated([{0}, e, {0}], [e, e, e], [False, True, False], 1),  # obj not monotone
                 not py_isolated([{0}, {0}, {0}], [{0}, {0}, {0}], [False, True, False], 2),  # Con, no new object
                 not py_isolated([e, e, {0}], [e, e, {0}], [False, True, False], 1),  # new object already resolved
                 not py_isolated([e, {0}, {0}], [e, {0}, {0}], [True, True, False], 1)]),  # Con at 0, Exh at 1
            "control: py_isolated")
    t.check(all([py_oy4([True, True], [], {0}, {0}), not py_oy4([True, False], [], e, e),
                 not py_oy4([True], [(0, 0)], e, e), not py_oy4([True], [], {0}, e),
                 not py_oy4([True], [], e, {0})]), "control: py_oy4")

    # ---- Proposition Oy.5 (minyan): |K| = 0..14
    for k in range(0, 15):
        J = [z3.Bool(f"mj{k}_{i}") for i in range(k)]
        size = isum([b2i(j) for j in J])
        nonempty_proper = conj([B(size >= 1), B(size <= k - 1)])
        big = B(size >= 10)
        body = [z3.ForAll(J, imp(nonempty_proper, neg(big)))] if k > 0 else []
        crit = conj([z3.BoolVal(10 <= k)] + body)
        prove(t, f"Prop Oy.5 minyan: crit. coll. feasible iff |K| = 10, |K|={k}", iff(crit, z3.BoolVal(k == 10)))
        if k >= 2:  # control of the encoding: the nonempty proper subsets have sizes exactly 1..k-1
            t.check(all([distinct(J), is_unsat([nonempty_proper, B(size == 1)]) is False,
                         is_unsat([nonempty_proper, B(size == k - 1)]) is False,
                         is_unsat([nonempty_proper, B(size == 0)]) is True,
                         is_unsat([nonempty_proper, B(size == k)]) is True]), f"control: nonempty proper, |K|={k}")
        if k > 10:  # the proof's witness: any ten members form a nonempty proper realisable subset
            m = find(t, f"Prop Oy.5 witness |K|={k}", [nonempty_proper, big])
            if m is None:
                t.check(False, f"Prop Oy.5 python witness |K|={k}: no witness")
            else:
                sel = [i for i in range(k) if bval(m, J[i])]
                t.check(py_minyan_witness(sel, k), f"Prop Oy.5 python witness |K|={k}")
        if k == 10:
            refute(t, "Prop Oy.5 |K|=10: no nonempty proper subset has >= 10 members", [nonempty_proper, big])

    # ---- Proposition Oy.2 (a)-(c) and Corollary Oy.3 over O = {0..N-1}, times 0..T
    for N in range(1, 6):
        for T in range(1, 6):
            times = list(range(T + 1))
            steps = list(range(T))
            obj = [[z3.Bool(f"ob{N}{T}_{s}_{o}") for o in range(N)] for s in times]
            res = [[z3.Bool(f"re{N}{T}_{s}_{o}") for o in range(N)] for s in times]
            con = [z3.Bool(f"co{N}{T}_{s}") for s in times]
            t.check(all([len(obj) == T + 1, len(res) == T + 1, len(con) == T + 1,
                         distinct([v for row in obj + res for v in row] + con)]), f"Oy.2 variables N={N} T={T}")
            gen = conj([conj([imp(obj[s][o], obj[s + 1][o]) for o in range(N)]
                             + [imp(con[s], disj([conj([obj[s + 1][o], neg(obj[s][o]), neg(res[s + 1][o])])
                                                  for o in range(N)]))]) for s in steps])

            def exh(s: int) -> z3.BoolRef:
                return conj([imp(obj[s][o], res[s][o]) for o in range(N)])

            def card(s: int) -> z3.ArithRef:
                return isum([b2i(obj[s][o]) for o in range(N)])

            def ccount(s: int) -> z3.ArithRef:
                return isum([b2i(con[u]) for u in range(s)])

            def lb(s: int) -> z3.ArithRef:
                return A(card(0) + ccount(s))

            def hyp(mm: int, s: int) -> z3.BoolRef:
                return B(ccount(s) > mm - card(0))

            def concl(mm: int, s: int) -> z3.BoolRef:
                return B(card(s) > mm)

            def both(s: int) -> z3.BoolRef:
                return conj([con[s], exh(s)])
            prove(t, f"Prop Oy.2(a) N={N} T={T}", imp(gen, conj([imp(con[s], neg(exh(s + 1))) for s in steps])))
            prove(t, f"Prop Oy.2(b) N={N} T={T}", imp(gen, conj([B(card(s) >= lb(s)) for s in times])))
            for mm in range(0, 7):
                prove(t, f"Prop Oy.2(c) m={mm} N={N} T={T}",
                      imp(gen, conj([imp(hyp(mm, s), concl(mm, s)) for s in times])))
            if N >= 2:
                # sharpness controls: (b) is attained after one Con step; the hypothesis of (c) holds with
                # ccount = m - card(0) + 1, and its conclusion fails at card = m
                t.check(all([find(t, f"control: Oy.2(b) attained N={N} T={T}",
                                  [gen, con[0], B(card(1) <= lb(1))]) is not None,
                             find(t, f"control: Oy.2(c) hypothesis N={N} T={T}",
                                  [gen, B(card(0) == 1), con[0], hyp(1, 1)]) is not None,
                             find(t, f"control: Oy.2(c) conclusion N={N} T={T}",
                                  [gen, B(card(0) == 0), neg(concl(0, 0))]) is not None]),
                        f"control: Oy.2(b), (c) are sharp N={N} T={T}")
            prove(t, f"Cor Oy.3 no two consecutive times with Con and Exh, N={N} T={T}",
                  imp(gen, conj([neg(conj([both(s), both(s + 1)])) for s in steps])))
            if N >= 1 and T >= 2:
                # consensus with exhaustiveness at an isolated time is possible (text after Cor Oy.3)
                m = find(t, f"isolated Con and Exh N={N} T={T}", [gen, both(1)])
                if m is None:
                    t.check(False, f"python: isolated Con and Exh witness N={N} T={T}: no witness")
                else:
                    O = [{o for o in range(N) if bval(m, obj[s][o])} for s in times]
                    R = [{o for o in range(N) if bval(m, res[s][o])} for s in times]
                    C = [bval(m, con[s]) for s in times]
                    t.check(py_isolated(O, R, C, N), f"python: isolated Con and Exh witness N={N} T={T}")

    # ---- Example Oy.4 (static deliberation): K in F_sigma, so not an n-lemma; m <= 3 agents, |O| <= 2
    for mag in range(1, 4):
        for no in range(0, 3):
            v = [z3.Bool(f"v{mag}{no}_{a}") for a in range(mag)]
            dep = [[z3.Bool(f"dp{mag}{no}_{a}_{b}") for b in range(mag)] for a in range(mag)]
            ob = [z3.Bool(f"oo{mag}{no}_{o}") for o in range(no)]
            rs = [z3.Bool(f"rr{mag}{no}_{o}") for o in range(no)]
            t.check(all([len(v) == mag, len(ob) == no, len(rs) == no,
                         distinct(v + [d for row in dep for d in row] + ob + rs)]), f"Ex Oy.4 variables m={mag} |O|={no}")
            wf = conj([neg(dep[a][a]) for a in range(mag)] + [imp(rs[o], ob[o]) for o in range(no)])
            con_ = conj([B(v[a] == v[0]) for a in range(mag)])
            ind = conj([neg(dep[a][b]) for a in range(mag) for b in range(mag)])
            ex = conj([B(rs[o] == ob[o]) for o in range(no)])
            m = find(t, f"Ex Oy.4 all three satisfied, m={mag} |O|={no}", [wf, con_, ind, ex])
            if m is None:
                t.check(False, f"Ex Oy.4 python m={mag} |O|={no}: no witness")
            else:
                vv = [bval(m, x) for x in v]
                dd = [(a, b) for a in range(mag) for b in range(mag) if bval(m, dep[a][b])]
                oo = {o for o in range(no) if bval(m, ob[o])}
                rr = {o for o in range(no) if bval(m, rs[o])}
                t.check(py_oy4(vv, dd, oo, rr), f"Ex Oy.4 python m={mag} |O|={no}")
    finish(t, 369)


if __name__ == "__main__":
    main()
