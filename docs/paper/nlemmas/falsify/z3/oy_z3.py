"""Z3 checks for Appendix Oy: Proposition Oy.2, Corollary Oy.3, Example Oy.4 and Proposition Oy.5 (the minyan).

Encoding follows oy/Oy.lean: a state is (obj, res, con) with obj, res finite subsets of O and con a flag;
Exh <-> obj subset of res; Generates <-> for all t, obj_t subset of obj_{t+1} and
(con_t -> exists o in obj_{t+1}, o not in obj_t, o not in res_{t+1}).  Bounded: O = {0..N-1}, times 0..T.
(Res is not required to lie inside Obj, as in Lean.)  Minyan: CritFeasible(fun J => 10 <= |J|) <-> |K| = 10.
"""
from __future__ import annotations

import z3

from zcommon import B, Tally, b2i, bval, conj, disj, find, finish, iff, imp, isum, neg, prove, refute


def main() -> None:
    t = Tally("oy_z3: Appendix Oy")

    # ---- Proposition Oy.5 (minyan): |K| = 0..14
    for k in range(0, 15):
        J = [z3.Bool(f"mj{k}_{i}") for i in range(k)]
        size = isum([b2i(j) for j in J])
        nonempty_proper = conj([B(size >= 1), B(size <= k - 1)])
        crit = conj([z3.BoolVal(10 <= k), z3.ForAll(J, imp(nonempty_proper, B(size < 10)))]) if k > 0 \
            else z3.BoolVal(10 <= k)
        prove(t, f"Prop Oy.5 minyan: crit. coll. feasible iff |K| = 10, |K|={k}", iff(crit, z3.BoolVal(k == 10)))
        if k > 10:  # the proof's witness: any ten members form a nonempty proper realisable subset
            m = find(t, f"Prop Oy.5 witness |K|={k}", [nonempty_proper, B(size >= 10)])
            if m is not None:
                sel = [i for i in range(k) if bval(m, J[i])]
                t.check(0 < len(sel) < k and len(sel) >= 10, f"Prop Oy.5 python witness |K|={k}")
        if k == 10:
            refute(t, "Prop Oy.5 |K|=10: no nonempty proper subset has >= 10 members", [nonempty_proper, B(size >= 10)])

    # ---- Proposition Oy.2 (a)-(c) and Corollary Oy.3 over O = {0..N-1}, times 0..T
    for N in range(1, 6):
        for T in range(1, 6):
            obj = [[z3.Bool(f"ob{N}{T}_{s}_{o}") for o in range(N)] for s in range(T + 1)]
            res = [[z3.Bool(f"re{N}{T}_{s}_{o}") for o in range(N)] for s in range(T + 1)]
            con = [z3.Bool(f"co{N}{T}_{s}") for s in range(T + 1)]
            gen = conj([conj([imp(obj[s][o], obj[s + 1][o]) for o in range(N)]
                             + [imp(con[s], disj([conj([obj[s + 1][o], neg(obj[s][o]), neg(res[s + 1][o])])
                                                  for o in range(N)]))]) for s in range(T)])

            def exh(s: int) -> z3.BoolRef:
                return conj([imp(obj[s][o], res[s][o]) for o in range(N)])

            def card(s: int) -> z3.ArithRef:
                return isum([b2i(obj[s][o]) for o in range(N)])

            def ccount(s: int) -> z3.ArithRef:
                return isum([b2i(con[u]) for u in range(s)])
            prove(t, f"Prop Oy.2(a) N={N} T={T}", imp(gen, conj([imp(con[s], neg(exh(s + 1))) for s in range(T)])))
            prove(t, f"Prop Oy.2(b) N={N} T={T}",
                  imp(gen, conj([B(card(s) >= card(0) + ccount(s)) for s in range(T + 1)])))
            for mm in range(0, 7):
                prove(t, f"Prop Oy.2(c) m={mm} N={N} T={T}",
                      imp(gen, conj([imp(B(ccount(s) > mm - card(0)), B(card(s) > mm)) for s in range(T + 1)])))
            prove(t, f"Cor Oy.3 no two consecutive times with Con and Exh, N={N} T={T}",
                  imp(gen, conj([neg(conj([con[s], exh(s), con[s + 1], exh(s + 1)])) for s in range(T)])))
            if N >= 1 and T >= 2:
                # consensus with exhaustiveness at an isolated time is possible (text after Cor Oy.3)
                m = find(t, f"isolated Con and Exh N={N} T={T}", [gen, con[1], exh(1)])
                if m is not None:
                    O = [{o for o in range(N) if bval(m, obj[s][o])} for s in range(T + 1)]
                    R = [{o for o in range(N) if bval(m, res[s][o])} for s in range(T + 1)]
                    C = [bval(m, con[s]) for s in range(T + 1)]
                    okg = all(O[s] <= O[s + 1] and (not C[s] or any(o in O[s + 1] and o not in O[s] and o not in R[s + 1]
                                                                   for o in range(N))) for s in range(T))
                    t.check(okg and C[1] and O[1] <= R[1], f"python: isolated Con and Exh witness N={N} T={T}")

    # ---- Example Oy.4 (static deliberation): K in F_sigma, so not an n-lemma; m <= 3 agents, |O| <= 2
    for mag in range(1, 4):
        for no in range(0, 3):
            v = [z3.Bool(f"v{mag}{no}_{a}") for a in range(mag)]
            dep = [[z3.Bool(f"dp{mag}{no}_{a}_{b}") for b in range(mag)] for a in range(mag)]
            ob = [z3.Bool(f"oo{mag}{no}_{o}") for o in range(no)]
            rs = [z3.Bool(f"rr{mag}{no}_{o}") for o in range(no)]
            wf = conj([neg(dep[a][a]) for a in range(mag)] + [imp(rs[o], ob[o]) for o in range(no)])
            con_ = conj([B(v[a] == v[0]) for a in range(mag)])
            ind = conj([neg(dep[a][b]) for a in range(mag) for b in range(mag)])
            ex = conj([B(rs[o] == ob[o]) for o in range(no)])
            m = find(t, f"Ex Oy.4 all three satisfied, m={mag} |O|={no}", [wf, con_, ind, ex])
            if m is not None:
                vv = [bval(m, x) for x in v]
                dd = [(a, b) for a in range(mag) for b in range(mag) if bval(m, dep[a][b])]
                oo = {o for o in range(no) if bval(m, ob[o])}
                rr = {o for o in range(no) if bval(m, rs[o])}
                t.check(len(set(vv)) == 1 and dd == [] and oo == rr and rr <= oo, f"Ex Oy.4 python m={mag} |O|={no}")
    finish(t)


if __name__ == "__main__":
    main()
