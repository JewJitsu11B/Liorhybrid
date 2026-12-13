"""Z3 checks for "Strong CP as a Property of the Algebraic Medium" (finite existence, non-existence and uniqueness).

Each claim is checked by asserting its NEGATION over the named finite domain: UNSAT proves the claim on that domain,
SAT is a countermodel (printed and counted as FAIL), UNKNOWN counts as FAIL.

  Z1  Prop. 2.6: the 16-dimensional representations of compact G2 are 16*1, 9*1+7, 2*1+2*7, 2*1+14 (Dynkin indices
      0, 1, 2, 4 with ind 7 = 1, ind 14 = 4, ind 1 = 0; the next irreducible has dimension 27 > 16).
  Z2  Prop. 2.6: the 8-dimensional complements are 8*1 and 1+7 (indices 0 and 1).
  Z3  Prop. 2.6 (D11): 32 i - c = 30 j, i in {0,1,2,4}, c in {0,1}, j >= 0, has only i = c = j = 0.
  Z4  Prop. 2.5(v) (D12): no complex simple Lie algebra has dimension 124; e8 is the only one of dimension 248
      (classical families with n <= 400, which covers every dimension <= 248 since each family is increasing in n).
  Z5  Lemma 4.2: the totally antisymmetric 4-tensors on R^4 form a 1-dimensional space (a tensor with T_0123 = 0
      vanishes), over the reals.
  Z6  Lemma 4.2: every contraction of eps with a symmetric bilinear form (in any two slots) vanishes, symbolic g.
  Z7  Def. 3.1 / Prop. 3.2: among all 3^7 assignments of characters to the seven steps exactly one satisfies the
      definition (orientation steps Hodge; Weyl-chiral p spinor; otherwise tensor), and its phase total is 20 pi.
  Z8  Def. 3.1: Weyl chirality of the so(n) factor is n even, for n = 9, 10, 12, 16; Bott: the spinor of Spin(n) is
      real / complex / quaternionic according to (n - 1) mod 8 (table of Cl(0, m)), giving R, C, H, R.
  Z9  Prop. 2.2, exclusion arithmetic (R12-R19): every inequality between smallest-representation dimensions and
      the maximal-compact bounds used in the text.
Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import os
import sys

import z3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
with contextlib.redirect_stdout(io.StringIO()):   # dimensions computed from the Cartan matrices (their output suppressed)
    import strong_cp_realforms as _rf
    import strong_cp_windings as _w

PASSES: list[int] = [0]
FAILS: list[int] = [0]


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def selftest() -> None:
    """Unit test of the harness (silent): a false check is counted and reported as FAIL, and fails the run."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)
    (x,) = ints("selftest_x")
    assert sat([B(x == 1)]) and not sat([B(x == 1), B(x == 2)])


def check(ok: bool, label: str) -> None:
    print(tally(ok), label)


def B(x: object) -> z3.BoolRef:
    """Narrow a z3 term to BoolRef (z3's operator overloads are typed as unions)."""
    assert isinstance(x, z3.BoolRef), x
    return x


def A(x: object) -> z3.ArithRef:
    """Narrow a z3 term to ArithRef."""
    assert isinstance(x, z3.ArithRef), x
    return x


def ints(names: str) -> list[z3.ArithRef]:
    return [A(z3.Int(nm)) for nm in names.split()]


def conj(xs: list[z3.BoolRef]) -> z3.BoolRef:
    assert xs, "empty conjunction"
    return B(z3.And(*xs))


def disj(xs: list[z3.BoolRef]) -> z3.BoolRef:
    assert xs, "empty disjunction"
    return B(z3.Or(*xs))


def sat(fs: list[z3.BoolRef]) -> bool:
    s = z3.Solver()
    s.add(*fs)
    return s.check() == z3.sat


def prove(label: str, hyps: list[z3.BoolRef], claim: z3.BoolRef, control: z3.BoolRef | None = None,
          sols: tuple[list[z3.ArithRef], set[tuple[int, ...]]] | None = None) -> None:
    """PASS iff hyps AND NOT claim is UNSAT, and the proof is not vacuous: the hypotheses are satisfiable; a control
    claim (if given) is refuted under the same hypotheses; the hypotheses have exactly the stated solutions (if given)."""
    s = z3.Solver()
    s.set("timeout", 60000)
    s.add(*hyps)
    s.add(z3.Not(claim))
    r = s.check()
    if r == z3.sat:
        print("   countermodel:", s.model())
    live = sat(hyps) and (control is None or sat(hyps + [B(z3.Not(control))]))
    if sols is not None:
        live = live and solutions(hyps, sols[0]) == sols[1]
    check(r == z3.unsat and live, f"{label}  [{r}]")


def solutions(hyps: list[z3.BoolRef], xs: list[z3.ArithRef]) -> set[tuple[int, ...]]:
    """All integer solutions of hyps in the variables xs (the domain must be finite)."""
    s = z3.Solver()
    s.add(*hyps)
    out: set[tuple[int, ...]] = set()
    while s.check() == z3.sat:
        m = s.model()
        vals: list[int] = []
        for x in xs:
            v = m.eval(x, model_completion=True)
            assert isinstance(v, z3.IntNumRef)
            vals.append(v.as_long())
        sol = tuple(vals)
        out.add(sol)
        s.add(disj([B(x != v) for x, v in zip(xs, sol)]))
    return out


def main() -> None:
    selftest()
    # ---------------------------------------------------------------- Z1, Z2: G2 representations of dim 16 and 8
    a, b, c = ints("a b c")  # multiplicities of 1, 7, 14 (27 and larger do not fit)
    dom = [B(a >= 0), B(b >= 0), B(c >= 0)]
    s16 = solutions(dom + [B(a + A(7 * b) + A(14 * c) == 16)], [a, b, c])
    check(s16 == {(16, 0, 0), (9, 1, 0), (2, 2, 0), (2, 0, 1)}, f"Z1 16-dim G2 reps: {sorted(s16)}")
    check({y + 4 * z for _, y, z in s16} == {0, 1, 2, 4}, "Z1 their Dynkin indices are {0, 1, 2, 4}")
    s8 = solutions(dom + [B(a + A(7 * b) + A(14 * c) == 8)], [a, b, c])
    check(s8 == {(8, 0, 0), (1, 1, 0)} and {y + 4 * z for _, y, z in s8} == {0, 1}, f"Z2 8-dim complements: {sorted(s8)}, indices {{0, 1}}")
    # ---------------------------------------------------------------- Z3: Dynkin index equation
    i, cc, j = ints("i c j")
    dom_ic = [disj([B(i == 0), B(i == 1), B(i == 2), B(i == 4)]), disj([B(cc == 0), B(cc == 1)])]
    assert solutions(dom_ic, [i, cc]) == {(x_, y_) for x_ in (0, 1, 2, 4) for y_ in (0, 1)}
    prove("Z3 32 i - c = 30 j (i in {0,1,2,4}, c in {0,1}, j >= 0) forces i = c = j = 0",
          dom_ic + [B(j >= 0), B(32 * i - cc == 30 * j)],
          conj([B(i == 0), B(cc == 0), B(j == 0)]), sols=([i, cc, j], {(0, 0, 0)}))
    # also with every index the 16-dim reps allow and the complement's: the same equation over the solution sets
    allowed = [(32 * (y + 4 * z), y2 + 4 * z2) for _, y, z in s16 for _, y2, z2 in s8]
    assert {p_ for p_, _ in allowed} == {0, 32, 64, 128} and {q_ for _, q_ in allowed} == {0, 1}   # 32 x {0,1,2,4}; {0,1}
    check(all((p_ - q_) % 30 != 0 or (p_, q_) == (0, 0) for p_, q_ in allowed),
          "Z3 cross-check: over the Z1 x Z2 solution sets only the trivial pair satisfies 32 ind V - ind C = 0 mod 30")
    # ---------------------------------------------------------------- Z4: dimensions of simple Lie algebras
    (n,) = ints("n")

    def fA(k: int) -> int: return k * k + 2 * k        # A_k: dim sl(k+1)

    def fB(k: int) -> int: return k * (2 * k + 1)      # B_k, C_k

    def fD(k: int) -> int: return k * (2 * k - 1)      # D_k

    def fam(dim: int) -> z3.BoolRef:  # A_n: n^2 + 2n;  B_n, C_n: n(2n+1);  D_n: n(2n-1)
        return disj([conj([B(n >= 1), B(A(n * n) + A(2 * n) == dim)]), conj([B(n >= 2), B(A(2 * n * n) + n == dim)]),
                     conj([B(n >= 4), B(A(2 * n * n) - n == dim)])])

    for dim in (124, 248):
        prove(f"Z4 no A_n, B_n, C_n, D_n (n <= 400) has dimension {dim}", [B(n <= 400)], B(z3.Not(fam(dim))))
    exc = {t.lower(): _w.minimal[t][2] for t in ("G2", "F4", "E6", "E7", "E8")}   # from the Cartan matrices
    classical = {d for d in range(1, 61) if sat([B(n <= 400), fam(d)])}
    check(124 not in exc.values() and [k for k, v in exc.items() if v == 248] == ["e8"]
          and exc == {"g2": 14, "f4": 52, "e6": 78, "e7": 133, "e8": 248}
          and classical == {3, 8, 10, 15, 21, 24, 28, 35, 36, 45, 48, 55}
          and [solutions([B(n <= 400), fam(d)], [n]) for d in (8, 10, 28)] == [{(2,)}, {(2,)}, {(4,)}],   # A2, B2/C2, D4
          "Z4 exceptional dimensions: 124 absent; 248 only e8 (the family formulas give the classical dimensions <= 60)")
    check(all(fA(k + 1) - fA(k) == 2 * k + 3 and fB(k + 1) - fB(k) == 4 * k + 3 and fD(k + 1) - fD(k) == 4 * k + 1
              for k in range(1, 401)) and min(fA(400), fB(400), fD(400)) > 248,
          "Z4 each family is increasing, and n = 400 already exceeds 248: the bound covers all n")
    # ---------------------------------------------------------------- Z5, Z6: totally antisymmetric 4-tensors
    T = {idx: A(z3.Real("T_" + "".join(map(str, idx)))) for idx in itertools.product(range(4), repeat=4)}
    assert len({t.sexpr() for t in T.values()}) == 4**4   # 256 distinct unknowns
    anti: list[z3.BoolRef] = []
    for idx in T:
        for p in range(3):
            swl = list(idx)
            swl[p], swl[p + 1] = swl[p + 1], swl[p]
            anti.append(B(T[idx] == -T[tuple(swl)]))
    prove("Z5 a totally antisymmetric T on R^4 with T_0123 = 0 is zero (so dim Alt^4 = 1)",
          anti + [B(T[(0, 1, 2, 3)] == 0)], conj([B(t == 0) for t in T.values()]))
    g = {(p, q): A(z3.Real(f"g_{min(p, q)}{max(p, q)}")) for p in range(4) for q in range(4)}  # symmetric by construction
    eps = {idx: (1 if _perm_sign(idx) > 0 else -1) if len(set(idx)) == 4 else 0 for idx in itertools.product(range(4), repeat=4)}
    # the antisymmetry relations are exactly right: with T_0123 = 1 they force T = eps (so Alt^4 is 1-dimensional, not 0)
    assert sat(anti + [B(T[(0, 1, 2, 3)] == 1)])
    assert not sat(anti + [B(T[(0, 1, 2, 3)] == 1), B(z3.Not(conj([B(T[idx] == eps[idx]) for idx in T])))])
    # control: an antisymmetric form, for which the same contractions do not all vanish
    bf = {(p, q): A(A(z3.Real(f"b_{min(p, q)}{max(p, q)}")) * (1 if p < q else -1 if p > q else 0))
          for p in range(4) for q in range(4)}

    def contractions(form: dict[tuple[int, int], z3.ArithRef]) -> list[z3.BoolRef]:
        out: list[z3.BoolRef] = []
        for s1, s2 in itertools.combinations(range(4), 2):
            rest = [k for k in range(4) if k not in (s1, s2)]
            for x, y in itertools.product(range(4), repeat=2):
                terms: list[z3.ArithRef] = []
                for u, v in itertools.product(range(4), repeat=2):
                    slot = [0, 0, 0, 0]
                    slot[s1], slot[s2], slot[rest[0]], slot[rest[1]] = u, v, x, y
                    e = eps[tuple(slot)]
                    if e:
                        terms.append(A(e * form[(u, v)]))
                out.append(B(A(z3.Sum(*terms)) == 0) if terms else B(z3.BoolVal(True)))
        return out
    claims = contractions(g)
    assert len(claims) == 6 * 16 and len({c.sexpr() for c in claims if not z3.is_true(c)}) == 12   # 12 distinct sums
    prove("Z6 every contraction of eps with a symmetric g (all slot pairs, all free indices) vanishes", [], conj(claims),
          control=conj(contractions(bf)))
    # ---------------------------------------------------------------- Z7: characters and phases
    initiators = ["G2", "F4", "E6", "E7", "E8", "E8xE8", "Cl18"]
    orient = {"G2": True, "Cl18": True}
    nso = {"F4": 9, "E6": 10, "E7": 12, "E8": 16, "E8xE8": 16}
    assert set(nso) <= set(initiators) and set(orient) <= set(initiators)
    HODGE, TENSOR, SPINOR = 0, 1, 2
    phase = {HODGE: 1, TENSOR: 2, SPINOR: 4}
    ch = [A(z3.Int(f"ch_{x}")) for x in initiators]
    rules: list[z3.BoolRef] = []
    for rung, chv in zip(initiators, ch):
        rules.append(conj([B(chv >= 0), B(chv <= 2)]))
        if orient.get(rung, False):
            rules.append(B(chv == HODGE))
        else:
            chiral = rung in nso and nso[rung] % 2 == 0
            rules.append(B(chv == (SPINOR if chiral else TENSOR)))
    sols = solutions(rules, list(ch))
    check(len(sols) == 1, f"Z7 exactly one of the 3^7 assignments satisfies Def. 3.1: {sorted(sols)}")
    total = sum(phase[q] for q in next(iter(sols))) if len(sols) == 1 else -1
    check(total == 20 and next(iter(sols)) == (HODGE, TENSOR, SPINOR, SPINOR, SPINOR, SPINOR, HODGE),
          f"Z7 it is Hodge, tensor, spinor x4, Hodge; total {total} pi")
    # ---------------------------------------------------------------- Z8: Weyl and Bott
    check([nso[x] % 2 == 0 for x in ("F4", "E6", "E7", "E8")] == [False, True, True, True], "Z8 Weyl: chiral spinor iff n even: F4 no; E6, E7, E8 yes")
    cl0 = {0: "R", 1: "C", 2: "H", 3: "H+H", 4: "H", 5: "C", 6: "R", 7: "R+R"}
    red = {"R": "real", "R+R": "real", "C": "complex", "H": "quaternionic", "H+H": "quaternionic"}
    m8, nn = ints("m8 nn")
    ns = [nso[x] for x in ("F4", "E6", "E7", "E8")]
    prove("Z8 (n - 1) mod 8 for n = 9, 10, 12, 16 is 0, 1, 3, 7",
          [disj([B(nn == k) for k in ns]), B(m8 == A(nn - 1) % 8)],
          disj([conj([B(nn == k), B(m8 == (k - 1) % 8)]) for k in ns]),
          sols=([nn, m8], {(9, 0), (10, 1), (12, 3), (16, 7)}))
    bott_table = ["real", "complex", "quaternionic", "quaternionic", "quaternionic", "complex", "real", "real"]
    check([red[cl0[(k - 1) % 8]] for k in ns] == ["real", "complex", "quaternionic", "real"]
          and [red[cl0[(k - 1) % 8]] for k in range(1, 17)] == bott_table * 2,
          "Z8 Bott: spinors of Spin(9), Spin(10), Spin(12), Spin(16) are real, complex, quaternionic, real")
    # ---------------------------------------------------------------- Z9: Prop. 2.2 exclusion arithmetic
    mr = {k: A(z3.Int("min_" + k)) for k in ("g2", "so9", "so10", "f4", "e6", "e7")}
    known = {k: _rf.minirr[k] for k in mr}   # Weyl dimension formula, via strong_cp_realforms.py
    assert known == {"g2": 7, "so9": 9, "so10": 10, "f4": 26, "e6": 27, "e7": 56}
    vals = [B(mr[k] == known[k]) for k in mr]
    prove("Z9 the exclusion inequalities of Prop. 2.2 hold (7 > 6; 9 > 8; 26, 27 > 16; 10 > 8; 27, 56 > 16; 7 <= 16)", vals,
          conj([B(mr["g2"] > 6), B(mr["so9"] > 8), B(mr["f4"] > 16), B(mr["e6"] > 16), B(mr["so10"] > 8), B(mr["e7"] > 16), B(mr["g2"] <= 16)]))
    print(f"z3 {z3.get_version_string()}")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


def _perm_sign(idx: tuple[int, ...]) -> int:
    sgn = 1
    lst = list(idx)
    for p in range(len(lst)):
        for q in range(p + 1, len(lst)):
            if lst[p] > lst[q]:
                sgn = -sgn
    return sgn


if __name__ == "__main__":
    main()
