"""Z3 checks of the game-theoretic claims: Definition 2.3, Proposition 2.11, Section 8 (Definitions 8.1-8.2,
Proposition 8.3 (a)-(e), Proposition 8.4, Corollary 8.5, Remark 8.6, the captions of Figures 1-3), and a finite
probe of open question Q1 (Section 9).

Encodings follow defs/NLemma.lean and games/Games.lean:
  SymNE u x   <-> for all z, u z x <= u x x
  Efficient   <-> SymNE u x and for all y, SymNE u y -> u y y <= u x x
  Safe (Lean) <-> for all z, exists y, for all w, u z y <= u x w        (expanded over the finite strategy set)
  sigma_u(x) = {eff if Efficient} u {safe if Safe};  strategic dilemma <-> 2-lemma.
Weakest link (Def 8.1): levels Hare=1 < Boar=2 < Stag=3, u_i(a) = 3 min_j a_j - 2 a_i + 1.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from itertools import product

import z3

from zcommon import A, B, Q, Tally, conj, disj, distinct, finish, iff, imp, intvars, is_unsat, neg, prove, reals, rsum

Pay = list[list[z3.ArithRef]]


def ints(rows: list[list[int]]) -> Pay:
    return [[A(z3.IntVal(v)) for v in r] for r in rows]


def sym_ne(u: Pay, x: int) -> z3.BoolRef:
    return conj([B(u[z][x] <= u[x][x]) for z in range(len(u))])


def efficient(u: Pay, x: int) -> z3.BoolRef:
    n = len(u)
    return conj([sym_ne(u, x)] + [imp(sym_ne(u, y), B(u[y][y] <= u[x][x])) for y in range(n)])


def safe_lean(u: Pay, x: int) -> z3.BoolRef:
    n = len(u)
    return conj([disj([conj([B(u[z][y] <= u[x][w]) for w in range(n)]) for y in range(n)]) for z in range(n)])


def zmin(xs: list[z3.ArithRef]) -> z3.ArithRef:
    m = xs[0]
    for v in xs[1:]:
        m = A(z3.If(v < m, v, m))
    return m


def safe_text(u: Pay, x: int) -> z3.BoolRef:
    """Definition 2.3 text: min_b u(x, b) >= min_b u(c, b) for all c."""
    n = len(u)
    return conj([B(zmin(u[x]) >= zmin(u[c])) for c in range(n)])


def sigma(u: Pay, x: int) -> tuple[z3.BoolRef, z3.BoolRef]:
    return efficient(u, x), safe_lean(u, x)


def two_lemma(u: Pay) -> z3.BoolRef:
    """IsNLemmaOf 2 sigma_u: no strategy is eff and safe; some is eff; some is safe."""
    n = len(u)
    sg = [sigma(u, x) for x in range(n)]
    return conj([neg(disj([conj([e, s]) for e, s in sg])), disj([e for e, _ in sg]), disj([s for _, s in sg])])


def sig_is(u: Pay, x: int, eff: bool, saf: bool) -> z3.BoolRef:
    e, s = sigma(u, x)
    return conj([e if eff else neg(e), s if saf else neg(s)])


def wl(a: int, b: int) -> int:
    """Two-player weakest link, row payoff; a, b in {1, 2, 3}."""
    return 3 * min(a, b) - 2 * a + 1


def lvl(v: z3.ArithRef) -> z3.BoolRef:
    """v is a level: Hare = 1 <= v <= 3 = Stag."""
    return conj([B(v >= 1), B(v <= 3)])


def py_sigma(u: list[list[int]], x: int) -> set[str]:
    n = len(u)
    ne = [all(u[z][y] <= u[y][y] for z in range(n)) for y in range(n)]
    eff = ne[x] and all(u[y][y] <= u[x][x] for y in range(n) if ne[y])
    saf = all(min(u[x]) >= min(u[c]) for c in range(n))
    return ({"eff"} if eff else set()) | ({"safe"} if saf else set())


def main() -> None:
    t = Tally("games_z3: Def 2.3, Prop 2.11, Section 8, Q1 probe")

    # ---- controls: py_sigma on a game with sigma(0) = {eff, safe}, sigma(1) = {safe}; the level domain is {1, 2, 3}
    t.check(all([py_sigma([[1, 0], [0, 0]], 0) == {"eff", "safe"}, py_sigma([[1, 0], [0, 0]], 1) == {"safe"},
                 py_sigma([[0, 0], [1, 1]], 0) == set(), py_sigma([[0]], 0) == {"eff", "safe"}]),
            "control: py_sigma")
    lv = A(z3.Int("lvl_ctl"))
    t.check(all(is_unsat([lvl(lv), B(lv == c)]) is (c not in (1, 2, 3)) for c in range(-1, 6)),
            "control: level domain is {1, 2, 3}")

    # ---- Definition 2.3: Lean's forall-exists-forall Safe equals the text's maximin form; all integer payoffs, |A| <= 3
    for n in (1, 2, 3):
        u: Pay = [[A(z3.Int(f"s{n}_{i}_{j}")) for j in range(n)] for i in range(n)]
        prove(t, f"Def 2.3 Safe (Lean) <-> maximin (text), |A|={n}, all integer payoffs",
              conj([iff(safe_lean(u, x), safe_text(u, x)) for x in range(n)]))

    # ---- Proposition 8.3 (a): conformity game (0 = Dissent, 1 = Conform)
    conf = [[4, -3], [2, 1]]
    uc = ints(conf)
    prove(t, "Prop 8.3(a) sigma(Dissent) = {eff}", sig_is(uc, 0, True, False))
    prove(t, "Prop 8.3(a) sigma(Conform) = {safe}", sig_is(uc, 1, False, True))
    prove(t, "Prop 8.3(a) conformity game is a strategic dilemma", two_lemma(uc))
    t.check(py_sigma(conf, 0) == {"eff"} and py_sigma(conf, 1) == {"safe"}, "Prop 8.3(a) python")

    # ---- Definition 8.1 / Table 4 and Proposition 8.3 (b)
    table4 = [[2, 2, 2], [0, 3, 3], [-2, 1, 4]]
    t.check([[wl(a, b) for b in (1, 2, 3)] for a in (1, 2, 3)] == table4, "Table 4 from u = 3 min - 2a + 1")
    uw = ints(table4)
    prove(t, "Prop 8.3(b) sigma(Stag) = {eff}", sig_is(uw, 2, True, False))
    prove(t, "Prop 8.3(b) sigma(Hare) = {safe}", sig_is(uw, 0, False, True))
    prove(t, "Prop 8.3(b) sigma(Boar) = {}", sig_is(uw, 1, False, False))
    prove(t, "Prop 8.3(b) weakest link is a strategic dilemma", two_lemma(uw))
    t.check(py_sigma(table4, 2) == {"eff"} and py_sigma(table4, 0) == {"safe"} and py_sigma(table4, 1) == set(),
            "Prop 8.3(b) python")

    # ---- Proposition 8.3 (c): pure NE of the 2-player game are the diagonal profiles (Lean isNE);
    # also, beyond the paper's claim, for m-player weakest link with 2 <= m <= 5.
    for m in range(2, 6):
        prof = [A(z3.Int(f"pr{m}_{i}")) for i in range(m)]
        dom = conj([lvl(p) for p in prof])

        def pay_i(i: int, ai: z3.ArithRef, others: list[z3.ArithRef]) -> z3.ArithRef:
            mn = zmin([ai] + others)
            return A(A(A(3 * mn) - A(2 * ai)) + 1)
        prove(t, f"control: Prop 8.3(c) encoded payoff = Def 8.1 (wl) when the others agree, m={m}",
              conj([B(pay_i(0, A(z3.IntVal(a1)), [A(z3.IntVal(b1))] * (m - 1)) == wl(a1, b1))
                    for a1 in (1, 2, 3) for b1 in (1, 2, 3)]))
        ne_parts: list[z3.BoolRef] = []
        for i in range(m):
            oth = [prof[j] for j in range(m) if j != i]
            ne_parts.append(conj([B(pay_i(i, A(z3.IntVal(c)), oth) <= pay_i(i, prof[i], oth)) for c in (1, 2, 3)]))
        diag = conj([B(prof[i] == prof[0]) for i in range(1, m)])
        prove(t, f"Prop 8.3(c) pure NE iff all players equal, m={m}", imp(dom, iff(conj(ne_parts), diag)))
    hare = A(z3.Int("hare_o"))
    prove(t, "Prop 8.3(c) Hare's payoff is constant 2",
          imp(lvl(hare), B(A(A(3 * zmin([A(z3.IntVal(1)), hare])) - 1) == 2)))
    a, b, c = intvars("ma mb mc")
    dom3 = conj([lvl(v) for v in (a, b, c)])
    prove(t, "Prop 8.3(c) (L, min) commutative idempotent monoid, unit Stag, absorbing Hare",
          imp(dom3, conj([B(zmin([a, b]) == zmin([b, a])), B(zmin([a, a]) == a),
                          B(zmin([zmin([a, b]), c]) == zmin([a, zmin([b, c])])),
                          B(zmin([a, A(z3.IntVal(3))]) == a), B(zmin([a, A(z3.IntVal(1))]) == 1)])))

    # ---- Proposition 8.3 (d): conformer's payoff depends on partner; no positive affine map and no bijection of
    # strategies turns the conformity game into the {Hare, Stag} restriction (over the reals).
    prove(t, "Prop 8.3(d) u(Conform, Dissent) != u(Conform, Conform)", B(uc[1][0] != uc[1][1]))
    al, be = reals("alpha beta")
    hs = [[table4[i][j] for j in (0, 2)] for i in (0, 2)]  # {Hare, Stag} restriction of Table 4
    t.check(hs == [[wl(a1, b1) for b1 in (1, 3)] for a1 in (1, 3)], "Hare/Stag restriction from u = 3 min - 2a + 1")
    for perm in ((0, 1), (1, 0)):
        eqs = conj([B(z3.RealVal(conf[i][j]) == al * hs[perm[i]][perm[j]] + be) for i in range(2) for j in range(2)])
        prove(t, f"Prop 8.3(d) not a positive affine image of Hare/Stag, bijection {perm}", imp(B(al > 0), neg(eqs)))

    # ---- Proposition 8.3 (e): K' = {not eff, not safe, eff or safe} makes the 2-player weakest link a 3-lemma
    def kprime(u: Pay, x: int) -> list[z3.BoolRef]:
        e, s = sigma(u, x)
        return [neg(e), neg(s), disj([e, s])]
    kp = [kprime(uw, x) for x in range(3)]

    def kp_ach(J: list[int]) -> z3.BoolRef:
        return disj([conj([kp[x][i] for i in J]) for x in range(3)])
    lemma3 = conj([neg(kp_ach([0, 1, 2])), kp_ach([1, 2]), kp_ach([0, 2]), kp_ach([0, 1])])
    prove(t, "Prop 8.3(e) weakest link is a 3-lemma for K'", lemma3)
    expect = {0: [True, False, True], 1: [True, True, False], 2: [False, True, True]}  # Hare, Boar, Stag
    for x, bits in expect.items():
        prove(t, f"Prop 8.3(e) sigma'(strategy {x}) as stated", conj([kp[x][i] if bits[i] else neg(kp[x][i])
                                                                      for i in range(3)]))
    # invariance of sigma_u (hence of K') under positive affine changes u -> alpha u + beta: all real payoffs, |A| <= 3
    for n in (1, 2, 3):
        u = [[A(z3.Real(f"af{n}_{i}_{j}")) for j in range(n)] for i in range(n)]
        al2, be2 = reals(f"al{n} be{n}")
        v: Pay = []
        for i in range(n):
            row: list[z3.ArithRef] = []
            for j in range(n):
                row.append(A(al2 * u[i][j] + be2))
            v.append(row)
        same = conj([conj([iff(sigma(u, x)[0], sigma(v, x)[0]), iff(sigma(u, x)[1], sigma(v, x)[1])])
                     for x in range(n)])
        prove(t, f"Prop 8.3(e) sigma_u invariant under positive affine maps, |A|={n}, real payoffs",
              imp(B(al2 > 0), same), 120000)

    # ---- Proposition 2.11 (threshold), real payoffs and real q (the text has q rational)
    uaa, uab, uba, ubb, q = reals("uaa uab uba ubb q")
    d = A(A(uaa - uba) + A(ubb - uab))
    qc = A(1 - q)
    lhs = B(A(A(q * uaa) + A(qc * uab)) > A(A(q * uba) + A(qc * ubb)))
    prove(t, "Prop 2.11 threshold", imp(B(d > 0), iff(lhs, B(q > (ubb - uab) / d))))
    # Remark 8.6 and Figure 3 (left): conformity threshold 2/3; Dissent pays 7q - 3, Conform pays q + 1
    prove(t, "Fig 3 / Remark 8.6 expected payoffs",
          conj([B(A(A(4 * q) - A(3 * qc)) == A(A(7 * q) - 3)), B(A(A(2 * q) + qc) == A(q + 1))]))
    prove(t, "Remark 8.6 conformity threshold 2/3", iff(B(A(A(7 * q) - 3) > A(q + 1)), B(q > Q(2, 3))))
    t.check(Fr(1 - (-3), (4 - 2) + (1 - (-3))) == Fr(2, 3), "Remark 8.6 arithmetic")

    # ---- Proposition 8.4: payoffs of staying / moving up derived from Def 8.1, all profiles of others, 2 <= m <= 7
    for m in range(2, 8):
        for k in (1, 2):
            good = 0
            for others in product((k, k + 1), repeat=m - 1):
                stay = 3 * min((k,) + others) - 2 * k + 1
                move = 3 * min((k + 1,) + others) - 2 * (k + 1) + 1
                allup = all(o == k + 1 for o in others)
                good += all([stay == k + 1, move == (k + 2 if allup else k - 1)])
            t.check(good == 2 ** (m - 1), f"Prop 8.4 payoffs m={m} k={k} (all 2^(m-1) profiles of the others)")
    chi = A(z3.Real("chi"))
    for k in (1, 2):
        prove(t, f"Prop 8.4 move up strictly better iff chi > 2/3, k={k}",
              imp(conj([B(chi >= 0), B(chi <= 1)]), iff(B(A(A(chi * (k + 2)) + A(A(1 - chi) * (k - 1))) > k + 1), B(chi > Q(2, 3)))))
    # ---- Corollary 8.5: independent partners; expectation over all 2^(m-1) profiles equals the chi formula with
    # chi = p^(m-1); threshold p > (2/3)^(1/(m-1)), encoded as p > tt with tt > 0, tt^(m-1) = 2/3.  2 <= m <= 6.
    p, tt = reals("p tt")
    for m in range(2, 7):
        for k in (1, 2):
            terms: list[z3.ArithRef] = []
            for others in product((0, 1), repeat=m - 1):
                w: z3.ArithRef = A(z3.RealVal(1))
                for o in others:
                    w = A(w * (p if o else A(1 - p)))
                lv = tuple(k + o for o in others)
                mv = 3 * min((k + 1,) + lv) - 2 * (k + 1) + 1
                terms.append(A(w * mv))
            chi_m = A(p ** (m - 1))
            prove(t, f"Cor 8.5 expected move payoff = chi formula with chi = p^(m-1), m={m} k={k}",
                  B(rsum(terms) == A(A(chi_m * (k + 2)) + A(A(1 - chi_m) * (k - 1)))))
        prove(t, f"Cor 8.5 threshold p*_m = (2/3)^(1/(m-1)), m={m}",
              imp(conj([B(p >= 0), B(p <= 1), B(tt > 0), B(tt ** (m - 1) == Q(2, 3))]),
                  iff(B(p ** (m - 1) > Q(2, 3)), B(p > tt))), 120000)

    # ---- Figure 2 caption: population mean payoff x^T U x on the simplex has exact minimum 4/3, at (2/3, 0, 1/3)
    xs = reals("xh xb xs")
    simplex = conj([B(xs[0] >= 0), B(xs[1] >= 0), B(xs[2] >= 0), B(xs[0] + xs[1] + xs[2] == 1)])
    mean = rsum([A(A(xs[i] * xs[j]) * table4[i][j]) for i in range(3) for j in range(3)])
    prove(t, "Fig 2 min of mean payoff >= 4/3 on simplex", imp(simplex, B(mean >= Q(4, 3))))
    at = conj([B(xs[0] == Q(2, 3)), B(xs[1] == 0), B(xs[2] == Q(1, 3))])
    prove(t, "Fig 2 minimum 4/3 attained only at (2/3, 0, 1/3)", imp(simplex, iff(B(mean == Q(4, 3)), at)))
    # ---- Figure 1 caption: symmetric NE of Table 4 = 3 pure + the three pairwise 2/3 mixtures (2/3 on the higher level)
    fit = [rsum([A(xs[j] * table4[i][j]) for j in range(3)]) for i in range(3)]
    avg = rsum([A(xs[i] * fit[i]) for i in range(3)])
    sym_eq = conj([B(fit[i] <= avg) for i in range(3)])
    th, tw, o0, o1 = Q(1, 3), Q(2, 3), Q(0, 1), Q(1, 1)
    pts = [(o1, o0, o0), (o0, o1, o0), (o0, o0, o1), (th, tw, o0), (th, o0, tw), (o0, th, tw)]
    listed = disj([conj([B(xs[i] == pt[i]) for i in range(3)]) for pt in pts])
    prove(t, "Fig 1 symmetric mixed NE are exactly 3 pure + 3 pairwise (1/3, 2/3) mixtures",
          imp(simplex, iff(sym_eq, listed)), 120000)
    for pt in [(Fr(1), Fr(0), Fr(0)), (Fr(0), Fr(1), Fr(0)), (Fr(0), Fr(0), Fr(1)), (Fr(1, 3), Fr(2, 3), Fr(0)),
               (Fr(1, 3), Fr(0), Fr(2, 3)), (Fr(0), Fr(1, 3), Fr(2, 3))]:
        f = [sum((pt[j] * table4[i][j] for j in range(3)), Fr(0)) for i in range(3)]
        av = sum((pt[i] * f[i] for i in range(3)), Fr(0))
        t.check(all(fi <= av for fi in f), f"Fig 1 python NE check {pt}")

    # ---- Q1 probe (Section 9): the componentwise product game (A x A', u + u') has
    # sigma_{u+u'}(a, a') = sigma_u(a) INTERSECT sigma_{u'}(a'), for all integer payoffs with |A|, |A'| <= 2 and 3 x 2.
    for n1, n2 in ((1, 2), (2, 2), (3, 2)):
        u1 = [[A(z3.Int(f"g1_{n1}{n2}_{i}_{j}")) for j in range(n1)] for i in range(n1)]
        u2 = [[A(z3.Int(f"g2_{n1}{n2}_{i}_{j}")) for j in range(n2)] for i in range(n2)]
        t.check(all([distinct([e for r in u1 + u2 for e in r]), len(u1) == n1, len(u2) == n2]),
                f"Q1 probe variables |A|={n1} |A'|={n2}")
        pairs = [(i, j) for i in range(n1) for j in range(n2)]
        up: Pay = []
        for (i, j) in pairs:
            row2: list[z3.ArithRef] = []
            for (k2, l2) in pairs:
                row2.append(A(u1[i][k2] + u2[j][l2]))
            up.append(row2)
        claim = conj([conj([iff(sigma(up, ix)[0], conj([sigma(u1, i)[0], sigma(u2, j)[0]])),
                            iff(sigma(up, ix)[1], conj([sigma(u1, i)[1], sigma(u2, j)[1]]))])
                      for ix, (i, j) in enumerate(pairs)])
        prove(t, f"Q1 probe: sigma of product game = intersection, |A|={n1} |A'|={n2}", claim, 120000)
    # the lax comparison sigma_u(a) u sigma_u'(a') -> sigma_{u+u'}(a,a') (identity on A x A', codiagonal on K) fails:
    # conformity x conformity at (Dissent, Conform): union {eff, safe}, product sigma = {} (both eff and safe fail)
    cc = [[conf[i][k2] + conf[j][l2] for (k2, l2) in product(range(2), repeat=2)] for (i, j) in product(range(2), repeat=2)]
    t.check(py_sigma(conf, 0) | py_sigma(conf, 1) == {"eff", "safe"} and py_sigma(cc, 1) == set(),
            "Q1 probe: union-reading counterexample conformity x conformity at (Dissent, Conform)")

    finish(t, 85)


if __name__ == "__main__":
    main()
