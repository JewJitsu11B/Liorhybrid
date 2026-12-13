"""Independent checks for the institutional stag-hunt paper (exact arithmetic / sympy).

Prints PASS/FAIL counts. Run: python3 check_institutional_games.py
"""
from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction as F
from itertools import product

import sympy as sp

Table = list[list[F]]

PASS = FAIL = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


R, S, T, P = F(5), F(-2), F(3), F(2)  # Example 2.3 (ex:four)


def pure_ne(u1: Table, u2: Table) -> list[str]:
    """Pure Nash equilibria of a 2x2 game; u[a1][a2], action 0 = C, 1 = D."""
    out: list[str] = []
    for a1, a2 in product((0, 1), repeat=2):
        if u1[a1][a2] >= u1[1 - a1][a2] and u2[a1][a2] >= u2[a1][1 - a2]:
            out.append("CD"[a1] + "CD"[a2])
    return out


def game(kappa_u: F = F(0), kappa_c: F = F(0), delta: F = F(0)) -> tuple[Table, Table]:
    """Player 1 / player 2 payoff tables with uniform cost, cooperation tax, and extra cost on 1."""
    base = [[R, S], [T, P]]  # own payoff, rows = own action, cols = other's action
    u = [[base[a][b] - kappa_u - (kappa_c if a == 0 else 0) for b in (0, 1)] for a in (0, 1)]
    u1 = [[u[a][b] - (delta if a == 0 else 0) for b in (0, 1)] for a in (0, 1)]
    u2t = u  # player 2's own table
    u2 = [[u2t[b][a] for b in (0, 1)] for a in (0, 1)]  # indexed [a1][a2]
    return u1, u2


# Example 2.3 (ex:four) tables (G1..G4)
def tb(rows: list[list[int]]) -> Table:
    """Integer table as exact rationals."""
    return [[F(x) for x in row] for row in rows]


g1 = game()
check(g1 == (tb([[5, -2], [3, 2]]), tb([[5, 3], [-2, 2]])), "G1 table")
check(pure_ne(*g1) == ["CC", "DD"], "G1 equilibria")
g2 = game(kappa_u=F(4))
check(g2[0] == [[1, -6], [-1, -2]], "G2 table")
check(pure_ne(*g2) == ["CC", "DD"], "G2 equilibria")
g3 = game(kappa_c=F(4))
check(g3[0] == [[1, -6], [3, 2]], "G3 table")
check(pure_ne(*g3) == ["DD"], "G3 equilibria")
g4 = game(delta=F(3))
check(g4[0] == [[2, -5], [3, 2]] and g4[1] == [[5, 3], [-2, 2]], "G4 tables")
check(pure_ne(*g4) == ["DD"], "G4 equilibria")
check(sum(x[0][0] for x in [g4[0]]) + g4[1][0][0] == 7 and 2 * P == 4, "G4 welfare 7 vs 4")

# Propositions 3.5 (prop:tax) and 3.6 (prop:burden) thresholds on an exact grid of costs
D = R - S - T + P
for kc in [F(n, 4) for n in range(0, 25)]:
    u1, u2 = game(kappa_c=kc)
    dom = u1[1][0] > u1[0][0] and u1[1][1] > u1[0][1]
    check(dom == (kc > R - T), f"coop tax dominance at kappa={kc}")
    v1, v2 = game(delta=kc)
    dom1 = v1[1][0] > v1[0][0] and v1[1][1] > v1[0][1]
    check(dom1 == (kc > R - T), f"asym dominance at delta={kc}")
    qk = (P - S + kc) / D
    # indifference at q
    lhs = qk * (R - kc) + (1 - qk) * (S - kc)
    rhs = qk * T + (1 - qk) * P
    check(lhs == rhs, f"indifference at delta={kc}")
    check((qk < 1) == (kc < R - T), f"threshold<1 at delta={kc}")
check((P - S) / D == F(2, 3), "base threshold 2/3")

# Proposition 3.6(e) (prop:burden): at delta = R - T, payoff(C) - payoff(D) for player 1 equals -(1 - q) M
qs, Rs, Ss, Ts, Ps = sp.symbols("q R S T P", real=True)
dlt = Rs - Ts
diff = qs * (Rs - dlt) + (1 - qs) * (Ss - dlt) - (qs * Ts + (1 - qs) * Ps)
check(sp.expand(diff + (1 - qs) * (Rs - Ss - Ts + Ps)) == 0, "Prop 3.6(e) identity")
for p_ in [F(n, 12) for n in range(13)]:
    # q = 1: player 2's C is a best response iff p >= q2 (exact grid)
    c2 = p_ * R + (1 - p_) * S >= p_ * T + (1 - p_) * P
    check(c2 == (p_ >= (P - S) / D), f"Prop 3.6(e) player 2 at p={p_}")

# Risk dominance of DD in the base game: (P-S)^2 > (R-T)^2
check((P - S) ** 2 > (R - T) ** 2, "DD risk dominant")

# Proposition 3.2 (prop:ruin): ruin round under uniform cost kappa=4 at DD, W0 = 20
W0, kap = F(20), F(4)
w, n = W0, 0
while w > 0:
    w += P - kap
    n += 1
check(n == 10 and n == -(-W0 // (kap - P)), "ruin at round 10")
w, n = W0, 0
for _ in range(1000):
    w += R - kap
check(w > W0, "CC accumulates under kappa=4")

# Lemma 4.3 (lem:step) and Proposition 4.4 (prop:decay), symbolic
x, eta, r = sp.symbols("x eta r", real=True)
step = (r * x) * (x + eta * (1 - x)) + (1 - r * x) * ((1 - eta) * x)
check(sp.simplify(step - (1 - eta * (1 - r)) * x) == 0, "one-step identity")
# exact Markov chain check: enumerate all accept/reject paths of length <= 8
for (eta_v, r_v, x0) in [(F(1, 3), F(1, 2), F(3, 4)), (F(1, 5), F(4, 5), F(1, 2)), (F(1, 2), F(0), F(1))]:
    lam = 1 - eta_v * (1 - r_v)
    dist: dict[F, F] = {x0: F(1)}
    for t in range(1, 9):
        nd: dict[F, F] = {}
        for xv, pr in dist.items():
            pa = r_v * xv
            for nx, pp in ((xv + eta_v * (1 - xv), pa), ((1 - eta_v) * xv, 1 - pa)):
                if pp:
                    nd[nx] = nd.get(nx, F(0)) + pr * pp
        dist = nd
        ex = sum((xv * pr for xv, pr in dist.items()), F(0))
        check(ex == lam ** t * x0, f"E x_t closed form t={t} eta={eta_v} r={r_v}")

# Proposition 6.2 (prop:residual): retraction residual
# arbitrary positive weights: residual > 0; geometric weights rho>1: limit (rho-1) sum rho^{-s}
rho, t = sp.symbols("rho t", positive=True)
Kset = [3, 4, 7]
for rv in [sp.Rational(3, 2), sp.Integer(2), sp.Integer(3)]:
    num = sum(rv ** (t - s) for s in Kset)
    den = rv * (rv ** (t - 1) - 1) / (rv - 1)
    lim = sp.limit(num / den, t, sp.oo)
    check(sp.simplify(lim - (rv - 1) * sum(rv ** (-s) for s in Kset)) == 0, f"geometric residual rho={rv}")
# W_t closed form check
for fv in [F(3, 2), F(2), F(3)]:
    for tt in range(2, 12):
        check(sum((fv ** j for j in range(1, tt)), F(0)) == fv * (fv ** (tt - 1) - 1) / (fv - 1), "W_t closed form")
# nonincreasing weights: residual decreases to 0 numerically along a long horizon (exact rationals)
weights: list[Callable[[int], F]] = [lambda j: F(1, j), lambda j: F(1, j * j), lambda j: F(1)]
for wfun in weights:
    Wt = F(0)
    vals: list[F] = []
    for tt in range(2, 400):
        Wt += wfun(tt - 1)
        wnum = sum((wfun(tt - s) for s in Kset if s < tt), F(0))
        vals.append(wnum / Wt)
    check(all(v >= 0 for v in vals) and vals[-1] < F(1, 20), "nonincreasing weights residual -> 0")


# Section 6: window-m best-response dynamics
def run(
    m: int,
    q1: F,
    q2: F,
    hist1: list[int],
    hist2: list[int],
    rounds: int,
    obs1: Callable[[int, int], int] | None = None,
    q1_at: Callable[[int], F] | None = None,
) -> tuple[list[int], list[int]]:
    """hist lists of 1 (C) / 0 (D). obs1(t, true_a2) -> what player 1 observes; q1_at(t) threshold."""
    a1, a2 = list(hist1), list(hist2)
    o1 = list(hist2)
    for t in range(len(a1), len(a1) + rounds):
        b1 = F(sum(o1[t - m:t]), m)
        b2 = F(sum(a1[t - m:t]), m)
        th1 = q1_at(t) if q1_at else q1
        a1.append(1 if b1 >= th1 else 0)
        a2.append(1 if b2 >= q2 else 0)
        o1.append(obs1(t, a2[-1]) if obs1 else a2[-1])
    return a1, a2


q = F(2, 3)
# Proposition 6.4 (prop:robust): CC history, rumor of length k at rounds [t0, t0+k): stays CC iff k <= m(1-q)
for m in range(1, 9):
    for k in range(1, 3 * m + 2):
        t0 = m

        def obs(t: int, a: int, t0: int = t0, k: int = k) -> int:
            return 0 if t0 <= t < t0 + k else a
        a1, a2 = run(m, q, q, [1] * m, [1] * m, 60, obs1=obs)
        stays = all(a1) and all(a2)
        if k <= m * (1 - q):
            check(stays, f"robust m={m} k={k}")
# Example 6.5 (ex:cycle): m = 1, one round of rumor -> permanent alternation
a1, a2 = run(1, q, q, [1], [1], 40, obs1=lambda t, a: 0 if t == 1 else a)
check(a1[1] == 1 and a2[1] == 1, "m=1 round 1 CC")
check(all(a1[t] != a2[t] for t in range(2, 41)), "m=1 permanent miscoordination")
check(all(a1[t] != a1[t + 1] for t in range(2, 40)), "m=1 alternation")

# Theorem 6.6 (thm:accommodation): start DD, subsidy [t0, t0+k) makes C weakly dominant for 1
for m in range(1, 9):
    for delta in [F(0), F(1), F(3, 2), F(2), F(5, 2), F(3), F(4)]:
        q1 = (P - S + delta) / D
        for k in range(1, 3 * m + 2):
            t0 = m
            def q1_at(t: int, t0: int = t0, k: int = k, q1: F = q1) -> F:
                return F(-1) if t0 <= t < t0 + k else q1
            a1, a2 = run(m, q1, q, [0] * m, [0] * m, 80, q1_at=q1_at)
            tail_cc = all(a1[-20:]) and all(a2[-20:])
            tail_dd = not any(a1[-20:]) and not any(a2[-20:])
            if delta > R - T:
                check(tail_dd, f"no permanent effect m={m} delta={delta} k={k}")
            elif k >= 2 * m:
                check(tail_cc, f"permanent CC m={m} delta={delta} k={k}")
            if delta > R - T:
                # exact onset: DD from round t0+k+m on
                check(not any(a1[t0 + k:]) and not any(a2[t0 + k + m:]), f"DD onset m={m} k={k}")

# Theorem 6.6(c): without accommodation, -(P-S) < delta <= R-T keeps (D,D) forever from a (D,D) start
for m in range(1, 9):
    for delta in [F(-3), F(-1), F(0), F(1), F(2)]:
        q1 = (P - S + delta) / D
        a1, a2 = run(m, q1, q, [0] * m, [0] * m, 60)
        check(not any(a1) and not any(a2), f"no accommodation stays DD m={m} delta={delta}")

# Proposition 7.2 (prop:classify): classification of the burdened game, from mixed-strategy best responses
def ne_set_kind(Rg: F, Sg: F, Tg: F, Pg: F, d: F) -> str:
    """Classify Gamma_delta from its payoff tables alone (independent of igames.py)."""
    u1 = [[Rg - d, Sg - d], [Tg, Pg]]  # player 1, [own][other]
    u2 = [[Rg, Sg], [Tg, Pg]]
    cdom = u1[0][0] > u1[1][0] and u1[0][1] > u1[1][1]
    ddom = u1[1][0] > u1[0][0] and u1[1][1] > u1[0][1]
    strict_cc = u1[0][0] > u1[1][0] and u2[0][0] > u2[1][0]
    strict_dd = u1[1][1] > u1[0][1] and u2[1][1] > u2[0][1]
    pareto = u1[0][0] > u1[1][1] and u2[0][0] > u2[1][1]
    if cdom:
        return "C dominant"
    if ddom:
        return "dilemma" if pareto else "exclusion"
    if strict_cc and strict_dd and pareto:
        return "coordination"
    return "boundary"


def predicted(Rg: F, Sg: F, Tg: F, Pg: F, d: F) -> str:
    """Proposition 7.2 as stated."""
    if d < -(Pg - Sg):
        return "C dominant"
    if -(Pg - Sg) < d < Rg - Tg:
        return "coordination"
    if Rg - Tg < d < Rg - Pg:
        return "dilemma"
    if d > Rg - Tg and d >= Rg - Pg:
        return "exclusion"
    return "boundary"


games = [(F(5), F(-2), F(3), F(2)), (F(4), F(0), F(3), F(3)), (F(7), F(1), F(2), F(3, 2)), (F(3), F(-1), F(1), F(0))]
for (Rg, Sg, Tg, Pg) in games:
    for k in range(-80, 121):
        d = F(k, 8)
        check(ne_set_kind(Rg, Sg, Tg, Pg, d) == predicted(Rg, Sg, Tg, Pg, d), f"classify {(Rg, Sg, Tg, Pg)} d={d}")
        if Rg - Tg < d < Rg - Pg:  # (c): unique NE (D,D): no mixed equilibrium either (D strictly dominant)
            check((Pg - Sg + d) / (Rg - Sg - Tg + Pg) > 1, "dilemma: q1 > 1")
    check((Tg > Pg) == any(Rg - Tg < F(k, 64) < Rg - Pg for k in range(-640, 641)), "window nonempty iff T > P")
    for k in range(-80, 121):
        d = F(k, 8)
        check((2 * Pg < (Rg - d) + Rg) == (d < 2 * (Rg - Pg)), "joint surplus")
check(predicted(R, S, T, P, F(5, 2)) == "dilemma" and predicted(R, S, T, P, F(-1)) == "coordination", "Ex 7.6 classes")

# Theorem 7.5 (thm:collective): Nash equilibria of the contribution game, brute force over a deviation grid
def mpay(x: list[F], j: int, a: F, b: F) -> F:
    """Member payoff minus P."""
    return (b if sum(x) >= a else F(0)) - x[j]


def brute_ne(x: list[F], a: F, b: F) -> bool:
    """No member gains by any deviation in a grid that contains every exact candidate."""
    grid = sorted({F(k, 4) for k in range(0, 4 * 12 + 1)} | {max(F(0), a - (sum(x) - x[j])) for j in range(len(x))})
    for j in range(len(x)):
        for y in grid:
            dev = list(x)
            dev[j] = y
            if mpay(dev, j, a, b) > mpay(x, j, a, b):
                return False
    return True


def theorem_ne(x: list[F], a: F, b: F) -> bool:
    """Theorem 7.5(a)-(c): zero profile iff a >= b; exact profiles iff every x_j <= b; nothing else."""
    tot = sum(x)
    if tot == 0:
        return a >= b
    if tot == a:
        return all(v <= b for v in x)
    return False


b = R - P  # 3
vals = [F(k, 2) for k in range(0, 9)]
for n in (1, 2, 3):
    for a in (F(1), F(2), F(3), F(9, 2), F(6), F(8)):
        for x in product(vals, repeat=n):
            xs = list(x)
            check(brute_ne(xs, a, b) == theorem_ne(xs, a, b), f"contribution NE n={n} a={a} x={xs}")
        # (b): an exact profile with every x_j <= b exists iff a <= n b; (d) equal split improves iff a < n b
        exists = any(sum(x) == a and all(v <= b for v in x) for x in product([F(k, 4) for k in range(0, 4 * 4 + 1)], repeat=n))
        check(exists == (a <= n * b), f"exact NE exists n={n} a={a}")
        check((R - a / n > P) == (a < n * b), f"equal split n={n} a={a}")

# Example 7.6: delta = 8 at (5,-2,3,2): a* = 6, b = 3
a_star = F(8) - (R - T)
check(a_star == 6 and b == 3, "Ex 7.6 a*, b")
check(theorem_ne([F(0)] * 3, a_star, b) and brute_ne([F(0)] * 3, a_star, b), "Ex 7.6 zero NE n=3")
check(brute_ne([F(2)] * 3, a_star, b) and R - F(2) == 3, "Ex 7.6 equal split n=3, payoff 3")
check(not any(brute_ne([v], a_star, b) for v in vals if v > 0), "Ex 7.6 n=1: only the zero profile")
check(brute_ne([F(3), F(3)], a_star, b) and R - 3 == P, "Ex 7.6 n=2: split NE at payoff P")
check(R - (F(8) - a_star) == T, "participant payoff T at provision")

print(f"PASS={PASS} FAIL={FAIL}")
