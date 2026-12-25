#!/usr/bin/env python3
"""Independent re-check of the F2 finite-game certificates, in sympy, sharing no code with custodes_cert
(neither the producers in custodes_cert.games nor the spec decoders) and none with the Lean checker.

Every claim is re-decided from the payoff tables. Where a witness exists it is checked as well, but the
verdict on the claim never depends on it, except for the mixed and epsilon equilibria, where the profile IS
the claim.

  Q.game_pure_nash         every unilateral deviation from p, exhaustively
  Q.game_no_pure_nash      every profile, exhaustively: each has a profitable deviation
  Q.game_mixed_nash        probabilities sum to 1; every pure strategy in a player's support earns the same,
                           and none earns more (the support characterisation, not Lean's deviation bound)
  Q.game_eps_nash          the largest pure-deviation gain is at most eps
  Q.game_dominated         decided WITHOUT the witness, by Pearce's lemma: a is strictly dominated exactly
                           when no belief over the others' profiles makes it a best response, i.e. when the
                           polytope { beta in the simplex : E_beta u(b) <= E_beta u(a) for all b } is empty.
                           It lies in the simplex, so it is empty exactly when it has no vertex; every vertex
                           is found by solving each choice of tight constraints (sympy, exact). The witness mu
                           is then checked directly as well.
  Q.game_undominated       the same polytope is nonempty, and the witness belief lies in it
  Q.game_pareto_efficient  every outcome, exhaustively
  Q.game_pareto_dominated  q against p componentwise, and p is not efficient by exhaustion
  Q.game_correlated        pi is a distribution and, for every recommendation with positive mass, no switch
                           raises the conditional expected payoff (conditioned by division, unlike Lean's
                           unnormalised sums)
  Q.game_not_correlated    the same test fails
  Q.game_zero_sum_value    decided WITHOUT the witness by the Shapley-Snow characterisation: the value is
                           the largest t over square subgames (rows R, columns C) whose equalising row
                           mixture is nonnegative and earns at least t against every column; then the
                           witness pair is checked to guarantee v from both sides
  Q.game_interval_*        every corner of the box over the entries the claim reads (p and each unilateral
                           deviation, per player), exhaustively: ACCEPT iff every corner is an equilibrium,
                           REJECT iff none is, ABSTAIN iff both kinds occur; the equilibrium set in the box is
                           monotone in those entries, so its extreme points are corners

Exponential in the size of the game, which is the point: a slow, obviously correct second route for the
corpus. Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0.

    python python/check_games.py [certificate.json ...]     (default: python/corpus/games/*.json)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, cast

import sympy as sp

MAX_SUBSETS = 200_000
npass = nfail = 0
Prof = tuple[int, ...]


def ok(name: str, cond: object) -> None:
    global npass, nfail
    if bool(cond):
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def rat(s: object) -> sp.Expr:
    if not isinstance(s, str):
        raise ValueError(f"not a rational string: {s!r}")
    return sp.Rational(s)


def vec(v: object) -> list[sp.Expr]:
    if not isinstance(v, list):
        raise ValueError("not a vector")
    return [rat(x) for x in cast("list[object]", v)]


def ints(v: object) -> list[int]:
    if not isinstance(v, list):
        raise ValueError("not a list of integers")
    xs = cast("list[object]", v)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in xs):
        raise ValueError("not a list of integers")
    return list(cast("list[int]", xs))


class Game:
    def __init__(self, d: dict[str, Any], key: str = "u") -> None:
        self.s = ints(d["s"])
        self.n = len(self.s)
        self.profiles: list[Prof] = list(itertools.product(*(range(k) for k in self.s)))
        tabs = [vec(r) for r in d[key]]
        if len(tabs) != self.n or any(len(t) != len(self.profiles) for t in tabs):
            raise ValueError("payoff tables do not match s")
        # profile -> payoffs, by enumerating profiles in product order (a different route from an index formula)
        self.u: dict[Prof, list[sp.Expr]] = {p: [tabs[i][k] for i in range(self.n)] for k, p in enumerate(self.profiles)}

    def dev(self, p: Prof, i: int, a: int) -> Prof:
        return p[:i] + (a,) + p[i + 1:]

    def is_nash(self, p: Prof) -> bool:
        return all(self.u[self.dev(p, i, a)][i] <= self.u[p][i] for i in range(self.n) for a in range(self.s[i]))

    def value(self, sigma: list[list[sp.Expr]], i: int, a: int | None = None) -> sp.Expr:
        """Expected payoff of i under sigma, or of i playing a against the others' sigma."""
        tot: sp.Expr = sp.Integer(0)
        for p in self.profiles:
            if a is not None and p[i] != a:
                continue
            w: sp.Expr = sp.Integer(1)
            for j, x in enumerate(p):
                if a is None or j != i:
                    w *= sigma[j][x]
            tot += w * self.u[p][i]
        return tot

    def others(self, i: int) -> list[Prof]:
        return list(itertools.product(*(range(k) for j, k in enumerate(self.s) if j != i)))

    def full(self, i: int, o: Prof, a: int) -> Prof:
        return o[:i] + (a,) + o[i:]

    def belief_vertices(self, i: int, a: int) -> list[list[sp.Expr]]:
        """Vertices of { beta >= 0, sum beta = 1, sum_o beta_o (u(b,o) - u(a,o)) <= 0 for all b }."""
        O = self.others(i)
        K = len(O)
        G = [[self.u[self.full(i, o, b)][i] - self.u[self.full(i, o, a)][i] for o in O] for b in range(self.s[i])]
        rows = G + [[sp.Integer(-1) if t == j else sp.Integer(0) for t in range(K)] for j in range(K)]
        if math.comb(len(rows), K - 1) > MAX_SUBSETS:
            raise ValueError("too large for vertex enumeration")
        out: list[list[sp.Expr]] = []
        for S in itertools.combinations(range(len(rows)), K - 1):
            M = sp.Matrix([rows[t] for t in S] + [[sp.Integer(1)] * K])
            if M.det() == 0:
                continue
            sol = cast("Any", M).LUsolve(sp.Matrix([0] * (K - 1) + [1]))
            beta: list[sp.Expr] = [cast("sp.Expr", sol[t]) for t in range(K)]
            if all(x >= 0 for x in beta) and all(sum((g * x for g, x in zip(r, beta)), sp.Integer(0)) <= 0 for r in G):
                out.append(beta)
        return out


def zero_sum_value(g: Game) -> sp.Expr:
    """max over square subgames of the equalising value, among those whose row mixture is a guarantee."""
    A = [[g.u[(r, c)][0] for c in range(g.s[1])] for r in range(g.s[0])]
    best: sp.Expr | None = None
    for k in range(1, min(g.s) + 1):
        for R in itertools.combinations(range(g.s[0]), k):
            for C in itertools.combinations(range(g.s[1]), k):
                # unknowns x_R (k) and t: sum_r x_r A[r][c] = t for c in C, sum x = 1
                M = sp.Matrix([[A[r][c] for r in R] + [-1] for c in C] + [[1] * k + [0]])
                if M.det() == 0:
                    continue
                sol = cast("Any", M).LUsolve(sp.Matrix([0] * k + [1]))
                x = [cast("sp.Expr", sol[t]) for t in range(k)]
                t = cast("sp.Expr", sol[k])
                if all(v >= 0 for v in x) and all(
                        sum((x[j] * A[r][c] for j, r in enumerate(R)), sp.Integer(0)) >= t for c in range(g.s[1])):
                    best = t if best is None or t > best else best
    if best is None:
        raise ValueError("no square subgame gives a guarantee")
    return best


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check(path: Path) -> None:
    c: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    sid, d, tag = c["spec_id"], c["data"], path.stem
    g = Game(d, "lo" if sid.startswith("Q.game_interval_") else "u")

    def prof(k: str) -> Prof:
        p = ints(d[k])
        if len(p) != g.n or not all(0 <= x < k2 for x, k2 in zip(p, g.s)):
            raise ValueError(f"{k} is not a profile")
        return tuple(p)

    def mixed(k: str) -> list[list[sp.Expr]]:
        sig = [vec(r) for r in d[k]]
        if len(sig) != g.n or any(len(r) != k2 for r, k2 in zip(sig, g.s)):
            raise ValueError("sigma does not match s")
        return sig

    def is_dist(r: list[sp.Expr]) -> bool:
        return all(x >= 0 for x in r) and sum(r, sp.Integer(0)) == 1

    def pareto_dom(q: Prof, p: Prof) -> bool:
        return all(g.u[p][i] <= g.u[q][i] for i in range(g.n)) and any(g.u[p][i] < g.u[q][i] for i in range(g.n))

    if sid == "Q.game_pure_nash":
        ok(f"{tag}: no profitable unilateral deviation from p", g.is_nash(prof("p")))
    elif sid == "Q.game_no_pure_nash":
        ok(f"{tag}: every profile has a profitable deviation", not any(g.is_nash(p) for p in g.profiles))
    elif sid in ("Q.game_mixed_nash", "Q.game_eps_nash"):
        sig = mixed("sigma")
        eps = rat(d["eps"]) if sid == "Q.game_eps_nash" else sp.Integer(0)
        ok(f"{tag}: every player's mixture is a probability vector", all(is_dist(r) for r in sig))
        for i in range(g.n):
            vals = [g.value(sig, i, a) for a in range(g.s[i])]
            best = max(vals)
            if sid == "Q.game_mixed_nash":
                sup = [vals[a] for a in range(g.s[i]) if sig[i][a] != 0]
                ok(f"{tag}: player {i}: every strategy in the support earns the best reply value {best}",
                   all(v == best for v in sup))
            else:
                ok(f"{tag}: player {i}: best pure deviation gains at most eps = {eps}", best - g.value(sig, i) <= eps)
    elif sid in ("Q.game_dominated", "Q.game_undominated"):
        i, a = d["i"], d["a"]
        if not (isinstance(i, int) and 0 <= i < g.n and isinstance(a, int) and 0 <= a < g.s[i]):
            raise ValueError("i, a out of range")
        V = g.belief_vertices(i, a)
        if sid == "Q.game_dominated":
            mu = vec(d["mu"])
            ok(f"{tag}: no belief makes strategy {a} a best response (witness not read)", not V)
            ok(f"{tag}: the witness mixture is a distribution and strictly better against every profile",
               len(mu) == g.s[i] and is_dist(mu) and all(
                   g.u[g.full(i, o, a)][i] < sum((mu[b] * g.u[g.full(i, o, b)][i] for b in range(g.s[i])), sp.Integer(0))
                   for o in g.others(i)))
        else:
            beta = vec(d["beta"])
            ok(f"{tag}: some belief makes strategy {a} a best response (witness not read)", bool(V))
            # the certificate's belief is over full profiles; marginalise out player i's own coordinate
            w = {p: x for p, x in zip(g.profiles, beta)}
            marg = [sum((w[g.full(i, o, b)] for b in range(g.s[i])), sp.Integer(0)) for o in g.others(i)]
            ok(f"{tag}: the witness belief is a distribution under which strategy {a} is a best response",
               len(beta) == len(g.profiles) and is_dist(beta) and all(
                   sum((m * (g.u[g.full(i, o, b)][i] - g.u[g.full(i, o, a)][i]) for m, o in zip(marg, g.others(i))),
                       sp.Integer(0)) <= 0 for b in range(g.s[i])))
    elif sid == "Q.game_pareto_efficient":
        p = prof("p")
        ok(f"{tag}: no outcome Pareto-dominates p", not any(pareto_dom(q, p) for q in g.profiles))
    elif sid == "Q.game_pareto_dominated":
        p, q = prof("p"), prof("q")
        ok(f"{tag}: some outcome Pareto-dominates p (witness not read)", any(pareto_dom(r, p) for r in g.profiles))
        ok(f"{tag}: the witness q Pareto-dominates p", pareto_dom(q, p))
    elif sid in ("Q.game_correlated", "Q.game_not_correlated"):
        pi = vec(d["pi"])
        if len(pi) != len(g.profiles):
            raise ValueError("pi does not match the profiles")
        w = dict(zip(g.profiles, pi))
        good = is_dist(pi)
        if good:
            for i in range(g.n):
                for a in range(g.s[i]):
                    mass = sum((w[g.full(i, o, a)] for o in g.others(i)), sp.Integer(0))
                    if mass == 0:
                        continue
                    stay = sum((w[g.full(i, o, a)] * g.u[g.full(i, o, a)][i] for o in g.others(i)), sp.Integer(0)) / mass
                    for b in range(g.s[i]):
                        switch = sum((w[g.full(i, o, a)] * g.u[g.full(i, o, b)][i] for o in g.others(i)),
                                     sp.Integer(0)) / mass
                        good = good and bool(switch <= stay)
        want = sid == "Q.game_correlated"
        ok(f"{tag}: pi {'is' if want else 'is not'} a correlated equilibrium", good == want)
    elif sid == "Q.game_zero_sum_value":
        if g.n != 2:
            raise ValueError("not two players")
        v = rat(d["v"])
        sig = mixed("sigma")
        ok(f"{tag}: zero-sum", all(g.u[p][1] == -g.u[p][0] for p in g.profiles))
        ok(f"{tag}: the value is {v} (Shapley-Snow, witness not read)", zero_sum_value(g) == v)
        ok(f"{tag}: the witness pair is mixed", all(is_dist(r) for r in sig))
        ok(f"{tag}: player 0's mixture guarantees at least v against every column",
           all(g.value([sig[0], [sp.Integer(int(c == b)) for c in range(g.s[1])]], 0) >= v for b in range(g.s[1])))
        ok(f"{tag}: player 1's mixture holds player 0 to at most v against every row",
           all(g.value([[sp.Integer(int(r == a)) for r in range(g.s[0])], sig[1]], 0) <= v for a in range(g.s[0])))
    elif sid.startswith("Q.game_interval_"):
        lo, hi = g.u, Game(d, "hi").u
        p = prof("p")
        ok(f"{tag}: the box is non-empty", all(lo[q][i] <= hi[q][i] for q in g.profiles for i in range(g.n)))
        cells: list[tuple[int, Prof]] = []
        for i in range(g.n):
            for a in range(g.s[i]):
                cells.append((i, g.dev(p, i, a)))
        cells = sorted(set(cells))
        verdicts: set[bool] = set()
        for corner in itertools.product((0, 1), repeat=len(cells)):
            val = {cell: (hi if bit else lo)[cell[1]][cell[0]] for cell, bit in zip(cells, corner)}
            verdicts.add(all(val[(i, g.dev(p, i, a))] <= val[(i, p)] for i in range(g.n) for a in range(g.s[i])))
        want = {"Q.game_interval_accept": {True}, "Q.game_interval_reject": {False},
                "Q.game_interval_abstain": {True, False}}[sid]
        ok(f"{tag}: the corners of the box give {sorted(verdicts)}", verdicts == want)
        if sid == "Q.game_interval_abstain":
            for k, eq in (("u_yes", True), ("u_no", False)):
                t = Game(d, k)
                ok(f"{tag}: {k} lies in the box", all(lo[q][i] <= t.u[q][i] <= hi[q][i] for q in g.profiles
                                                      for i in range(g.n)))
                ok(f"{tag}: p {'is' if eq else 'is not'} an equilibrium under {k}", t.is_nash(p) == eq)
    else:
        ok(f"{tag}: known game spec {sid}", False)


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((Path(__file__).parent / "corpus" / "games").glob("*.json"))
    for p in paths:
        try:
            check(p)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            ok(f"{p.stem}: well-formed ({type(e).__name__}: {e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
