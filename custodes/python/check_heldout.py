#!/usr/bin/env python3
"""Independent exact re-check of python/corpus/heldout: shortest walks in a graph, perfect equilibria of two players, and the
prisoner's dilemma played twice. No code is shared with the generator, the producers (custodes_cert) or the Lean modules.
Everything is decided from the stated graph or game, never from a stored table:

  walks         by listing them edge by edge, without potentials: the shortest one, or that there is none
  program       the matrix and the right-hand side of a certificate, row by row from the edges; then its potentials, its flow
                or its ray, edge by edge
  payoffs       of the game played twice by playing it: a strategy is a first act and an answer to the two first acts
  equilibrium   each player's strategy against every pure one, for pairs of strategies and for mixtures
  perfect       an equilibrium, a profile without a zero, and every part a best reply to it. For two players this is enough
                (perfect_of_tau); for more it would not be
  not perfect   an equilibrium in which another mixture of player 0 earns at least as much against every strategy of player 1 and
                more against one; and for each strategy that is used, a belief without a zero to which it is a best reply
  32 x 32       all pairs of full strategies, whose second act may look at both first acts

An entry is a sidecar and its certificate, or a sidecar alone for a theorem. It holds exactly the keys of its kind, and its
claim is the sentence that this script writes from what it decided, so a number or a word in it cannot be wrong unnoticed.
The texts beside the claim (source, assumptions, scope) are not read. `recheck` returns None or a named reason. The entries of
the corpus must pass, and each false one of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_heldout.py
"""
from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, cast

if sys.version_info >= (3, 11):
    import tomllib

    def read_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:
    def read_toml(text: str) -> dict[str, Any]:
        raise RuntimeError(f"reading a sidecar ({len(text)} characters) needs Python 3.11 or newer (tomllib)")

CORPUS = Path(__file__).resolve().parent / "corpus" / "heldout"
PATHS, PERFECT, REPEATED = "Custodes.LP.ShortestPath.", "Custodes.Games.Perfect.", "Custodes.Games.Repeated."

Vector = list[Fraction]
Edge = tuple[int, int, Fraction]                 # start, end, length
Walk = tuple[int, ...]                           # the numbers of the edges
Pay = Callable[[int, int], tuple[int, int]]      # the strategies of both players -> what both get
Game = tuple[int, Pay]                           # the number of strategies of each player, and the payoffs
Full = tuple[int, tuple[int, ...]]               # the first act; the second one at 2 * own first act + first act of the other
Entry = tuple[dict[str, Any], dict[str, Any] | None]     # a sidecar and its certificate, if there is one
npass = nfail = 0


class Refused(Exception):
    """An entry is not true; the text begins with the named reason."""


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def need(cond: bool, why: str) -> None:
    if not cond:
        raise Refused(why)


def numbers(v: object, n: int) -> Vector:
    """A list of n fractions, as a list of texts or as one text with blanks."""
    row = cast("list[object]", v) if isinstance(v, list) else v.split() if isinstance(v, str) else []
    if len(row) != n or not all(isinstance(x, str) for x in row):
        raise ValueError(f"not {n} fractions: {v}")
    return [Fraction(cast("str", x)) for x in row]


def rows(v: object, m: int, n: int) -> list[Vector]:
    out = cast("list[object]", v) if isinstance(v, list) else []
    if len(out) != m:
        raise ValueError(f"not {m} rows: {v}")
    return [numbers(r, n) for r in out]


def shown(v: Sequence[object]) -> str:
    return "(" + ", ".join(map(str, v)) + ")"


# ------------------------------------------------------------------------------------------- graphs

NODES, TARGET = 4, 3                             # the nodes 0 to 3; a walk starts at node 0
FIVE = [(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 3)]
GRAPHS = {name: [(a, b, Fraction(w)) for a, b, w in edges] for name, edges in
          ((f"{PATHS}graph_program", FIVE), (f"{PATHS}shortest", FIVE), (f"{PATHS}cut_program", FIVE[:3]))}


def ways(edges: list[Edge]) -> list[Walk]:
    """Every walk from node 0 to the target with fewer edges than there are nodes. No length is negative, and a walk with more
    edges meets a node twice, so leaving out the round trip makes it no longer."""
    found: list[Walk] = []
    unfinished: list[tuple[Walk, int]] = [((), 0)]
    for _ in range(NODES):
        found += [walk for walk, at in unfinished if at == TARGET]
        unfinished = [((*walk, k), b) for walk, at in unfinished for k, (a, b, _) in enumerate(edges) if a == at]
    return found


def leads(edges: list[Edge], walk: Walk) -> bool:
    """The edges follow each other from node 0 to the target."""
    at = 0
    for k in walk:
        if not 0 <= k < len(edges) or edges[k][0] != at:
            return False
        at = edges[k][1]
    return at == TARGET


def length(edges: list[Edge], walk: Walk) -> Fraction:
    return sum((edges[k][2] for k in walk), Fraction(0))


def stated_edges(side: dict[str, Any], name: str) -> list[Edge]:
    need(name in GRAPHS, f"link_unknown: {name}")
    edges = GRAPHS[name]
    # compared as fractions: a node number that is cut to a whole one could turn a node that is not there into one that is
    need(rows(side["edges"], len(side["edges"]), 3) == [[Fraction(a), Fraction(b), w] for a, b, w in edges],
         f"graph_mismatch: these edges are not those of {name}")
    need(all(w >= 0 for *_, w in edges), "negative_length: the listing of walks needs lengths of at least 0")
    return edges


def shortest(side: dict[str, Any], edges: list[Edge]) -> tuple[str, Fraction]:
    """The stated walk, which must be a shortest one, and its length."""
    walk = tuple(int(k) for k in str(side["walk"]).split())
    need(leads(edges, walk), f"not_a_walk: {walk} from node 0 to node {TARGET}")
    best = min(length(edges, w) for w in ways(edges))
    need(length(edges, walk) == best, f"not_shortest: {walk} has length {length(edges, walk)}, the shortest walk {best}")
    return ", ".join(map(str, walk)), best


def decide_walk(side: dict[str, Any]) -> str:
    edges = stated_edges(side, side["decl"])
    walk, best = shortest(side, edges)
    return (f"in the graph with {len(edges)} edges the edges {walk} lead from node 0 to node {TARGET} with length {best}, and no walk from node 0 "
            f"to node {TARGET} is shorter")


def decide_program(side: dict[str, Any], kind: str, data: dict[str, Any]) -> str:
    edges, n = stated_edges(side, side["link"]), NODES - 1
    for k, ((a, b, w), entries, bound) in enumerate(zip(edges, rows(data["A"], len(edges), n), numbers(data["b"], len(edges)), strict=True)):
        true = [Fraction(int(node == b) - int(node == a)) for node in range(1, NODES)]
        need(entries == true and bound == w, f"graph_mismatch: row {k} is {shown(entries)} <= {bound}, and the edge from {a} to {b} gives {shown(true)} <= {w}")
    goal = numbers(data["c"], n)
    need(goal == [Fraction(int(node == TARGET)) for node in range(1, NODES)], f"graph_mismatch: the objective {shown(goal)} is not node {TARGET}")
    x = [Fraction(0), *numbers(data["x"], n)]
    need(min(x) >= 0, f"negative_potential: {shown(x)}")
    for a, b, w in edges:
        need(x[b] - x[a] <= w, f"edge_broken: from {a} to {b} the potential grows by {x[b] - x[a]}, and the length is {w}")
    if kind == "Q.lp_unbounded":
        found = ways(edges)
        need(not found, f"walk_exists: the edges {found[:1]} lead to node {TARGET}")
        r = [Fraction(0), *numbers(data["r"], n)]
        need(min(r) >= 0 and r[TARGET] > 0 and all(r[b] <= r[a] for a, b, _ in edges), f"ray_broken: {shown(r)}")
        return (f"the potential of node {TARGET} in the program of the graph with {len(edges)} edges has no upper bound, and no walk leads from node 0 "
                f"to node {TARGET}")
    walk, best = shortest(side, edges)
    v, y = Fraction(data["v"]), numbers(data["y"], len(edges))
    need(v == x[TARGET] == best, f"bound_wrong: value {v}, potential {x[TARGET]}, shortest walk {best}")
    for node in range(1, NODES):
        kept = sum((f * (int(b == node) - int(a == node)) for f, (a, b, _) in zip(y, edges, strict=True)), Fraction(0))
        need(kept >= int(node == TARGET), f"flow_broken: node {node} keeps {kept}")
    need(min(y) >= 0 and sum((f * w for f, (*_, w) in zip(y, edges, strict=True)), Fraction(0)) == v, f"flow_broken: {shown(y)} does not cost {v}")
    return (f"the largest potential of node {TARGET} in the program of the graph with {len(edges)} edges is {v}, the length of a shortest walk from "
            f"node 0 to node {TARGET}, by the edges {walk}")


# ------------------------------------------------------------------------------------------- the game played twice

ROUND = {(0, 0): (3, 3), (0, 1): (0, 5), (1, 0): (5, 0), (1, 1): (1, 1)}      # act 0 cooperates, act 1 defects
PLANS: list[tuple[int, ...]] = list(product((0, 1), repeat=3))                # first act, after cooperation, after defection
FULL: list[Full] = [(first, answer) for first in (0, 1) for answer in product((0, 1), repeat=4)]


def as_full(plan: tuple[int, ...]) -> Full:
    """A plan does not look at its own first act."""
    first, after_c, after_d = plan
    return first, (after_c, after_d, after_c, after_d)


def as_plan(full: Full) -> tuple[int, ...]:
    first, answer = full
    return first, answer[2 * first], answer[2 * first + 1]


def play(p: Full, q: Full) -> tuple[int, int]:
    a, b = p[0], q[0]
    c, d = p[1][2 * a + b], q[1][2 * b + a]
    one, two = ROUND[a, b], ROUND[c, d]
    return one[0] + two[0], one[1] + two[1]


def play_plans(x: int, y: int) -> tuple[int, int]:
    return play(as_full(PLANS[x]), as_full(PLANS[y]))


def play_blind(x: int, y: int) -> tuple[int, int]:
    """The wrong game: the second act answers cooperation, whatever happened."""
    (a, c, _), (b, d, _) = PLANS[x], PLANS[y]
    one, two = ROUND[a, b], ROUND[c, d]
    return one[0] + two[0], one[1] + two[1]


def meaning(numbered: Sequence[int]) -> str:
    act = ("cooperate", "defect")
    return " (" + "; ".join(f"plan {k}: {act[a]} first, {act[r]} after cooperation, {act[q]} after defection"
                            for k in sorted(set(numbered)) for a, r, q in [PLANS[k]]) + ")"


# ------------------------------------------------------------------------------------------- games in one table

ROWS = ((4, 0, 1), (0, 4, 1), (3, 3, 1))
ONE_FIRST = "in the game in which both players get 1 if both choose their first strategy and 0 otherwise, the "
ROW_GAME = f"in the game in which player 0 gets the entry of the rows {', '.join(map(shown, ROWS))} and player 1 gets 0, the "


def both_first(a: int, b: int) -> tuple[int, int]:
    return (1, 1) if a == b == 0 else (0, 0)


def row_game(a: int, b: int) -> tuple[int, int]:
    return ROWS[a][b], 0


TABLES: dict[str, tuple[Game, str, str]] = {      # what a certificate links to: the game, the words before a pair, a strategy's name
    f"{REPEATED}repeated_table": ((8, play_plans), "in the prisoner's dilemma played twice the pair of plans ", "plan"),
    f"{PERFECT}both": ((2, both_first), f"{ONE_FIRST}pair of strategies ", "strategy")}


def changes(game: Game, x: int, y: int) -> list[list[int]]:
    """What each player gets with each of the own strategies while the other keeps to the pair (x, y)."""
    n, pay = game
    return [[pay(a, y)[0] for a in range(n)], [pay(x, b)[1] for b in range(n)]]


def is_equilibrium(game: Game, x: int, y: int) -> bool:
    return all(max(gets) <= now for gets, now in zip(changes(game, x, y), game[1](x, y), strict=True))


def pair_of(v: object, n: int) -> tuple[int, int]:
    p = cast("list[object]", v) if isinstance(v, list) else []
    if len(p) != 2 or not all(type(x) is int and 0 <= x < n for x in p):
        raise ValueError(f"not a pair of strategies: {v}")
    return cast("int", p[0]), cast("int", p[1])


def decide_game(side: dict[str, Any], kind: str, data: dict[str, Any]) -> str:
    game, words, unit = TABLES[side["link"]]
    n, pay = game
    for key in ("lo", "hi") if kind == "Q.game_interval_reject" else ("u",):
        need(data["s"] == [n, n], f"table_mismatch: sizes {data['s']}")
        for i, table in enumerate(rows(data[key], 2, n * n)):
            for (x, y), entry in zip(product(range(n), repeat=2), table, strict=True):
                need(entry == pay(x, y)[i], f"table_mismatch: player {i} at ({x}, {y}): {entry} in the table, {pay(x, y)[i]} in the game")
    x, y = pair_of(data["p"], n)
    now, named, tail = pay(x, y), [x, y], ""
    if unit == "plan":
        stated = [tuple(int(act) for act in str(plan).split()) for plan in side["plans"]]
        need(stated == [PLANS[x], PLANS[y]], f"plan_mismatch: the numbers ({x}, {y}) mean {PLANS[x]} and {PLANS[y]}, not {stated}")
    if kind == "Q.game_pareto_dominated":
        q = pair_of(data["q"], n)
        better = pay(*q)
        need(better[0] >= now[0] and better[1] >= now[1] and better != now, f"not_dominated: {q} pays {better}, ({x}, {y}) pays {now}")
        more = "more for both players" if better[0] > now[0] and better[1] > now[1] else "at least as much for both players and more for one"
        named, tail = [x, y, *q], f"pays {shown(now)}, and the pair {shown(q)} pays {shown(better)}, {more}"
    elif kind == "Q.game_pure_nash":
        need(is_equilibrium(game, x, y), f"not_an_equilibrium: ({x}, {y}) pays {now}, and a change alone up to {[max(g) for g in changes(game, x, y)]}")
        tail = f"is a pure equilibrium and pays {shown(now)}"
    else:
        need(not is_equilibrium(game, x, y), f"is_an_equilibrium: ({x}, {y})")
        who, gets = next((i, g) for i, g in enumerate(changes(game, x, y)) if max(g) > now[i])
        best = " or ".join(f"{unit} {k}" for k, g in enumerate(gets) if g == max(gets))
        tail = (f"pays {shown(now)} and is no equilibrium: by changing alone to {best} player {who} gets {max(gets)}, the most that any {unit} "
                "gets there")
    return f"{words}({x}, {y}) {tail}{meaning(named) if unit == 'plan' else ''}"


def decide_full(side: dict[str, Any]) -> str:
    """All pairs of full strategies: an equilibrium exactly when both follow the stated plan."""
    pays = {(p, q): play(p, q) for p, q in product(FULL, FULL)}
    best0, best1 = {q: max(pays[p, q][0] for p in FULL) for q in FULL}, {p: max(pays[p, q][1] for q in FULL) for p in FULL}
    found = {(p, q) for p, q in pays if pays[p, q] == (best0[q], best1[p])}
    mine, other = [tuple(int(act) for act in str(plan).split()) for plan in side["plans"]]
    wrong = [pair for pair in pays if (pair in found) != ((as_plan(pair[0]), as_plan(pair[1])) == (mine, other))]
    need(not wrong and mine == other, f"other_equilibria: {len(found)} pairs are equilibria, and {wrong[:1]} is not as the plans {mine}, {other} say")
    number = PLANS.index(mine)
    return ("in the prisoner's dilemma played twice, with a second act that may look at both first acts, each player has "
            f"{len(FULL)} full strategies, and a pair of them is an equilibrium exactly when both follow plan {number}, which {len(found)} of the {len(pays)} "
            f"pairs do{meaning([number])}")


# ------------------------------------------------------------------------------------------- perfect equilibria of two players

MIXED: dict[str, tuple[Game, str]] = {f"{PERFECT}both": ((2, both_first), ONE_FIRST), f"{PERFECT}rowGame": ((3, row_game), ROW_GAME)}
# what each theorem speaks of: the game and the profile
PROFILES = {f"{PERFECT}perfect_both_first": ("both", ["1 0", "1 0"]), f"{PERFECT}not_perfect_both_second": ("both", ["0 1", "0 1"]),
            f"{PERFECT}support_is_not_enough": ("rowGame", ["1/2 1/2 0", "0 0 1"])}


def distribution(d: Vector) -> Vector:
    need(min(d) >= 0 and sum(d) == 1, f"not_a_distribution: {shown(d)}")
    return d


def pure(n: int, a: int) -> Vector:
    return [Fraction(int(a == b)) for b in range(n)]


def against(game: Game, who: int, mixture: Vector) -> Vector:
    """What the mixture of player `who` earns against each strategy of the other."""
    n, pay = game
    return [sum((p * (pay(a, b)[0] if who == 0 else pay(b, a)[1]) for a, p in enumerate(mixture)), Fraction(0)) for b in range(n)]


def earns(game: Game, who: int, mixture: Vector, other: Vector) -> Fraction:
    return sum((p * e for p, e in zip(other, against(game, who, mixture), strict=True)), Fraction(0))


def is_best_reply(game: Game, who: int, mixture: Vector, other: Vector) -> bool:
    return all(earns(game, who, pure(game[0], a), other) <= earns(game, who, mixture, other) for a in range(game[0]))


def weakly_dominates(game: Game, mixture: Vector, part: Vector) -> bool:
    """For player 0."""
    a, b = against(game, 0, mixture), against(game, 0, part)
    return all(x >= y for x, y in zip(a, b, strict=True)) and a != b


def stated_profile(side: dict[str, Any]) -> tuple[Game, str, list[Vector]]:
    """The profile, which must be an equilibrium, and the beginning of the sentence."""
    need(side["game"] in MIXED, f"link_unknown: {side['game']}")
    game, words = MIXED[side["game"]]
    parts = [distribution(part) for part in rows(side["profile"], 2, game[0])]
    for who in (0, 1):
        need(is_best_reply(game, who, parts[who], parts[1 - who]), f"not_an_equilibrium: player {who} gains against {shown(parts[1 - who])}")
    return game, f"{words}profile {shown(parts[0])}, {shown(parts[1])} is ", parts


def of_the_theorem(side: dict[str, Any]) -> None:
    name, profile = PROFILES[side["decl"]]
    need((side["game"], side["profile"]) == (f"{PERFECT}{name}", profile), f"theorem_mismatch: {side['decl']} speaks of {profile} in {name}")


def decide_perfect(side: dict[str, Any]) -> str:
    game, words, parts = stated_profile(side)
    tau = [distribution(part) for part in rows(side["tau"], 2, game[0])]
    need(all(min(part) > 0 for part in tau), f"not_completely_mixed: {shown(tau[0])}, {shown(tau[1])}")
    for who in (0, 1):
        need(is_best_reply(game, who, parts[who], tau[1 - who]), f"not_a_best_reply: player {who} gains against {shown(tau[1 - who])}")
    of_the_theorem(side)
    return (f"{words}a perfect equilibrium: it is an equilibrium, and each part of it is a best reply to the completely mixed profile "
            f"{shown(tau[0])}, {shown(tau[1])}")


def decide_dominated(side: dict[str, Any]) -> str:
    game, words, parts = stated_profile(side)
    mixture = distribution(numbers(side["dominator"], game[0]))
    here, there = against(game, 0, parts[0]), against(game, 0, mixture)
    need(weakly_dominates(game, mixture, parts[0]), f"not_dominating: {shown(mixture)} earns {shown(there)}, the part of player 0 {shown(here)}")
    alone = ""
    if "beliefs" in side:
        n, used = game[0], [a for a, p in enumerate(parts[0]) if p]
        for a, belief in zip(used, rows(side["beliefs"], len(used), n * n), strict=True):
            need(min(belief) > 0 and sum(belief) == 1, f"belief_invalid: {shown(belief)}")
            columns = [sum(belief[b::n], Fraction(0)) for b in range(n)]      # the strategy of player 0 in the profile does not matter
            need(is_best_reply(game, 0, pure(n, a), columns), f"not_undominated: strategy {a} is no best reply to {shown(columns)}")
        alone = f"; no mixture weakly dominates {' or '.join(f'strategy {a}' for a in used)} by itself"
    of_the_theorem(side)
    return (f"{words}an equilibrium and is not perfect: against the strategies of player 1 the part of player 0 earns {shown(here)}, and the mixture "
            f"{shown(mixture)} earns {shown(there)}{alone}")


def grid(n: int, parts: int) -> list[Vector]:
    """All mixtures of n strategies in steps of 1 / parts."""
    return [[Fraction(k, parts) for k in ks] for ks in product(range(parts + 1), repeat=n) if sum(ks) == parts]


def exclusive(name: str) -> str | None:
    """On a grid, no mixture of player 0 is both weakly dominated and a best reply to a strategy of player 1 without a zero, and
    there are mixtures of either sort."""
    game = MIXED[f"{PERFECT}{name}"][0]
    mixtures = grid(game[0], 6)
    dominated = [m for m in mixtures if any(weakly_dominates(game, other, m) for other in mixtures)]
    replies = [m for m in mixtures if any(min(t) > 0 and is_best_reply(game, 0, m, t) for t in mixtures)]
    both = [m for m in dominated if m in replies]
    return f"{shown(both[0])} is both" if both else None if dominated and replies else "nothing to compare"


# ------------------------------------------------------------------------------------------- an entry

TEXTS = {"source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict"}
# kind of certificate: the verdict, the data, and the keys of the sidecar that hold numbers
KINDS: dict[str, tuple[str, set[str], set[str]]] = {
    "Q.lp_optimal": ("optimal", {"A", "b", "c", "x", "y", "v"}, {"edges", "walk"}),
    "Q.lp_unbounded": ("unreachable", {"A", "b", "c", "x", "r"}, {"edges"}),
    "Q.game_pure_nash": ("pure_equilibrium", {"s", "u", "p"}, set()),
    "Q.game_pareto_dominated": ("dominated", {"s", "u", "p", "q"}, set()),
    "Q.game_interval_reject": ("no_equilibrium", {"s", "lo", "hi", "p"}, set())}
# theorem: its module, the family, the verdict, the keys with numbers, and how it is decided
THEOREMS: dict[str, tuple[str, str, str, set[str], Callable[[dict[str, Any]], str]]] = {
    f"{PATHS}shortest": ("Optimization/ShortestPath", "shortest_path", "shortest", {"edges", "walk"}, decide_walk),
    f"{PERFECT}perfect_both_first": ("Games/Perfect", "games_perfect", "perfect", {"game", "profile", "tau"}, decide_perfect),
    f"{PERFECT}not_perfect_both_second": ("Games/Perfect", "games_perfect", "not_perfect", {"game", "profile", "dominator"}, decide_dominated),
    f"{PERFECT}support_is_not_enough": ("Games/Perfect", "games_perfect", "not_perfect", {"game", "profile", "dominator", "beliefs"}, decide_dominated),
    f"{REPEATED}full_equilibrium": ("Games/Repeated", "games_repeated", "only_equilibrium", {"plans"}, decide_full)}


def decided(side: dict[str, Any], cert: dict[str, Any] | None) -> str:
    """The true sentence of the entry."""
    if cert is None:
        need(side["decl"] in THEOREMS, f"theorem_unknown: {side['decl']}")
        module, family, verdict, keys, decide = THEOREMS[side["decl"]]
        need(set(side) == TEXTS | {"decl", "module", "family"} | keys, f"keys_mismatch: {sorted(side)} beside {side['decl']}")
        need((side["module"], side["family"]) == (f"lean/Custodes/{module}.lean", family), f"theorem_unknown: {side['decl']} in {side['module']}")
        need((side["expected"], side["expected_verdict"]) == ("ACCEPT", verdict), f"verdict_mismatch: {side['expected_verdict']}, not {verdict}")
        return decide(side)
    kind, data = cert["spec_id"], cert["data"]
    need(kind == side["spec_id"] and kind in KINDS, f"kind_mismatch: {kind}, the sidecar says {side['spec_id']}")
    verdict, own, keys = KINDS[kind]
    game = kind.startswith("Q.game_")
    need(side["link"] in (TABLES if game else GRAPHS), f"link_unknown: {side['link']} for the kind {kind}")
    plans = {"plans"} if side["link"] == f"{REPEATED}repeated_table" else set[str]()
    need(set(data) == own and set(side) == TEXTS | {"spec_id", "link"} | keys | plans, f"keys_mismatch: {sorted(data)}, {sorted(side)} for the kind {kind}")
    need((side["expected"], side["expected_verdict"]) == ("ACCEPT", verdict), f"verdict_mismatch: {side['expected_verdict']}, not {verdict}")
    return decide_game(side, kind, data) if game else decide_program(side, kind, data)


def recheck(side: dict[str, Any], cert: dict[str, Any] | None) -> str | None:
    """None when the entry is decided true and its claim is the decided sentence, else its named reason."""
    try:
        true = decided(side, cert)
        need(side["claim"] == true, f"claim_mismatch: decided is: {true}")
    except Refused as e:
        return str(e)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return f"malformed: {type(e).__name__}: {e}"
    return None


# ------------------------------------------------------------------------------------------- the false entries

# (name, what is wrong, named reason, (entry of the corpus, its changes)). A change of the certificate's data has `data.` before
# its key, and a table is written as one text of 64 numbers for each player. The first three fields are read by
# tools/audit/feature_audit.py. The certificates of `edge_reversed`, `history_dropped` and `replies_exchanged` are true of the
# program or table they hold, so no check of the certificate alone can refuse them.
PLANTED: list[tuple[str, str, str, tuple[str, dict[str, object]]]] = [
    ("potential_breaks_edge", "potentials_1_4_6_with_the_right_value", "edge_broken",
     ("shortest_path_optimal", {"data.x": ["1", "4", "6"]})),
    ("edge_reversed", "edge_2_read_as_2_to_1_with_its_own_optimum_7", "graph_mismatch",
     ("shortest_path_optimal", {"data.A": ["1 0 0", "0 1 0", "1 -1 0", "-1 0 1", "0 -1 1"], "data.x": ["1", "4", "7"],
                                "data.y": ["0", "1", "0", "0", "1"], "data.v": "7"})),
    ("path_too_long", "edges_1_and_4_of_length_7", "not_shortest", ("shortest_walk", {"walk": "1 4"})),
    ("reachable_called_unreachable", "all_five_edges_with_the_ray_of_the_cut_graph", "walk_exists",
     ("shortest_path_unreachable", {"link": "Custodes.LP.ShortestPath.graph_program", "edges": ["0 1 1", "0 2 4", "1 2 2", "1 3 6", "2 3 3"],
                                    "data.A": ["1 0 0", "0 1 0", "-1 1 0", "-1 0 1", "0 -1 1"], "data.b": ["1", "4", "2", "6", "3"]})),
    ("tau_not_a_reply", "second_strategies_against_even_chances", "not_a_best_reply", ("both_first_perfect", {"profile": ["0 1", "0 1"]})),
    ("tau_with_a_zero", "second_strategies_against_themselves", "not_completely_mixed",
     ("both_first_perfect", {"profile": ["0 1", "0 1"], "tau": ["0 1", "0 1"]})),
    ("dominator_does_not_dominate", "second_strategy_against_the_first", "not_dominating",
     ("both_second_not_perfect", {"profile": ["1 0", "1 0"], "dominator": "0 1"})),
    ("history_dropped", "second_act_always_answers_cooperation", "table_mismatch",
     ("repeated_defect_equilibrium", {"data.u": [
         "6 6 3 3 3 3 0 0 6 6 3 3 3 3 0 0 8 8 4 4 5 5 1 1 8 8 4 4 5 5 1 1 8 8 5 5 4 4 1 1 8 8 5 5 4 4 1 1 10 10 6 6 6 6 2 2 10 10 6 6 6 6 2 2",
         "6 6 8 8 8 8 10 10 6 6 8 8 8 8 10 10 3 3 4 4 5 5 6 6 3 3 4 4 5 5 6 6 3 3 5 5 4 4 6 6 3 3 5 5 4 4 6 6 0 0 1 1 1 1 2 2 0 0 1 1 1 1 2 2"]})),
    ("replies_exchanged", "number_4a_plus_2q_plus_r_for_both_players", "table_mismatch",
     ("repeated_defect_equilibrium", {"data.u": [
         "6 3 6 3 3 0 3 0 8 4 8 4 3 0 3 0 6 3 6 3 5 1 5 1 8 4 8 4 5 1 5 1 8 8 5 5 4 4 1 1 10 10 6 6 4 4 1 1 8 8 5 5 6 6 2 2 10 10 6 6 6 6 2 2",
         "6 8 6 8 8 10 8 10 3 4 3 4 8 10 8 10 6 8 6 8 5 6 5 6 3 4 3 4 5 6 5 6 3 3 5 5 4 4 6 6 0 0 1 1 4 4 6 6 3 3 5 5 1 1 2 2 0 0 1 1 1 1 2 2"]})),
    ("copy_called_equilibrium", "plan_1_against_itself", "not_an_equilibrium",
     ("repeated_defect_equilibrium", {"data.p": [1, 1], "plans": ["0 0 1", "0 0 1"]}))]


def corpus() -> dict[str, Entry]:
    out: dict[str, Entry] = {}
    for path in sorted(CORPUS.glob("*.meta.toml")):
        stem = path.name.removesuffix(".meta.toml")
        side = read_toml(path.read_text(encoding="utf-8"))
        out[stem] = side, None if "decl" in side else json.loads(path.with_name(f"{stem}.json").read_text(encoding="utf-8"))
    return out


def altered(entry: Entry, new: dict[str, object]) -> Entry:
    """A copy of the entry with some values replaced or added; a matrix may be given as one text for each row."""
    side, cert = copy.deepcopy(entry)
    for key, value in new.items():
        if key.startswith("data."):
            assert cert is not None
            split = key in ("data.A", "data.u", "data.lo", "data.hi") and isinstance(value, list)
            cert["data"][key[5:]] = [str(row).split() for row in cast("list[object]", value)] if split else value
        else:
            side[key] = value
    return side, cert


def main() -> None:
    entries = corpus()
    alone = sorted(p.stem for p in CORPUS.glob("*.json") if entries.get(p.stem, ({}, None))[1] is None)
    ok(not alone, f"certificates without a sidecar: {alone}")
    ok(sum(cert is not None for _, cert in entries.values()) == 6 and len(entries) == 11, "six certificates and five theorems")
    for stem, (side, cert) in entries.items():
        why = recheck(side, cert)
        ok(why is None, f"{stem}: {why}")
    for name, edges in GRAPHS.items():
        lists = [walk for n in range(NODES) for walk in product(range(len(edges)), repeat=n)]
        ok([walk for walk in lists if leads(edges, walk)] == sorted(ways(edges), key=lambda w: (len(w), w)), f"two ways of finding the walks of {name}")
    pairs = list(product(range(8), repeat=2))
    found = [pair for pair in pairs if is_equilibrium((8, play_plans), *pair)]
    ok(found == [(7, 7)], f"pure equilibria of the game played twice: {found}")
    differ = sum(play_plans(*pair) != play_blind(*pair) for pair in pairs)
    ok(differ == 28 and is_equilibrium((8, play_blind), 7, 7) and (play_plans(1, 7), play_blind(1, 7)) == ((1, 6), (0, 10)),
       f"the table without memory: {differ} pairs pay something else")
    for name in ("both", "rowGame"):
        why = exclusive(name)
        ok(why is None, f"dominated mixtures and best replies in {name}: {why}")
    for name, how, want_reason, (stem, new) in PLANTED:
        why = recheck(*altered(entries[stem], new)) if stem in entries else "no such entry"
        ok(why is not None and why.startswith(want_reason + ":"), f"planted {name}/{how}: expected {want_reason}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
