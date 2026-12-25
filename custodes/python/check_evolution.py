"""Independent exact check of the evolution certificates (lean/Custodes/Games/Evolution.lean and Potential.lean).

Shares no code with custodes_cert. Three parts, all with whole numbers and fractions only:

  1. the statements on small and random instances: for two strategies the certificate exists exactly for the stable
     mixtures, and stability is decided there by the two pure strategies alone; for three strategies no mixture of a grid
     enters where the certificate exists; a potential built from a table is found again, its maximizers are equilibria, and a
     game has a potential exactly when every loop of two players closes;
  2. every certificate of python/corpus/evolution is decided from its data, and its claim a second time without its
     witness: positive definite by the leading minors instead of the factors, and a potential by building one from the first
     profile, which either fits every single change or runs into a contradiction;
  3. planted faults, each a corpus certificate changed in one place, are refused for their named reason, and the second
     decision agrees with what the table says about the claim itself.

A refusal reads `<reason>: <detail>`. The reasons, in the order in which they are tested:

    Q.game_ess           x_is_dist, x_best_reply, best_replies_listed, ldl_product, l_unit_lower, pivots_positive
    Q.game_not_ess       x_is_dist, y_is_dist, y_differs, y_refutes
    Q.game_potential     potential_exact, p_maximizes
    Q.game_no_potential  loop_sum_nonzero
    all                  malformed (keys, lengths, ranges, order, spelling of numbers)

    python python/check_evolution.py                 (everything)
    python python/check_evolution.py cert.json ...   (decide only these certificates, from their data)
"""
import json
import random
import re
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as Fr
from itertools import product
from math import prod
from pathlib import Path
from typing import cast

CORPUS = Path(__file__).resolve().parent / "corpus" / "evolution"
MOST_STRATEGIES, MOST_PLAYERS, MOST_PROFILES = 16, 6, 4096
Rows = list[list[Fr]]
Profile = tuple[int, ...]
Payoffs = dict[Profile, Fr]
npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


# ---------------------------------------------------------------- reading a certificate

def as_obj(v: object) -> dict[str, object] | None:
    """v as a JSON object (values unchecked), or None."""
    return cast("dict[str, object]", v) if isinstance(v, dict) else None


def entries(v: object, what: str, lo: int, hi: int) -> list[object]:
    if not isinstance(v, list) or not lo <= len(cast("list[object]", v)) <= hi:
        raise ValueError(f"{what} is not a list of {lo} to {hi} entries")
    return cast("list[object]", v)


def whole(v: object, what: str, below: int, least: int = 0) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not least <= v < below:
        raise ValueError(f"{what} is not a whole number from {least} to {below - 1}")
    return v


def fraction(v: object, what: str) -> Fr:
    if not isinstance(v, str) or not re.fullmatch(r"-?[0-9]+(/[0-9]*[1-9][0-9]*)?", v) or str(Fr(v)) != v:
        raise ValueError(f"{what} is not a canonical fraction")
    return Fr(v)


def vector(d: dict[str, object], key: str, n: int) -> list[Fr]:
    return [fraction(v, key) for v in entries(d[key], key, n, n)]


def rows(d: dict[str, object], key: str, n: int, width: int) -> Rows:
    return [[fraction(v, key) for v in entries(r, key, width, width)] for r in entries(d[key], key, n, n)]


def symmetric(d: dict[str, object]) -> tuple[Rows, list[Fr]]:
    n = len(entries(d["A"], "A", 1, MOST_STRATEGIES))
    return rows(d, "A", n, n), vector(d, "x", n)


def finite(d: dict[str, object]) -> tuple[list[int], list[Payoffs]]:
    """The number of strategies of each player, and each player's payoff at each profile; the last player changes first."""
    s = [whole(v, "s", MOST_PROFILES + 1, 1) for v in entries(d["s"], "s", 1, MOST_PLAYERS)]
    if prod(s) > MOST_PROFILES:
        raise ValueError(f"more than {MOST_PROFILES} profiles")
    return s, [by_profile(s, r) for r in rows(d, "u", len(s), prod(s))]


def by_profile(s: Sequence[int], values: Sequence[Fr]) -> Payoffs:
    return dict(zip(product(*map(range, s)), values))


def profile(d: dict[str, object], s: Sequence[int]) -> Profile:
    return tuple(whole(v, "p", k) for v, k in zip(entries(d["p"], "p", len(s), len(s)), s))


# ---------------------------------------------------------------- deciding stability

def not_mixture(x: Sequence[Fr]) -> str | None:
    if any(t < 0 for t in x):
        return f"an entry is {min(x)}"
    return None if sum(x) == 1 else f"the entries add up to {sum(x)}"


def average(A: Rows, x: Sequence[Fr], y: Sequence[Fr]) -> Fr:
    """What x earns against y."""
    return sum((x[a] * A[a][b] * y[b] for a in range(len(x)) for b in range(len(y))), Fr(0))


def single(n: int, a: int) -> list[Fr]:
    return [Fr(a == b) for b in range(n)]


def step(n: int, r: int, o: int) -> list[Fr]:
    """The direction from strategy o to strategy r."""
    return [p - q for p, q in zip(single(n, r), single(n, o))]


def slopes(A: Rows, B: Sequence[int]) -> Rows:
    """Minus the symmetric part of A in the directions from B[0] to each other entry of B."""
    way = [step(len(A), r, B[0]) for r in B[1:]]
    return [[-(average(A, v, w) + average(A, w, v)) / 2 for w in way] for v in way]


def determinant(M: Rows) -> Fr:
    if not M:
        return Fr(1)
    return sum(((-1) ** j * M[0][j] * determinant([r[:j] + r[j + 1:] for r in M[1:]])
                for j in range(len(M)) if M[0][j]), Fr(0))


def best_replies(A: Rows, x: Sequence[Fr]) -> list[int]:
    n = len(x)
    earned = [average(A, single(n, a), x) for a in range(n)]
    return [a for a in range(n) if earned[a] == max(earned)]


def certified(A: Rows, x: Sequence[Fr]) -> bool:
    """Whether a certificate Q.game_ess exists for x: a mixture of best replies to itself, and every leading minor of the
    slopes between all best replies is positive."""
    B = best_replies(A, x)
    if not_mixture(x) or average(A, x, x) != average(A, single(len(x), B[0]), x):
        return False
    M = slopes(A, B)
    return all(determinant([r[:k] for r in M[:k]]) > 0 for k in range(1, len(B)))


def enters(A: Rows, x: Sequence[Fr], y: Sequence[Fr]) -> bool:
    """y, another mixture than x, earns more against x, or as much against x and at least as much against y."""
    gain = average(A, y, x) - average(A, x, x)
    return gain > 0 or (gain == 0 and average(A, y, y) >= average(A, x, y))


def ess_reason(d: dict[str, object]) -> str | None:
    A, x = symmetric(d)
    n = len(x)
    B = [whole(v, "B", n) for v in entries(d["B"], "B", 1, n)]
    if any(a >= b for a, b in zip(B, B[1:])):
        raise ValueError("B is not strictly increasing")
    m = len(B) - 1
    L, pivots = rows(d, "L", m, m), vector(d, "dv", m)
    M = slopes(A, B)
    if why := not_mixture(x):
        return f"x_is_dist: {why}"
    own, earned = average(A, x, x), [average(A, single(n, a), x) for a in range(n)]
    if max(earned) > own:
        return f"x_best_reply: strategy {earned.index(max(earned))} earns {max(earned)} against x, x earns {own}"
    if B != (tied := [a for a in range(n) if earned[a] == own]):
        return f"best_replies_listed: B is {B}, the strategies that earn as much as x are {tied}"
    for i, j in product(range(m), repeat=2):
        if (have := sum((L[i][k] * pivots[k] * L[j][k] for k in range(m)), Fr(0))) != M[i][j]:
            return f"ldl_product: the factors give {have} at ({i}, {j}), the tangent matrix has {M[i][j]}"
    for i, j in product(range(m), repeat=2):
        if j >= i and L[i][j] != (i == j):
            return f"l_unit_lower: L has {L[i][j]} at ({i}, {j})"
    if m and min(pivots) <= 0:
        return f"pivots_positive: a pivot is {min(pivots)}"
    return None


def ess_holds(d: dict[str, object]) -> bool:
    A, x = symmetric(d)
    return certified(A, x)


def not_ess_reason(d: dict[str, object]) -> str | None:
    A, x = symmetric(d)
    y = vector(d, "y", len(x))
    if why := not_mixture(x):
        return f"x_is_dist: {why}"
    if why := not_mixture(y):
        return f"y_is_dist: {why}"
    if x == y:
        return "y_differs: y is x"
    if not enters(A, x, y):
        return (f"y_refutes: against x, y earns {average(A, y, x)} and x {average(A, x, x)}; against y, y earns "
                f"{average(A, y, y)} and x {average(A, x, y)}")
    return None


def not_ess_holds(d: dict[str, object]) -> bool:
    """Decided from the slopes alone. A game with no certificate for x need not have a mixture that enters: this is right for
    two strategies, and for every x that uses all of its best replies."""
    A, x = symmetric(d)
    return not_mixture(x) is None and not certified(A, x)


# ---------------------------------------------------------------- deciding potentials

def changed(p: Profile, i: int, a: int) -> Profile:
    return p[:i] + (a,) + p[i + 1:]


def gain(u: Sequence[Payoffs], p: Profile, i: int, a: int) -> Fr:
    return u[i][changed(p, i, a)] - u[i][p]


def changes(s: Sequence[int]) -> list[tuple[Profile, int, int]]:
    return [(p, i, a) for p in product(*map(range, s)) for i in range(len(s)) for a in range(s[i])]


def built(s: Sequence[int], u: Sequence[Payoffs]) -> Payoffs | None:
    """The potential with the value 0 at the first profile, reached from there one change at a time; None if a change does not
    fit, which shows that no function is a potential."""
    first: Profile = (0,) * len(s)
    values: Payoffs = {first: Fr(0)}
    reached: list[Profile] = [first]
    for p in reached:       # grows while it is read
        for i in range(len(s)):
            for a in range(s[i]):
                q = changed(p, i, a)
                value = values[p] + gain(u, p, i, a)
                if q not in values:
                    values[q] = value
                    reached.append(q)
                elif values[q] != value:
                    return None
    return values


def around(u: Sequence[Payoffs], p: Profile, i: int, a: int, j: int, b: int) -> Fr:
    """The movers' gains when i goes to a, j to b, i back and j back."""
    total = Fr(0)
    at = p
    for who, to in ((i, a), (j, b), (i, p[i]), (j, p[j])):
        total += gain(u, at, who, to)
        at = changed(at, who, to)
    return total


def potential_reason(d: dict[str, object]) -> str | None:
    s, u = finite(d)
    P = by_profile(s, vector(d, "pot", prod(s)))
    p = profile(d, s)
    for q, i in product(P, range(len(s))):      # any other change is the difference of two changes to strategy 0
        if gain(u, q, i, 0) != P[changed(q, i, 0)] - P[q]:
            return (f"potential_exact: from {q}, player {i} gains {gain(u, q, i, 0)} with 0, the potential changes by "
                    f"{P[changed(q, i, 0)] - P[q]}")
    if P[p] != max(P.values()):
        return f"p_maximizes: the potential is {P[p]} at p and {max(P.values())} at {max(P, key=lambda q: P[q])}"
    return None


def equilibrium(s: Sequence[int], u: Sequence[Payoffs], p: Profile) -> bool:
    return all(gain(u, p, i, a) <= 0 for i in range(len(s)) for a in range(s[i]))


def potential_holds(d: dict[str, object]) -> bool:
    """The stated table is the built one up to a constant, and no player gains by leaving its stated largest entry."""
    s, u = finite(d)
    P, p, own = by_profile(s, vector(d, "pot", prod(s))), profile(d, s), built(s, u)
    return (own is not None and len({P[q] - own[q] for q in own}) == 1 and own[p] == max(own.values())
            and equilibrium(s, u, p))


def no_potential_reason(d: dict[str, object]) -> str | None:
    s, u = finite(d)
    p, i, j = profile(d, s), whole(d["i"], "i", len(s)), whole(d["j"], "j", len(s))
    a, b = whole(d["a"], "a", s[i]), whole(d["b"], "b", s[j])
    if around(u, p, i, a, j, b) == 0:
        return f"loop_sum_nonzero: from {p}, the gains of player {i} with {a} and player {j} with {b} add up to 0"
    return None


def no_potential_holds(d: dict[str, object]) -> bool:
    return built(*finite(d)) is None


Decider = Callable[[dict[str, object]], str | None]
KINDS: dict[object, tuple[set[str], Decider, Callable[[dict[str, object]], bool]]] = {
    "Q.game_ess": ({"A", "x", "B", "L", "dv"}, ess_reason, ess_holds),
    "Q.game_not_ess": ({"A", "x", "y"}, not_ess_reason, not_ess_holds),
    "Q.game_potential": ({"s", "u", "pot", "p"}, potential_reason, potential_holds),
    "Q.game_no_potential": ({"s", "u", "p", "i", "a", "j", "b"}, no_potential_reason, no_potential_holds)}


def recheck(cert: object) -> str | None:
    """None if the certificate shows its claim, else the named reason it is refused."""
    c = as_obj(cert)
    if c is None or c.get("spec_id") not in KINDS:
        return "out_of_scope: not an evolution certificate"
    keys, reason, _ = KINDS[c["spec_id"]]
    data = as_obj(c.get("data"))
    if data is None or set(data) != keys:
        return f"malformed: the data keys are not {', '.join(sorted(keys))}"
    try:
        return reason(data)
    except ValueError as e:
        return f"malformed: {e}"


def holds(cert: object) -> bool:
    """Whether the claim is true, decided without the certificate's witness. The form is right: `recheck` read it."""
    c = as_obj(cert)
    data = as_obj(c.get("data")) if c is not None else None
    assert c is not None and data is not None
    return KINDS[c["spec_id"]][2](data)


# ---------------------------------------------------------------- the statements on small and random instances

def two_strategies() -> None:
    """All tables with entries from -1 to 1. Against x the gain of a mixture is linear in its share, and with no gain the second
    comparison is a square times one number: so the two pure strategies decide for all mixtures."""
    shares = [Fr(k, 4) for k in range(5)]
    for w in product(range(-1, 2), repeat=4):
        A = [[Fr(w[0]), Fr(w[1])], [Fr(w[2]), Fr(w[3])]]
        slope = w[0] - w[1] - w[2] + w[3]
        inner = Fr(w[3] - w[1], slope) if slope else Fr(1, 2)
        for t in {Fr(0), Fr(1), min(max(inner, Fr(0)), Fr(1))}:
            x = [t, 1 - t]
            pure = [y for y in (single(2, 0), single(2, 1)) if y != x]
            stable = not any(enters(A, x, y) for y in pure)
            grid = not any(enters(A, x, [r, 1 - r]) for r in shares if r != t)
            ok(certified(A, x) == stable and (grid or not stable), f"checkESS_sound, A = {w}, x = ({x[0]}, {x[1]}): certified "
               f"{certified(A, x)}, pure strategies {stable}, grid {grid}")


def three_strategies(seed: int) -> None:
    """Where the certificate exists, no mixture of a grid enters; where it does not exist although x uses all its best
    replies, one of the two ways along a bad direction enters."""
    rng = random.Random(seed)
    drawn = [[Fr(rng.randint(-2, 2)) for _ in range(3)] for _ in range(3)]
    grid = [[Fr(a, 6), Fr(b, 6), Fr(6 - a - b, 6)] for a in range(7) for b in range(7 - a)]
    x = single(3, 0) if seed % 4 < 2 else rng.choice(grid)
    # with an odd seed every strategy earns 0 against x, so all three are best replies
    A = [[v - (seed % 2) * sum(s * t for s, t in zip(r, x)) for v in r] for r in drawn]
    if certified(A, x):
        ok(not any(enters(A, x, y) for y in grid if y != x), f"checkESS_sound, table {seed}: a certified mixture is entered")
    elif len(best_replies(A, x)) == 3 and 0 not in x:
        M = slopes(A, [0, 1, 2])
        v = [Fr(1), Fr(0)] if M[0][0] <= 0 else [-M[0][1], M[0][0]]
        y = [x[0] - (v[0] + v[1]) / 120, x[1] + v[0] / 120, x[2] + v[1] / 120]
        ok(not_mixture(y) is None and y != x and enters(A, x, y), f"checkNotESS_sound, table {seed}: {y} does not enter")


def potentials(seed: int) -> None:
    """Payoffs made of one function and a part the mover does not control have a potential; with one payoff changed, the game
    has a potential exactly when every loop of two players closes."""
    rng = random.Random(1000 + seed)
    s = [rng.randint(1, 3) for _ in range(rng.randint(2, 3))]
    profiles = list(product(*map(range, s)))
    P = {q: Fr(rng.randint(-6, 6), 2) for q in profiles}
    rest = [{changed(q, i, 0): Fr(rng.randint(-3, 3)) for q in profiles} for i in range(len(s))]
    u = [{q: P[q] + rest[i][changed(q, i, 0)] for q in profiles} for i in range(len(s))]
    own = built(s, u)
    ok(own is not None and {P[q] - own[q] for q in profiles} == {P[profiles[0]]}, f"potential {seed}: not found again")
    ok(all(equilibrium(s, u, q) for q in profiles if P[q] == max(P.values())),
       f"IsExactPotential.pureNash, game {seed}: a maximizer is no equilibrium")
    where = rng.choice(profiles)
    u[rng.randrange(len(s))][where] += rng.choice((-1, 1))
    closed = all(around(u, q, i, a, j, b) == 0 for q, i, a in changes(s) for j in range(len(s)) for b in range(s[j]))
    ok((built(s, u) is not None) == closed, f"checkNoPotential_sound, game {seed}: every loop closes: {closed}")


def outside() -> None:
    """A stable strategy without a certificate (Custodes.Games.outside): the certificate is sufficient, not necessary."""
    A, x = [[Fr(0)] * 3, [Fr(0), Fr(-1), Fr(-2)], [Fr(0), Fr(-2), Fr(-1)]], single(3, 0)
    grid = [[Fr(a, 12), Fr(b, 12), Fr(12 - a - b, 12)] for a in range(13) for b in range(13 - a)]
    ok(not certified(A, x) and not any(enters(A, x, y) for y in grid if y != x), "outside: certified, or entered on the grid")


# ---------------------------------------------------------------- planted faults

# (corpus certificate, name of the fault, the reason the re-check must give, whether the claim is true all the same, the
# changed entries of the data). The faults named malformed have no claim to decide. A plain literal without calls, because
# tools/audit/feature_audit.py reads the list from the text of this file.
PLANTED: list[tuple[str, str, str, bool, dict[str, object]]] = [
    ("hawk_dove_mixed", "x_scaled", "x_is_dist", False, {"A": [["-3/2", "3/2"], ["-1/2", "1/2"]], "x": ["1", "1"]}),
    ("hawk_dove_mixed", "x_negative", "x_is_dist", False, {"A": [["0", "0"], ["2", "1"]], "x": ["-1", "2"], "dv": ["1"]}),
    ("dilemma_defect", "better_reply_ignored", "x_best_reply", False, {"x": ["1", "0"], "B": [0]}),
    ("dilemma_defect", "best_reply_omitted", "best_replies_listed", False,
     {"A": [["1", "0"], ["1", "2"]], "x": ["1", "0"], "B": [0]}),
    ("hawk_dove_mixed", "wrong_pivot", "ldl_product", True, {"dv": ["1"]}),
    ("rps_win_counts_more", "factor_not_unit", "l_unit_lower", False,
     {"A": [["0", "0", "0"], ["2", "-1", "-1"], ["2", "-1", "-1"]], "L": [["1", "0"], ["1", "0"]], "dv": ["3", "1"]}),
    ("tie_second_condition", "second_condition_fails", "pivots_positive", False, {"A": [["1", "0"], ["1", "2"]], "dv": ["-2"]}),
    ("rps_win_counts_more", "zero_pivot", "pivots_positive", False,
     {"A": [["0", "0", "0"], ["2", "-1", "-1"], ["2", "-1", "-1"]], "L": [["1", "0"], ["1", "1"]], "dv": ["3", "0"]}),
    ("rps_uniform_not_stable", "x_scaled", "x_is_dist", False, {"x": ["2/3", "2/3", "2/3"]}),
    ("hawks_invaded_by_dove", "x_negative", "x_is_dist", False, {"x": ["-1", "2"]}),
    ("hawks_invaded_by_dove", "y_scaled", "y_is_dist", False,
     {"A": [["3", "0"], ["5", "1"]], "x": ["0", "1"], "y": ["0", "2"]}),
    ("hawks_invaded_by_dove", "y_negative", "y_is_dist", False,
     {"A": [["3", "0"], ["5", "1"]], "x": ["0", "1"], "y": ["-1", "2"]}),
    ("hawks_invaded_by_dove", "same_strategy", "y_differs", False, {"x": ["1/2", "1/2"], "y": ["1/2", "1/2"]}),
    ("hawks_invaded_by_dove", "y_loses", "y_refutes", False, {"x": ["1/2", "1/2"], "y": ["1", "0"]}),
    ("stag_hunt_hare", "one_payoff_changed", "potential_exact", False, {"u": [["4", "0", "3", "4"], ["4", "3", "0", "3"]]}),
    ("stag_hunt_hare", "not_a_maximizer", "p_maximizes", False, {"p": [0, 0]}),
    ("matching_pennies", "loop_closes", "loop_sum_nonzero", False, {"u": [["4", "0", "3", "3"], ["4", "3", "0", "3"]]}),
    ("matching_pennies", "one_player", "loop_sum_nonzero", True, {"j": 0}),
    ("hawk_dove_mixed", "decimal", "malformed", False, {"x": ["0.5", "1/2"]}),
    ("hawk_dove_mixed", "row_missing", "malformed", False, {"A": [["-1", "2"]]}),
    ("hawk_dove_mixed", "best_replies_unordered", "malformed", False, {"B": [1, 0]}),
    ("coordination_mixed_not_stable", "not_reduced", "malformed", False, {"x": ["2/4", "1/2"]}),
    ("hawks_invaded_by_dove", "mixture_short", "malformed", False, {"y": ["1"]}),
    ("stag_hunt_hare", "decimal", "malformed", False, {"pot": ["0", "-1", "-1", "2.0"]}),
    ("stag_hunt_hare", "table_short", "malformed", False, {"pot": ["0", "-1", "-1"]}),
    ("stag_hunt_hare", "strategy_out_of_range", "malformed", False, {"p": [1, 2]}),
    ("matching_pennies", "not_reduced", "malformed", False, {"u": [["1", "-1", "-1", "2/2"], ["-1", "1", "1", "-1"]]}),
    ("matching_pennies", "table_short", "malformed", False, {"u": [["1", "-1", "-1"], ["-1", "1", "1"]]}),
    ("matching_pennies", "player_out_of_range", "malformed", False, {"j": 2}),
]


def corrupt(cert: object, change: dict[str, object]) -> dict[str, object]:
    """A deep copy of `cert` with the entries of `change` in its data."""
    c = as_obj(json.loads(json.dumps(cert)))
    data = as_obj(c.get("data")) if c is not None else None
    assert c is not None and data is not None
    c["data"] = {**data, **change}
    return c


def once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check_certificates(paths: Sequence[Path]) -> None:
    for p in paths:
        why = recheck(json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=once))
        ok(why is None, f"evolution certificate {p.name}: {why}")


def check_planted() -> None:
    for stem, name, want, true_claim, change in PLANTED:
        base = CORPUS / f"{stem}.json"
        if not base.is_file():
            ok(False, f"planted fault {stem}/{name}: no certificate {base.name}")
            continue
        bad = corrupt(json.loads(base.read_text(encoding="utf-8")), change)
        why = recheck(bad)
        ok(why is not None and why.startswith(f"{want}: "), f"planted fault {stem}/{name}: expected {want}, got {why}")
        if want != "malformed":
            ok(holds(bad) == true_claim, f"planted fault {stem}/{name}: its claim is {'false' if true_claim else 'true'}")


def main() -> None:
    if len(sys.argv) > 1:       # decide only the given certificates
        check_certificates([Path(a) for a in sys.argv[1:]])
    else:
        two_strategies()
        for seed in range(300):
            three_strategies(seed)
            potentials(seed)
        outside()
        found = sorted(CORPUS.glob("*.json"))
        ok(bool(found), f"no certificate in {CORPUS}")
        check_certificates(found)
        for p in found:
            ok(holds(json.loads(p.read_text(encoding="utf-8"))), f"{p.name}: the claim fails, decided without the witness")
        check_planted()
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
