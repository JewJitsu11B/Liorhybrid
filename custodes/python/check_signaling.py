#!/usr/bin/env python3
"""Independent exact re-check of the signaling games in python/corpus/signaling: is the payoff table of each certificate the
table of the stated game with messages, does the word for the sender fit, and does the claim hold of the game.

No code is shared with the generator, the producers (custodes_cert) or lean/Custodes/Games/Signaling.lean. Everything is
decided from the game itself, never from a stored table or a certificate's witness:

  the game          state 0 with probability 2/3, state 1 with 1/3; the sender sees the state and sends message 0 or 1, the
                    receiver sees the message and picks act 0 or 1. The receiver gets 1 when the act is the state; so does the
                    sender of `common`, and the sender of `conflict` gets 1 for act 0
  table             the payoffs of all 16 pairs of strategies, each a pair (what is done at 0, what is done at 1), by going
                    through the states: state, message, act, payoff
  word for the      the messages sent in each state, for every answer of the receiver that occurs: never the same message in
  sender            both states (separating), one message ever (pooling), equal probabilities in both states (says nothing)
  equilibrium       every strategy a player is told to play against every other one, over the probability of each pair. For a
                    pair of pure strategies and for independent mixtures this is a Nash equilibrium (each strategy that is
                    played is a best answer), for a common draw a correlated one
  efficient,        all 16 pairs
  dominated
  three theorems    `conflict_no_separating` over the 16 pairs; the two general ones over small games: 324 with two acts, and
                    six payoffs of a sender who does not care about the state, with three acts

An entry is a sidecar and its certificate, or a sidecar alone for a theorem. A certificate holds exactly the data of its kind: a
key of another kind would be read in the place of the profile that is certified. `recheck` returns None or a named reason. The
entries of the corpus must pass, and each false one of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_signaling.py
"""
from __future__ import annotations

import copy
import json
import re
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

CORPUS = Path(__file__).resolve().parent / "corpus" / "signaling"
NAMESPACE, MODULE = "Custodes.Games.Signaling", "lean/Custodes/Games/Signaling.lean"

Strategy = tuple[int, ...]                       # what is done at 0, at 1: a message for a state, an act for a message
Pair = tuple[Strategy, Strategy]                 # the sender's strategy, the receiver's
Law = dict[Pair, Fraction]                       # the probability of each pair
Gain = Callable[[int, int], Fraction]            # (state, act) -> what one player gets
Entry = tuple[dict[str, Any], dict[str, Any] | None]     # a sidecar and its certificate, if there is one

STRATEGIES: list[Strategy] = list(product((0, 1), repeat=2))     # in the order of their numbers 0 to 3
PAIRS: list[Pair] = list(product(STRATEGIES, STRATEGIES))        # in the order of the certificates' tables
PRIOR = (Fraction(2, 3), Fraction(1, 3))
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- the game

def act_is_state(state: int, act: int) -> Fraction:
    return Fraction(int(act == state))


def act_is_zero(_state: int, act: int) -> Fraction:
    return Fraction(int(act == 0))


GAMES: dict[str, tuple[Gain, Gain]] = {"common": (act_is_state, act_is_state), "conflict": (act_is_zero, act_is_state)}


def expected(prior: Sequence[Fraction], gain: Gain, f: Strategy, g: Strategy) -> Fraction:
    total = Fraction(0)
    for state, p in enumerate(prior):
        message = f[state]
        act = g[message]
        total += p * gain(state, act)
    return total


def payoffs(game: tuple[Gain, Gain], law: Law) -> list[Fraction]:
    return [sum((p * expected(PRIOR, gain, *pair) for pair, p in law.items()), Fraction(0)) for gain in game]


def temptation(prior: Sequence[Fraction], game: tuple[Gain, Gain], law: Law, acts: int = 2) -> str | None:
    """The first change of strategy that pays a player who is told what to play, or None: then `law` is an equilibrium."""
    changes = [list(product((0, 1), repeat=len(prior))), list(product(range(acts), repeat=2))]
    for who, player in enumerate(("sender", "receiver")):
        for told in {pair[who] for pair, p in law.items() if p}:
            for other in changes[who]:
                extra = Fraction(0)
                for (f, g), p in law.items():
                    if (f, g)[who] == told:
                        new = (other, g) if who == 0 else (f, other)
                        extra += p * (expected(prior, game[who], *new) - expected(prior, game[who], f, g))
                if extra > 0:
                    return f"the {player} gains {extra} by playing {other} instead of {told}"
    return None


def words(law: Law) -> set[str]:
    """The words that fit the sender. What the receiver is told to play may say something too, so each answer that occurs is
    looked at by itself."""
    fit = {"separating", "pooling", "says nothing"}
    if len({f[state] for (f, _), p in law.items() if p for state in (0, 1)}) > 1:
        fit.discard("pooling")
    for answer in {g for (_, g), p in law.items() if p}:
        said = [[sum((p for (f, g), p in law.items() if g == answer and f[state] == message), Fraction(0)) for message in (0, 1)]
                for state in (0, 1)]
        if any(said[0][message] and said[1][message] for message in (0, 1)):
            fit.discard("separating")
        if said[0] != said[1]:
            fit.discard("says nothing")
    return fit


def better(game: tuple[Gain, Gain], pair: Pair, than: Pair) -> bool:
    """At least as good for both players and better for one."""
    a, b = payoffs(game, {pair: Fraction(1)}), payoffs(game, {than: Fraction(1)})
    return a[0] >= b[0] and a[1] >= b[1] and a != b


# ------------------------------------------------------------------------------------------- the three theorems

def no_separating() -> str | None:
    """Every pure equilibrium of the conflict game, and whether its messages differ."""
    found = [pair for pair in PAIRS if temptation(PRIOR, GAMES["conflict"], {pair: Fraction(1)}) is None]
    bad = [pair for pair in found if len(set(pair[0])) == 2]
    return f"separating_equilibrium: {bad[0]}" if bad else None if found else "no_equilibrium_found"


def pooling() -> str | None:
    """Two states, two acts, 81 payoffs of the receiver, four priors, one of them no distribution (the theorem needs none)."""
    for a, b in ((Fraction(1, 4), Fraction(3, 4)), (Fraction(2, 3), Fraction(1, 3)), (Fraction(0), Fraction(1)), (Fraction(1), Fraction(1))):
        for r in product((-1, 0, 2), repeat=4):
            def sender(state: int, act: int, r: tuple[int, ...] = r) -> Fraction:
                return Fraction(r[2 * act + 1 - state] - state)

            def receiver(state: int, act: int, r: tuple[int, ...] = r) -> Fraction:
                return Fraction(r[2 * state + act])
            if all(temptation((a, b), (sender, receiver), {((0, 0), (act, act)): Fraction(1)}) for act in (0, 1)):
                return f"no_pooling_equilibrium: prior {a}, {b}, receiver {r}"
    return None


def heard(prior: tuple[Fraction, Fraction], worth: tuple[int, ...]) -> tuple[int, int]:
    """Three acts, a sender who gets `worth` for them in either state, 64 payoffs of the receiver: the number of pure
    equilibria in which the messages differ, and of those in which the answers differ too."""
    def sender(_state: int, act: int) -> Fraction:
        return Fraction(worth[act])
    every = told = 0
    for r in product((0, 1), repeat=6):
        def receiver(state: int, act: int, r: tuple[int, ...] = r) -> Fraction:
            return Fraction(r[3 * state + act])
        for f, g in product(((0, 1), (1, 0)), product(range(3), repeat=2)):
            if temptation(prior, (sender, receiver), {(f, g): Fraction(1)}, 3) is None:
                every, told = every + 1, told + (g[0] != g[1])
    return every, told


def unheard() -> str | None:
    for prior in ((Fraction(2, 3), Fraction(1, 3)), (Fraction(1, 5), Fraction(4, 5))):
        for worth in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
            every, told = heard(prior, worth)
            if told or not every:
                return f"answers_differ: {told} of {every} equilibria at prior {prior[0]}, payoffs {worth}"
    return None


THEOREMS: dict[str, tuple[str, Callable[[], str | None]]] = {
    "conflict_no_separating": ("no_separating_equilibrium", no_separating),
    "pooling_exists": ("equilibrium_exists", pooling),
    "state_free_sender_unheard": ("answered_alike", unheard)}


# ------------------------------------------------------------------------------------------- an entry

VERDICTS = {"Q.game_pure_nash": "pure_equilibrium", "Q.game_mixed_nash": "mixed_equilibrium",
            "Q.game_correlated": "correlated_equilibrium", "Q.game_interval_reject": "no_equilibrium",
            "Q.game_pareto_efficient": "efficient", "Q.game_pareto_dominated": "dominated"}
# the data of each kind: the sizes, the tables, and what the certificate speaks of
KEYS = {"Q.game_pure_nash": {"s", "u", "p"}, "Q.game_mixed_nash": {"s", "u", "sigma"}, "Q.game_correlated": {"s", "u", "pi"},
        "Q.game_interval_reject": {"s", "lo", "hi", "p"}, "Q.game_pareto_efficient": {"s", "u", "p"},
        "Q.game_pareto_dominated": {"s", "u", "p", "q"}}


def numbers(v: object, n: int) -> list[Fraction]:
    row = cast("list[object]", v) if isinstance(v, list) else []
    if len(row) != n or not all(isinstance(x, str) for x in row):
        raise ValueError(f"not a list of {n} fractions: {v}")
    return [Fraction(cast("str", x)) for x in row]


def rows(v: object, m: int, n: int) -> list[list[Fraction]]:
    out = cast("list[object]", v) if isinstance(v, list) else []
    if len(out) != m:
        raise ValueError(f"not {m} rows: {v}")
    return [numbers(r, n) for r in out]


def pair_of(v: object) -> Pair:
    p = cast("list[object]", v) if isinstance(v, list) else []
    if len(p) != 2 or not all(type(x) is int and 0 <= x < 4 for x in p):
        raise ValueError(f"not a pair of strategies: {v}")
    return STRATEGIES[cast("int", p[0])], STRATEGIES[cast("int", p[1])]


def law_of(data: dict[str, Any]) -> Law:
    """The probability of each pair of strategies that the certificate speaks of. By KEYS exactly one of `sigma`, `pi` and `p` is
    there."""
    if "sigma" in data:
        x, y = rows(data["sigma"], 2, 4)
        dists = [x, y]
        law = {pair: a * b for pair, (a, b) in zip(PAIRS, product(x, y), strict=True)}
    elif "pi" in data:
        dists = [numbers(data["pi"], 16)]
        law = dict(zip(PAIRS, dists[0], strict=True))
    else:
        return {pair_of(data["p"]): Fraction(1)}
    if any(min(d) < 0 or sum(d) != 1 for d in dists):
        raise ValueError("not a distribution")
    return {pair: p for pair, p in law.items() if p}


def recheck(side: dict[str, Any], cert: dict[str, Any] | None) -> str | None:
    """None when the entry is decided true, else its named reason."""
    try:
        return recheck_theorem(side) if cert is None else recheck_certificate(side, cert)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return f"malformed: {type(e).__name__}: {e}"


def recheck_theorem(side: dict[str, Any]) -> str | None:
    name = str(side["decl"]).removeprefix(f"{NAMESPACE}.")
    if name not in THEOREMS or side["decl"] != f"{NAMESPACE}.{name}" or side["module"] != MODULE:
        return f"theorem_unknown: {side['decl']} in {side['module']}"
    verdict, decide = THEOREMS[name]
    if (side["expected"], side["expected_verdict"]) != ("ACCEPT", verdict):
        return f"verdict_mismatch: {side['expected_verdict']}, not {verdict}"
    return decide()


def recheck_certificate(side: dict[str, Any], cert: dict[str, Any]) -> str | None:
    kind, data, name, word = cert["spec_id"], cert["data"], side["game"], side["sender"]
    if kind != side["spec_id"] or name not in GAMES:
        return f"kind_mismatch: {kind} of the game {name}, the sidecar says {side['spec_id']}"
    if (side["expected"], side["expected_verdict"]) != ("ACCEPT", VERDICTS[kind]):
        return f"verdict_mismatch: {side['expected_verdict']}, not {VERDICTS[kind]}"
    if set(data) != KEYS[kind]:
        return f"keys_mismatch: {sorted(data)} in a certificate of the kind {kind}"
    if side["link"] != f"{NAMESPACE}.{name}_table":
        return f"link_mismatch: {side['link']} for the game {name}"
    prior = numbers(side["prior"], 2)
    if min(prior) < 0 or sum(prior) != 1:
        return f"prior_invalid: {prior[0]}, {prior[1]} is no distribution"
    if tuple(prior) != PRIOR:
        return f"prior_mismatch: {prior[0]}, {prior[1]}, and the game {name} has {PRIOR[0]}, {PRIOR[1]}"
    game = GAMES[name]
    for key in ("lo", "hi") if kind == "Q.game_interval_reject" else ("u",):
        if data["s"] != [4, 4]:
            return f"table_mismatch: sizes {data['s']}"
        for i, row in enumerate(rows(data[key], 2, 16)):
            for (f, g), entry in zip(PAIRS, row, strict=True):
                if entry != (true := expected(prior, game[i], f, g)):
                    return f"table_mismatch: player {i} at {f}, {g}: {entry} in the table, {true} in the game"
    law = law_of(data)
    if word not in words(law):
        return f"{'message_informative' if word == 'says nothing' else 'label_mismatch'}: {word} said of {sorted(law)}"
    if kind in ("Q.game_pareto_efficient", "Q.game_pareto_dominated"):
        (pair,) = law
        above = [q for q in PAIRS if better(game, q, pair)]
        if kind == "Q.game_pareto_efficient" and above:
            return f"not_efficient: {above[0]} is better than {pair}"
        if kind == "Q.game_pareto_dominated" and pair_of(data["q"]) not in above:
            return f"not_dominated: {data['q']} is not better than {pair}"
    else:
        why = temptation(prior, game, law)
        if kind == "Q.game_interval_reject" and why is None:
            return f"is_an_equilibrium: {sorted(law)}"
        if kind != "Q.game_interval_reject" and why is not None:
            return f"not_an_equilibrium: {why}"
    return recheck_numbers(str(side["claim"]), kind, game, law)


def recheck_numbers(claim: str, kind: str, game: tuple[Gain, Gain], law: Law) -> str | None:
    """The payoffs that the claim's sentence names."""
    said = re.findall(r"\bpays \(([\d/]+), ([\d/]+)\)", claim)
    true = payoffs(game, law)
    if len(said) != 1 or [Fraction(x) for x in said[0]] != true:
        return f"payoff_mismatch: the claim says {said}, the game pays {true[0]}, {true[1]}"
    if kind == "Q.game_interval_reject":
        best = max(expected(PRIOR, game[0], (0, 0), g) for _, g in law)
        if re.findall(r"by always sending message 0 the sender would get ([\d/]+)$", claim) != [str(best)]:
            return f"payoff_mismatch: by always sending message 0 the sender would get {best}"
    return None


# ------------------------------------------------------------------------------------------- the false entries

# (name, what is wrong, named reason, (entry of the corpus, its changed fields)). A table is written as one text of 16 numbers
# for each player. The first three fields are read by tools/audit/feature_audit.py. All but `separating_claimed_equilibrium`
# leave a certificate that is true of the table it holds, so no check of the certificate alone can refuse them.
PLANTED: list[tuple[str, str, str, tuple[str, dict[str, object]]]] = [
    ("pooling_called_separating", "wrong_word_for_the_sender", "label_mismatch",
     ("common_pooling_equilibrium", {"sender": "separating"})),
    ("table_entry_changed", "entry_1_1_is_five_sixths_for_both_players", "table_mismatch",
     ("common_separating_equilibrium", {"u": ["2/3 2/3 1/3 1/3 2/3 5/6 0 1/3 2/3 0 1 1/3 2/3 1/3 2/3 1/3",
                                              "2/3 2/3 1/3 1/3 2/3 5/6 0 1/3 2/3 0 1 1/3 2/3 1/3 2/3 1/3"]})),
    ("prior_swapped", "table_of_the_prior_the_other_way_round", "table_mismatch",
     ("common_separating_equilibrium", {"u": ["1/3 1/3 2/3 2/3 1/3 1 0 2/3 1/3 0 1 2/3 1/3 2/3 1/3 2/3",
                                              "1/3 1/3 2/3 2/3 1/3 1 0 2/3 1/3 0 1 2/3 1/3 2/3 1/3 2/3"]})),
    ("strategies_misnumbered", "number_f0_plus_2_f1_for_both_players", "table_mismatch",
     ("common_separating_equilibrium", {"u": ["2/3 1/3 2/3 1/3 2/3 1 0 1/3 2/3 0 1 1/3 2/3 2/3 1/3 1/3",
                                              "2/3 1/3 2/3 1/3 2/3 1 0 1/3 2/3 0 1 1/3 2/3 2/3 1/3 1/3"]})),
    ("prior_not_a_distribution", "two_thirds_for_either_state_with_its_own_table", "prior_invalid",
     ("common_separating_equilibrium", {"prior": ["2/3", "2/3"],
                                        "u": ["2/3 2/3 2/3 2/3 2/3 4/3 0 2/3 2/3 0 4/3 2/3 2/3 2/3 2/3 2/3",
                                              "2/3 2/3 2/3 2/3 2/3 4/3 0 2/3 2/3 0 4/3 2/3 2/3 2/3 2/3 2/3"]})),
    ("separating_claimed_equilibrium", "truthful_code_in_the_conflict_game", "not_an_equilibrium",
     ("conflict_pooling_equilibrium", {"p": [1, 1], "sender": "separating"})),
    ("informative_called_babbling", "strategy_1_as_the_mixture_that_says_nothing", "message_informative",
     ("conflict_babbling_mixed", {"game": "common", "link": "Custodes.Games.Signaling.common_table",
                                  "sigma": [["0", "1", "0", "0"], ["0", "1", "0", "0"]],
                                  "u": ["2/3 2/3 1/3 1/3 2/3 1 0 1/3 2/3 0 1 1/3 2/3 1/3 2/3 1/3",
                                        "2/3 2/3 1/3 1/3 2/3 1 0 1/3 2/3 0 1 1/3 2/3 1/3 2/3 1/3"]}))]


def corpus() -> dict[str, Entry]:
    out: dict[str, Entry] = {}
    for path in sorted(CORPUS.glob("*.meta.toml")):
        stem = path.name.removesuffix(".meta.toml")
        cert = path.with_name(f"{stem}.json")
        side = read_toml(path.read_text(encoding="utf-8"))
        out[stem] = side, None if "decl" in side else json.loads(cert.read_text(encoding="utf-8"))
    return out


def altered(entry: Entry, changes: dict[str, object]) -> Entry:
    """A copy of the entry with some fields replaced: in its certificate's data those that stand there, in its sidecar the others."""
    side, cert = copy.deepcopy(entry)
    for key, value in changes.items():
        if cert is not None and key in cert["data"]:
            split = key in ("u", "lo", "hi") and isinstance(value, list)
            cert["data"][key] = [str(row).split() for row in cast("list[object]", value)] if split else value
        else:
            side[key] = value
    return side, cert


def main() -> None:
    entries = corpus()
    alone = sorted(p.stem for p in CORPUS.glob("*.json") if entries.get(p.stem, ({}, None))[1] is None)
    ok(not alone, f"certificates without a sidecar: {alone}")
    ok(sum(cert is not None for _, cert in entries.values()) == 9 and len(entries) == 12, "nine certificates and three theorems")
    for stem, (side, cert) in entries.items():
        why = recheck(side, cert)
        ok(why is None, f"{stem}: {why}")
    ok([x for x, f in enumerate(STRATEGIES) if "separating" in words({(f, (0, 0)): Fraction(1)})] == [1, 2], "strategies 1 and 2 separate")
    for name, want in (("common", [(0, 0), (1, 1), (2, 2), (3, 0)]), ("conflict", [(0, 0), (0, 1), (3, 0), (3, 2)])):
        found = [divmod(k, 4) for k, pair in enumerate(PAIRS) if temptation(PRIOR, GAMES[name], {pair: Fraction(1)}) is None]
        ok(found == want, f"pure equilibria of the {name} game: {found}")
    for name, how, want_reason, (stem, changes) in PLANTED:
        why = recheck(*altered(entries[stem], changes)) if stem in entries else "no such entry"
        ok(why is not None and why.startswith(want_reason + ":"), f"planted {name}/{how}: expected {want_reason}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
