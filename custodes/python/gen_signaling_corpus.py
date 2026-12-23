#!/usr/bin/env python3
"""Write the corpus of signaling games, python/corpus/signaling: nine F2 certificates <name>.json, produced by the untrusted
producers in custodes_cert.games, each with a sidecar <name>.meta.toml, and three sidecars without a certificate for
theorems of lean/Custodes/Games/Signaling.lean.

    python python/gen_signaling_corpus.py [--check]

--check regenerates in memory and prints STALE <file> for every file that differs, is missing or is not made here, and for
the Lean module when the numbers of the two games do not stand in it as they do in the certificates.

The game: state 0 has probability 2/3, state 1 has 1/3. The sender sees the state and sends message 0 or 1; the receiver sees
the message and picks act 0 or 1. The receiver gets 1 when the act matches the state. In the game `common` the sender gets
the same, in the game `conflict` the sender gets 1 for act 0 in either state. Strategy x of the sender sends x // 2 in state 0
and x % 2 in state 1; strategy y of the receiver answers message 0 with y // 2 and message 1 with y % 2.

The payoff tables are computed here from the prior and the payoffs. Payoffs and witnesses are also stated by hand in FIXTURES;
a producer or a table that gives another value stops the run, so that a disagreement is seen and not overwritten."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "signaling"
LEAN = HERE.parent / "lean" / "Custodes" / "Games" / "Signaling.lean"
MODULE, NAMESPACE = "lean/Custodes/Games/Signaling.lean", "Custodes.Games.Signaling"

Table = list[F]
Value = str | list[str]
S4 = [4, 4]
PRIOR = [F(2, 3), F(1, 3)]


def match_payoff(state: int, act: int) -> F:
    return F(int(state == act))


def act0_payoff(_state: int, act: int) -> F:
    return F(int(act == 0))


def strategy(x: int) -> tuple[int, int]:
    return x // 2, x % 2


def table_of(pay: Callable[[int, int], F]) -> Table:
    """Expected payoff at each pair of strategies, the sender's number first."""
    return [sum((p * pay(w, strategy(y)[strategy(x)[w]]) for w, p in enumerate(PRIOR)), F(0)) for x in range(4) for y in range(4)]


MATCH, ACT0 = table_of(match_payoff), table_of(act0_payoff)
GAMES: dict[str, list[Table]] = {"common": [MATCH, MATCH], "conflict": [ACT0, MATCH]}

# The first sentence of every `scope`: step 13a looks for it, character by character.
SCOPE = "This is about the stated game only: it does not say what a message means, that any speaker plays it so, or why."
LEWIS = "constructed; the kind of game is that of D. Lewis, Convention, 1969"
CRAWFORD_SOBEL = ("constructed; after V. Crawford and J. Sobel, Strategic information transmission, Econometrica 50(6), 1982, "
                  "1431-1451")
ASSUMPTIONS = "the payoffs and the prior as stated; sending a message costs nothing"
FINITE = "a small finite game of this kind; the continuous model of the cited paper is not formalized"


class Fixture(NamedTuple):
    """One certificate. `args` follow the sizes and the table; `stated` is what the producer must return under `key`; `pays` is
    what the two players get, sender first; {pays} in the claim is filled from it."""
    name: str
    spec_id: str
    game: str
    args: tuple[object, ...]
    key: str
    stated: object
    pays: tuple[str, str]
    sender: str
    verdict: str
    claim: str
    limit: str


H = F(1, 2)
BABBLE = [[H, F(0), F(0), H], [F(1), F(0), F(0), F(0)]]
TWO_POINTS = [H if k in (0, 12) else F(0) for k in range(16)]      # (0, 0) and (3, 0)
FIXTURES = [
    Fixture("common_separating_equilibrium", "Q.game_pure_nash", "common", ([1, 1],), "p", [1, 1], ("1", "1"),
            "separating", "pure_equilibrium",
            "the sender sends message 0 in state 0 and message 1 in state 1, the receiver answers message 0 with act 0 and message "
            "1 with act 1: a pure equilibrium of the common game that {pays}",
            "The mirrored code (2, 2) is an equilibrium as well, and neither of the two is preferred here."),
    Fixture("common_separating_efficient", "Q.game_pareto_efficient", "common", ([1, 1],), "p", [1, 1], ("1", "1"),
            "separating", "efficient",
            "no pair of pure strategies of the common game is at least as good for both players and better for one than the "
            "truthful code with the matching answers, which {pays}",
            "Pure strategies only; mixed ones are not compared."),
    Fixture("common_pooling_equilibrium", "Q.game_pure_nash", "common", ([0, 0],), "p", [0, 0], ("2/3", "2/3"),
            "pooling", "pure_equilibrium",
            "the sender always sends message 0 and the receiver picks act 0 at either message: a pure equilibrium of the common "
            "game that {pays}",
            "That players with a common interest end there is not claimed."),
    Fixture("common_pooling_dominated", "Q.game_pareto_dominated", "common", ([0, 0],), "q", [1, 1], ("2/3", "2/3"),
            "pooling", "dominated",
            "the equilibrium of the common game in which the message says nothing {pays}, and the pair (1, 1), in which the "
            "message tells the state, is better for both",
            "Pure strategies only; that players leave the worse equilibrium is not claimed."),
    Fixture("conflict_pooling_equilibrium", "Q.game_pure_nash", "conflict", ([0, 0],), "p", [0, 0], ("1", "2/3"),
            "pooling", "pure_equilibrium",
            "the sender always sends message 0 and the receiver picks act 0 at either message: a pure equilibrium of the conflict "
            "game that {pays}",
            "One of its four pure equilibria."),
    Fixture("conflict_pooling_efficient", "Q.game_pareto_efficient", "conflict", ([0, 0],), "p", [0, 0], ("1", "2/3"),
            "pooling", "efficient",
            "no pair of pure strategies of the conflict game is at least as good for both players and better for one than always "
            "message 0 with always act 0, which {pays}",
            "Pure strategies only; that the outcome is fair to the receiver is not claimed."),
    Fixture("conflict_separating_refuted", "Q.game_interval_reject", "conflict", ([1, 1],), "p", [1, 1], ("2/3", "1"),
            "separating", "no_equilibrium",
            "the truthful code with the matching answers is no equilibrium of the conflict game: it {pays}, and by always sending "
            "message 0 the sender would get 1",
            "The certificate is of the kind for payoffs between two tables; here both tables are the same."),
    Fixture("conflict_babbling_mixed", "Q.game_mixed_nash", "conflict", (BABBLE,), "sigma",
            [["1/2", "0", "0", "1/2"], ["1", "0", "0", "0"]], ("1", "2/3"), "says nothing", "mixed_equilibrium",
            "in either state the sender sends each message with probability 1/2, and the receiver picks act 0 at either message: a "
            "mixed equilibrium of the conflict game that {pays}",
            "Equilibria in mixed strategies that carry some information are not excluded."),
    Fixture("conflict_babbling_correlated", "Q.game_correlated", "conflict", (TWO_POINTS,), "pi",
            [str(x) for x in TWO_POINTS], ("1", "2/3"), "says nothing", "correlated_equilibrium",
            "a draw between (0, 0) and (3, 0) with probability 1/2 each, always message 0 or always message 1 against always act 0, "
            "is a correlated equilibrium of the conflict game that {pays}",
            "This joint distribution only."),
]


class LeanOnly(NamedTuple):
    """One theorem of the module without a certificate."""
    name: str
    source: str
    assumptions: str
    verdict: str
    claim: str
    limit: str


LEAN_ONLY = [
    LeanOnly("pooling_exists", LEWIS, "as in the theorem; sending a message costs nothing", "equilibrium_exists",
             "every game with finitely many states, two messages and at least one act has a pure equilibrium in which the sender "
             "always sends message 0 and the receiver gives the same answer to either message",
             "Nothing is said about whether anybody ends there."),
    LeanOnly("state_free_sender_unheard", CRAWFORD_SOBEL, "as in the theorem; sending a message costs nothing", "answered_alike",
             "two states, both possible, and two messages: if what the sender gets depends on the act only and no two acts give the "
             "sender the same, then in every pure equilibrium in which the states send different messages the receiver answers both "
             "messages alike",
             f"Pure strategies and two states only, {FINITE}. That such a sender lies is not claimed."),
    LeanOnly("conflict_no_separating", CRAWFORD_SOBEL, ASSUMPTIONS, "no_separating_equilibrium",
             "in no pure equilibrium of the conflict game do the two states send different messages",
             f"Pure strategies only, {FINITE}. Equilibria in mixed strategies that carry some information are not excluded."),
]


def lean_list(row: Table) -> str:
    return "[" + ", ".join(map(str, row)) + "]"


def lean_lines() -> list[str]:
    """Lines of the module that hold a number of the corpus; each must stand there exactly once."""
    prior = f"⟨!{lean_list(PRIOR)}, fun "
    return [f"def matchTbl : List ℚ := {lean_list(MATCH)}\n", f"def act0Tbl : List ℚ := {lean_list(ACT0)}\n",
            f"def common : Game 2 2 := {prior}_ ω a => if ω = a then 1 else 0⟩\n",
            f"def conflict : Game 2 2 :=\n  {prior}i ω a => if i = 0 then (if a = 0 then 1 else 0) else (if ω = a then 1 else 0)⟩\n",
            f"def babble : Fin 4 → ℚ := !{lean_list(BABBLE[0])}\n",
            f"(mixedOfLists S4 ![{lean_list(BABBLE[0])}, {lean_list(BABBLE[1])}])) :=\n"]


def paid(fx: Fixture) -> tuple[str, str]:
    """What the two players get, from the table and the probability of each pair of strategies."""
    weight = {(x, y): BABBLE[0][x] * BABBLE[1][y] for x in range(4) for y in range(4)}
    if fx.key == "pi":
        weight = {(x, y): TWO_POINTS[4 * x + y] for x in range(4) for y in range(4)}
    elif fx.key != "sigma":
        weight = {(x, y): F(int([x, y] == fx.args[0])) for x in range(4) for y in range(4)}
    a, b = (sum((w * u[4 * x + y] for (x, y), w in weight.items()), F(0)) for u in GAMES[fx.game])
    return str(a), str(b)


def toml_value(v: Value) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(map(toml_value, v)) + "]"
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def sidecar(head: str, meta: dict[str, Value]) -> str:
    return f"# {head}\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in meta.items())


def render() -> dict[str, str]:
    """Every file of the corpus, name to text."""
    out: dict[str, str] = {}
    for fx in FIXTURES:
        u = GAMES[fx.game]
        cert = specs.produce(fx.spec_id, S4, *((u, u) if fx.spec_id == "Q.game_interval_reject" else (u,)), *fx.args)
        if cert["data"][fx.key] != fx.stated or paid(fx) != fx.pays:
            raise SystemExit(f"{fx.name}: found {fx.key} = {cert['data'][fx.key]} and payoffs {paid(fx)}, stated {fx.stated} and "
                             f"{fx.pays}: record this as a finding, do not overwrite it")
        limit = fx.limit if fx.game == "common" else f"{fx.limit} It is {FINITE}."
        out[f"{fx.name}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        out[f"{fx.name}.meta.toml"] = sidecar(f"provenance for {fx.name}.json (not part of the hashed certificate)", {
            "spec_id": fx.spec_id, "source": LEWIS if fx.game == "common" else CRAWFORD_SOBEL, "citation_status": "unvalidated",
            "assumptions": ASSUMPTIONS, "claim": fx.claim.format(pays=f"pays ({fx.pays[0]}, {fx.pays[1]})"),
            "scope": f"{SCOPE} {limit}", "expected": "ACCEPT", "expected_verdict": fx.verdict, "game": fx.game,
            "prior": [str(p) for p in PRIOR], "sender": fx.sender, "link": f"{NAMESPACE}.{fx.game}_table"})
    for th in LEAN_ONLY:
        out[f"{th.name}.meta.toml"] = sidecar(f"provenance for a theorem of {MODULE}; there is no certificate file", {
            "decl": f"{NAMESPACE}.{th.name}", "module": MODULE, "family": "semiotics_signaling", "source": th.source,
            "citation_status": "unvalidated", "assumptions": th.assumptions,
            "claim": th.claim, "scope": f"{SCOPE} {th.limit}", "expected": "ACCEPT", "expected_verdict": th.verdict})
    return out


def main(argv: list[str]) -> int:
    files, n = render(), len(FIXTURES) + len(LEAN_ONLY)
    stale: list[str] = []
    if "--check" in argv:
        on_disk = {p.name: p.read_bytes() for p in OUT.iterdir()} if OUT.is_dir() else {}
        stale = sorted(name for name in {*files, *on_disk} if name not in files or on_disk.get(name) != files[name].encode())
        text = LEAN.read_text(encoding="utf-8")
        stale += [LEAN.name] if any(text.count(line) != 1 for line in lean_lines()) else []
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print("".join(f"STALE {name}\n" for name in stale) + f"{n} fixtures {'checked' if '--check' in argv else 'written'} in {OUT}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
