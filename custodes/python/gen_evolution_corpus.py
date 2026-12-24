#!/usr/bin/env python3
"""Write the evolution corpus (certificate kinds Q.game_ess, Q.game_not_ess, Q.game_potential, Q.game_no_potential) and
its planted faults.

    python/corpus/evolution/<name>.json       the certificate, produced by the untrusted custodes_cert.evolution
    python/corpus/evolution/<name>.meta.toml  provenance, outside the hashed certificate
    python/faults/evolution/<id>.json         a planted fault: a re-hashed certificate that is wrong in one place
    python/faults/evolution/faults.toml       each fault, the layers that must refuse it, and the named reason

    python python/gen_evolution_corpus.py [--check]

--check makes every text in memory and fails if a file on disk differs or is missing, or if one of the two folders
holds a file that nothing here produces.

An entry gives the game and the question. The answer (best replies, factors, entering mixture, potential, loop) is computed,
and the run stops if it is not the one the entry expects, or if python/check_evolution.py refuses the certificate.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_evolution  # noqa: E402
from custodes_cert import schema, specs, specs_evolution  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "evolution"
FAULTS = HERE / "faults" / "evolution"

ESS, NOT_ESS, POTENTIAL, NO_POTENTIAL = specs_evolution.SPECS
SCOPE = ("This is about the stated payoffs only: a textbook or constructed game, no statement about animals, people or "
         "traffic. ")
CONSTRUCTED = ("constructed", "constructed")
MAYNARD_SMITH = ("J. Maynard Smith, Evolution and the Theory of Games, Cambridge University Press, 1982", "unvalidated")
MONDERER_SHAPLEY = ("D. Monderer and L. S. Shapley, Potential games, Games and Economic Behavior 14 (1996), 124-143",
                    "unvalidated")
ROSENTHAL = ("constructed; congestion games after R. W. Rosenthal, A class of games possessing pure-strategy Nash "
             "equilibria, International Journal of Game Theory 2 (1973), 65-67", "unvalidated")
SKYRMS = ("after B. Skyrms, The Stag Hunt and the Evolution of Social Structure, Cambridge, 2004 (payoffs illustrative)",
          "inherited")
JORDAN = ("J. S. Jordan, Three problems in learning mixed-strategy Nash equilibria, Games and Economic Behavior 5 (1993), "
          "368-386", "inherited")
STABLE = "Sufficient, not necessary: a missing certificate would not mean that the mixture is not stable."
ENTERS = "The mixture may still be an equilibrium."
MAXIMUM = "The maximizer need not be the best equilibrium for the players."
NO_FUNCTION = "Exact potentials only, not weighted or ordinal ones; the game may still have an equilibrium."

HAWK_DOVE = ["-1 2", "0 1"]
DILEMMA = ["3 0", "5 1"]
COORDINATION = ["2 0", "0 1"]
RPS = ["0 -1 1", "1 0 -1", "-1 1 0"]
THIRDS = "1/3 1/3 1/3"
STAG = ["4 0 3 3", "4 3 0 3"]


@dataclass(frozen=True)
class Entry:
    name: str
    spec_id: str
    game: Sequence[str]         # the rows of A; or the payoff table of each player
    question: str               # the mixture x; or the number of strategies of each player
    first: str                  # the potential at the first profile, "" for the other kinds
    expect: Mapping[str, object]
    source: tuple[str, str]
    claim: str
    scope: str


def entry(name: str, spec_id: str, game: Sequence[str], question: str, expect: Mapping[str, object], source: tuple[str, str],
          claim: str, scope: str, first: str = "") -> Entry:
    return Entry(name, spec_id, game, question, first, expect, source, claim, scope)


ENTRIES: list[Entry] = [
    entry("hawk_dove_mixed", ESS, HAWK_DOVE, "1/2 1/2", {"B": [0, 1], "L": [["1"]], "dv": ["2"]}, MAYNARD_SMITH,
          "with a prize of 2 and a cost of 4, half hawk and half dove is evolutionarily stable", STABLE),
    entry("dilemma_defect", ESS, DILEMMA, "0 1", {"B": [1], "L": [], "dv": []}, CONSTRUCTED,
          "defection in the prisoner's dilemma is evolutionarily stable: it is the only best reply to itself", STABLE),
    entry("tie_second_condition", ESS, ["1 2", "1 0"], "1 0", {"B": [0, 1], "L": [["1"]], "dv": ["2"]}, CONSTRUCTED,
          "strategy 0 is stable although strategy 1 earns as much against it: against strategy 1 it earns 2 and strategy 1 "
          "earns 0", STABLE),
    entry("rps_win_counts_more", ESS, ["0 -1 2", "2 0 -1", "-1 2 0"], THIRDS,
          {"B": [0, 1, 2], "L": [["1", "0"], ["1/2", "1"]], "dv": ["1", "3/4"]}, CONSTRUCTED,
          "rock, paper, scissors with win 2 and loss 1: the uniform mixture is evolutionarily stable", STABLE),
    entry("rps_uniform_not_stable", NOT_ESS, RPS, THIRDS, {"y": ["1", "0", "0"]}, CONSTRUCTED,
          "rock, paper, scissors with win 1 and loss 1: the uniform mixture is not evolutionarily stable, strategy 0 can enter",
          ENTERS),
    entry("hawks_invaded_by_dove", NOT_ESS, HAWK_DOVE, "1 0", {"y": ["0", "1"]}, MAYNARD_SMITH,
          "only hawks is not evolutionarily stable: a dove earns 0 against hawks, a hawk -1", ENTERS),
    entry("coordination_mixed_not_stable", NOT_ESS, COORDINATION, "1/3 2/3", {"y": ["1", "0"]}, CONSTRUCTED,
          "the mixed equilibrium of a coordination game is not evolutionarily stable: strategy 0 earns as much against it and "
          "more against itself", ENTERS),
    entry("two_roads", POTENTIAL, ["-4 -2 -3 -6", "-4 -3 -2 -6"], "2 2", {"pot": ["-6", "-5", "-5", "-9"], "p": [0, 1]},
          ROSENTHAL, "two drivers, two roads that cost 2r and 3r with r drivers on them: the game has an exact potential, "
          "largest when each driver has a road of their own", MAXIMUM, "-6"),
    entry("three_drivers", POTENTIAL,
          ["-6 -4 -4 -2 -3 -6 -6 -9", "-6 -4 -3 -6 -4 -2 -6 -9", "-6 -3 -4 -6 -4 -6 -2 -9"], "2 2 2",
          {"pot": ["-12", "-9", "-9", "-11", "-9", "-11", "-11", "-18"], "p": [0, 0, 1]}, ROSENTHAL,
          "three drivers on the same two roads: the game has an exact potential, largest with two on the first road", MAXIMUM,
          "-12"),
    entry("stag_hunt_hare", POTENTIAL, STAG, "2 2", {"pot": ["0", "-1", "-1", "2"], "p": [1, 1]}, SKYRMS,
          "the stag hunt has an exact potential, and it is largest where both hunt hare, which pays both players 3 and not 4",
          MAXIMUM, "0"),
    entry("matching_pennies", NO_POTENTIAL, ["1 -1 -1 1", "-1 1 1 -1"], "2 2",
          {"p": [0, 0], "i": 0, "a": 1, "j": 1, "b": 1}, MONDERER_SHAPLEY,
          "matching pennies has no exact potential: on the way around the four outcomes the movers' gains add up to -8",
          NO_FUNCTION),
    entry("jordan", NO_POTENTIAL, ["1 1 -1 -1 -1 -1 1 1", "1 -1 -1 1 1 -1 -1 1", "-1 1 -1 1 1 -1 1 -1"], "2 2 2",
          {"p": [0, 0, 0], "i": 0, "a": 1, "j": 1, "b": 1}, JORDAN,
          "Jordan's three-player matching pennies has no exact potential: a loop of players 0 and 1 adds up to -4",
          NO_FUNCTION),
]


def row(text: str) -> list[F]:
    return [F(t) for t in text.split()]


def certificate(e: Entry) -> schema.Cert:
    """The certificate of one entry, made by the producer, with the expected answer, accepted by the re-check."""
    game = [row(t) for t in e.game]
    try:
        if e.spec_id in (ESS, NOT_ESS):
            cert = specs.produce(e.spec_id, game, row(e.question))
        else:
            s = [int(t) for t in e.question.split()]
            cert = specs.produce(e.spec_id, s, game, *([F(e.first)] if e.first else []))
    except ValueError as err:
        raise SystemExit(f"{e.name}: {err}") from None
    for key, want in e.expect.items():
        if cert["data"][key] != want:
            raise SystemExit(f"{e.name}: {key} is {cert['data'][key]}, the entry expects {want}: record this as a finding, do "
                             "not overwrite it")
    why = check_evolution.recheck(cert)
    if why:
        raise SystemExit(f"{e.name}: {why}")
    return cert


def toml_value(v: object) -> str:
    """Texts and lists of texts. JSON writes them as TOML reads them."""
    return json.dumps(v, ensure_ascii=False)


def sidecar(e: Entry) -> str:
    meta = {"spec_id": e.spec_id, "source": e.source[0], "citation_status": e.source[1],
            "assumptions": "the payoffs as stated", "claim": e.claim, "scope": SCOPE + e.scope, "expected": "ACCEPT"}
    return (f"# provenance for {e.name}.json (not part of the hashed certificate)\n"
            + "".join(f"{k} = {toml_value(v)}\n" for k, v in meta.items()))


# ---------------------------------------------------------------- planted faults
# (id, corpus certificate it is made from, changed entries of the data, reason, why). A reason of the re-checks means that
# the numbers are wrong and every deciding layer refuses the fault; "malformed" means that the form is wrong: the decoder and
# the Rust form check refuse it before anything is decided, with the text in the last field.
Fault = tuple[str, str, Mapping[str, object], str, str, str]


def table(*rows: str) -> list[list[str]]:
    return [r.split() for r in rows]


TWO_ALIKE = {"A": table("0 0 0", "2 -1 -1", "2 -1 -1"), "x": THIRDS.split(), "B": [0, 1, 2]}
FAULT_LIST: list[Fault] = [
    ("ess_x_scaled", "hawk_dove_mixed", {"A": table("-3/2 3/2", "-1/2 1/2"), "x": ["1", "1"]}, "x_is_dist",
     "the entries of x add up to 2", ""),
    ("ess_x_negative", "hawk_dove_mixed", {"A": table("0 0", "2 1"), "x": ["-1", "2"], "dv": ["1"]}, "x_is_dist",
     "x has the entry -1; its entries add up to 1", ""),
    ("ess_better_reply_ignored", "dilemma_defect", {"x": ["1", "0"], "B": [0]}, "x_best_reply",
     "cooperation in the prisoner's dilemma: defection earns 5 against it, not 3", ""),
    ("ess_best_reply_omitted", "dilemma_defect", {"A": table("1 0", "1 2"), "x": ["1", "0"], "B": [0]},
     "best_replies_listed", "strategy 1 earns as much against strategy 0 and is not listed, so its direction is not tested", ""),
    ("ess_wrong_pivot", "hawk_dove_mixed", {"dv": ["1"]}, "ldl_product",
     "the pivot 1 instead of 2: the claim is true, the factors are not those of the tangent matrix", ""),
    ("ess_factor_not_unit", "rps_win_counts_more", {**TWO_ALIKE, "L": table("1 0", "1 0"), "dv": ["3", "1"]}, "l_unit_lower",
     "two equal strategies: the tangent matrix (3,3;3,3) is not positive definite, and only a factor with 0 on the diagonal "
     "hides that", ""),
    ("ess_second_condition_fails", "tie_second_condition", {"A": table("1 0", "1 2"), "dv": ["-2"]}, "pivots_positive",
     "strategy 1 earns as much against strategy 0 and more against itself: the pivot is -2", ""),
    ("ess_zero_pivot", "rps_win_counts_more", {**TWO_ALIKE, "L": table("1 0", "1 1"), "dv": ["3", "0"]}, "pivots_positive",
     "two equal strategies: moving from one to the other costs nothing, the second pivot is 0", ""),
    ("not_ess_x_scaled", "rps_uniform_not_stable", {"x": ["2/3", "2/3", "2/3"]}, "x_is_dist",
     "the entries of x add up to 2", ""),
    ("not_ess_x_negative", "hawks_invaded_by_dove", {"x": ["-1", "2"]}, "x_is_dist",
     "x has the entry -1; its entries add up to 1", ""),
    ("not_ess_y_scaled", "hawks_invaded_by_dove", {"A": table("3 0", "5 1"), "x": ["0", "1"], "y": ["0", "2"]}, "y_is_dist",
     "defection called unstable with a y whose entries add up to 2", ""),
    ("not_ess_y_negative", "hawks_invaded_by_dove", {"A": table("3 0", "5 1"), "x": ["0", "1"], "y": ["-1", "2"]},
     "y_is_dist", "defection called unstable with a y that has the entry -1", ""),
    ("not_ess_same_strategy", "hawks_invaded_by_dove", {"x": ["1/2", "1/2"], "y": ["1/2", "1/2"]}, "y_differs",
     "the stable mixture called unstable with itself as the one that enters", ""),
    ("not_ess_y_loses", "hawks_invaded_by_dove", {"x": ["1/2", "1/2"], "y": ["1", "0"]}, "y_refutes",
     "hawks earn as much against the stable mixture, but -1 against hawks where the mixture earns -1/2", ""),
    ("potential_one_payoff_changed", "stag_hunt_hare", {"u": table("4 0 3 4", "4 3 0 3")}, "potential_exact",
     "one payoff of player 0 is 4 instead of 3, so one of the four moves gains more than the potential says", ""),
    ("potential_not_a_maximizer", "stag_hunt_hare", {"p": [0, 0]}, "p_maximizes",
     "both hunt stag: an equilibrium with the potential 0, below the 2 of both hunting hare", ""),
    ("no_potential_loop_closes", "matching_pennies", {"u": table("4 0 3 3", "4 3 0 3")}, "loop_sum_nonzero",
     "the stag hunt has a potential: every loop adds up to 0", ""),
    ("no_potential_one_player", "matching_pennies", {"j": 0}, "loop_sum_nonzero",
     "a loop of one player adds up to 0 in every game: the claim is true, the loop is no witness", ""),
    ("ess_decimal", "hawk_dove_mixed", {"x": ["0.5", "1/2"]}, "malformed", "a decimal instead of the fraction 1/2",
     "not a canonical rational string"),
    ("ess_row_missing", "hawk_dove_mixed", {"A": table("-1 2")}, "malformed", "a table with one row and two columns",
     "A must be 1 rows of 1 entries"),
    ("ess_best_replies_unordered", "hawk_dove_mixed", {"B": [1, 0]}, "malformed", "the best replies not in increasing order",
     "B must be strictly increasing"),
    ("not_ess_not_reduced", "coordination_mixed_not_stable", {"x": ["2/4", "1/2"]}, "malformed", "1/2 written as 2/4",
     "rational not in lowest terms"),
    ("not_ess_mixture_short", "hawks_invaded_by_dove", {"y": ["1"]}, "malformed", "two strategies and a mixture of one",
     "y must be a list of 2 entries"),
    ("potential_decimal", "stag_hunt_hare", {"pot": ["0", "-1", "-1", "2.0"]}, "malformed", "a decimal instead of the whole "
     "number 2", "not a canonical rational string"),
    ("potential_table_short", "stag_hunt_hare", {"pot": ["0", "-1", "-1"]}, "malformed", "four profiles and three values",
     "pot must be a list of 4 entries"),
    ("potential_strategy_out_of_range", "stag_hunt_hare", {"p": [1, 2]}, "malformed", "strategy 2 of a player who has 0 and 1",
     "p[1] must be an integer in [0, 2)"),
    ("no_potential_not_reduced", "matching_pennies", {"u": table("1 -1 -1 2/2", "-1 1 1 -1")}, "malformed", "1 written as 2/2",
     "rational not in lowest terms"),
    ("no_potential_table_short", "matching_pennies", {"u": table("1 -1 -1", "-1 1 1")}, "malformed",
     "four profiles and three payoffs for each player", "expected 4 columns"),
    ("no_potential_player_out_of_range", "matching_pennies", {"j": 2}, "malformed", "player 2 in a game of players 0 and 1",
     "j must be an integer in [0, 2)"),
]
FAULTS_HEAD = """# Planted faults for the evolution certificates (python/gen_evolution_corpus.py writes this file).
# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's message (schema: the
# SchemaError text, also refused by the Rust form check; recheck: a FAIL line of python/check_evolution.py, the same reason
# as in rust/custodes-check/src/recheck/evolution.rs; z3: REFUTED from tools/independent/z3_certs.py, which decides the claim
# and not the witness; the kernel verdict is REJECT). tools/f0_faults.py runs every layer but Z3.
# The conditions each fault breaks: python/faults/conditions.toml.
"""
TRUE_CLAIMS = ("ess_wrong_pivot", "no_potential_one_player")    # only the witness is wrong: Z3 has nothing to refute


def fault_files(certs: Mapping[str, schema.Cert]) -> dict[Path, str]:
    out: dict[Path, str] = {}
    index = FAULTS_HEAD
    for fid, base, change, reason, why, schema_text in FAULT_LIST:
        cert = schema.make(certs[base]["spec_id"], "Q", {**certs[base]["data"], **change})
        got = check_evolution.recheck(cert)
        if got is None or not got.startswith(f"{reason}: "):
            raise SystemExit(f"{fid}: the re-check says {got}, the fault is planted as {reason}")
        out[FAULTS / f"{fid}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        layers = {"schema": schema_text, "recheck": reason} if schema_text else {"recheck": reason}
        if not schema_text and fid not in TRUE_CLAIMS:
            layers["z3"] = "REFUTED"
        refused = [*layers] if schema_text else ["kernel", *layers]
        index += (f"\n[[fault]]\nid = {toml_value(fid)}\nfile = {toml_value(fid + '.json')}\n"
                  f"spec_id = {toml_value(cert['spec_id'])}\nrefused_by = {toml_value(refused)}\n"
                  + "".join(f"reason_{k} = {toml_value(r)}\n" for k, r in layers.items()) + f"why = {toml_value(why)}\n")
    out[FAULTS / "faults.toml"] = index
    return out


def files() -> dict[Path, str]:
    """Every file of the two folders with its text."""
    out: dict[Path, str] = {}
    certs: dict[str, schema.Cert] = {}
    for e in ENTRIES:
        certs[e.name] = cert = certificate(e)
        out[OUT / f"{e.name}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        out[OUT / f"{e.name}.meta.toml"] = sidecar(e)
    return {**out, **fault_files(certs)}


def main(argv: list[str]) -> int:
    want = files()
    if "--check" not in argv:
        for path, text in want.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{len(want)} files written in {OUT} and {FAULTS}")
        return 0
    bad = 0
    for path, text in want.items():
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            print(f"STALE {path.name}")
            bad += 1
    for path in sorted({*OUT.glob("*"), *FAULTS.glob("*")} - set(want)):
        print(f"STRAY {path.name}")
        bad += 1
    print(f"{len(want)} files checked in {OUT} and {FAULTS}, {bad} wrong")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
