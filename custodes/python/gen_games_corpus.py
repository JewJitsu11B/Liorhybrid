#!/usr/bin/env python3
"""Write the F2 finite-game corpus: python/corpus/games/<name>.json (the certificate, produced by the
untrusted producers in custodes_cert.games) and <name>.meta.toml (provenance, outside the hashed
certificate).

    python python/gen_games_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Publication is provenance, not proof:
every fixture is checked like any other certificate. Where the source states a value (an equilibrium, an
epsilon), `expected_value` records it, and a producer that finds something else stops the run so the
disagreement is seen rather than overwritten.

Payoffs are flat tables, one per player, indexed by profile with player 0 most significant
(custodes_cert.games.index). Strategy 0 is the first one named in each fixture's claim.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "games"

Fixture = tuple[str, str, tuple[object, ...], dict[str, str]]


def q(*v: object) -> list[F]:
    return [F(str(x)) for x in v]


def table(*rows: list[F]) -> list[list[F]]:
    return list(rows)


# Prisoner's dilemma with Axelrod's numbers T=5, R=3, P=1, S=0. Strategy 0 = cooperate, 1 = defect.
PD = ([2, 2], table(q(3, 0, 5, 1), q(3, 5, 0, 1)))
PD_SRC = ("A. W. Tucker (1950 lecture) after M. Flood and M. Dresher (RAND, 1950); payoffs T=5, R=3, P=1, S=0 "
          "as in R. Axelrod, The Evolution of Cooperation, Basic Books, 1984")
# Matching pennies: player 0 wins on a match.
MP = ([2, 2], table(q(1, -1, -1, 1), q(-1, 1, 1, -1)))
MP_SRC = "J. von Neumann and O. Morgenstern, Theory of Games and Economic Behavior, Princeton, 1944"
# Rock, paper, scissors (0, 1, 2), zero-sum.
RPS = ([3, 3], table(q(0, -1, 1, 1, 0, -1, -1, 1, 0), q(0, 1, -1, -1, 0, 1, 1, -1, 0)))
# Battle of the sexes: both prefer to coordinate; player 0 prefers outcome (0,0), player 1 prefers (1,1).
BOS = ([2, 2], table(q(2, 0, 0, 1), q(1, 0, 0, 2)))
BOS_SRC = "R. D. Luce and H. Raiffa, Games and Decisions, Wiley, 1957"
# Stag hunt (0 = stag, 1 = hare).
SH = ([2, 2], table(q(4, 0, 3, 3), q(4, 3, 0, 3)))
SH_SRC = "after B. Skyrms, The Stag Hunt and the Evolution of Social Structure, Cambridge, 2004 (payoffs illustrative)"
# Shapley's game: player 0 wants to match, player 1 wants to be one ahead (mod 3).
SHAP = ([3, 3], table(q(1, 0, 0, 0, 1, 0, 0, 0, 1), q(0, 1, 0, 0, 0, 1, 1, 0, 0)))
SHAP_SRC = ("L. S. Shapley, Some topics in two-person games, in Advances in Game Theory, Annals of "
            "Mathematics Studies 52, Princeton, 1964, 1-28")
# Jordan's three-player matching pennies: 0 matches 1, 1 matches 2, 2 mismatches 0.
JORDAN = ([2, 2, 2], table(
    q(*[1 if a == b else -1 for a in (0, 1) for b in (0, 1) for _ in (0, 1)]),
    q(*[1 if b == c else -1 for _ in (0, 1) for b in (0, 1) for c in (0, 1)]),
    q(*[1 if c != a else -1 for a in (0, 1) for _ in (0, 1) for c in (0, 1)])))
JORDAN_SRC = ("J. S. Jordan, Three problems in learning mixed-strategy Nash equilibria, Games and Economic "
              "Behavior 5 (1993), 368-386")
# Dominance by a mixture only: row M = (1,1) is beaten by neither T = (3,0) nor B = (0,3), but by their average.
MIXDOM = ([3, 2], table(q(3, 0, 1, 1, 0, 3), q(0, 0, 0, 0, 0, 0)))
# The same with M = (2,2): now M is a best response to the belief (1/2, 1/2) and no mixture dominates it.
MIXUNDOM = ([3, 2], table(q(3, 0, 2, 2, 0, 3), q(0, 0, 0, 0, 0, 0)))

# Chicken (dare = 0, chicken = 1) with Aumann's payoffs (6,6), (2,7), (7,2), (0,0).
CHICKEN = ([2, 2], table(q(0, 7, 2, 6), q(0, 2, 7, 6)))
AUMANN_SRC = ("R. J. Aumann, Subjectivity and correlation in randomized strategies, Journal of Mathematical "
              "Economics 1 (1974), 67-96")
# A zero-sum game with a non-trivial value: player 0's payoffs [[2, -1], [-1, 1]]; value 1/5.
ZS = ([2, 2], table(q(2, -1, -1, 1), q(-2, 1, 1, -1)))
# A prisoner's dilemma whose temptation payoff is known only to lie in an interval (reward 3, punishment 1,
# sucker 0). Temptation in [2, 4]: whether (C, C) is an equilibrium depends on where in the box it lies.
PDI_LO = table(q(3, 0, 2, 1), q(3, 2, 0, 1))
PDI_HI = table(q(3, 0, 4, 1), q(3, 4, 0, 1))
# Temptation in [4, 5]: above the reward everywhere in the box.
PDJ_LO = table(q(3, 0, 4, 1), q(3, 4, 0, 1))
PDJ_HI = table(q(3, 0, 5, 1), q(3, 5, 0, 1))
PDI_SRC = "constructed (the prisoner's dilemma with an uncertain temptation payoff)"

H = F(1, 2)
T3 = F(1, 3)
S6 = F(1, 6)
FIXTURES: list[Fixture] = [
    ("pd_equilibrium", "Q.game_pure_nash", PD, {
        "source": PD_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "(defect, defect) is a pure Nash equilibrium of the prisoner's dilemma",
        "scope": "equilibrium of this profile; uniqueness is not claimed by this certificate",
        "expected": "ACCEPT", "expected_value": "[1, 1]"}),
    ("pd_cooperate_dominated", "Q.game_dominated", PD + (0, 0), {
        "source": PD_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "cooperating is strictly dominated (by defecting) for player 0",
        "scope": "strict dominance of one strategy of one player; the witness is the dominating mixture",
        "expected": "ACCEPT", "expected_value": "['0', '1']"}),
    ("pd_defect_undominated", "Q.game_undominated", PD + (0, 1), {
        "source": PD_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "defecting is not strictly dominated by any mixture, for player 0",
        "scope": "the witness is a belief to which defecting is a best response (Pearce's lemma)",
        "expected": "ACCEPT"}),
    ("pd_equilibrium_pareto_dominated", "Q.game_pareto_dominated", PD + ([1, 1],), {
        "source": PD_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "the equilibrium (defect, defect) is Pareto-dominated by (cooperate, cooperate)",
        "scope": "pure outcomes only", "expected": "ACCEPT", "expected_value": "[0, 0]"}),
    ("pd_cooperation_pareto_efficient", "Q.game_pareto_efficient", PD + ([0, 0],), {
        "source": PD_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "(cooperate, cooperate) is Pareto efficient among pure outcomes",
        "scope": "pure outcomes only; mixed or correlated outcomes are not compared", "expected": "ACCEPT"}),
    ("matching_pennies_no_pure", "Q.game_no_pure_nash", MP, {
        "source": MP_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "matching pennies has no pure Nash equilibrium",
        "scope": "an impossibility claim over all four profiles; no witness", "expected": "ACCEPT"}),
    ("matching_pennies_mixed", "Q.game_mixed_nash", MP, {
        "source": MP_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "both players mixing (1/2, 1/2) is a mixed Nash equilibrium",
        "scope": "equilibrium against every real mixed deviation", "expected": "ACCEPT",
        "expected_value": "[['1/2', '1/2'], ['1/2', '1/2']]"}),
    ("rps_uniform", "Q.game_mixed_nash", RPS, {
        "source": "constructed (rock, paper, scissors)", "citation_status": "constructed",
        "assumptions": "the payoffs as stated", "claim": "uniform play by both is a mixed Nash equilibrium",
        "scope": "equilibrium against every real mixed deviation", "expected": "ACCEPT",
        "expected_value": "[['1/3', '1/3', '1/3'], ['1/3', '1/3', '1/3']]"}),
    ("rps_eps", "Q.game_eps_nash", RPS + ([[H, F(1, 4), F(1, 4)], [H, F(1, 4), F(1, 4)]],), {
        "source": "constructed (rock, paper, scissors)", "citation_status": "constructed",
        "assumptions": "the payoffs as stated",
        "claim": "both playing (1/2, 1/4, 1/4) is a 1/4-equilibrium and no better (paper gains 1/4)",
        "scope": "the least epsilon for this profile; it is not an exact equilibrium", "expected": "ACCEPT",
        "expected_value": "1/4"}),
    ("bos_mixed", "Q.game_mixed_nash", BOS + ([[F(2, 3), T3], [T3, F(2, 3)]],), {
        "source": BOS_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "the fully mixed equilibrium: player 0 plays (2/3, 1/3), player 1 plays (1/3, 2/3)",
        "scope": "one of the three equilibria; the two pure ones are not part of this claim",
        "expected": "ACCEPT", "expected_value": "[['2/3', '1/3'], ['1/3', '2/3']]"}),
    ("stag_hunt_hare_pareto_dominated", "Q.game_pareto_dominated", SH + ([1, 1],), {
        "source": SH_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "the safe equilibrium (hare, hare) is Pareto-dominated by (stag, stag)",
        "scope": "pure outcomes only", "expected": "ACCEPT", "expected_value": "[0, 0]"}),
    ("stag_hunt_hare_equilibrium", "Q.game_pure_nash", SH + ([1, 1],), {
        "source": SH_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "(hare, hare) is a pure Nash equilibrium although it is Pareto-dominated",
        "scope": "equilibrium of this profile", "expected": "ACCEPT", "expected_value": "[1, 1]"}),
    ("shapley_no_pure", "Q.game_no_pure_nash", SHAP, {
        "source": SHAP_SRC, "citation_status": "inherited",
        "assumptions": "the payoffs as stated, in the common normalisation (1 for a win, 0 otherwise)",
        "claim": "Shapley's game has no pure Nash equilibrium",
        "scope": "an impossibility claim over all nine profiles", "expected": "ACCEPT"}),
    ("shapley_uniform", "Q.game_mixed_nash", SHAP, {
        "source": SHAP_SRC, "citation_status": "inherited",
        "assumptions": "the payoffs as stated, in the common normalisation (1 for a win, 0 otherwise)",
        "claim": "uniform play by both players is a mixed Nash equilibrium",
        "scope": "equilibrium only; the non-convergence of fictitious play is not certified",
        "expected": "ACCEPT", "expected_value": "[['1/3', '1/3', '1/3'], ['1/3', '1/3', '1/3']]"}),
    ("jordan_no_pure", "Q.game_no_pure_nash", JORDAN, {
        "source": JORDAN_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "Jordan's three-player matching pennies has no pure Nash equilibrium",
        "scope": "an impossibility claim over all eight profiles", "expected": "ACCEPT"}),
    ("jordan_uniform", "Q.game_mixed_nash", JORDAN + ([[H, H], [H, H], [H, H]],), {
        "source": JORDAN_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "all three players mixing (1/2, 1/2) is a mixed Nash equilibrium",
        "scope": "three players: the profile is given, not searched for", "expected": "ACCEPT",
        "expected_value": "[['1/2', '1/2'], ['1/2', '1/2'], ['1/2', '1/2']]"}),
    ("mixture_dominates", "Q.game_dominated", MIXDOM + (0, 1), {
        "source": "constructed (the standard textbook illustration)", "citation_status": "constructed",
        "assumptions": "the payoffs as stated",
        "claim": "the middle row is strictly dominated by a mixture of the top and bottom rows, though by "
                 "neither of them alone",
        "scope": "dominance by a mixture; the witness is one dominating mixture", "expected": "ACCEPT"}),
    ("mixture_undominated", "Q.game_undominated", MIXUNDOM + (0, 1), {
        "source": "constructed (the standard textbook illustration)", "citation_status": "constructed",
        "assumptions": "the payoffs as stated",
        "claim": "with the middle row raised to (2, 2), no mixture dominates it",
        "scope": "the witness is a belief to which the middle row is a best response", "expected": "ACCEPT"}),
    ("bos_pure_first", "Q.game_pure_nash", BOS + ([0, 0],), {
        "source": BOS_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "both choosing player 0's preferred event is a pure Nash equilibrium",
        "scope": "one of the three equilibria (with bos_pure_second and bos_mixed)", "expected": "ACCEPT",
        "expected_value": "[0, 0]"}),
    ("bos_pure_second", "Q.game_pure_nash", BOS + ([1, 1],), {
        "source": BOS_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "both choosing player 1's preferred event is a pure Nash equilibrium",
        "scope": "one of the three equilibria (with bos_pure_first and bos_mixed)", "expected": "ACCEPT",
        "expected_value": "[1, 1]"}),
    ("chicken_correlated", "Q.game_correlated", CHICKEN + ([0, T3, T3, T3],), {
        "source": AUMANN_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "the mediator drawing (dare, chicken), (chicken, dare), (chicken, chicken) with probability "
                 "1/3 each is a correlated equilibrium",
        "scope": "this joint distribution; it is not a product of mixtures, so no Nash equilibrium gives it",
        "expected": "ACCEPT", "expected_value": "['0', '1/3', '1/3', '1/3']"}),
    ("chicken_not_correlated", "Q.game_not_correlated", CHICKEN + ([H, 0, 0, H],), {
        "source": AUMANN_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "a coin flip between (dare, dare) and (chicken, chicken) is not a correlated equilibrium: told "
                 "to dare, a player knows the other dares too and gains by switching",
        "scope": "this joint distribution only", "expected": "ACCEPT"}),
    ("shapley_correlated", "Q.game_correlated", SHAP + ([S6, S6, 0, 0, S6, S6, S6, 0, S6],), {
        "source": SHAP_SRC, "citation_status": "constructed",
        "assumptions": "the payoffs as stated, in the common normalisation (1 for a win, 0 otherwise)",
        "claim": "the uniform distribution over the six profiles in which some player wins is a correlated "
                 "equilibrium",
        "scope": "this joint distribution; Shapley's game was chosen because its play cycles",
        "expected": "ACCEPT", "expected_value": "['1/6', '1/6', '0', '0', '1/6', '1/6', '1/6', '0', '1/6']"}),
    ("matching_pennies_value", "Q.game_zero_sum_value", MP, {
        "source": MP_SRC, "citation_status": "inherited", "assumptions": "the payoffs as stated",
        "claim": "matching pennies has value 0, both players optimal at (1/2, 1/2)",
        "scope": "value and one optimal pair, against every real mixture", "expected": "ACCEPT",
        "expected_value": "0"}),
    ("rps_value", "Q.game_zero_sum_value", RPS, {
        "source": "constructed (rock, paper, scissors)", "citation_status": "constructed",
        "assumptions": "the payoffs as stated", "claim": "rock, paper, scissors has value 0",
        "scope": "value and one optimal pair, against every real mixture", "expected": "ACCEPT",
        "expected_value": "0"}),
    ("zero_sum_one_fifth", "Q.game_zero_sum_value", ZS, {
        "source": "constructed", "citation_status": "constructed", "assumptions": "the payoffs as stated",
        "claim": "the zero-sum game with payoffs [[2, -1], [-1, 1]] to player 0 has value 1/5, player 0 "
                 "optimal at (2/5, 3/5)",
        "scope": "value and one optimal pair, against every real mixture", "expected": "ACCEPT",
        "expected_value": "1/5"}),
    ("pd_interval_defect_accept", "Q.game_interval_accept", ([2, 2], PDI_LO, PDI_HI, [1, 1]), {
        "source": PDI_SRC, "citation_status": "constructed", "assumptions": "temptation anywhere in [2, 4]",
        "claim": "(defect, defect) is a pure equilibrium for every payoff table in the box",
        "scope": "ACCEPT over the whole box", "expected": "ACCEPT"}),
    ("pd_interval_cooperate_abstain", "Q.game_interval_abstain", ([2, 2], PDI_LO, PDI_HI, [0, 0]), {
        "source": PDI_SRC, "citation_status": "constructed", "assumptions": "temptation anywhere in [2, 4]",
        "claim": "the box does not decide whether (cooperate, cooperate) is an equilibrium: it is when the "
                 "temptation is at most 3, and is not above 3",
        "scope": "ABSTAIN: the two witnesses are tables in the box, one each way", "expected": "ACCEPT"}),
    ("pd_interval_cooperate_reject", "Q.game_interval_reject", ([2, 2], PDJ_LO, PDJ_HI, [0, 0]), {
        "source": PDI_SRC, "citation_status": "constructed", "assumptions": "temptation anywhere in [4, 5]",
        "claim": "(cooperate, cooperate) is an equilibrium for no payoff table in the box",
        "scope": "REJECT over the whole box", "expected": "ACCEPT"}),
]

CHECKED = {"Q.game_pure_nash": "p", "Q.game_dominated": "mu", "Q.game_pareto_dominated": "q",
           "Q.game_mixed_nash": "sigma", "Q.game_eps_nash": "eps", "Q.game_correlated": "pi",
           "Q.game_zero_sum_value": "v"}


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(name: str, spec_id: str, args: tuple[object, ...], meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce(spec_id, *args)
    key = CHECKED.get(spec_id)
    if "expected_value" in meta and key and str(cert["data"].get(key)) != meta["expected_value"]:
        raise SystemExit(f"{name}: the producer found {key} = {cert['data'].get(key)}, the source states "
                         f"{meta['expected_value']}: record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = {toml_str(spec_id)}\n"
    tm += "".join(f"{k} = {toml_str(v)}\n" for k, v in meta.items())
    return js, tm


def main(argv: list[str]) -> int:
    check = "--check" in argv
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, spec_id, args, meta in FIXTURES:
        js, tm = render(name, spec_id, args, meta)
        for path, text in ((OUT / f"{name}.json", js), (OUT / f"{name}.meta.toml", tm)):
            if check:
                if not path.is_file() or path.read_text(encoding="utf-8") != text:
                    print(f"STALE {path.name}")
                    bad += 1
            else:
                path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(FIXTURES)} fixtures {'checked' if check else 'written'} in {OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
