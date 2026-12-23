#!/usr/bin/env python3
"""Write the collective-decision corpus (family F3) and its planted faults.

    python/corpus/voting/<name>.json       the certificate, produced by the untrusted custodes_cert.voting
    python/corpus/voting/<name>.meta.toml  provenance, outside the hashed certificate (v0.1.6 section 1b)
    python/faults/voting/<id>.json         a planted fault: a well-formed, re-hashed certificate for a
                                           corrupted claim or witness
    python/faults/voting/faults.toml       each fault, the layers that must refuse it, and the named reason

    python python/gen_voting_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Publication is provenance, not proof:
every fixture is checked like any other certificate, and `expected_value` records what the source states,
so that a disagreement is visible rather than silently overwritten. Every citation is unvalidated
(`inherited`) until the citation-ledger pass of step 18.

The plan's fixture `condorcet_paradox_cycle_only` (expected REJECT) is a planted fault here
(`vote_cycle_only`): every corpus file is a claim the repository stands behind, and the Z3 sweep and the
re-check treat each one as genuine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import schema, specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "voting"
FAULTS = HERE / "faults" / "voting"

PARADOX = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
CYCLE_ONLY = [[3, 0, 1, 2], [3, 1, 2, 0], [3, 2, 0, 1]]
WITH_WINNER = [[0, 1, 2], [0, 2, 1], [1, 2, 0]]
TIE = [[0, 1, 2], [2, 1, 0]]
BVC = [[0, 1, 2], [1, 2, 0]]           # counts 3, 2: Condorcet A, Borda B
BVC_COUNTS = [3, 2]
PLOSER = [[0, 1, 2], [1, 2, 0], [2, 1, 0]]   # counts 4, 3, 2: plurality elects the Condorcet loser
PLOSER_COUNTS = [4, 3, 2]
COPE_TIE = [[0, 1, 2], [1, 0, 2]]
BURY = [[0, 1, 2], [1, 0, 2], [1, 0, 2]]
ABC = [0, 1, 2]
SIX = [[0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5], [0, 1, 3, 2, 5, 4]]

CONDORCET = ("M. J. A. N. de Caritat, marquis de Condorcet, Essai sur l'application de l'analyse a la "
             "probabilite des decisions rendues a la pluralite des voix, Paris, 1785")
BORDA = "J.-C. de Borda, Memoire sur les elections au scrutin, Histoire de l'Academie royale des sciences, 1781"
SAARI = "D. G. Saari, Basic Geometry of Voting, Springer, 1995"
GS = ("A. Gibbard, Manipulation of voting schemes: a general result, Econometrica 41(4) (1973), 587-601; "
      "M. A. Satterthwaite, Strategy-proofness and Arrow's conditions, Journal of Economic Theory 10(2) (1975), "
      "187-217")
COPELAND = ("A. H. Copeland, A reasonable social welfare function, University of Michigan seminar notes, 1951 "
            "(cited through a secondary source, e.g. " + SAARI + ")")
ONE_PROFILE = "this profile only; nothing about other profiles or about the rule in general"

# (name, spec_id, producer arguments, sidecar)
Fixture = tuple[str, str, tuple[object, ...], dict[str, str]]

FIXTURES: list[Fixture] = [
    ("condorcet_paradox_no_winner", "Q.vote_no_condorcet", (3, PARADOX), {
        "source": CONDORCET, "citation_status": "inherited",
        "assumptions": "three voters with strict rankings A > B > C, B > C > A, C > A > B",
        "claim": "no alternative is a Condorcet winner: C defeats A, A defeats B, B defeats C, each 2 to 1",
        "scope": ONE_PROFILE + "; the witness names a defeater for every alternative",
        "expected": "ACCEPT", "expected_value": "[[0, 2], [1, 0], [2, 1]]"}),
    ("condorcet_winner_simple", "Q.vote_condorcet_winner", (3, WITH_WINNER), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "ballots A > B > C, A > C > B, B > C > A",
        "claim": "A beats B and C, each 2 to 1: A is the Condorcet winner",
        "scope": ONE_PROFILE, "expected": "ACCEPT", "expected_value": "0"}),
    ("two_voter_tie_no_winner", "Q.vote_no_condorcet", (3, TIE), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "two voters with opposite rankings A > B > C and C > B > A",
        "claim": "every margin is 0, so no alternative is a Condorcet winner; each defeater only ties",
        "scope": ONE_PROFILE, "expected": "ACCEPT", "expected_value": "[[0, 1], [1, 0], [2, 0]]"}),
    ("borda_vs_condorcet_condorcet", "Q.vote_condorcet_winner", (3, BVC, BVC_COUNTS), {
        "source": BORDA + "; textbook form: " + SAARI, "citation_status": "inherited",
        "assumptions": "three voters A > B > C and two voters B > C > A (given with counts)",
        "claim": "A is the Condorcet winner (beats B and C 3 to 2); the companion fixture "
                 "borda_vs_condorcet_borda shows B is the Borda winner",
        "scope": ONE_PROFILE, "expected": "ACCEPT", "expected_value": "0"}),
    ("borda_vs_condorcet_borda", "Q.vote_borda", (3, BVC, BVC_COUNTS), {
        "source": BORDA + "; textbook form: " + SAARI, "citation_status": "inherited",
        "assumptions": "three voters A > B > C and two voters B > C > A (given with counts)",
        "claim": "the Borda winner set is {B} (scores A 6, B 7, C 2), while A is the Condorcet winner",
        "scope": ONE_PROFILE + "; the winner set without any tie-break", "expected": "ACCEPT",
        "expected_value": "[1]"}),
    ("plurality_condorcet_loser", "Q.vote_plurality", (3, PLOSER, PLOSER_COUNTS), {
        "source": "constructed (the classic three-way split)", "citation_status": "constructed",
        "assumptions": "four voters A > B > C, three B > C > A, two C > B > A",
        "claim": "plurality elects A (4 first places), although A loses both pairwise contests 4 to 5",
        "scope": ONE_PROFILE + "; the certificate states the plurality winner set; that A is the Condorcet "
                 "loser is the companion statement plurality_condorcet_loser_condorcet",
        "expected": "ACCEPT", "expected_value": "[0]"}),
    ("plurality_condorcet_loser_condorcet", "Q.vote_condorcet_winner", (3, PLOSER, PLOSER_COUNTS), {
        "source": "constructed (the classic three-way split)", "citation_status": "constructed",
        "assumptions": "four voters A > B > C, three B > C > A, two C > B > A",
        "claim": "B is the Condorcet winner of the profile where plurality elects A",
        "scope": ONE_PROFILE, "expected": "ACCEPT", "expected_value": "1"}),
    ("copeland_tie", "Q.vote_copeland", (3, COPE_TIE), {
        "source": COPELAND, "citation_status": "inherited",
        "assumptions": "ballots A > B > C and B > A > C",
        "claim": "the Copeland winner set is {A, B}: they tie each other and both beat C (scores 1, 1, -2)",
        "scope": ONE_PROFILE + "; the winner set without any tie-break", "expected": "ACCEPT",
        "expected_value": "[0, 1]"}),
    ("borda_manipulation", "Q.vote_manipulable", (3, BURY, None, "borda", ABC, 0), {
        "source": "theorem: " + GS + "; the instance is constructed", "citation_status": "inherited",
        "assumptions": "voter 0 sincerely A > B > C, voters 1 and 2 B > A > C; Borda, tie-break order A, B, C",
        "claim": "voter 0 gains by burying B: reporting A > C > B ties A and B at 4 and the tie-break elects A, "
                 "which voter 0 prefers to the sincere outcome B",
        "scope": "one profile, one voter, one rule and one tie-break order; never that Borda is manipulable in "
                 "general (that is the cited theorem, not certified)",
        "expected": "ACCEPT", "expected_value": "[0, 2, 1]"}),
    ("borda_voter1_not_manipulable", "Q.vote_not_manipulable", (3, BURY, None, "borda", ABC, 1), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "the borda_manipulation profile; voter 1, whose favourite B already wins",
        "claim": "no ranking voter 1 could report gives an outcome voter 1 prefers (all 6 tried)",
        "scope": "that profile and that voter only", "expected": "ACCEPT"}),
    ("dictatorship_not_manipulable", "Q.vote_not_manipulable", (3, BURY, None, "dictator", ABC, 0, 0), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "the rule elects voter 0's top choice; voter 0",
        "claim": "voter 0 cannot gain: the dictator already gets the favourite",
        "scope": "that profile and that voter only; not the general fact that dictatorship is strategy-proof",
        "expected": "ACCEPT"}),
    ("six_alternatives_not_manipulable", "Q.vote_not_manipulable", (6, SIX, None, "plurality", list(range(6)), 1), {
        "source": "constructed (the plan's limit n = 6: all 720 ballots enumerated by the kernel)",
        "citation_status": "constructed",
        "assumptions": "three voters over six alternatives; plurality with tie-break order 0, 1, ..., 5; voter 1",
        "claim": "alternative 0 has two first places from voters 0 and 2; no ranking voter 1 reports changes that, "
                 "so voter 1 (who prefers 1) cannot gain",
        "scope": "that profile and that voter only", "expected": "ACCEPT"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


WITNESS = {"Q.vote_condorcet_winner": "x", "Q.vote_no_condorcet": "defeaters", "Q.vote_plurality": "winners",
           "Q.vote_borda": "winners", "Q.vote_copeland": "winners", "Q.vote_manipulable": "misreport"}


def render(name: str, spec_id: str, args: tuple[object, ...], meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce(spec_id, *args)
    key = WITNESS.get(spec_id)
    got = str(cert["data"][key]) if key else None
    if "expected_value" in meta and got != meta["expected_value"]:
        raise SystemExit(f"{name}: the producer found {got}, the source states {meta['expected_value']}: "
                         "record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = {toml_str(spec_id)}\n"
    tm += "".join(f"{k} = {toml_str(val)}\n" for k, val in meta.items())
    return js, tm


# ---------------------------------------------------------------- planted faults
# (id, spec_id, data, refused_by, reasons per layer, why). Layers: "schema" (the Python decoder and the Rust
# schema arm in rust/custodes-cert/src/spec.rs, which mirrors it), "kernel" (decide +kernel on the emitted
# Lean file: REJECT), "recheck" (python/check_voting.py: a FAIL line containing the reason), "z3"
# (tools/independent/z3_certs.py --cert: REFUTED when the claim is false, REFUSED when the input is outside
# its domain). A fault without "z3" is witness-only or a form error: Z3 never reads the witness (settled fact
# B1). Every certificate is re-hashed, so the corruption is what is caught, never the stale sha256.
Fault = tuple[str, str, dict[str, object], list[str], dict[str, str], str]

PARADOX_D = [[0, 2], [1, 0], [2, 1]]
BURY_D: dict[str, object] = {"n": 3, "ballots": BURY, "rule": "borda", "tiebreak": ABC}


def faults() -> list[Fault]:
    return [
        ("vote_self_defeater", "Q.vote_no_condorcet",
         {"n": 3, "ballots": PARADOX, "defeaters": [[0, 0], [1, 0], [2, 1]]},
         ["kernel", "recheck"], {"recheck": "defeater of 0 differs from it"},
         "Condorcet's paradox with A named as its own defeater; the claim is true, the witness is not"),
        ("vote_losing_defeater", "Q.vote_no_condorcet",
         {"n": 3, "ballots": PARADOX, "defeaters": [[0, 1], [1, 0], [2, 1]]},
         ["kernel", "recheck"], {"recheck": "defeater 1 beats or ties 0"},
         "B named as defeater of A, but A beats B 2 to 1 (margin > 0 for A)"),
        ("vote_defeater_missing", "Q.vote_no_condorcet",
         {"n": 3, "ballots": PARADOX, "defeaters": [[0, 2], [1, 0]]},
         ["kernel", "recheck"], {"recheck": "every alternative has a defeater (missing: [2])"},
         "C has no defeater entry; defeatersOfList sends it to itself, which the kernel refuses"),
        ("vote_cycle_only", "Q.vote_no_condorcet",
         {"n": 4, "ballots": CYCLE_ONLY, "defeaters": PARADOX_D},
         ["kernel", "recheck", "z3"], {"recheck": "no Condorcet winner exists", "z3": "REFUTED"},
         "the plan's fixture condorcet_paradox_cycle_only: a 3-cycle among A, B, C while D, ranked first by "
         "every voter, beats all; a cycle is not a witness and the claim is false"),
        ("vote_condorcet_wrong_x", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": WITH_WINNER, "x": 1},
         ["kernel", "recheck", "z3"], {"recheck": "x is the Condorcet winner", "z3": "REFUTED"},
         "B claimed as Condorcet winner where A is"),
        ("vote_counts_swapped", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": BVC, "counts": [2, 3], "x": 0},
         ["kernel", "recheck", "z3"], {"recheck": "x is the Condorcet winner", "z3": "REFUTED"},
         "borda_vs_condorcet with the two ballots' counts swapped: B now beats A 3 to 2"),
        ("vote_condorcet_tie_claimed", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": TIE, "x": 0},
         ["kernel", "recheck", "z3"], {"recheck": "x is the Condorcet winner", "z3": "REFUTED"},
         "A claimed as Condorcet winner where every margin is 0: a tie is not a strict majority"),
        ("vote_ballot_repeat", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": [[0, 1, 1], [0, 1, 2], [0, 2, 1]], "x": 0},
         ["kernel", "recheck", "z3"], {"recheck": "every ballot ranks all n alternatives once", "z3": "REFUSED"},
         "a ballot lists B twice and omits C: not a ranking. Read naively A still beats B and C, so only the "
         "validity check (validB) refuses it"),
        ("vote_ballot_short", "Q.vote_plurality",
         {"n": 3, "ballots": [[0, 1], [1, 2, 0]], "winners": [0, 1]},
         ["kernel", "recheck", "z3"], {"recheck": "every ballot ranks all n alternatives once", "z3": "REFUSED"},
         "a ballot of length 2 for three alternatives"),
        ("vote_alt_out_of_range", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": [[0, 1, 3], [0, 2, 1], [1, 2, 0]], "x": 0},
         ["schema", "recheck"], {"schema": "ballots[0] entry must be an integer in [0, 2]",
                                 "recheck": "ballot entries are alternatives in [0, n)"},
         "alternative 3 for n = 3: as a Fin 3 literal it would be read as 0, so the decoder must refuse it"),
        ("vote_count_negative", "Q.vote_condorcet_winner",
         {"n": 3, "ballots": BVC, "counts": [-1, 2], "x": 1},
         ["schema", "recheck"], {"schema": "counts[0] must be an integer in [0, 100]",
                                 "recheck": "counts are nonnegative integers"},
         "a count of -1: no Nat represents it"),
        ("vote_n_too_large", "Q.vote_condorcet_winner",
         {"n": 7, "ballots": [list(range(7))], "x": 0},
         ["schema", "recheck"], {"schema": "n must be an integer in [1, 6]", "recheck": "n is an integer in [1, 6]"},
         "seven alternatives: above the limit of six (7! = 5040 ballots for the exhaustive claim)"),
        ("vote_defeater_key_repeated", "Q.vote_no_condorcet",
         {"n": 3, "ballots": PARADOX, "defeaters": [[0, 2], [0, 0], [1, 0]]},
         ["schema", "recheck"], {"schema": "defeaters: an alternative has two entries",
                                 "recheck": "defeater entries are distinct alternatives"},
         "A listed twice (and C not at all); lookup reads the first entry, so the second would be silently "
         "shadowed: the decoder refuses the repeat itself"),
        ("vote_plurality_one_of_tie", "Q.vote_plurality",
         {"n": 3, "ballots": TIE, "winners": [0]},
         ["kernel", "recheck", "z3"], {"recheck": "the claimed winners equal the exact plurality winner set",
                                       "z3": "REFUTED"},
         "A and C tie at one first place each; the set {A} is off by one"),
        ("vote_copeland_all", "Q.vote_copeland",
         {"n": 3, "ballots": COPE_TIE, "winners": [0, 1, 2]},
         ["kernel", "recheck", "z3"], {"recheck": "the claimed winners equal the exact copeland winner set",
                                       "z3": "REFUTED"},
         "C (Copeland score -2) added to the winner set {A, B}"),
        ("vote_borda_condorcet_claimed", "Q.vote_borda",
         {"n": 3, "ballots": BVC, "counts": BVC_COUNTS, "winners": [0], "scores": [6, 7, 2]},
         ["kernel", "recheck", "z3"], {"recheck": "the claimed winners equal the exact borda winner set",
                                       "z3": "REFUTED"},
         "the Condorcet winner A claimed as Borda winner (B has 7 points, A 6)"),
        ("vote_borda_scores_wrong", "Q.vote_borda",
         {"n": 3, "ballots": BVC, "counts": BVC_COUNTS, "winners": [1], "scores": [7, 6, 2]},
         ["kernel", "recheck"], {"recheck": "the scores field equals the recomputed Borda scores"},
         "the winner set is right, the convenience scores field swaps A and B: witness-only, Z3 never reads it"),
        ("vote_misreport_no_change", "Q.vote_manipulable",
         {**BURY_D, "voter": 0, "misreport": [2, 0, 1]},
         ["kernel", "recheck"], {"recheck": "the misreport gains"},
         "C > A > B still elects B; the claim (voter 0 can gain) is true, the witness is not"),
        ("vote_misreport_other_voter", "Q.vote_manipulable",
         {**BURY_D, "voter": 1, "misreport": [0, 2, 1]},
         ["kernel", "recheck", "z3"], {"recheck": "the voter gains by some misreport", "z3": "REFUTED"},
         "the burying misreport claimed for voter 1, whose favourite B already wins: the claim is false"),
        ("vote_misreport_not_ranking", "Q.vote_manipulable",
         {**BURY_D, "voter": 0, "misreport": [0, 0, 1]},
         ["kernel", "recheck"], {"recheck": "the misreport is a ranking of all n alternatives"},
         "a misreport with A twice; the claim is true, the witness is not a ballot"),
        ("vote_tiebreak_not_ranking", "Q.vote_manipulable",
         {**BURY_D, "tiebreak": [0, 0, 1], "voter": 0, "misreport": [0, 2, 1]},
         ["kernel", "recheck", "z3"], {"recheck": "the tie-break order is a ranking of all n alternatives",
                                       "z3": "REFUSED"},
         "tie-break order A, A, B: not a ranking, so the rule is not resolute as stated"),
        ("vote_voter_out_of_range", "Q.vote_manipulable",
         {**BURY_D, "voter": 3, "misreport": [0, 2, 1]},
         ["kernel", "recheck", "z3"], {"recheck": "the voter is an index of the profile", "z3": "REFUTED"},
         "voter 3 of a three-voter profile: the claim requires the voter to exist"),
        ("vote_not_manipulable_false", "Q.vote_not_manipulable",
         {**BURY_D, "voter": 0},
         ["kernel", "recheck", "z3"], {"recheck": "no misreport gains", "z3": "REFUTED"},
         "voter 0 of borda_manipulation claimed not manipulable; burying B gains"),
        ("vote_dictator_key_missing", "Q.vote_not_manipulable",
         {**BURY_D, "rule": "dictator", "voter": 0},
         ["schema", "recheck"], {"schema": "the key dictator must be present exactly when rule is dictator",
                                 "recheck": "a dictator index is given exactly for the dictator rule"},
         "rule dictator without the dictator's index"),
        ("vote_no_voters", "Q.vote_no_condorcet",
         {"n": 3, "ballots": PARADOX, "counts": [0, 0, 0], "defeaters": PARADOX_D},
         ["schema", "recheck"], {"schema": "counts expand to 0 voters; at least 1 is needed",
                                 "recheck": "the profile has at least one voter"},
         "every ballot counted 0 times: all margins are 0, so the kernel alone would accept the claim about an "
         "election in which nobody voted"),
        ("vote_dictator_not_a_voter", "Q.vote_not_manipulable",
         {**BURY_D, "rule": "dictator", "dictator": 3, "voter": 0},
         ["schema", "recheck"], {"schema": "dictator must be an integer in [0, 2]",
                                 "recheck": "the dictator is an index of the profile"},
         "dictator 3 of a three-voter profile: every score is 0 and the tie-break order alone decides, so the "
         "kernel alone would accept the claim about a rule with no dictator"),
    ]


def fault_files() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    idx = ("# Planted faults for the collective-decision certificates (python/gen_voting_corpus.py writes this\n"
           "# file). refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that\n"
           "# layer's message (schema: the SchemaError text, also refused by the Rust arm; recheck: a FAIL line of\n"
           "# python/check_voting.py; z3: REFUTED or REFUSED from tools/independent/z3_certs.py; the kernel\n"
           "# verdict is REJECT). tools/voting_faults.py runs every layer.\n")
    for fid, spec_id, data, layers, reasons, why in faults():
        cert = schema.make(spec_id, "Q", dict(data))
        out.append((FAULTS / f"{fid}.json", json.dumps(cert, indent=1, ensure_ascii=False) + "\n"))
        idx += f"\n[[fault]]\nid = {toml_str(fid)}\nfile = {toml_str(fid + '.json')}\nspec_id = {toml_str(spec_id)}\n"
        idx += "refused_by = [" + ", ".join(toml_str(x) for x in layers) + "]\n"
        idx += "".join(f"reason_{k} = {toml_str(r)}\n" for k, r in sorted(reasons.items()))
        idx += f"why = {toml_str(why)}\n"
    out.append((FAULTS / "faults.toml", idx))
    return out


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files: list[tuple[Path, str]] = []
    for name, spec_id, args, meta in FIXTURES:
        js, tm = render(name, spec_id, args, meta)
        files += [(OUT / f"{name}.json", js), (OUT / f"{name}.meta.toml", tm)]
    files += fault_files()
    bad = 0
    for path, text in files:
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"STALE {path.name}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(FIXTURES)} fixtures and {len(files) - 2 * len(FIXTURES) - 1} faults "
          f"{'checked' if check else 'written'} in {OUT} and {FAULTS}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
