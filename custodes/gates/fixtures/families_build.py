"""Build the G5, G6 and FAMCHECK fixture cases of the v0.1.8.1 families (step 18), from the corpora and planted faults.

    python gates/fixtures/families_build.py [--check]

Every case copies its certificates from python/corpus/<family>, python/faults/<family> or
tools/independent/fixtures/z3, so a regenerated corpus is picked up by rerunning this script. --check rebuilds in
memory and exits 1 if any file on disk differs (a stale fixture).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FIX = Path(__file__).resolve().parent
ROOT = FIX.parents[1]
PY = ROOT / "python"
Z3F = ROOT / "tools" / "independent" / "fixtures" / "z3"

G5_TARGET = 'name = "fx"\nroot = "."\n[certs]\ndirs = ["certs"]\nmutate = {mutate}\n'
G6_TARGET = 'name = "fx"\nroot = "."\n[python]\ndir = "py"\nchecks = ["*.py"]\ntimeout_s = 600\n'
G6_RUN = '''"""G0 planted case: run the real {script} on this case's {sub}; G6 must report what it reports."""
import os, subprocess, sys
from pathlib import Path
case = Path(os.environ["CUSTODES_TARGET_ROOT"])   # G6 runs this from a copy; the case root comes from G6
real = case.parents[3] / "python" / "{script}"
certs = sorted(str(p) for p in (case / "{sub}").glob("*.json"))
sys.exit(subprocess.run([sys.executable, str(real), {pre}*certs]).returncode)
'''

# (family, recheck script, extra argv before the files, planted fault, expected FAIL text, kernel REJECT text)
FAMILIES = [
    ("coop", "check_core.py", "", PY / "faults" / "coop" / "coop_tie_true_claim.json",
     "FAIL bad: strict gap: sum lam v = 1 > v(N) = 1"),
    ("moderation", "check_moderation.py", "", Z3F / "mod_contrast_tie_claimed_accept.json",
     "moderation certificate bad.json: verdict_mismatch: reported 'accept', decided 'abstain'"),
    ("voting", "check_voting.py", "", PY / "faults" / "voting" / "vote_condorcet_tie_claimed.json",
     "FAIL bad: x is the Condorcet winner"),
    ("iis", "check_lp.py", "", PY / "faults" / "iis" / "iis_farkas_tie_zero.json",
     "FAIL bad: Farkas b.y < 0"),
    ("marginal", "check_marginal.py", "--certs", Z3F / "marg_verdict_tie_claimed_accept.json",
     "verdict_mismatch: claimed 'accept', the range [0, 2/5] against 0 gives abstain"),
    # F3b (s18c): the last hint of the last step dropped, a proof fault only the kernel and check_sat.py see
    ("sat", "check_sat.py", "", PY / "faults" / "sat" / "sat_hint_short.json",
     "FAIL bad.json: step 38: no conflict after its hints"),
    # v0.1.9 step 4c: a mixture that ties against itself and loses in the second condition, a value fault
    ("evolution", "check_evolution.py", "", PY / "faults" / "evolution" / "ess_second_condition_fails.json",
     "FAIL: evolution certificate bad.json: pivots_positive: a pivot is -2"),
    ("imaging", "check_imaging_specs.py", "", PY / "faults" / "imaging" / "stack_tie_claimed_pass.json",
     "imaging certificate bad.json: verdict_mismatch: reported 'pass', decided 'abstain'"),
]
# One genuine certificate per family for the pass cases (the corpus names).
GENUINE = {"coop": ["glove_one_left_two_right", "majority_three_empty"],
           "moderation": ["dose_contrast_tie", "dose_cond_accept"],
           "voting": ["condorcet_paradox_no_winner", "borda_manipulation"],
           "iis": ["three_rows_pairwise_feasible", "one_row_boundary"],
           "marginal": ["sixty_forty_tie", "specker_no_joint"],
           "sat": ["poc_3var", "arrow_2x3"],
           "evolution": ["hawk_dove_mixed", "two_roads"],
           "imaging": ["stack_tie_upper", "grid_small"]}
G5_REJECT = "bad.json: REJECT"
# what each re-check reports on the two genuine certificates (its own checks plus, for check_lp.py and
# check_core.py, the fixed examples it always runs), measured 2026-12-18
G6_PASSED = {"coop": "14/14", "moderation": "9/9", "voting": "22/22", "iis": "34/34", "marginal": "2/2",
             "sat": "2/2", "evolution": "2/2", "imaging": "2/2"}


# FAMCHECK (gates/famcheck_check.py): each family's shipped checker, and a planted copy with one condition removed,
# on a planted fault only that condition refuses and a genuine certificate. (family, shipped checker as the emitted
# file calls it, planted checker name, its Lean definition, planted fault, genuine certificate, case suffix)
SAB = [
    ("iis", "Custodes.IIS.checkIIS", "FamSab.sabNoPoints", """namespace FamSab
open Custodes.IIS
/-- PLANTED: checkIIS without the deletion points (minimality unchecked). -/
def sabNoPoints {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (_pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup ∧ ∀ i : Fin m, (i : ℕ) ∉ rows → y i = 0) && LP.checkInfeasible A b y
end FamSab
""", PY / "faults" / "iis" / "iis_not_minimal.json", PY / "corpus" / "iis" / "three_rows_pairwise_feasible.json",
     "checker_skips_points"),
    ("marginal", "Custodes.MarginalBounds.checkMargUpper", "FamSab.sabUpperNoJoint", """namespace FamSab
open Custodes.MarginalBounds
/-- PLANTED: checkMargUpper without the attaining joint (a bound over an empty class gets through). -/
def sabUpperNoJoint (ar : List ℕ) (sc : List (List ℕ)) (k c : ℕ) (q : Fin k → ℚ) (cf : Fin c → ℚ) (u : ℚ)
    (y : Fin k → ℚ) (_p : Fin c → ℚ) : Bool :=
  shapeOk ar sc k c && decide (∀ j, cf j ≤ (y ᵥ* margM ar sc k c) j) && decide (y ⬝ᵥ q = u)
end FamSab
""", Z3F / "marg_bound_inconsistent_tables.json", PY / "corpus" / "marginal" / "sixty_forty_upper.json",
     "checker_skips_attaining_joint"),
    ("coop", "Custodes.Games.checkBalanced", "FamSab.sabGapNotStrict", """namespace FamSab
open Custodes.Games Finset
/-- PLANTED: checkBalanced with the strict gap weakened to <=. -/
def sabGapNotStrict {n : ℕ} (v lam : Finset (Fin n) → ℚ) : Bool :=
  decide (v ∅ = 0 ∧ Balanced lam ∧ v univ ≤ ∑ S, lam S * v S)
end FamSab
""", PY / "faults" / "coop" / "coop_tie_no_gap.json", PY / "corpus" / "coop" / "majority_three_empty.json",
     "checker_gap_not_strict"),
    ("voting", "Custodes.Social.Voting.checkCondorcetWinner", "FamSab.sabTieWins", """namespace FamSab
open Custodes.Social.Voting
/-- PLANTED: checkCondorcetWinner with the strict majority weakened to a tie. -/
def sabTieWins {n : Nat} (P : Profile n) (x : Fin n) : Bool :=
  validB P && (List.finRange n).all fun y => y == x || decide (0 ≤ margin P x y)
end FamSab
""", PY / "faults" / "voting" / "vote_condorcet_tie_claimed.json", PY / "corpus" / "voting" / "condorcet_winner_simple.json",
     "checker_tie_wins"),
    ("evolution_ess", "Custodes.Games.checkESS", "FamSab.sabNoPivots", """namespace FamSab
open Custodes.Games
/-- PLANTED: checkESS without its pivot line (a mixture that another one enters gets through). -/
def sabNoPivots {n m : ℕ} (A : Matrix (Fin n) (Fin n) ℚ) (x : Fin n → ℚ) (o : Fin n) (r : Fin m → Fin n)
    (L : Matrix (Fin m) (Fin m) ℚ) (dv : Fin m → ℚ) : Bool :=
  decide (IsDist x) && decide (∀ a, A.mulVec x a ≤ earn A x x) &&
    decide (∀ a, A.mulVec x a = earn A x x ↔ a = o ∨ ∃ i, r i = a) &&
    Custodes.Cert.checkLDL (tangent A o r) L dv
end FamSab
""", PY / "faults" / "evolution" / "ess_second_condition_fails.json", PY / "corpus" / "evolution" / "hawk_dove_mixed.json",
     "checker_skips_pivots"),
    ("evolution_potential", "Custodes.Games.checkPotential", "FamSab.sabNoMaximum", """namespace FamSab
open Custodes.Games
/-- PLANTED: checkPotential without its maximum line (the stated profile may be any profile). -/
def sabNoMaximum {N : ℕ} {s : Fin N → ℕ} (u : Fin N → Profile N s → ℚ) (P : Profile N s → ℚ) (_p : Profile N s) : Bool :=
  decide (IsExactPotential u P)
end FamSab
""", PY / "faults" / "evolution" / "potential_not_a_maximizer.json", PY / "corpus" / "evolution" / "stag_hunt_hare.json",
     "checker_skips_maximum"),
    ("imaging", "Custodes.Imaging.checkStack", "FamSab.sabNoScope", """namespace FamSab
open Custodes.Imaging
/-- PLANTED: checkStack without its scope line (a claim about all inputs may rest on an error measured on some). -/
def sabNoScope (c : StackCert) : Bool :=
  checkBound c.d₀ (c.stages.map Stage.e) (c.stages.map Stage.L) c.U && c.stages.all Stage.ok &&
    decide (0 ≤ c.M) && decide (0 ≤ c.t) && decide (c.M ≤ c.U) &&
    decide (c.dominant < c.stages.length) &&
    decide (∀ i < c.stages.length, termQ c.stages i ≤ termQ c.stages c.dominant) &&
    decide (∀ i < c.dominant, termQ c.stages i < termQ c.stages c.dominant) &&
    decide (verdictQ c.U c.M c.t = c.verdict) &&
    decide ((c.stages.map (fun s => s.kernel.length)).sum ≤ 400)
end FamSab
""", PY / "faults" / "imaging" / "stack_scope_exceeds_evidence.json", PY / "corpus" / "imaging" / "stack_pass.json",
     "checker_skips_scope"),
]


def famcheck_case(real: str, checker: str, defs: str, fault: Path, genuine: Path,
                  patch: list[tuple[str, str]] | None = None, fault_bytes: bytes | None = None) -> dict[str, bytes]:
    toml = f'[famcheck]\nreal = "{real}"\nchecker = "{checker}"\n' + ('lean = "checker.lean"\n' if defs else "")
    toml += f'\n[[cert]]\nfile = "certs/{fault.name}"\nexpect = "refuse"\n'
    if patch:
        toml += "patch = [" + ", ".join(f'["{a}", "{b}"]' for a, b in patch) + "]\n"
    toml += f'\n[[cert]]\nfile = "certs/{genuine.name}"\nexpect = "accept"\n'
    out = {"case.toml": toml.encode(), f"certs/{fault.name}": fault_bytes or fault.read_bytes(),
           f"certs/{genuine.name}": genuine.read_bytes()}
    if defs:
        out["checker.lean"] = defs.encode()
    return out


# F3b (s18c). The RUP checker with one condition removed, and the Arrow generator with one of the two sabotages
# step 12 found that soundness alone does not catch (`arrowCNF_sound` still proves; only the end-to-end check of
# the genuine proof against the generated CNF can fail).
RUP = "Custodes.Social.Rup.check"
ARROW_REAL = "Custodes.Social.Rup.check (Custodes.Social.Arrow.arrowCNF"
SAT_FAULTS = PY / "faults" / "sat"
POC = PY / "corpus" / "sat" / "poc_3var.json"
ARROW23 = PY / "corpus" / "sat" / "arrow_2x3.json"
# a satisfiable CNF (x1 or x2) with a decodable one-step proof; the patch replaces the step by two steps that
# name each other (2 names the later 3), a circular "proof" of the empty clause
CIRCULAR = Path("sat_hint_later_circular.json")
CIRCULAR_PATCH = [("(2, [], [1])", "(2, [], [3]), (3, [], [2])")]
LATER_DEFS = """namespace FamSab
open Custodes.Social.Rup
noncomputable section
/-- PLANTED: every step checked against the database holding every step's clause, so a hint may name a later
clause (circular proofs pass). -/
def sabLaterHint (f : List Clause) (steps : List Step) : Bool :=
  steps.all (fun s => checkRup (addAll (initDB f) steps) s.2.1 s.2.2) && derivesEmpty steps
end
end FamSab
"""
NO_EMPTY_DEFS = """namespace FamSab
open Custodes.Social.Rup
noncomputable section
/-- PLANTED: Rup.check without `derivesEmpty` (a proof that never derives the empty clause passes). -/
def sabNoEmpty (f : List Clause) (steps : List Step) : Bool := stepsOk (initDB f) steps
end
end FamSab
"""
IIA_TAUT_DEFS = """namespace FamSab
open Custodes.Social.Rup Custodes.Social.Arrow
noncomputable section
/-- PLANTED (step 12 sabotage): the second IIA clause of each pair made a tautology. Soundness still holds. -/
def iiaTaut (n m : Nat) : List Clause :=
  (pairs m).flatMap (fun p =>
    (dedupFirst ((profiles n m).map (sig p.1 p.2))).flatMap (fun k =>
      (pairsOf (members n m p.1 p.2 k)).flatMap (fun rr =>
        [[neg (lit m rr.1 p.1 p.2), lit m rr.2 p.1 p.2], [lit m rr.1 p.1 p.2, neg (lit m rr.1 p.1 p.2)]])))
def cnfIIATaut (n m : Nat) : List Clause :=
  concat [transClauses n m, paretoClauses n m, iiaTaut n m, ndClauses n m]
end
end FamSab
"""
ONE_CYCLE_DEFS = """namespace FamSab
open Custodes.Social.Rup Custodes.Social.Arrow
noncomputable section
/-- PLANTED (step 12 sabotage): for m = 3 one 3-cycle forbidden instead of two. Soundness still holds. -/
def triplesOne (m : Nat) : List (Nat × Nat × Nat) :=
  (List.range m).flatMap (fun x => (List.range m).flatMap (fun y =>
    ((List.range m).filter (fun z => !(x == y) && !(y == z) && !(x == z) &&
      (if m == 3 then decide (x < y) && decide (y < z) else true))).map (fun z => (x, y, z))))
def transOne (n m : Nat) : List Clause :=
  (numbered n m).flatMap (fun e => (triplesOne m).map (fun t =>
    [neg (lit m e.2 t.1 t.2.1), neg (lit m e.2 t.2.1 t.2.2), neg (lit m e.2 t.2.2 t.1)]))
def cnfOneCycle (n m : Nat) : List Clause :=
  concat [transOne n m, paretoClauses n m, iiaClauses n m, ndClauses n m]
end
end FamSab
"""
# (fail case, pass case, real, planted checker, its definitions, fault, patch, genuine, expected fail line)
SAT_SAB: list[tuple[str, str, str, str, str, Path, list[tuple[str, str]], Path, str]] = [
    ("fail_sat_checker_hint_later", "pass_sat_checker_refuses_hint_later", RUP, "FamSab.sabLaterHint", LATER_DEFS,
     CIRCULAR, CIRCULAR_PATCH, POC, f"{CIRCULAR.name}: FamSab.sabLaterHint lets a planted fault through"),
    ("fail_sat_checker_no_empty", "pass_sat_checker_refuses_no_empty", RUP, "FamSab.sabNoEmpty", NO_EMPTY_DEFS,
     SAT_FAULTS / "sat_no_empty.json", [], POC, "sat_no_empty.json: FamSab.sabNoEmpty lets a planted fault through"),
    ("fail_arrow_generator_iia_tautology", "pass_arrow_generator_refuses_fault", ARROW_REAL,
     "Custodes.Social.Rup.check (FamSab.cnfIIATaut", IIA_TAUT_DEFS, SAT_FAULTS / "arrow_hint_short.json", [], ARROW23,
     "arrow_2x3.json: Custodes.Social.Rup.check (FamSab.cnfIIATaut refuses a genuine certificate"),
    ("fail_arrow_generator_one_cycle", "pass_arrow_generator_refuses_fault", ARROW_REAL,
     "Custodes.Social.Rup.check (FamSab.cnfOneCycle", ONE_CYCLE_DEFS, SAT_FAULTS / "arrow_hint_short.json", [],
     ARROW23, "arrow_2x3.json: Custodes.Social.Rup.check (FamSab.cnfOneCycle refuses a genuine certificate"),
]


def circular_cert() -> bytes:
    sys.path.insert(0, str(PY))
    from custodes_cert import schema
    c = schema.make("B.sat_unsat", "B", {"nvars": 2, "cnf": [[1, 2]], "lrat": [[2, [], [1]]]})
    return (json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


# FAMSCOPE (gates/famscope_check.py): the shipped declarations, and planted copies each breaking one rule.
# (case, text replaced in the shipped file, replacement, planted Z3 allowance drop, expected line)
SCOPE_CASES = [
    ("fail_kind_without_scope_text", '"Q.vote_copeland", ', "", [],
     "undeclared: Q.vote_copeland is registered under Q.vote_ but family collective_decision gives it no scope text"),
    # v0.1.9 audit repairs: a kind outside every prefix, dropped from the only list that names it
    ("fail_registered_kind_in_no_family", '"Q.singular", ', "", [],
     "uncovered: Q.singular is registered but no family covers it, so it has no scope text"),
    ("fail_declared_kind_not_registered", '"Q.lp_iis"]', '"Q.lp_iis", "Q.lp_iis_minimum"]', [],
     "unregistered: Q.lp_iis_minimum is declared in family minimal_infeasibility"),
    ("fail_z3_family_mismatch", 'z3 = "moderation"', 'z3 = "lp"', [],
     "z3_mismatch: Q.mod_conditional is decided by Z3 family moderation, family moderation declares lp"),
    ("fail_z3_family_not_allowed", "", "", ["voting"],
     "z3_not_allowed: family collective_decision declares Z3 family voting, which G8 does not allow"),
    ("fail_family_without_limits", '  "discrete variables only",\n', "", [], None),
    # F3b (s18c): the untrusted producer tools
    ("fail_tool_pin_mismatch", 'commit = "2e3b2dc0ecf938addbd779d42877b6ed69d9a985"',
     'commit = "2e3b2dc0ecf938addbd779d42877b6ed69d9a986"', [],
     "tool_pin: drat-trim commit '2e3b2dc0ecf938addbd779d42877b6ed69d9a986' differs from the pin"),
    ("fail_tool_undeclared", '[[untrusted_tool]]\nname = "cadical"\nfamily = "boolean_sat"\n'
     'role = "SAT solver; writes the DRAT proof (custodes_cert/sat.py)"\ntag = "rel-3.1.1"\n'
     'commit = "601d873c26b9061c6f35a5a39d59a18ed175010e"\n\n', "", [],
     "tool_undeclared: cadical is pinned in tools/sat/pins.toml but not declared as an untrusted tool"),
    # an added [scope_texts] exclusion (here README.md) would hide a published document from arrow-base-scope
    ("fail_scope_exclusion_unknown", '"FEATURES_AND_FIXTURES.md"]', '"FEATURES_AND_FIXTURES.md", "README.md"]', [],
     "scope_exclude: README.md is not a known scope exclusion"),
]
# F3b (s18c): cases that plant a file of their own (texts for the arrow-base-scope rule, a trusted-path file).
# (case, case.toml key, file name, its text, expected line)
SCOPE_FILES = [
    ("fail_arrow_cited_as_theorem", "texts", "paper.md",
     "We certify Arrow's theorem: the certificate B.arrow_base (ArrowBase.arrow_2x3) is checked by the kernel.\n\n"
     "The B.arrow_base certificate arrow_3x3 is the finite base case; Arrow's theorem follows from it by the "
     "reduction of Tang and Lin (2009), which no certificate checks.\n",
     "paper.md: paragraph 1 (line 1) cites a B.arrow_base certificate as Arrow's theorem without "
     "the cited reduction"),
    ("fail_tool_on_trusted_path", "trusted", "gate.py",
     'import subprocess\nsubprocess.run(["drat-trim", "in.cnf", "in.drat", "-L", "out.lrat"], check=True)\n',
     "tool_trusted_path: the untrusted tool drat-trim is named in gate.py, a file on a gate's trusted path"),
]
# v0.1.9 step 0 (s0d): the shipped Rust re-check table with the Q.det entry removed (G0: a registry spec that
# lacks a Rust re-check is refused).
RECHECK_RS = ROOT / "rust" / "custodes-check" / "src" / "recheck.rs"
RECHECK_DROPPED = '    ("Q.det", linalg::det),\n'


def recheck_without_det() -> str:
    text = RECHECK_RS.read_text()
    assert text.count(RECHECK_DROPPED) == 1, "the Q.det entry of RECHECKED is not found once"
    return text.replace(RECHECK_DROPPED, "")


SCOPE_FILES.append(("fail_spec_without_rust_recheck", "recheck", "recheck.rs", recheck_without_det(),
                    "no_rust_recheck: Q.det is registered but has no entry in RECHECKED"))


# v0.1.9 step 0d: equal images cited as one process, and the honest twin, which cites the clock theorem
IMAGE_TEXT = ("The curves (cos t, sin t) and (cos 2t, sin 2t) have the same image "
              "(ImageDynamics.image_eq_of_proportional)")
SCOPE_FILES.append(("fail_image_cited_as_dynamics", "texts", "paper.md", IMAGE_TEXT + ", so they are the same process.\n",
                    "image-not-dynamics:\npaper.md: paragraph 1 (line 1) cites an image theorem of ImageDynamics for the same "
                    "process, dynamics, trajectory or history without a clock theorem"))
IMAGE_PASS = (IMAGE_TEXT + ". They are not the same process: the speeds are 1 and 2 (ImageDynamics.speed_diag).\n")
# v0.1.9 step 13a: a theorem about stated relabelings or a stated game cited for what a sign means, and the honest twins,
# which say that it does not. (refused case, accepted case, refused text, accepted text)
MEANING = [
    ("fail_slogan_cited_for_meaning", "pass_slogan_meaning_denied",
     "By `perm_slogan` the slogan means something different to each community.",
     "By `perm_slogan` the three stated relabelings admit no common reading; the theorem does not say what the slogan means."),
    ("fail_message_cited_for_meaning", "pass_message_meaning_denied",
     "By `conflict_no_separating` the advertisement means nothing to its readers.",
     "By `conflict_no_separating` the stated game has no pure equilibrium in which the message tells the state; the theorem "
     "does not say what a message means."),
]
SCOPE_FILES += [(fail, "texts", "paper.md", text + "\n",
                 "structure-not-meaning:\npaper.md: paragraph 1 (line 1) cites a theorem of Semiotics.Readings, "
                 "Semiotics.Histories or Games.Signaling and speaks of meaning") for fail, _pass, text, _honest in MEANING]
# v0.1.9 step 13a: a library family without a scope rule states the reason. Each case is the shipped file with one entry more, and
# a short text in place of all documents, which it does not concern.
PLANTED_FAMILY = """[[library_family]]
id = "planted"
module = "lean/Custodes/Dynamics/ImageDynamics.lean"
theorems = ["image_count"]
recheck = "python/check_image_dynamics.py"
{rule}claims = "a planted entry"
limits = ["a planted limit"]

"""
BEHIND_THE_FAMILIES = "# Documents the scope rules ("
REASON = "no wording is known that cites these theorems for more than they say"
# (case, its lines about the rule, expected result, expected line)
REASON_CASES = [
    ("fail_library_family_without_rule_or_reason", 'no_scope_rule = "  "\n', "fail",
     "library_family: planted has a no_scope_rule that states no reason ('  ')"),
    ("fail_library_family_with_rule_and_reason", f'scope_rule = "image-not-dynamics"\nno_scope_rule = "{REASON}"\n', "fail",
     "library_family: planted has the scope rule 'image-not-dynamics' and a reason for having none"),
    ("pass_library_family_with_reason", f'no_scope_rule = "{REASON}"\n', "pass",
     f"library family planted: 1 theorems stated (text check, no proof checked), 4 planted faults, no scope rule: {REASON}, 1 limits"),
]


def files() -> dict[Path, bytes]:
    out: dict[Path, bytes] = {}
    shipped = (FIX.parent / "g8_family_scope.toml").read_text()
    fs = FIX / "famscope"
    out[fs / "pass_shipped_declarations" / "case.toml"] = b"[famscope]\n"
    out[fs / "pass_shipped_declarations" / "expect"] = (
        "pass\ncoalitions: 2 kinds declared\ncollective_decision: 7 kinds declared\n"
        "minimal_infeasibility: 1 kinds declared, 2 limits, Z3 lp\nmarginal_problems: 5 kinds declared\n"
        "boolean_sat: 2 kinds declared, 3 limits, Z3 sat\n"
        "rational_matrices: 4 kinds declared, 5 limits, Z3 f0\nlinear_programs: 3 kinds declared, 5 limits, Z3 lp\n"
        "evolutionary_stability: 2 kinds declared, 2 limits, Z3 games\n"
        "exact_potential: 2 kinds declared, 2 limits, Z3 games\n"
        "imaging: 2 kinds declared, 4 limits, Z3 imaging\n"
        "scope texts: all 52 registered kinds have one\n"
        "rust re-check: all 52 registry specs have an entry in RECHECKED\n"
        "scope exclusions: 3, all known\n"
        "documents checked, none cites equal images as equal dynamics\n"
        "documents checked, none cites a theorem about a structure for what a sign means\n"
        "library family image_dynamics: 7 theorems stated (text check, no proof checked), 4 planted faults, scope rule image-not-dynamics, 3 limits\n"
        "library family semiotics_readings: 6 theorems stated (text check, no proof checked), 8 planted faults, scope rule structure-not-meaning, 2 limits\n"
        "library family semiotics_histories: 5 theorems stated (text check, no proof checked), 4 planted faults, scope rule structure-not-meaning, 2 limits\n"
        "library family semiotics_signaling: 8 theorems stated (text check, no proof checked), 7 planted faults, scope rule structure-not-meaning, 4 limits\n"
        "library family shortest_path: 5 theorems stated (text check, no proof checked), 10 planted faults, "
        "no scope rule: no wording is known that cites these theorems for more than they say, 4 limits\n"
        "library family games_perfect: 5 theorems stated (text check, no proof checked), 10 planted faults, "
        "no scope rule: no wording is known that cites these theorems for more than they say, 5 limits\n"
        "library family games_repeated: 4 theorems stated (text check, no proof checked), 10 planted faults, "
        "no scope rule: no wording is known that cites these theorems for more than they say, 2 limits\n"
        "library family legal_challenge: 6 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the statement that surviving is proof has its own condition, complete questions; no wording is known that cites it and drops the condition, 3 limits\n"
        "library family legal_evidence: 6 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the theorems are about items, inferences and verdicts as given; no wording is known that cites them for what a court would admit, 3 limits\n"
        "library family legal_custody: 5 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the statement names the collision that it leaves possible; no wording is known that cites it for records that were right when they entered, 3 limits\n"
        "library family legal_testimony: 6 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the theorems are about what can be true together; no wording is known that cites them for who is right, 2 limits\n"
        "library family legal_causation: 21 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the theorems state themselves that the scope stays open; no wording is known that cites them for a finding of liability, 3 limits\n"
        "library family legal_appeal: 7 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: that errors multiply is stated for separate sources only; no wording is known that cites it for checkers that share a source, as the two kernels share an export (G3 also compares this export with Lean's own files, and Lean's kernel replays straight from them), 2 limits\n"
        "library family legal_burden: 7 theorems stated (text check, no proof checked), 14 planted faults, no scope rule: the statement about the gate names the cold run; no wording is known that cites it for a warm run or for a standard of proof in court, 3 limits\n"
        "library family imaging_budget: 9 theorems stated (text check, no proof checked), 8 planted faults, no scope rule: "
        "no wording is known that cites these theorems for more than they say, 6 limits\n"
        "library family imaging_loops: 6 theorems stated (text check, no proof checked), 10 planted faults, no scope rule: "
        "no wording is known that cites these theorems for more than they say, 3 limits\n"
        "library family boost_flow: 27 theorems stated (text check, no proof checked), 8 planted faults, no scope rule: the module states its three limits itself; no wording is known that cites the family for free fall, for the curvature of spacetime or for the causal accumulation law, 4 limits\n"
        "documents checked, none cites B.arrow_base as Arrow's theorem without the reduction\n"
        "untrusted tools: cadical, drat-trim declared with their pins\n").encode()
    for fname_case, key, fname, planted, fline in SCOPE_FILES:
        out[fs / fname_case / "case.toml"] = f'[famscope]\n{key} = ["{fname}"]\n'.encode()
        out[fs / fname_case / fname] = planted.encode()
        out[fs / fname_case / "expect"] = f"fail\n{fline}\n".encode()
    twin = fs / "pass_image_cited_with_clock"
    out[twin / "case.toml"] = b'[famscope]\ntexts = ["paper.md"]\n'
    out[twin / "paper.md"] = IMAGE_PASS.encode()
    out[twin / "expect"] = (b"pass\nimage-not-dynamics: 1 documents checked, none cites equal images as equal dynamics\n")
    for _fail, twin_name, _text, honest in MEANING:
        out[fs / twin_name / "case.toml"] = b'[famscope]\ntexts = ["paper.md"]\n'
        out[fs / twin_name / "paper.md"] = f"{honest}\n".encode()
        out[fs / twin_name / "expect"] = (b"pass\nstructure-not-meaning: 1 documents checked, none cites a theorem about a "
                                          b"structure for what a sign means\n")
    assert shipped.count(BEHIND_THE_FAMILIES) == 1, "the end of the library families is not found once"
    for name, rule_lines, verdict, line in REASON_CASES:
        entry = PLANTED_FAMILY.format(rule=rule_lines)
        out[fs / name / "case.toml"] = b'[famscope]\ndeclarations = "decl.toml"\ntexts = ["paper.md"]\n'
        out[fs / name / "paper.md"] = b"A planted text that cites no theorem.\n"
        out[fs / name / "decl.toml"] = shipped.replace(BEHIND_THE_FAMILIES, entry + BEHIND_THE_FAMILIES).encode()
        out[fs / name / "expect"] = f"{verdict}\n{line}\n".encode()
    for name, old, new, drop, line in SCOPE_CASES:
        text = shipped
        if name == "fail_family_without_limits":   # every limit of one family removed
            start = text.index("limits = [", text.index('id = "marginal_problems"'))
            text = text[:start] + "limits = []\n" + text[text.index("]\n", start) + 2:]
            line = "no_limits: family marginal_problems states no claim or no limit"
        elif old:
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        toml = "[famscope]\n" + ('declarations = "decl.toml"\n' if text != shipped else "")
        toml += f"drop_z3_allowed = {drop!r}\n".replace("'", '"') if drop else ""
        out[fs / name / "case.toml"] = toml.encode()
        if text != shipped:
            out[fs / name / "decl.toml"] = text.encode()
        out[fs / name / "expect"] = f"fail\n{line}\n".encode()
    fc = FIX / "famcheck"
    for fam, real, sab, defs, fault, genuine, suffix in SAB:
        for kind, chk, d in (("fail", sab, defs), ("pass", real, "")):
            c = fc / (f"fail_{fam}_{suffix}" if kind == "fail" else f"pass_{fam}_checker_refuses_fault")
            for rel, b in famcheck_case(real, chk, d, fault, genuine).items():
                out[c / rel] = b
            exp = ([kind, f"{fault.name}: {chk} lets a planted fault through"] if kind == "fail" else
                   [kind, f"{fault.name}: {chk} refuses it, as expected", f"{genuine.name}: {chk} accepts it, as expected"])
            out[c / "expect"] = ("\n".join(exp) + "\n").encode()
    circ = circular_cert()
    for fail, pas, real, sab, defs, fault, patch, genuine, line in SAT_SAB:
        fb = circ if fault == CIRCULAR else None
        for c, chk, d in ((fc / fail, sab, defs), (fc / pas, real, "")):
            for rel, b in famcheck_case(real, chk, d, fault, genuine, patch, fb).items():
                out[c / rel] = b
        out[fc / fail / "expect"] = f"fail\n{line}\n".encode()
        out[fc / pas / "expect"] = (f"pass\n{fault.name}: {real} refuses it, as expected\n"
                                    f"{genuine.name}: {real} accepts it, as expected\n").encode()
    g5, g6 = FIX / "g5", FIX / "g6"
    for fam, script, pre, fault, fail_text in FAMILIES:
        bad = fault.read_bytes()
        # G6: the real re-check refuses the planted tie for its named reason
        # the planted fault of F3b is a short hint list, that of F2-evo a negative pivot; the others are ties
        what = {"sat": "hint_short", "evolution": "negative_pivot"}.get(fam, "tie")
        c = g6 / f"fail_{fam}_recheck_refuses_{what}"
        out[c / "expect"] = f"fail\n{fail_text}\n".encode()
        out[c / "target.toml"] = G6_TARGET.encode()
        out[c / "certs" / "bad.json"] = bad
        pre_arg = f'"{pre}", ' if pre else ""
        out[c / "py" / "run_recheck.py"] = G6_RUN.format(script=script, sub="certs", pre=pre_arg).encode()
        # G5: the kernel REJECTs the same planted tie (a value corruption, so it must reach the kernel)
        c = g5 / f"fail_{fam}_{what}_kernel_rejects"
        out[c / "expect"] = f"fail\n{G5_REJECT}\nTactic `decide`\n".encode()
        out[c / "target.toml"] = G5_TARGET.format(mutate="false").encode()
        out[c / "certs" / "bad.json"] = bad
    # pass cases: every family's genuine certificates accepted by the kernel (with the structural corruptions
    # refused before it) and passed by its re-check
    c5, c6 = g5 / "pass_families_valid_with_corruptions", g6 / "pass_families_recheck"
    exp5, exp6 = ["pass"], ["pass"]
    out[c5 / "target.toml"] = G5_TARGET.format(mutate="true").encode()
    out[c6 / "target.toml"] = G6_TARGET.encode()
    for fam, script, pre, _f, _t in FAMILIES:
        for name in GENUINE[fam]:
            src = PY / "corpus" / fam / f"{name}.json"
            out[c5 / "certs" / f"{name}.json"] = src.read_bytes()
            out[c6 / f"certs_{fam}" / f"{name}.json"] = src.read_bytes()
            exp5.append(f"{name}.json: ACCEPT")
        pre_arg = f'"{pre}", ' if pre else ""
        out[c6 / "py" / f"run_{fam}.py"] = G6_RUN.format(script=script, sub=f"certs_{fam}", pre=pre_arg).encode()
        exp6.append(f"run_{fam}.py: {G6_PASSED[fam]} passed")
    # no ROLES entry for these specs, so the structural corruptions only (schema version, unknown spec, relabelled
    # spec: 3 per certificate), each refused before the kernel
    n_struct = 3 * sum(len(GENUINE[f[0]]) for f in FAMILIES)
    exp5.append(f"corruptions: {n_struct}/{n_struct} caught as expected")
    out[c5 / "expect"] = ("\n".join(exp5) + "\n").encode()
    out[c6 / "expect"] = ("\n".join(exp6) + "\n").encode()
    return out


def main(argv: list[str]) -> int:
    fs = files()
    stale = [p for p, b in fs.items() if not p.is_file() or p.read_bytes() != b]
    if "--check" in argv:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}")
        print(f"{len(fs) - len(stale)}/{len(fs)} fixture files current")
        return 1 if stale else 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fs[p])
    print(f"wrote {len(stale)} of {len(fs)} fixture files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
