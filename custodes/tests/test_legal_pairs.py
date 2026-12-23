"""Seven legal ideas and their counterparts (v0.1.9 step LG): the independent re-check python/check_legal_pairs.py with its
planted false claims, and the statements of lean/Custodes/Legal/*.lean. The fast tests read the seven modules only as text. The
lean_kernel tests at the end compile them, read the axioms of every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by
path. Each pin file has one part for each module, under a line with its name. A change of a statement or a definition changes
both files in the same commit. If only the hash in the last line of a part of the text pin differs, a proof changed: read the
diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "python" / "check_legal_pairs.py"
LEGAL = ROOT / "lean" / "Custodes" / "Legal"
MODULES = ["Challenge", "Evidence", "Custody", "Testimony", "Causation", "Appeal", "Burden"]
SPACE = "Custodes.Legal"
PINS = Path(__file__).resolve().parent / "fixtures" / "legal_pairs"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_legal_pairs_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_legal_pairs")
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout == f"PASS={84 + 14} FAIL=0\n", r.stdout + r.stderr      # true claims, planted ones


REASONS = {
    "no_question_is_needed": "question_needed", "long_sample_as_proof": "sample_misses",
    "taint_despite_a_source": "independent_source",
    "last_value_as_the_records": "collision_among_the_hashed",
    "three_agree_in_pairs": "whole_does_not_agree", "conflict_as_an_accusation": "no_one_singled_out",
    "two_fires_but_for": "harm_without_it_too", "risks_as_scope": "scope_left_open", "risks_as_cause": "cause_left_open",
    "second_look_for_free": "true_claim_refused", "errors_multiply": "shared_reason",
    "burden_without_a_world": "contradictory_evidence", "one_side_at_any_standard": "standard_below_one_half",
    "reused_as_pass": "reused_leaves_it_open"}


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    assert {p[0]: p[2] for p in CHK.PLANTED} == REASONS and len(CHK.PLANTED) == len(REASONS)
    for name, _how, want, claim in CHK.PLANTED:
        why = CHK.recheck(claim)
        assert why is not None and why.startswith(want + ":"), (name, why)
    assert str(CHK.recheck(("no_such_statement", ()))).startswith("unknown_claim:")


def test_every_statement_of_the_script_is_claimed_or_planted() -> None:
    claimed, planted = {c[0] for c in CHK.CLAIMS}, {p[3][0] for p in CHK.PLANTED}
    assert claimed | planted == set(CHK.STATEMENTS) and not claimed & planted
    assert len(set(CHK.CLAIMS)) == len(CHK.CLAIMS) == 84


def test_a_comparison_sees_both_directions_and_both_answers() -> None:
    assert CHK.same("s", [(True, True, 0), (False, False, 1)]) is None
    assert CHK.same("s", [(True, False, 0)]) == "s: the sides are True and False for 0"
    assert CHK.same("s", [(False, True, 0)]) == "s: the sides are False and True for 0"
    for one in (True, False):
        assert str(CHK.same("s", [(one, one, 0)])).startswith("one_sided:")
    assert CHK.follows("f", [(True, True, 0), (False, False, 1)]) is None and CHK.follows("f", [(True, False, 0)]) == "f: 0"
    for nothing in ([], [(False, True, 0)]):
        assert str(CHK.follows("f", nothing)).startswith("premise_never_holds:")


def test_worked_cases() -> None:
    assert CHK.misses(0b0111, 4, 3) == 27                                          # three of four questions passed, three drawn
    assert CHK.shown(CHK.WITH_TIP, 1 << CHK.TIP) == 0b1110 and CHK.shown(CHK.SEARCH_ONLY, 1 << CHK.TIP) == 1 << CHK.TIP
    assert not CHK.derived(((0b10, 0), (0b01, 1)), 0, 0)                           # two items that only follow from each other
    everyone_but_one = (0b110, 0b101, 0b011)                                       # each witness says: the world is not mine
    assert CHK.conflicts(everyone_but_one, 0b111, 3) == [0b111]
    assert len(CHK.harms(3, True)) == 20 and all(CHK.monotone(h, 3) for h in CHK.harms(3, True))   # 20 monotone of the 256
    assert sum(CHK.monotone(h, 3) for h in CHK.harms(3, False)) == 20
    assert CHK.minimal(CHK.TWO_FIRES, CHK.BOTH) == [0b01, 0b10]
    assert CHK.risks(10)[3, 1] == {2, 3} and CHK.ends(3, 1, 10) == (CHK.Fraction(2, 3), 1)         # risks 0.3 and 0.1
    assert CHK.gate_is_burden() is None and CHK.LEAVES["WAIVED"] == CHK.LEAVES[None] == (0, 1)


def test_a_collision_needs_two_different_inputs() -> None:
    """With one record and a hash that counts 0, 1, 0, a log compared with itself shows a collision only once it is long
    enough to hash two different pairs to one value."""
    for alike, collision, to_start, (h, d, log, _) in CHK.chained(3, 1, 3):
        if h == (1, 2, 2) and d == 0 and alike:
            assert collision == (len(log) == 3) and not to_start, log


# (label, old, new, what the output then says)
SCRIPT_SABOTAGE = [
    ("one question survived is enough", "    return all(table[c] >> q & 1 for q in members(asked))",
     "    return any(table[c] >> q & 1 for q in members(asked))", "survives_sound_iff"),
    ("one false claim caught is enough", "    return all(any(not table[c] >> q & 1", "    return any(any(not table[c] >> q & 1", "survives_sound_iff"),
    ("samples of one question", "for s in product(range(questions), repeat=n))", "for s in product(range(questions), repeat=min(n, 1)))",
     "sample_card"),
    ("verdict compared on equal records only", "if agree_on(r, s, admissible))", "if r == s)", "respects_iff"),
    ("one step of inference", "        if more == items:\n            return items\n", "        return more\n", "not_shown_iff"),
    ("every item that is shown is fruit", " and not shown(rules, items & ~(1 << t)) >> e & 1", "", "search_and_tip"),
    ("the way to the start value forgotten", "to_start = any(h[v * records + r] == d for v, r in pairs + others)", "to_start = False", "same_head"),
    ("the first pair only", "        pairs.append((start, r))\n", "        pairs = pairs or [(start, r)]\n", "chain_append"),
    ("true in every world", "    return any(all(t[i] >> w & 1 for i in members(group)) for w in range(worlds))",
     "    return all(all(t[i] >> w & 1 for i in members(group)) for w in range(worlds))", "smaller_groups_not_enough"),
    ("a conflict that is not smallest", " and all(consistent(t, m & ~(1 << i), worlds) for i in members(m))]", "]", "nobody_singled_out"),
    ("acts that protect", "for g in fewer if within(f, g)]", "for g in fewer]", "harm_iff_branch"),
    ("but-for without the harm", "done >> i & 1 and harm >> done & 1 and not harm", "done >> i & 1 and not harm", "but_for_is_ness"),
    ("a sufficient set that is not smallest", "if harm >> m & 1 and not any(harm >> (m & ~(1 << i)) & 1 for i in members(m))]",
     "if harm >> m & 1]", "ness_iff"),
    ("nobody harmed only without the conduct", "(always + only_with, always + only_without)", "(always + only_with, always)", "necessity_iff"),
    ("the whole harm in the scope", "    return sum(v[r] for r in members(scope))", "    return sum(v)", "scope_eq_iff"),
    ("scope not asked", "but_for(h, done, i) and bool(s >> i & 1)) for h, s in models)", "but_for(h, done, i)) for h, s in models)",
     "is settled as a legal cause"),
    ("one checker is enough", "    return all(row >> c & 1 for row in table)", "    return any(row >> c & 1 for row in table)", "wrongly_upheld_iff"),
    ("errors do not multiply", "== weight(w, e) * weight(u, f), (w, e, u, f))", "== min(weight(w, e), weight(u, f)), (w, e, u, f))", "separate_sources"),
    ("no world has to be left open", "    return len(left) > 0 and all(", "    return all(", "not_both"),
    ("the standard itself is enough", "all(x > t for x in open_)", "all(x >= t for x in open_)", "both_at_iff"),
    ("reused as pass", "\"REUSED\": (0, 1)}", "\"REUSED\": (1,)}", "gate_is_burden"),
    ("one direction compared", "        if left != right:\n", "        if right and not left:\n",
     "planted reused_as_pass/warm_run_called_a_burden_of_proof: expected reused_leaves_it_open, got None"),
    ("conclusions not looked at", "        if premise and not conclusion:\n", "        if False:\n",
     "planted no_question_is_needed/complete_set_called_complete_without_any_one_question: expected question_needed, got None"),
    ("one answer taken for a comparison", "    return None if len(seen) == 2 else f\"one_sided", "    return None if len(seen) == 3 else f\"one_sided",
     "one_sided"),
    ("no claim decided", "    return STATEMENTS[name](*sizes)\n", "    return None\n",
     "planted two_fires_but_for/each_of_two_fires_called_a_but_for_cause: expected harm_without_it_too, got None"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = sbt.outside("check_legal_pairs")
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = subprocess.run([sys.executable, str(sab)], capture_output=True, text=True, timeout=300)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 1 and seen in r.stdout, (label, r.stdout[-1500:], r.stderr[-500:])


# ------------------------------------------------------------------------------------------- the statements are pinned

def text_of(module: str) -> str:
    return (LEGAL / f"{module}.lean").read_bytes().decode("utf-8")


def swapped(module: str, *pairs: tuple[str, str]) -> str:
    """The text of the module with each first part, which stands in it once, replaced by the second."""
    src = text_of(module)
    for old, new in pairs:
        assert src.count(old) == 1, (module, old)
        src = src.replace(old, new)
    return src


def parts(path: Path) -> dict[str, list[str]]:
    """The lines of a pin file for each module."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.fullmatch(r"== (\w+)", line):
            assert m[1] not in out, line
            out[m[1]] = []
        else:
            out[list(out)[-1]].append(line)
    return out


def source_lines(source: str) -> list[str]:
    return [*PIN.source_statements(source), PIN.code_line(source)]


def test_the_folder_and_both_pins_have_the_seven_modules() -> None:
    assert sorted(p.name for p in LEGAL.iterdir()) == sorted(f"{m}.lean" for m in MODULES)
    assert list(parts(SOURCE_PIN)) == list(parts(ELABORATED_PIN)) == MODULES


@pytest.mark.parametrize("module", MODULES)
def test_every_statement_in_the_text_is_the_pinned_one(module: str) -> None:
    now, pin = source_lines(text_of(module)), parts(SOURCE_PIN)[module]
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def names(lines: list[str]) -> list[str]:
    """What the text of a module declares, by the lines of its pin."""
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def|inductive) ([\w.]+)", x))]


# what Lean makes itself for the one inductive type and for the one recursive definition
MADE = {
    "Evidence": {f"Shown.{x}" for x in ("item", "step", "rec", "recOn", "casesOn", "brecOn", "below", "below.item", "below.step", "below.rec",
                                        "below.casesOn")},
    "Custody": {"inputs.eq_def"}}


@pytest.mark.parametrize("module", MODULES)
def test_the_two_pins_name_the_same_declarations(module: str) -> None:
    text = names(parts(SOURCE_PIN)[module])
    lines = [x.replace(f"{SPACE}.{module}.", "", 1).split()[:2] for x in parts(ELABORATED_PIN)[module]]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert lean == {*text, *MADE.get(module, set())} and len(text) == len(set(text))
    assert lean <= {name for kind, name in lines if kind == "explicit"}
    assert not [x for x in lines if x[0] == "axiom"]


@pytest.mark.parametrize("module", MODULES)
def test_the_imports_are_narrow(module: str) -> None:
    """Importing all of Mathlib is not accepted; only the module about the gate reads one of Custodiet's own."""
    imports = [x.removeprefix("import ") for x in parts(SOURCE_PIN)[module] if x.startswith("import ")]
    own = ["Custodes.Policy.Gate"] if module == "Burden" else []
    assert [x for x in imports if not x.startswith("Mathlib.")] == own and len(imports) > len(own)
    assert not {"Mathlib", "Mathlib.Tactic"} & set(imports)


@pytest.mark.parametrize("module", MODULES)
def test_every_module_says_where_the_comparison_ends(module: str) -> None:
    head = " ".join(text_of(module).split("-/")[0].split())
    for part in ("The legal idea.", "The counterpart.", "In Custodiet.", "Where the comparison ends.",
                 "states a counterpart, not the law, and gives no legal advice."):
        assert head.count(part) == 1, part


# (module, label, old, new, the declaration whose pin must differ)
WEAKENED = [
    ("Challenge", "one direction only", "(∀ c, Survives pass S c → c ∈ τ) ↔ Complete pass S τ :=",
     "Complete pass S τ → (∀ c, Survives pass S c → c ∈ τ) :=", "survives_sound_iff"),
    ("Challenge", "definition: one question is enough", "Prop := ∀ q ∈ S, pass c q\n", "Prop := ∃ q ∈ S, pass c q\n", "Survives"),
    ("Challenge", "definition: some false claim", "Prop := ∀ c ∉ τ, ∃ q ∈ S", "Prop := ∃ c ∉ τ, ∃ q ∈ S", "Complete"),
    ("Challenge", "a weaker bound", "≤ (1 - δ) ^ n * Fintype.card (Fin n → Q) :=", "≤ (1 - δ) ^ 0 * Fintype.card (Fin n → Q) :=", "sample_bound"),
    ("Challenge", "short samples only", "(h : pass c q) (n : ℕ) :", "(h : pass c q) (n : ℕ) (_ : n ≤ 5) :", "sample_never_proof"),
    ("Evidence", "the verdict of one record", "→ v r = v r'\n", "→ v r = v r\n", "Respects"),
    ("Evidence", "closed or not", "A ⊆ S ∧ Closed R S ∧ e ∉ S :=", "A ⊆ S ∧ e ∉ S :=", "not_shown_iff"),
    ("Evidence", "fruit without a derivation", "Prop := Shown R A e ∧ ¬Shown R (A \\ {t}) e", "Prop := ¬Shown R (A \\ {t}) e", "Fruit"),
    ("Evidence", "one premise is enough", "(∀ p ∈ ps, Shown R A p) → Shown R A e", "(∃ p ∈ ps, Shown R A p) → Shown R A e", "Shown"),
    ("Evidence", "the second story left out", "{0, 1} 0 3 ∧\n      ¬Fruit", "{0, 1} 0 3 ∨\n      ¬Fruit", "search_and_tip"),
    ("Custody", "a collision of a pair with itself", "p ≠ q ∧ H p.1 p.2 = H q.1 q.2", "H p.1 p.2 = H q.1 q.2", "same_head"),
    ("Custody", "a collision anywhere", "(∃ p ∈ inputs H d l, ∃ q ∈ inputs H d l', p ≠ q", "(∃ p, ∃ q, p ≠ q", "same_head"),
    ("Custody", "some loss, not the first", "∃ i < n, (∀ j ≤ i, P j) ∧ ¬P (i + 1)", "∃ i < n, P i ∧ ¬P (i + 1)", "first_loss"),
    ("Custody", "the start not hashed", "  | d, r :: l => (d, r) :: inputs (H d r) l", "  | d, _ :: l => inputs d l", "inputs"),
    ("Testimony", "a conflict that is not smallest", "¬Consistent T M ∧ ∀ i ∈ M, Consistent T (M.erase i)", "¬Consistent T M ∧ ∀ i ∈ M, i ∈ M", "Conflict"),
    ("Testimony", "one witness set aside", "∃ i ∈ M, i ∈ D :=", "∃ i ∈ M, i ∈ M :=", "repair_iff"),
    ("Testimony", "the others left out", "∃ w, w ∉ T i ∧ ∀ j ∈ M, j ≠ i → w ∈ T j :=", "∃ w, w ∉ T i :=", "nobody_singled_out"),
    ("Testimony", "few witnesses only", "theorem smaller_groups_not_enough (n : ℕ) :", "theorem smaller_groups_not_enough (n : ℕ) (_ : n ≤ 3) :",
     "smaller_groups_not_enough"),
    ("Causation", "but-for without the harm", "Prop := i ∈ A ∧ harm A ∧ ¬harm (A.erase i)", "Prop := i ∈ A ∧ ¬harm (A.erase i)", "ButFor"),
    ("Causation", "both tests taken for one", "↔ ∃! M, MinSuff harm A M :=", "↔ ∃ M, MinSuff harm A M :=", "tests_agree_iff"),
    ("Causation", "one fire", "(∀ i, ¬ButFor (fun", "(∃ i, ¬ButFor (fun", "two_fires"),
    ("Causation", "the upper end forgotten", "≤ c ∧ c ≤ min 1 ((1 - p₀) / p₁) := by", "≤ c ∧ c ≤ 1 := by", "necessity_iff"),
    ("Causation", "a law without the second risk", " ∧ ∑ b, j true b = p₁ ∧ ∑ a, j a true = p₀", " ∧ ∑ b, j true b = p₁", "IsCoupling"),
    ("Causation", "scope of the trial", "↔ 0 ≤ s ∧ s ≤ min p₁ (1 - p₀) := by", "→ 0 ≤ s := by", "scope_trial"),
    ("Causation", "scope not asked", "Prop := ButFor harm A i ∧ i ∈ scope", "Prop := ButFor harm A i", "LegalCause"),
    ("Causation", "one of the two questions", "∃ (harm : Finset Bool → Prop) (scope : Set Bool), true ∈ scope ∧ ¬LegalCause harm univ scope true :=",
     "∃ (harm : Finset Bool → Prop) (scope : Set Bool), ¬LegalCause harm univ scope true :=", "two_questions"),
    ("Appeal", "one checker upholds", "Prop := ∀ k, acc k c", "Prop := ∃ k, acc k c", "Upheld"),
    ("Appeal", "a bound for a product", "(∑ x, if e x then w x else 0) * ∑ y,", "(∑ x, if e x then w x else 0) + ∑ y,", "separate_sources"),
    ("Appeal", "one direction only", ": first c ∧ second c ↔ first c :=", ": first c ∧ second c → first c :=", "deference"),
    ("Burden", "no world left open", "Prop := ev.Nonempty ∧ ev ⊆ claim", "Prop := ev ⊆ claim", "Met"),
    ("Burden", "the standard itself is enough", "∀ x ∈ P, t < x\n", "∀ x ∈ P, t ≤ x\n", "MetAt"),
    ("Burden", "another mode of the gate", ": isOk .cold o = true ↔", ": isOk .warm o = true ↔", "gate_is_burden"),
    ("Burden", "skipped as shown", "  | some .pass => {true}\n", "  | some .pass => {true}\n  | some .skip => {true}\n", "leaves"),
    ("Burden", "a lower standard", "↔ t < 1 / 2 := by", "→ t < 1 := by", "both_at_iff"),
]


@pytest.mark.parametrize("module,label,old,new,name", WEAKENED, ids=[f"{w[0]}: {w[1]}" for w in WEAKENED])
def test_a_changed_statement_is_seen_in_the_text(module: str, label: str, old: str, new: str, name: str) -> None:
    now = source_lines(swapped(module, (old, new)))
    gone = [x for x in parts(SOURCE_PIN)[module][:-1] if x not in now]
    assert len(gone) == 1 and names(gone) == [name], (label, gone)


@pytest.mark.parametrize("module", MODULES)
def test_an_added_command_or_an_open_proof_is_seen_in_the_text(module: str) -> None:
    end, pin = f"\nend {SPACE}.{module}\n", parts(SOURCE_PIN)[module]
    for extra in ("axiom more : False", "theorem more : True := trivial", "attribute [simp] more"):
        assert extra.split(" :=")[0] in source_lines(swapped(module, (end, f"\n{extra}\n{end}")))
    start = text_of(module).rindex(":= ", 0, text_of(module).index(end))
    now = source_lines(f"{text_of(module)[:start]}:= sorry\n{end}")
    assert now != pin and now[-1] != pin[-1]


# ------------------------------------------------------------------------------------------- the modules compile

# the equations of what Lean makes for an inductive type cannot be asked for; the condition is that of Lean itself
OF_A_DEFINITION = "if c matches .defnInfo _ && !n.isInternalDetail"
REALIZED = " && (← getEnv).areRealizationsEnabledForConst n"


def print_statements() -> str:
    """The reader of declarations of tests/test_image_dynamics.py, with that condition also where it does not have it yet."""
    text = str(PIN.PRINT_STATEMENTS)
    assert text.count(OF_A_DEFINITION) == 1
    return text if REALIZED in text else text.replace(OF_A_DEFINITION, OF_A_DEFINITION + REALIZED)


def read_by_lean(module: str, source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used, those of its imports are) and returns Lean's exit
    code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    space = f"{SPACE}.{module}"
    stated = re.findall(r"^(?:theorem|lemma) ([\w.]+)", source, re.M)
    copy = tmp_path / f"{module}Copy.lean"
    copy.write_text(source + "".join(f"\n#print axioms {space}.{n}" for n in stated) + print_statements(), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(rf"'{re.escape(space)}\.([\w.]+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(rf"'{re.escape(space)}\.([\w.]+)' does not depend on any axioms", out)}
    assert set(found) == set(stated) and len(stated) == len(set(stated)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_the_lean_module_compiles_with_standard_axioms_only(module: str, tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(module, text_of(module), tmp_path)
    assert rc == 0 and ": warning" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = parts(ELABORATED_PIN)[module]
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The proof that a sufficient set contains a smallest one replaced by `sorry`: Lean only warns and exits 0, so the axioms of
    everything that rests on it must tell."""
    src = text_of("Causation")
    head = "∃ M ⊆ T, MinSuff harm A M := by\n"
    start = src.index(head) + len(head)
    assert src.count(head) == 1
    rc, axioms, _, out = read_by_lean("Causation", src[:start] + "  sorry" + src[src.index("\n\n", start):], tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {
        "exists_minSuff", "harm_iff_branch", "butFor_iff", "ness_iff", "exists_ness", "tests_agree_iff"}, out


# one statement of each module weakened with its proof repaired, so that Lean accepts the module with the standard axioms
ACCEPTED = {
    "Challenge": ("complete_without_iff", [("τ ↔ ¬∃ c ∉ τ, ∀ q ∈ S, q ≠ q₀ → pass c q := by", "τ → ¬∃ c ∉ τ, ∀ q ∈ S, q ≠ q₀ → pass c q := Iff.mp <| by")]),
    "Evidence": ("respects_iff_update", [("    Respects A v ↔ ∀ e ∉ A, ∀ (r : E → X) (x : X), v (Function.update r e x) = v r := by",
                                          "    Respects A v → ∀ e ∉ A, ∀ (r : E → X) (x : X), v (Function.update r e x) = v r := Iff.mp <| by")]),
    "Custody": ("first_bad_link", [("∃ i < n, (∀ j ≤ i, vals j = head H (vals 0) ((List.range j).map recs)) ∧ vals (i + 1) ≠ H (vals i) (recs i) := by",
                                    "∃ i < n, vals (i + 1) ≠ H (vals i) (recs i) := by"),
                                   ("  refine ⟨i, hi, hj, fun he => hb ?_⟩", "  refine ⟨i, hi, fun he => hb ?_⟩")]),
    "Testimony": ("repair_iff", [("Consistent T (S \\ D) ↔ ∀ M ⊆ S, Conflict T M → ∃ i ∈ M, i ∈ D := by",
                                  "Consistent T (S \\ D) → ∀ M ⊆ S, Conflict T M → ∃ i ∈ M, i ∈ D := Iff.mp <| by")]),
    "Causation": ("tests_agree_iff", [("(∀ i, ButFor harm A i ↔ Ness harm A i) ↔ ∃! M, MinSuff harm A M := by",
                                       "(∀ i, ButFor harm A i ↔ Ness harm A i) → ∃! M, MinSuff harm A M := Iff.mp <| by")]),
    "Appeal": ("deference", [(": first c ∧ second c ↔ first c :=\n  ⟨And.left, fun f => ⟨f, h c f⟩⟩", ": first c ∧ second c → first c :=\n  let _ := h; And.left")]),
    "Burden": ("gate_is_burden", [(": isOk .cold o = true ↔ Met (leaves o) {true} := by", ": isOk .cold o = true → Met (leaves o) {true} := Iff.mp <| by")]),
}


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_a_weakened_statement_that_lean_accepts_is_caught(module: str, tmp_path: Path) -> None:
    """Only the pins tell."""
    name, pairs = ACCEPTED[module]
    src = swapped(module, *pairs)
    rc, axioms, stated, out = read_by_lean(module, src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    gone = [x.split(" : ")[0] for x in parts(ELABORATED_PIN)[module] if x not in stated]
    assert gone == [f"{kind} {SPACE}.{module}.{name}" for kind in ("theorem", "explicit")], out
    assert names([x for x in parts(SOURCE_PIN)[module][:-1] if x not in source_lines(src)]) == [name]
