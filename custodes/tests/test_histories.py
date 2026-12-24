"""Two histories (v0.1.9 step 2): the sidecars python/corpus/histories with their generator, the independent re-check
python/check_histories.py with its planted false entries, and the statements of lean/Custodes/Semiotics/Histories.lean. The fast
tests read the module only as text. The lean_kernel tests at the end compile it, read the axioms of every theorem and compare
every declaration with the pinned one.

The helpers are those of tests/test_readings.py, and the readers of both pins those of tests/test_image_dynamics.py; both are
loaded from there by path. How to read a failing pin is said in test_readings.py."""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT, GENERATOR = ROOT / "python" / "check_histories.py", ROOT / "python" / "gen_histories.py"
CORPUS = ROOT / "python" / "corpus" / "histories"
LEAN = ROOT / "lean" / "Custodes" / "Semiotics" / "Histories.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "histories"
SOURCE_PIN, ELABORATED_PIN = PINS / "source_statements.txt", PINS / "elaborated_statements.txt"
NAMESPACE = "Custodes.Semiotics.Histories"


def helpers() -> ModuleType:
    """tests/test_readings.py under another name; its tests are not collected here."""
    name = "readings_tests_for_histories"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name("test_readings.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = helpers()
PIN = R.PIN
setattr(PIN, "LEAN", LEAN)      # `lean_text` and `swapped` of this copy read the module of this step
CHK, GEN = R.load(SCRIPT, "check_histories_under_test"), R.load(GENERATOR, "gen_histories_under_test")
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib
ENTRIES: dict[str, dict[str, Any]] = CHK.corpus()


# ------------------------------------------------------------------------------------------- the entries

# Written by hand from the work order of the step: values on 01, 13, 02, 23, the witness beside the three paths, verdict.
PATHS = {"first": [0, 1, 3], "second": [0, 2, 3], "loop": [0, 1, 3, 2, 0]}
STATED: dict[str, tuple[list[str], dict[str, object], str]] = {
    "histories_agree": (["sr0", "sr1", "r2", "r2"],
                        {"first_product": "r1", "second_product": "r1", "loop_product": "1", "alike": [0, 1, 2],
                         "relabeling": ["1", "sr0", "r1", "r2"]}, "carried_alike"),
    "same_steps_other_order": (["sr0", "sr1", "sr1", "sr0"],
                               {"first_product": "r1", "second_product": "r2", "loop_product": "r2", "alike": [],
                                "global_readings": []}, "not_carried_alike"),
    "histories_one_reading": (["sr0", "r1", "1", "1"],
                              {"first_product": "sr1", "second_product": "1", "loop_product": "sr1", "alike": [2],
                               "global_readings": [[2, 1, 2, 2]]}, "one_carried_alike"),
}
STEM = {verdict: name for name, (_, _, verdict) in STATED.items()}
ORDER = ("the relabeling of the edge (i, j) carries what stands at j into the terms of i; a product along a path is taken from left "
         "to right and carries what stands at the end of the path back to its start")
# If only this differs, a sentence of a sidecar changed: read the diff of the sidecars before the new hash is written here.
SIDECARS = "921c9739cd931466ff852d5f955b205797e52df671d1fe6bb0e3a11af0763d9a"


def test_the_corpus_holds_the_stated_entries_and_nothing_else() -> None:
    assert {p.name for p in CORPUS.iterdir()} == {f"{name}.meta.toml" for name in STATED}
    for name, (values, witness, verdict) in STATED.items():
        side = ENTRIES[name]
        assert set(side) == R.KEYS | {"edges"} and side["edges"] == [[0, 1], [1, 3], [0, 2], [2, 3]], name
        assert (side["values"], side["witness"], side["expected_verdict"]) == (values, {**PATHS, **witness}, verdict), name
        assert (side["kind"], side["decl"], side["order"]) == ("histories", f"{NAMESPACE}.{name}", ORDER), name
        assert (side["family"], side["module"], side["expected"]) == ("semiotics_histories", str(LEAN.relative_to(ROOT)), "ACCEPT")
        assert side["source"] == side["citation_status"] == "constructed" and f"\ntheorem {name} :" in PIN.lean_text(), name
        assert side["scope"].startswith(R.SCOPE) and len(side["scope"]) > len(R.SCOPE), name
    assert R.digest(CORPUS) == SIDECARS


STALE = [
    ("number", "histories_one_reading.meta.toml", 'loop_product = "sr1"', 'loop_product = "sr2"'),
    ("scope", "histories_agree.meta.toml", "Which history took place is not claimed", "The first history took place"),
    ("square", "Histories.lean", "⟨[(0, 1), (1, 3), (0, 2), (2, 3)], []⟩", "⟨[(0, 1), (1, 3), (0, 2)], []⟩"),
    ("histA", "Histories.lean", "def histA : List (Fin 4 × Bool) := [(1, true), (3, true)]", "def histA : List (Fin 4 × Bool) := [(3, true)]"),
    ("histB", "Histories.lean", "def histB : List (Fin 4 × Bool) := [(2, true), (3, true)]", "def histB : List (Fin 4 × Bool) := [(2, true)]"),
    ("the loop", "Histories.lean", "(3, true), (2, false), (0, false)] ∧", "(3, true), (2, false)] ∧"),
    ("agreeTbl", "Histories.lean", "((0, 2), r 2), ((2, 3), r 2)]", "((0, 2), r 2), ((2, 3), r 1)]"),
    ("orderTbl", "Histories.lean", "((0, 2), sr 1), ((2, 3), sr 0)]", "((0, 2), sr 0), ((2, 3), sr 1)]"),
    ("oneTbl", "Histories.lean", "((1, 3), r 1), ((0, 2), 1)", "((1, 3), r 2), ((0, 2), 1)"),
    ("a product", "Histories.lean", "hol (ofTable orderTbl) 0 histB = r 2 ∧", "hol (ofTable orderTbl) 0 histB = r 1 ∧"),
    ("a loop's product", "Histories.lean", "(histA ++ rev 0 histB) = sr 1 ∧", "(histA ++ rev 0 histB) = sr 2 ∧"),
    ("the one reading", "Histories.lean", "• x ↔ x = 2)", "• x ↔ x = 1)"),
    ("the global reading", "Histories.lean", "ρ = ![2, 1, 2, 2]", "ρ = ![2, 1, 2, 1]"),
    ("order of the steps", "Histories.lean", "histA = sr 0 * r 1 ∧", "histA = r 1 * sr 0 ∧"),
    ("common relabeling", "Histories.lean", "(h := ![1, sr 0, r 1, r 2])", "(h := ![1, sr 0, r 2, r 2])"),
]


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The generator reads a copy of the corpus and of the module."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    shutil.copy(LEAN, tmp_path / LEAN.name)
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")
    monkeypatch.setattr(GEN, "LEAN", tmp_path / LEAN.name)
    return tmp_path


def test_the_generator_finds_its_files_on_disk() -> None:
    r = R.run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"3 sidecars checked in {CORPUS}\n", r.stdout + r.stderr


@pytest.mark.parametrize("file,old,new", [s[1:] for s in STALE], ids=[s[0] for s in STALE])
def test_an_altered_number_is_stale(copied: Path, capsys: pytest.CaptureFixture[str], file: str, old: str, new: str) -> None:
    path = copied / file if file == LEAN.name else copied / "corpus" / file
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1 and GEN.main(["--check"]) == 0
    path.write_text(text.replace(old, new), encoding="utf-8")
    capsys.readouterr()
    assert GEN.main(["--check"]) == 1 and capsys.readouterr().out.startswith(f"STALE {file}\n3 sidecars checked")


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    # the folder, three entries, four facts about all squares, four false entries
    for _ in range(2):
        r = R.run(SCRIPT)
        assert r.returncode == 0 and r.stdout == f"PASS={1 + 3 + 4 + 4} FAIL=0\n", r.stdout + r.stderr


def test_every_planted_entry_is_refused_for_its_named_reason() -> None:
    assert {p[0]: p[2] for p in CHK.PLANTED} == {"other_order_as_the_same": "loop_mismatch", "steps_from_right_to_left": "loop_mismatch",
                                                 "one_reading_as_none": "count_mismatch", "path_as_a_loop": "not_a_loop"}
    for name, _how, want, (stem, changes) in CHK.PLANTED:
        assert str(CHK.recheck(CHK.altered(ENTRIES[stem], changes))).startswith(want + ":"), name


AGREE = ENTRIES["histories_agree"]["claim"]
FALSE = [
    ("product", "same_steps_other_order", {"witness": {"second_product": "r1"}}, "product_mismatch: the second_product is r2, not r1"),
    ("readings carried alike", "histories_one_reading", {"witness": {"alike": [1]}}, "count_mismatch: the readings carried alike are [2], not [1]"),
    ("verdict", "histories_agree", {"expected_verdict": "one_carried_alike"}, "count_mismatch"),
    ("loop the other way", "histories_agree", {"witness": {"loop": [0, 2, 3, 1, 0]}}, "not_a_loop"),
    ("other end", "histories_agree", {"witness": {"second": [0, 2]}}, "other_histories"),
    ("table without 23", "histories_agree", {"values": ["sr0", "sr1", "r2"]}, "edge_without_transition"),
    ("edges in another order", "histories_agree", {"edges": [[0, 1], [0, 2], [1, 3], [2, 3]]}, "edge_without_transition"),
    ("common relabeling", "histories_agree", {"witness": {"relabeling": ["1", "sr0", "r1", "r1"]}}, "relabeling_misses_edge"),
    ("three relabelings", "histories_agree", {"witness": {"relabeling": ["1", "sr0", "r1"]}}, "relabeling_misses_edge"),
    ("global reading", "histories_one_reading", {"witness": {"global_readings": [[2, 1, 2, 1]]}}, "reading_mismatch"),
    ("a global reading left out", "histories_agree", {"witness": {"global_readings": [[0, 0, 1, 2]]}}, "reading_mismatch"),
    ("other table, old relabeling", "histories_agree", {"values": ["sr0", "sr1", "r1", "1"]}, "relabeling_misses_edge"),
    ("other table, old claim", "histories_agree", {"values": ["sr0", "sr1", "r1", "1"], "witness": {"relabeling": ["1", "sr0", "r2", "r2"]}},
     "claim_mismatch"),
    ("claim about a product", "histories_agree", {"claim": AGREE.replace("r1 and r1,", "r1 and r2,")}, "claim_mismatch"),
    ("claim about the loop", "histories_agree", {"claim": AGREE.replace("0 is 1,", "0 is r1,")}, "claim_mismatch"),
    ("claim about the steps", "histories_agree", {"claim": AGREE.replace("(r2, r2)", "(r2, r1)")}, "claim_mismatch"),
    ("claim turned round", "histories_agree", {"claim": AGREE.replace("every reading", "no reading")}, "claim_mismatch"),
    ("no global reading", "histories_agree", {"claim": f"{AGREE}, and there is no global reading"}, "claim_mismatch"),
    ("theorem", "histories_agree", {"decl": f"{NAMESPACE}.histories_one_reading"}, "theorem_mismatch"),
    ("module", "histories_agree", {"module": "lean/Custodes/Semiotics/Readings.lean"}, "theorem_mismatch"),
    ("kind", "histories_agree", {"kind": "relabeling"}, "unknown_claim"),
    ("refusal expected", "histories_agree", {"expected": "REJECT"}, "unknown_claim"),
    ("unknown relabeling", "histories_agree", {"values": ["sr0", "sr1", "r2", "r5"]}, "malformed"),
    ("unknown witness", "histories_agree", {"witness": {"probability": 1}}, "malformed: the witness probability"),
]


@pytest.mark.parametrize("stem,changes,why", [f[1:] for f in FALSE], ids=[f[0] for f in FALSE])
def test_a_false_entry_is_refused(stem: str, changes: dict[str, object], why: str) -> None:
    assert str(CHK.recheck(CHK.altered(ENTRIES[stem], changes))).startswith(why)


@pytest.mark.parametrize("added", ["they carry no reading alike", "exactly one global reading exists", "a global reading exists", "the loop is 1",
                                   "the loop is not 1", "the products differ", "the sum is 0", "there is no common reading"])
def test_a_claim_with_one_more_sentence_is_refused(added: str) -> None:
    """Also a true sentence: it was not decided."""
    for name, side in ENTRIES.items():
        for claim in (f"{side['claim']}, and {added}", f"{added}, and {side['claim']}", side["claim"][:-1]):
            assert str(CHK.recheck({**side, "claim": claim})).startswith("claim_mismatch: decided is: " + side["claim"]), (name, claim)


def test_an_entry_has_exactly_the_keys_of_its_kind() -> None:
    for name, side in ENTRIES.items():
        for key in side:
            assert CHK.recheck({k: v for k, v in side.items() if k != key}) is not None, (name, key)
        for key in {"spec_id", "probability", "length", "edges"} - set(side):
            assert str(CHK.recheck({**side, key: 5})).startswith(f"malformed: the keys ['{key}']"), (name, key)


@pytest.mark.parametrize("key", sorted({*PATHS, "first_product", "second_product", "loop_product", "alike"}))
def test_an_entry_without_its_witness_is_refused(key: str) -> None:
    for side in ENTRIES.values():
        assert str(CHK.recheck({**side, "witness": {k: v for k, v in side["witness"].items() if k != key}})).startswith("malformed: KeyError")


def test_every_table_of_the_square_is_decided_as_the_group_says() -> None:
    """All 1296 tables with each of the three verdicts, against the rule for products in the group, which the script does not use."""
    words = {"carried_alike": "carry every reading alike", "not_carried_alike": "carry no reading alike",
             "one_carried_alike": "carry exactly one reading alike, the reading {}"}
    seen = dict.fromkeys(words, 0)
    for values in product(R.GROUP, repeat=4):
        a, b = R.times(*values[:2]), R.times(*values[2:])
        around = R.times(a, R.inverse(b))
        alike = [x for x in range(3) if R.acts(a, x) == R.acts(b, x)]
        true = {3: "carried_alike", 0: "not_carried_alike", 1: "one_carried_alike"}[len(alike)]
        seen[true] += 1
        for verdict, says in words.items():
            side = {**ENTRIES[STEM[verdict]], "values": list(values),
                    "witness": {**PATHS, "first_product": a, "second_product": b, "loop_product": around, "alike": alike},
                    "claim": f"the history 0, 1, 3 with the steps {R.bracket(values[:2])} and the history 0, 2, 3 with the steps "
                             f"{R.bracket(values[2:])} {says.format(*alike or [0])}: the products are {a} and {b}, the loop 0, 1, 3, 2, 0 is "
                             f"{around}"}
            why = CHK.recheck(side)
            assert (why is None) == (verdict == true) and (why is None or why.startswith("count_mismatch")), (values, verdict, why)
    assert seen == {"carried_alike": 216, "not_carried_alike": 432, "one_carried_alike": 648}


SCRIPT_SABOTAGE = [
    ("product right to left", "in reversed(list(zip(path, path[1:]))):\n", "in list(zip(path, path[1:])):\n", "FAIL same_steps_other_order: product_mismatch"),
    ("backward step not undone", "    return g[j, i].index(x)\n", "    return g[j, i][x]\n", "FAIL histories_agree: loop_mismatch"),
    ("one edge skipped", "for (i, j), f in g.items())]\n", "for (i, j), f in g.items() if j != 2)]\n", "FAIL histories_one_reading: reading_mismatch"),
    ("alike decided by the loop", "    alike = [x for x in range(3) if a[x] == b[x]]\n",
     "    alike = [x for x in range(3) if around == RELABELINGS[\"1\"]]\n", "FAIL histories_one_reading: count_mismatch"),
    ("any path for a loop", "    return path[0] == path[-1] and list(path) == [*first, *list(second)[-2::-1]]\n", "    return True\n",
     "FAIL planted path_as_a_loop/path_0_1_3_offered_as_a_loop: expected not_a_loop"),
    ("products not compared", "        if RELABELINGS[w[key]] != true:\n", "        if False:\n", "FAIL planted other_order_as_the_same/"),
    ("relabeling k + x", "tuple((k - x) % 3 for x", "tuple((k + x) % 3 for x", "FAIL histories_agree: "),
]


@pytest.mark.parametrize("old,new,seen", [s[1:] for s in SCRIPT_SABOTAGE], ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, old: str, new: str, seen: str) -> None:
    R.weakened(SCRIPT, tmp_path, old, new, seen)


# ------------------------------------------------------------------------------------------- the statements are pinned

def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert f"namespace {NAMESPACE}" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_the_two_pins_name_the_same_declarations() -> None:
    text = R.stated_names(PIN.pinned(SOURCE_PIN))
    lines = [x.replace(f"{NAMESPACE}.", "", 1).split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    assert len(text) == len(set(text)) == 21
    lean = {name for kind, name in lines if kind in ("theorem", "def")}
    assert lean == {*text, "rev.eq_def"} <= {name for kind, name in lines if kind == "explicit"}      # Lean makes the equation of `rev`
    assert {kind for kind, _ in lines} <= {"theorem", "def", "part", "explicit", "equation"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declaration whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts the
# module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("no empty history", "hol_loop", [("theorem hol_loop (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool)) (h : endpt a p = endpt a q) :",
                                       "theorem hol_loop (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool)) (h : endpt a p = endpt a q) (_hq : q ≠ []) :")]),
    ("one direction", "agree_iff_loop_one", [("hol g a p = hol g a q ↔ hol g a (p ++ rev a q) = 1", "hol g a p = hol g a q → hol g a (p ++ rev a q) = 1"),
                                             ("rw [hol_loop _ _ _ _ h, mul_inv_eq_one]", "rw [hol_append, h, hol_rev, mul_inv_eq_one]; exact id")]),
    ("one direction", "alike_iff", [("• x = hol g a q • x ↔ hol", "• x = hol g a q • x → hol"),
                                    ("rw [hol_loop _ _ _ _ h, mul_smul, inv_smul_smul]", "rw [hol_append, h, hol_rev, mul_smul, inv_smul_smul]; exact id")]),
    ("off the edges", "histories_form_a_loop", [("    onEdges square 0 (histA ++ rev 0 histB) = true ∧ endpt", "    endpt")]),
    ("some product", "histories_agree", [("hol (ofTable agreeTbl) 0 histA = r 1 ∧", "hol (ofTable agreeTbl) 0 histA ≠ 1 ∧")]),
    ("the table and not the readings", "same_steps_other_order", [
        ("¬ ∃ ρ : Fin 4 → ZMod 3, IsGlobal square (ofTable orderTbl) ρ :=", "¬ IsTrivial square (ofTable orderTbl) :="),
        ("    no_global_of_loop (a := 0)", "    not_trivial_of_hol (a := 0)")]),
    ("at most one reading", "histories_one_reading", [("IsGlobal square (ofTable oneTbl) ρ ↔ ρ =", "IsGlobal square (ofTable oneTbl) ρ → ρ =")]),
    ("or for and", "order_convention", [("histA = sr 0 * r 1 ∧ (sr 0", "histA = sr 0 * r 1 ∨ (sr 0")]),
]
# (old, new, the declaration): a definition, a number, a hypothesis or an order changed
CHANGED = [
    ("rev b p ++ [(a, !f)]", "rev b p ++ [(a, f)]", "rev"),
    ("endpt a (p ++ q) = endpt (endpt a p) q :=", "endpt a (p ++ q) = endpt (endpt a q) p :=", "endpt_append"),
    ("hol g a (p ++ q) = hol g a p * hol g (endpt a p) q :=", "hol g a (p ++ q) = hol g (endpt a p) q * hol g a p :=", "hol_append"),
    ("endpt (endpt a p) (rev a p) = a :=", "endpt (endpt a p) (rev a p) = endpt a [] :=", "endpt_rev"),
    ("(rev a p) = (hol g a p)⁻¹ :=", "(rev a p) = hol g a p :=", "hol_rev"),
    ("(onEdges N a p && onEdges N (endpt a p) q) :=", "(onEdges N a p || onEdges N (endpt a p) q) :=", "onEdges_append"),
    ("onEdges N (endpt a p) (rev a p) = onEdges N a p :=", "onEdges N (endpt a p) (rev a p) = !onEdges N a p :=", "onEdges_rev"),
    ("= hol g a p * (hol g a q)⁻¹ :=", "= (hol g a q)⁻¹ * hol g a p :=", "hol_loop"),
    ("⟨[(0, 1), (1, 3), (0, 2), (2, 3)], []⟩", "⟨[(0, 1), (1, 3), (0, 2), (3, 2)], []⟩", "square"),
    ("def histA : List (Fin 4 × Bool) := [(1, true)", "def histA : List (Fin 4 × Bool) := [(2, true)", "histA"),
    ("def histB : List (Fin 4 × Bool) := [(2, true)", "def histB : List (Fin 4 × Bool) := [(1, true)", "histB"),
    ("((1, 3), sr 1), ((0, 2), r 2), ((2, 3), r 2)]", "((1, 3), sr 1), ((0, 2), r 1), ((2, 3), 1)]", "agreeTbl"),
    ("((0, 2), sr 1), ((2, 3), sr 0)]", "((0, 2), sr 0), ((2, 3), sr 1)]", "orderTbl"),
    ("((1, 3), r 1), ((0, 2), 1)", "((1, 3), r 2), ((0, 2), 1)", "oneTbl"),
    ("• x ≠ hol (ofTable orderTbl)", "• x = hol (ofTable orderTbl)", "same_steps_other_order"),
    ("(histA ++ rev 0 histB) = sr 1 ∧", "(histA ++ rev 0 histB) = sr 2 ∧", "histories_one_reading"),
    ("ρ = ![2, 1, 2, 2]", "ρ = ![2, 1, 2, 1]", "histories_one_reading"),
]


def test_the_two_tables_change_every_declaration() -> None:
    assert {n for _, n, _ in WEAKENED} | {n for _, _, n in CHANGED} == set(R.stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("name,changes", [w[1:] for w in WEAKENED] + [(n, [(old, new)]) for old, new, n in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(name: str, changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert R.stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the module compiles

@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = R.by_lean(PIN.lean_text(), NAMESPACE, tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert len(axioms) == 14 and {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """One proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = R.by_lean(PIN.swapped(("  rw [hol_append, h, hol_rev]\n", "  sorry\n")), NAMESPACE, tmp_path)
    assert rc == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"hol_loop", "agree_iff_loop_one", "alike_iff"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = R.by_lean(src, NAMESPACE, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = {n for _, n, _ in WEAKENED}
    assert R.changed_in_lean(stated, ELABORATED_PIN, NAMESPACE) == names, out
    assert set(R.stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# The two histories have a common end, and without it `hol_loop` fails. The last line is false.
HYPOTHESES = """
namespace Custodes.Semiotics.Histories
open Custodes.NonAbelian Custodes.Semiotics.Readings DihedralGroup
attribute [local instance] relabel
theorem met : endpt (0 : Fin 4) histA = endpt 0 histB ∧ histA ≠ histB := by decide +kernel
theorem other_ends : endpt (0 : Fin 4) histA ≠ endpt 0 [(1, true)] ∧ hol (ofTable agreeTbl) 0 (histA ++ rev 0 [(1, true)]) ≠
    hol (ofTable agreeTbl) 0 histA * (hol (ofTable agreeTbl) 0 [(1, true)])⁻¹ := by decide +kernel
theorem faithful (g : Fin 4 → Fin 4 → DihedralGroup 3) : (∀ x : ZMod 3, hol g 0 histA • x = hol g 0 histB • x) ↔
    hol g 0 (histA ++ rev 0 histB) = 1 :=
  ⟨fun h => (agree_iff_loop_one g 0 histA histB rfl).1 (act_faithful _ _ h),
    fun h x => by rw [(agree_iff_loop_one g 0 histA histB rfl).2 h]⟩
example : ∃ ρ : Fin 4 → ZMod 3, ∀ e ∈ square.edges, ρ e.1 = ofTable orderTbl e.1 e.2 • ρ e.2 := by decide +kernel
end Custodes.Semiotics.Histories
"""


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_common_end_can_be_met_and_is_needed(tmp_path: Path) -> None:
    """`faithful` is the plain sentence of the module's text: every reading is carried alike exactly when the loop is 1."""
    R.only_the_example_is_refused(PIN.lean_text(), NAMESPACE, tmp_path, HYPOTHESES)
