"""Readings of a sign (v0.1.9 step 1): the sidecars python/corpus/readings with their generator, the independent re-check
python/check_readings.py with its planted false entries, and the statements of lean/Custodes/Semiotics/Readings.lean. The fast
tests read the module only as text. The lean_kernel tests at the end compile it, read the axioms of every theorem and compare
every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by
path. A change of a statement or a definition changes both pin files in the same commit. If only the hash in the last line of the
text pin differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
SCRIPT, GENERATOR = ROOT / "python" / "check_readings.py", ROOT / "python" / "gen_readings.py"
CORPUS = ROOT / "python" / "corpus" / "readings"
LEAN = ROOT / "lean" / "Custodes" / "Semiotics" / "Readings.lean"
SHIPPED = ROOT / "lean" / "Custodes" / "Algebra" / "NonAbelianExamples.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "readings"
SOURCE_PIN, ELABORATED_PIN = PINS / "source_statements.txt", PINS / "elaborated_statements.txt"
NAMESPACE = "Custodes.Semiotics.Readings"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_readings_under_test")
GEN = load(GENERATOR, "gen_readings_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_readings")
setattr(PIN, "LEAN", LEAN)      # `lean_text` and `swapped` of this copy read the module of this step
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib
ENTRIES: dict[str, dict[str, Any]] = CHK.corpus()


def run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=300)


def digest(corpus: Path) -> str:
    """The hash of all sidecars, one after the other in the order of their names."""
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(corpus.glob("*.meta.toml")))).hexdigest()


# ------------------------------------------------------------------------------------------- the entries

# Written by hand from the work order of the step: theorem, length or None, values, witness, verdict.
STATED: dict[str, tuple[str, int | None, list[object], dict[str, object], str]] = {
    "scale_coherent": ("scale_coherent", 5, [1, 3, 2], {"positions": [0, 1, 3]}, "one_reading_exists"),
    "scale_slogan": ("scale_slogan", 5, [1, 0, 0], {"triangle_sum": 1, "without_01": [0, 0, 0], "without_02": [0, 1, 1],
                                                    "without_12": [0, 1, 0]}, "no_common_reading"),
    "scale_length_3": ("scale_length_matters", 3, [1, -1, 1], {"positions": [0, 1, 2]}, "one_reading_exists"),
    "scale_length_5": ("scale_length_matters", 5, [1, -1, 1], {"triangle_sum": 3}, "no_common_reading"),
    "perm_coherent": ("perm_coherent", None, ["r2", "sr2", "sr0"], {"relabeling": ["1", "r1", "sr0"], "reading": [1, 0, 2]},
                      "one_reading_exists"),
    "perm_slogan": ("perm_slogan", None, ["sr0", "sr1", "1"], {"loop": "r1", "without_01": [0, 1, 0], "without_12": [0, 0, 0],
                                                               "without_02": [2, 1, 0]}, "no_common_reading"),
    "perm_loop_with_reading": ("perm_loop_with_reading", None, ["sr0", "1", "1"],
                               {"loop": "sr0", "common_relabelings": 0, "global_readings": [[0, 0, 0]]}, "one_reading_exists"),
}
KEYS = {"family", "module", "decl", "kind", "values", "witness", "order", "source", "citation_status", "assumptions", "claim",
        "scope", "expected", "expected_verdict"}
SCOPE = ("This is about the stated table of relabelings only: it does not say what the sign means, that any community reads it so, "
         "or why. ")
# If only this differs, a sentence of a sidecar changed: read the diff of the sidecars before the new hash is written here.
SIDECARS = "d126f061a2c93e65059d657e5a15f424694fae5d340a532e529f8900124847ed"


def test_the_corpus_holds_the_stated_entries_and_nothing_else() -> None:
    assert {p.name for p in CORPUS.iterdir()} == {f"{name}.meta.toml" for name in STATED}
    for name, (decl, length, values, witness, verdict) in STATED.items():
        side = ENTRIES[name]
        place = {"edges": [[0, 1], [1, 2], [0, 2]]} if length is None else {"length": length}
        assert set(side) == KEYS | set(place) and {k: side[k] for k in place} == place, name
        assert (side["kind"], side["decl"]) == ("relabeling" if length is None else "scale", f"{NAMESPACE}.{decl}"), name
        assert (side["values"], side["witness"], side["expected_verdict"]) == (values, witness, verdict), name
        assert (side["family"], side["module"], side["expected"]) == ("semiotics_readings", str(LEAN.relative_to(ROOT)), "ACCEPT")
        assert side["source"] == side["citation_status"] == "constructed" and f"\ntheorem {decl} :" in PIN.lean_text(), name
        assert side["scope"].startswith(SCOPE) and len(side["scope"]) > len(SCOPE), name
    assert digest(CORPUS) == SIDECARS


STALE = [
    ("number", "scale_coherent.meta.toml", "values = [1, 3, 2]", "values = [1, 3, 3]"),
    ("witness", "perm_slogan.meta.toml", "without_02 = [2, 1, 0]", "without_02 = [2, 1, 1]"),
    ("scope", "perm_coherent.meta.toml", "it does not say what the sign means", "it says what the sign means"),
    ("positions", "Readings.lean", "scaleD0 5 *ᵥ ![0, 1, 3] = ![1, 3, 2]", "scaleD0 5 *ᵥ ![1, 2, 4] = ![1, 3, 2]"),
    ("offsets of the slogan", "Readings.lean", "scaleD0 5 *ᵥ t = ![1, 0, 0]", "scaleD0 5 *ᵥ t = ![0, 1, 0]"),
    ("offsets at length 3", "Readings.lean", "scaleD0 3 *ᵥ t = ![1, -1, 1]", "scaleD0 3 *ᵥ t = ![1, 1, 0]"),
    ("length 5", "Readings.lean", "scaleD0 5 *ᵥ t = ![1, -1, 1]", "scaleD0 7 *ᵥ t = ![1, -1, 1]"),
    ("coherentTbl", "Readings.lean", "[((0, 1), r 2), ((1, 2), sr 2)", "[((0, 1), r 2), ((1, 2), sr 1)"),
    ("keptTbl", "Readings.lean", "[((0, 1), sr 0), ((1, 2), 1), ((0, 2), 1)]", "[((0, 1), sr 1), ((1, 2), 1), ((0, 2), 1)]"),
    ("reading", "Readings.lean", "(![1, 0, 2] : Fin 3 → ZMod 3)", "(![0, 2, 1] : Fin 3 → ZMod 3)"),
    ("the only reading", "Readings.lean", "ρ ↔ ρ = ![0, 0, 0]", "ρ ↔ ρ = ![0, 0, 1]"),
    ("comment", "Readings.lean", "left out: 010, 000, 210.", "left out: 010, 000, 211."),
    ("circle_g", "NonAbelianExamples.lean", "[((0, 1), sr 0), ((0, 2), r 0), ((1, 2), sr 1)]", "[((0, 1), sr 0), ((0, 2), r 1), ((1, 2), sr 1)]"),
    ("circle_hol", "NonAbelianExamples.lean", "hol circle_g 0 circle_loop = r 1", "hol circle_g 0 circle_loop = r 2"),
]


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The generator reads a copy of the corpus and of both modules."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    for key, path in (("LEAN", LEAN), ("SHIPPED", SHIPPED)):
        shutil.copy(path, tmp_path / path.name)
        monkeypatch.setattr(GEN, key, tmp_path / path.name)
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")
    return tmp_path


def test_the_generator_finds_its_files_on_disk() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"7 sidecars checked in {CORPUS}\n", r.stdout + r.stderr


@pytest.mark.parametrize("file,old,new", [s[1:] for s in STALE], ids=[s[0] for s in STALE])
def test_an_altered_number_is_stale(copied: Path, capsys: pytest.CaptureFixture[str], file: str, old: str, new: str) -> None:
    path = copied / file if file.endswith(".lean") else copied / "corpus" / file
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1 and GEN.main(["--check"]) == 0
    path.write_text(text.replace(old, new), encoding="utf-8")
    capsys.readouterr()
    assert GEN.main(["--check"]) == 1 and capsys.readouterr().out.startswith(f"STALE {file}\n7 sidecars checked")


def test_a_missing_and_an_extra_file_are_stale(copied: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (copied / "corpus" / "perm_slogan.meta.toml").rename(copied / "corpus" / "slogan.meta.toml")
    assert GEN.main(["--check"]) == 1
    assert capsys.readouterr().out.startswith("STALE perm_slogan.meta.toml\nSTALE slogan.meta.toml\n7 ")


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    # the folder, seven entries, scale_iff at six lengths, the six relabelings, four facts about all triangles, eight false entries
    for _ in range(2):
        r = run(SCRIPT)
        assert r.returncode == 0 and r.stdout == f"PASS={1 + 7 + 6 + 1 + 4 + 8} FAIL=0\n", r.stdout + r.stderr


def test_every_planted_entry_is_refused_for_its_named_reason() -> None:
    assert {p[0]: p[2] for p in CHK.PLANTED} == {
        "offsets_1_3_3": "not_a_cocycle", "positions_0_1_4": "correction_misses_overlap", "offsets_at_length_3": "correction_exists",
        "offsets_at_length_5": "no_correction", "loop_not_one": "global_reading_exists", "reading_0_0_1": "reading_misses_overlap",
        "table_without_02": "edge_without_transition", "one_community": "no_overlap"}
    for name, _how, want, (stem, changes) in CHK.PLANTED:
        assert str(CHK.recheck(CHK.altered(ENTRIES[stem], changes))).startswith(want + ":"), name


FALSE = [
    ("sum", "scale_slogan", {"witness": {"triangle_sum": 4}}, "sum_mismatch: the offsets add up to 1"),
    ("two at a time", "scale_slogan", {"witness": {"without_02": [0, 1, 0]}}, "correction_misses_overlap: without_02 (0, 1, 0) on the overlap 12"),
    ("position off the scale", "scale_coherent", {"witness": {"positions": [0, 1, 8]}}, "malformed"),
    ("no length", "scale_coherent", {"length": 0}, "malformed"),
    ("one reading of two", "scale_length_3", {"expected_verdict": "no_common_reading"}, "correction_exists"),
    ("common relabeling", "perm_coherent", {"witness": {"relabeling": ["1", "r2", "sr0"]}}, "relabeling_misses_overlap"),
    ("reading", "perm_coherent", {"witness": {"reading": [1, 0, 1]}}, "reading_misses_overlap: reading (1, 0, 1) on the overlap 12"),
    ("loop", "perm_slogan", {"witness": {"loop": "r2"}}, "loop_mismatch: the loop is r1, not r2"),
    ("pair of overlaps", "perm_slogan", {"witness": {"without_12": [0, 1, 0]}}, "reading_misses_overlap: without_12"),
    ("obstruction called a reading", "perm_slogan", {"expected_verdict": "one_reading_exists"}, "no_global_reading"),
    ("relabelings", "perm_loop_with_reading", {"witness": {"common_relabelings": 6}}, "count_mismatch: 0 common relabelings, not 6"),
    ("the same reading twice", "perm_loop_with_reading", {"witness": {"global_readings": [[0, 0, 0]] * 2}}, "count_mismatch: 1 global"),
    ("one of three readings", "perm_coherent", {"witness": {"global_readings": [[1, 0, 2]]}}, "count_mismatch: 3 global readings, not 1"),
    ("other table, old claim", "perm_loop_with_reading", {"values": ["sr0", "sr0", "sr0"]}, "claim_mismatch"),
    ("claim about the loop", "perm_slogan", {"claim": ENTRIES["perm_slogan"]["claim"].replace("is r1", "is r2")}, "claim_mismatch"),
    ("claim about the length", "scale_coherent", {"claim": ENTRIES["scale_coherent"]["claim"].replace("length 5", "length 7")},
     "claim_mismatch"),
    ("claim turned round", "scale_length_5", {"claim": "the offsets (1, -1, 1) come from some cyclic scale of length 5"},
     "claim_mismatch"),
    ("theorem", "scale_coherent", {"decl": f"{NAMESPACE}.scale_slogan"}, "theorem_mismatch"),
    ("module", "scale_coherent", {"module": "lean/Custodes/Semiotics/Histories.lean"}, "theorem_mismatch"),
    ("family", "scale_coherent", {"family": "semiotics_histories"}, "theorem_mismatch"),
    ("kind", "scale_coherent", {"kind": "relabeling"}, "malformed"),
    ("verdict", "scale_coherent", {"expected_verdict": "carried_alike"}, "unknown_claim"),
    ("refusal expected", "scale_coherent", {"expected": "REJECT"}, "unknown_claim"),
    ("unknown relabeling", "perm_slogan", {"values": ["sr0", "sr3", "1"]}, "malformed"),
    ("overlap named twice", "perm_slogan", {"edges": [[0, 1], [0, 1], [0, 2]]}, "malformed"),
    ("unknown witness", "perm_slogan", {"witness": {"probability": 1}}, "malformed: the witness probability"),
    ("unknown witness of a scale", "scale_coherent", {"witness": {"probability": 1}}, "malformed: the witness probability"),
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


@pytest.mark.parametrize("stem,key", [("scale_slogan", "without_01"), ("perm_slogan", "without_01"), ("perm_slogan", "loop"),
                                      ("scale_coherent", "positions"), ("perm_coherent", "reading"), ("scale_slogan", "triangle_sum"),
                                      ("perm_coherent", "relabeling"), ("perm_loop_with_reading", "loop"),
                                      ("perm_loop_with_reading", "global_readings"), ("perm_loop_with_reading", "common_relabelings")])
def test_an_entry_without_its_witness_is_refused(stem: str, key: str) -> None:
    side = ENTRIES[stem]
    assert str(CHK.recheck({**side, "witness": {k: v for k, v in side["witness"].items() if k != key}})).startswith("witness_missing")


# The group with six elements by the rule of Mathlib's DihedralGroup, which the script does not use: (is it a swap, k).
GROUP = {"1": (0, 0), "r1": (0, 1), "r2": (0, 2), "sr0": (1, 0), "sr1": (1, 1), "sr2": (1, 2)}
WORD = {v: k for k, v in GROUP.items()}


def times(a: str, b: str) -> str:
    (s, i), (t, j) = GROUP[a], GROUP[b]
    return WORD[(s + t) % 2, (j - i if t else i + j) % 3]


def inverse(a: str) -> str:
    return next(b for b in GROUP if times(a, b) == "1")


def acts(a: str, x: int) -> int:
    s, k = GROUP[a]
    return (k - x if s else x - k) % 3


def bracket(xs: object) -> str:
    return f"({', '.join(map(str, cast(Iterable[object], xs)))})"


def test_every_table_of_the_triangle_is_decided_as_the_group_says() -> None:
    """All 216 tables, each once as "no common reading" and once with its readings: true entries pass, false ones do not."""
    seen = {"one relabeling of each community": 0, "one reading only": 0, "none": 0}
    for a, b, c in product(GROUP, repeat=3):
        around = times(times(a, b), inverse(c))
        readings = sorted([x, acts(inverse(a), x), acts(inverse(c), x)] for x in range(3) if acts(around, x) == x)
        table, its_loop = f"the relabelings {bracket([a, b, c])} on the overlaps 01, 12, 02", f"the loop 0, 1, 2, 0 is {around}"
        pairs = {"without_01": [acts(c, 0), acts(b, 0), 0], "without_12": [0, acts(inverse(a), 0), acts(inverse(c), 0)],
                 "without_02": [acts(a, acts(b, 0)), acts(b, 0), 0]}
        none = {**ENTRIES["perm_slogan"], "values": [a, b, c], "witness": {"loop": around, **pairs}, "claim":
                f"{table} have a common reading two overlaps at a time and none on all three: {its_loop}, which keeps no reading"}
        reading = readings[0] if readings else [0, 0, 0]
        if around == "1":
            h = ["1", inverse(a), inverse(c)]
            some = {**ENTRIES["perm_coherent"], "values": [a, b, c], "witness": {"relabeling": h, "reading": reading}, "claim":
                    f"{table} come from one relabeling of each community, {bracket(h)}, and {bracket(reading)} is a global reading"}
        else:
            some = {**ENTRIES["perm_loop_with_reading"], "values": [a, b, c],
                    "witness": {"loop": around, "common_relabelings": 0, "global_readings": [reading]}, "claim":
                    f"{table} come from no relabeling of the communities, since {its_loop}, and still exactly one global reading exists, "
                    f"{bracket(reading)}"}
        why_none, why_some = CHK.recheck(none), CHK.recheck(some)
        assert (why_none is None) == (why_some is not None) == (not readings), (a, b, c, why_none, why_some)
        assert str(why_none if readings else why_some).startswith("global_reading_exists" if readings else "reading_misses_overlap")
        seen["one relabeling of each community" if around == "1" else "one reading only" if readings else "none"] += 1
    assert seen == {"one relabeling of each community": 36, "one reading only": 108, "none": 72}


def test_all_offsets_at_length_5_are_decided_as_their_sum_says() -> None:
    for c in product(range(5), repeat=3):
        total = (c[0] - c[1] + c[2]) % 5
        one = {**ENTRIES["scale_coherent"], "values": list(c), "witness": {"positions": [0, c[0], c[1]]}, "claim":
               f"the offsets {bracket(c)} on the overlaps 01, 02, 12 come from one cyclic scale of length 5: the positions {bracket([0, c[0], c[1]])} give them"}
        none = {**ENTRIES["scale_length_5"], "values": list(c), "witness": {"triangle_sum": total}, "claim":
                f"the offsets {bracket(c)} on the overlaps 01, 02, 12 come from no cyclic scale of length 5"}
        why_one, why_none = CHK.recheck(one), CHK.recheck(none)
        assert (why_one is None) == (total == 0) == (why_none is not None), (c, why_one, why_none)


SCRIPT_SABOTAGE = [
    ("product right to left", "    return tuple(f[g[x]] for x in range(3))\n", "    return tuple(g[f[x]] for x in range(3))\n",
     "FAIL perm_coherent: relabeling_misses_overlap"),
    ("one edge skipped", "    return next((e for e, f in g.items() if e != skip and", "    return next((e for e, f in g.items() if e != (0, 2) and",
     "FAIL perm_slogan: global_reading_exists"),
    ("one overlap of the scale skipped", "if e != skip and (t[e[1]]", "if e != (1, 2) and (t[e[1]]", "FAIL scale_slogan: correction_exists"),
    ("no reading decided by a loop that is not 1", "        if found:\n", "        if loop(g) == RELABELINGS[\"1\"]:\n",
     "FAIL planted loop_not_one/offered_as_no_global_reading: expected global_reading_exists"),
    ("wrong sign in the sum", "    return (c[0] + c[2] - c[1]) % p\n", "    return (c[0] + c[2] + c[1]) % p\n", "FAIL scale_iff at length 3"),
    ("relabeling k + x", "tuple((k - x) % 3 for x", "tuple((k + x) % 3 for x", "FAIL the six relabelings"),
    ("edge read the other way", "reading[e[0]] != f[reading[e[1]]]", "reading[e[1]] != f[reading[e[0]]]", "FAIL perm_coherent: reading_misses_overlap"),
    ("a table may lack an overlap", "        if (i, j) not in g:\n", "        if False:\n", "FAIL planted table_without_02/"),
    ("no overlap needed", "    if not edges:\n", "    if False:\n", "FAIL planted one_community/"),
]


@pytest.mark.parametrize("old,new,seen", [s[1:] for s in SCRIPT_SABOTAGE], ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, old: str, new: str, seen: str) -> None:
    weakened(SCRIPT, tmp_path, old, new, seen)


def weakened(script: Path, tmp_path: Path, old: str, new: str, seen: str) -> None:
    src = script.read_text(encoding="utf-8")
    assert src.count(old) == 1
    sab = tmp_path / f"{script.stem}_{SBT}_sabotage_tmp.py"
    sab.write_text(sbt.stub(src.replace(old, new), script), encoding="utf-8")
    r = run(sab)
    assert r.returncode == 1 and seen in r.stdout, r.stdout[-800:] + r.stderr[-800:]


# ------------------------------------------------------------------------------------------- the statements are pinned

def stated_names(lines: list[str]) -> list[str]:
    """The names that these commands declare."""
    return [m[1] for x in lines if (m := re.match(r"(?:@\[\w+\] )?(?:theorem|def) (\w+)", x))]


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert f"namespace {NAMESPACE}" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    lines = [x.replace(f"{NAMESPACE}.", "", 1).split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    assert len(text) == len(set(text)) == 26
    assert {name for kind, name in lines if kind in ("theorem", "def")} == set(text) <= {name for kind, name in lines if kind == "explicit"}
    assert {kind for kind, _ in lines} <= {"theorem", "def", "part", "explicit", "equation"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


Weaker = list[tuple[str, str, list[tuple[str, str]]]]
# (label, the declaration whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts the
# module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: Weaker = [
    ("the table and not the readings", "perm_slogan", [
        ("¬ ∃ ρ : Fin 3 → ZMod 3, IsGlobal circle circle_g ρ :=", "¬ IsTrivial circle circle_g :="),
        ("no_global_of_loop (a := 0) (p := circle_loop) (by decide +kernel) (by decide +kernel)\n    (by rw [circle_hol]; decide +kernel)⟩",
         "circle_obstructed⟩")]),
    ("no filled triangle", "hol_reads", [("(h : IsGlobal N g ρ) :\n    ∀ (a", "(h : IsGlobal N g ρ) (hs : N.tris = []) :\n    ∀ (a"),
                                         ("hol_reads h b p hp.2", "hol_reads h hs b p hp.2")]),
    ("no filled triangle here", "no_global_of_loop", [("(hf : ∀ x : X, hol g a p • x ≠ x) :", "(hf : ∀ x : X, hol g a p • x ≠ x) (hs : N.tris = []) :"),
                                                      ("hol_reads h a p hp", "hol_reads h hs a p hp")]),
    ("cocycles only", "global_of_trivial", [("(h : IsTrivial N g) (x : X)", "(h : IsTrivial N g) (_hc : IsCocycle N g) (x : X)")]),
    ("prime lengths only", "scale_iff", [("theorem scale_iff (p : ℕ) (c", "theorem scale_iff (p : ℕ) [Fact p.Prime] (c")]),
    ("some positions", "scale_coherent", [("scaleD0 5 *ᵥ ![0, 1, 3] = ![1, 3, 2]", "∃ t, scaleD0 5 *ᵥ t = ![1, 3, 2]")]),
    ("two of the three pairs", "scale_slogan", [("(∀ k : Fin 3, ∃ t : Fin 3 → ZMod 5, ∀ e", "(∀ k : Fin 3, k ≠ 2 → ∃ t : Fin 3 → ZMod 5, ∀ e")]),
    ("or for and", "scale_length_matters", [("scaleD0 3 *ᵥ t = ![1, -1, 1]) ∧", "scaleD0 3 *ᵥ t = ![1, -1, 1]) ∨")]),
    ("all but one", "act_faithful", [("∀ a b : DihedralGroup 3, (∀ x", "∀ a b : DihedralGroup 3, a ≠ 1 → (∀ x")]),
    ("one direction", "act_keeps", [("(∃ x, act a x = x) ↔ a = 1", "(∃ x, act a x = x) → a = 1")]),
    ("one direction", "rotation_is_offset", [("x = act (r k) y ↔ y - x = k", "x = act (r k) y → y - x = k")]),
    ("some edge", "perm_coherent", [("theorem perm_coherent : covers triangle coherentTbl = true ∧", "theorem perm_coherent : triangle.edges ≠ [] ∧")]),
    ("at most one reading", "perm_loop_with_reading", [("(ofTable keptTbl) ρ ↔ ρ =", "(ofTable keptTbl) ρ → ρ =")]),
]
# (old, new, the declaration): a definition, a number or a hypothesis changed
CHANGED = [
    ("  ∀ e ∈ N.edges, ρ e.1 = g e.1 e.2 • ρ e.2\n", "  ∀ e ∈ N.edges, ρ e.2 = g e.1 e.2 • ρ e.1\n", "IsGlobal"),
    ("  decide (∀ e ∈ N.edges, ρ e.1", "  decide (∃ e ∈ N.edges, ρ e.1", "checkGlobal"),
    ("(c : checkGlobal N g ρ = true) :", "(c : checkGlobal N g ρ = false) :", "global_of_check"),
    ("∀ x : X, hol g a p • x ≠ x", "∃ x : X, hol g a p • x ≠ x", "no_global_of_loop"),
    ("(hc : endpt a p = a) (hf", "(hf", "no_global_of_loop"),
    (".getD 1", ".getD (t.map Prod.snd).prod", "ofTable"),
    ("decide (t.map Prod.fst = N.edges)", "decide (t.map Prod.fst ⊆ N.edges)", "covers"),
    ("!![-1, 1, 0; -1, 0, 1; 0, -1, 1]", "!![-1, 1, 0; -1, 0, 1; 0, 1, -1]", "scaleD0"),
    ("↔ c 0 - c 1 + c 2 = 0", "↔ c 0 + c 1 + c 2 = 0", "scale_iff"),
    ("  | sr k, x => k - x\n", "  | sr k, x => k + x\n", "act"),
    ("act_one : ∀ x, act 1 x = x", "act_one : ∀ x, act 1 (act 1 x) = act 1 x", "act_one"),
    ("act (a * b) x = act a (act b x)", "act (a * b) x = act b (act a x)", "act_mul"),
    ("  smul := act\n", "  smul := fun _ x => x\n", "relabel"),
    ("⟨[(0, 1), (1, 2), (0, 2)], [(0, 1, 2)]⟩", "⟨[(0, 1), (1, 2), (0, 2)], []⟩", "triangle"),
    ("((1, 2), sr 2), ((0, 2), sr 0)]", "((1, 2), sr 1), ((0, 2), sr 2)]", "coherentTbl"),
    ("[((0, 1), sr 0), ((1, 2), 1)", "[((0, 1), sr 1), ((1, 2), 1)", "keptTbl"),
    ("(![1, 0, 2] : Fin 3 → ZMod 3)", "(![0, 2, 1] : Fin 3 → ZMod 3)", "perm_coherent"),
    ("¬ IsTrivial circle (ofTable keptTbl) ∧", "IsCocycle circle (ofTable keptTbl) ∧", "perm_loop_with_reading"),
]


def test_the_two_tables_change_every_declaration() -> None:
    assert {n for _, n, _ in WEAKENED} | {n for _, _, n in CHANGED} == set(stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("name,changes", [w[1:] for w in WEAKENED] + [(n, [(old, new)]) for old, new, n in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(name: str, changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the module compiles

def by_lean(source: str, namespace: str, tmp_path: Path, more: str = "") -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of a module from its source (no .olean of it is used, those of its imports are) with `more` behind it.
    Returns Lean's exit code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the
    output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    copy = tmp_path / "ModuleCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms {namespace}.{n}" for n in names) + (more or str(PIN.PRINT_STATEMENTS)), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out, at = r.stdout + r.stderr, re.escape(namespace)
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in re.finditer(rf"'{at}\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(rf"'{at}\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


def changed_in_lean(stated: list[str], pin: Path, namespace: str) -> set[str]:
    """The declarations with a line of the elaborated pin that Lean does not print now; `X._proof_1` and the like count as X."""
    return {x.split()[1].removeprefix(f"{namespace}.").split(".")[0] for x in PIN.pinned(pin) if x not in stated}


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = by_lean(PIN.lean_text(), NAMESPACE, tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert len(axioms) == 16 and {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """One proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = by_lean(PIN.swapped(("  exact hf (ρ a) this.symm\n", "  sorry\n")), NAMESPACE, tmp_path)
    assert rc == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"no_global_of_loop", "perm_slogan"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = by_lean(src, NAMESPACE, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = {n for _, n, _ in WEAKENED}
    assert changed_in_lean(stated, ELABORATED_PIN, NAMESPACE) == names, out
    assert set(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# The hypotheses of `no_global_of_loop` can be met, and without any of the three the conclusion fails: a path that is no loop, a
# loop off the overlaps, a loop that keeps a reading. The last line is false.
HYPOTHESES = """
namespace Custodes.Semiotics.Readings
open DihedralGroup Custodes.NonAbelian Custodes.NonAbelian.Examples
attribute [local instance] relabel
theorem met : onEdges circle 0 circle_loop = true ∧ endpt 0 circle_loop = 0 ∧ ∀ x : ZMod 3, hol circle_g 0 circle_loop • x ≠ x := by
  decide +kernel
theorem no_loop : onEdges triangle 0 [(1, true)] = true ∧ endpt (0 : Fin 3) [(1, true)] ≠ 0 ∧
    (∀ x : ZMod 3, hol (ofTable coherentTbl) 0 [(1, true)] • x ≠ x) ∧ IsGlobal triangle (ofTable coherentTbl) (![1, 0, 2] : Fin 3 → ZMod 3) := by
  unfold IsGlobal; decide +kernel
theorem off_the_overlaps : onEdges (⟨[], []⟩ : Nerve 3) 0 circle_loop = false ∧ endpt 0 circle_loop = 0 ∧
    (∀ x : ZMod 3, hol circle_g 0 circle_loop • x ≠ x) ∧ IsGlobal (⟨[], []⟩ : Nerve 3) circle_g (![0, 0, 0] : Fin 3 → ZMod 3) := by
  unfold IsGlobal; decide +kernel
theorem keeps_one : hol (ofTable keptTbl) 0 circle_loop ≠ 1 ∧ (∃ x : ZMod 3, hol (ofTable keptTbl) 0 circle_loop • x = x) ∧
    IsGlobal circle (ofTable keptTbl) (![0, 0, 0] : Fin 3 → ZMod 3) := by
  unfold IsGlobal; decide +kernel
example : ∃ ρ : Fin 3 → ZMod 3, ∀ e ∈ circle.edges, ρ e.1 = circle_g e.1 e.2 • ρ e.2 := by decide +kernel
end Custodes.Semiotics.Readings
"""


def only_the_example_is_refused(source: str, namespace: str, tmp_path: Path, more: str) -> None:
    rc, _, _, out = by_lean(source, namespace, tmp_path, more)
    errors = [int(x) for x in re.findall(r"ModuleCopy\.lean:(\d+):\d+: error", out)]
    text = (tmp_path / "ModuleCopy.lean").read_text(encoding="utf-8").splitlines()
    assert rc == 1 and len(errors) == 1 and text[errors[0] - 1].startswith("example : "), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_hypotheses_can_be_met_and_are_needed(tmp_path: Path) -> None:
    only_the_example_is_refused(PIN.lean_text(), NAMESPACE, tmp_path, HYPOTHESES)
