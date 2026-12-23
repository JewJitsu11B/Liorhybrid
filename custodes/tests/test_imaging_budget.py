"""The best split of an error budget over a chain of stages (v0.1.9 step 10): the four certificates of
python/corpus/imaging_budget with their sidecars, their generator, the independent re-check
python/check_imaging_budget.py with its planted false entries, and the statements of lean/Custodes/Imaging/Budget.lean.
The fast tests read the module only as text. The lean_kernel tests at the end compile it, read the axioms of every theorem
and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there
by path. A change of a statement or a definition changes both pin files in the same commit. If only the hash in the last
line of the text pin differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import schema  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "python" / "check_imaging_budget.py"
GENERATOR = ROOT / "python" / "gen_imaging_budget_corpus.py"
CORPUS = ROOT / "python" / "corpus" / "imaging_budget"
LEAN = ROOT / "lean" / "Custodes" / "Imaging" / "Budget.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "imaging_budget"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"
SPACE = "Custodes.Imaging.Budget"
STEMS = ["floor_over_five_halves", "floors_over_three_first", "floors_over_three_second", "split_optimal"]
Entry = tuple[dict[str, Any], dict[str, Any]]


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_imaging_budget_under_test")
GEN = load(GENERATOR, "gen_imaging_budget_corpus_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_imaging_budget")
setattr(PIN, "LEAN", LEAN)      # its readers of the module's text (`lean_text`, `swapped`) read the module of this step
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


def run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the entries

def test_the_script_passes_with_its_counts() -> None:
    r = run(SCRIPT)
    assert r.returncode == 0 and r.stdout == f"PASS={4 + 8} FAIL=0\n", r.stdout + r.stderr      # entries, planted ones


def test_the_corpus_holds_the_four_entries_and_nothing_else() -> None:
    assert sorted(p.name for p in CORPUS.iterdir()) == sorted(f"{s}{x}" for s in STEMS for x in (".json", ".meta.toml"))


@pytest.mark.parametrize("stem", STEMS)
def test_a_sidecar_says_what_its_entry_is_about(stem: str) -> None:
    side, cert = CHK.read(stem)
    assert CHK.recheck(side, cert) is None
    assert str(side["scope"]).startswith("This is about the stated numbers only: a constructed chain of three stages, no statement "
                                         "about any program, device or image.")
    assert "family" not in side and side["spec_id"] == cert["spec_id"] and side["expected"] == "ACCEPT"
    theorem = str(side["link"]).removeprefix(f"{SPACE}.")
    assert theorem == {"Q.lp_optimal": "demo_program", "Q.lp_iis": "demo_floor_program"}[cert["spec_id"]]
    assert re.search(rf"(?m)^theorem {theorem} :", LEAN.read_text(encoding="utf-8"))
    assert stem == "split_optimal" or "It is not claimed that these are the only stages in conflict" in side["claim"]


def test_the_claims_never_say_smallest() -> None:
    for path in [*CORPUS.glob("*.meta.toml"), GENERATOR, SCRIPT, LEAN]:
        assert "smallest" not in path.read_text(encoding="utf-8").lower(), path.name


def test_the_split_names_the_worth_and_the_shifted_value_apart() -> None:
    side, cert = CHK.read("split_optimal")
    assert (side["worth"], cert["data"]["v"], side["price"], side["allowances"]) == ("27/2", "11/2", "2", ["7/6", "1/2", "2"])
    for words in ("are worth 27/2", "whose value is 11/2", "worth the other 8", "by at most 2 for each unit",
                  "abstains at 6 and passes at 13/2"):
        assert words in side["claim"], words


# ------------------------------------------------------------------------------------------- the decisions of the script

def demo(budget: object = 6) -> Any:
    side, _ = CHK.read("split_optimal")
    return CHK.chain_of({**side, "budget": str(budget)})


def in_conflict(c: Any) -> list[tuple[int, ...]]:
    n = len(c.factors)
    return [s for k in range(n + 1) for s in combinations(range(n), k) if CHK.irreducible(c, s)]


def test_the_numbers_of_the_plan() -> None:
    assert CHK.weights(demo()) == (3, 1, 1)
    assert CHK.at_the_end(demo(), demo().floors) == 4 and CHK.worth(demo(), demo().floors) == 8
    tops = [e for e in CHK.candidates(demo(), F(6)) if CHK.worth(demo(), e) == F(27, 2)]
    assert set(tops) == {(F(7, 6), F(1, 2), F(2))}
    assert [CHK.best(demo(), F(t)) for t in ("4", "7", "3")] == [8, F(31, 2), None]
    # the price 2 is reached exactly for budgets from 11/2 to 23/2 and is an upper bound everywhere
    line = {t: F(27, 2) + 2 * (t - 6) for t in (F(k, 4) for k in range(16, 57))}
    assert all(CHK.best(demo(), t) <= v for t, v in line.items())
    assert [t for t, v in line.items() if CHK.best(demo(), t) == v] == [t for t in line if F(11, 2) <= t <= F(23, 2)]
    assert in_conflict(demo(3)) == [(0, 1), (0, 2)] and in_conflict(demo("5/2")) == [(0,)] and in_conflict(demo(4)) == []


def test_every_planted_entry_is_refused_for_its_named_reason() -> None:
    assert [(p[0], p[2]) for p in CHK.PLANTED] == [
        ("split_over_budget", "over_budget"), ("set_not_minimal", "not_irreducible"), ("split_below_floor", "floor_broken"),
        ("split_not_best", "not_best"), ("weights_of_earlier_stages", "program_mismatch"),
        ("shifted_value_as_worth", "worth_mismatch"), ("set_can_be_met", "floors_fit"), ("price_overstated", "price_mismatch")]
    for name, _how, want, base, side, data in CHK.PLANTED:
        why = CHK.recheck(*CHK.planted_entry(base, side, data))
        assert why is not None and why.startswith(f"{want}:"), (name, why)


# (label, entry, the changes of its sidecar, of its certificate, the reason): what else must not pass
FURTHER: list[tuple[str, str, dict[str, Any], dict[str, Any], str]] = [
    ("above a ceiling", "split_optimal", {"allowances": ["1", "1/2", "5/2"], "worth": "14"}, {}, "ceiling_broken"),
    ("price too low", "split_optimal", {"price": "1"}, {"y": ["1", "0", "0", "1"]}, "price_mismatch"),
    ("price a little above", "split_optimal", {"price": "21/10"}, {"y": ["21/10", "0", "0", "1"]}, "price_mismatch"),
    ("price of another row", "split_optimal", {}, {"y": ["5/2", "0", "0", "1"]}, "price_mismatch"),
    ("ceiling changed", "split_optimal", {"ceilings": ["3", "2", "3"]}, {}, "program_mismatch"),
    ("gain changed", "split_optimal", {"gains": ["6", "2", "3"]}, {}, "program_mismatch"),
    ("budget changed", "split_optimal", {"budget": "7"}, {}, "program_mismatch"),
    ("a row left out", "split_optimal", {}, {"A": [["3", "1", "1"], ["1", "0", "0"], ["0", "1", "0"]]}, "program_mismatch"),
    ("other parts above the floors", "split_optimal", {}, {"x": ["0", "1/2", "3/2"]}, "witness_mismatch"),
    ("another value", "split_optimal", {}, {"v": "27/2"}, "witness_mismatch"),
    ("two allowances for three stages", "split_optimal", {"allowances": ["7/6", "1/2"]}, {}, "malformed"),
    ("floor of a stage outside the set", "floors_over_three_first", {"floors": ["1", "1/2", "0"]}, {}, "program_mismatch"),
    ("weight of a stage", "floors_over_three_first", {"factors": ["1", "2", "1"]}, {}, "program_mismatch"),
    ("other stages than the rows", "floors_over_three_first", {"named_stages": [0, 2]}, {}, "stages_mismatch"),
    ("budget row not listed", "floors_over_three_first", {}, {"rows": [1, 2]}, "stages_mismatch"),
    ("a stage named twice", "floors_over_three_first", {"named_stages": [0, 1, 1]}, {}, "stages_mismatch"),
    ("a stage that does not exist", "floors_over_three_first", {"named_stages": [0, 3]}, {"rows": [0, 1, 4]}, "stages_mismatch"),
    ("every stage", "floors_over_three_first", {"named_stages": [0, 1, 2]}, {"rows": [0, 1, 2, 3]}, "not_irreducible"),
    ("link to the other program", "floors_over_three_first", {"link": f"{SPACE}.demo_program"}, {}, "link_mismatch"),
    ("the key of a sidecar without a certificate", "split_optimal", {"family": "imaging_budget"}, {}, "keys_mismatch"),
    ("scope without its sentence", "split_optimal", {"scope": "This is about every chain of three stages."}, {}, "scope_missing"),
    ("expected to be refused", "split_optimal", {"expected": "REJECT"}, {}, "expected_mismatch"),
    ("sidecar of another kind", "split_optimal", {"spec_id": "Q.lp_iis"}, {}, "kind_mismatch"),
    ("a word for a number", "split_optimal", {"budget": "six"}, {}, "malformed"),
    ("a number that is no text", "split_optimal", {"factors": [1, 3, 1]}, {}, "malformed"),
]


@pytest.mark.parametrize("stem,side,data,want", [x[1:] for x in FURTHER], ids=[x[0] for x in FURTHER])
def test_a_false_entry_is_refused_for_its_named_reason(stem: str, side: dict[str, Any], data: dict[str, Any], want: str) -> None:
    why = CHK.recheck(*CHK.planted_entry(stem, side, data))
    assert why is not None and why.startswith(f"{want}:"), why


def test_a_sidecar_without_one_of_its_keys_is_refused() -> None:
    for stem in STEMS:
        side, cert = CHK.read(stem)
        for key in side:
            assert CHK.recheck({k: v for k, v in side.items() if k != key}, cert) is not None, (stem, key)


def made(p: Any, budget: F, stages: list[int] | None) -> Entry:
    """An entry for another plan, by the generator's own programs and the untrusted producers."""
    side, _ = copy.deepcopy(CHK.read("split_optimal" if stages is None else "floors_over_three_first"))
    side |= {"factors": [*map(str, p.factors)], "floors": [*map(str, p.floors)], "ceilings": [*map(str, p.ceilings)],
             "gains": [*map(str, p.gains)], "budget": str(budget)}
    if stages is not None:
        cert = GEN.specs.produce("Q.lp_iis", *GEN.floor_program(p, budget), [0, *(i + 1 for i in stages)])
        return {**side, "named_stages": stages}, cert
    cert = GEN.specs.produce("Q.lp_optimal", *GEN.split_program(p, budget), p.gains)
    e = [lo + F(x) for lo, x in zip(p.floors, cert["data"]["x"], strict=True)]
    return {**side, "allowances": [*map(str, e)], "worth": str(GEN.dot(p.gains, e)), "price": cert["data"]["y"][0]}, cert


def test_true_entries_of_other_plans_pass_and_their_neighbors_do_not() -> None:
    """Chains of one, two and four stages, factors 0 and below 1, budgets at which the price jumps: the script refuses no true
    entry, and it refuses each of them once its worth, its price or its set of stages is another one."""
    splits = sets = 0
    plans = [GEN.Plan(list(L), list(lo), [x + up for x in lo], list(g)) for L in product(GEN.q(0, "1/2", 2), repeat=2)
             for lo in product(GEN.q(0, 1), repeat=2) for g in product(GEN.q(0, 1, 3), repeat=2) for up in GEN.q(0, 2)]
    plans += [GEN.Plan(GEN.q(5), GEN.q(1), GEN.q(4), GEN.q(2)),
              GEN.Plan(GEN.q(1, 3, "1/2", 2), GEN.q(1, "1/2", 0, "1/4"), GEN.q(2, 2, 2, 2), GEN.q(4, 1, 1, "3/2"))]
    for p, budget in product(plans, GEN.q("1/2", 1, 3, 5)):
        c = CHK.Chain(*(tuple(v) for v in p), budget)
        if CHK.best(c, budget) is not None:
            side, cert = made(p, budget, None)
            assert CHK.recheck(side, cert) is None, (p, budget)
            more = str(F(side["worth"]) + 1)
            assert str(CHK.recheck({**side, "worth": more}, cert)).startswith("worth_mismatch:")
            low = {**side, "price": "-1"}, {**cert, "data": {**cert["data"], "y": ["-1", *cert["data"]["y"][1:]]}}
            assert str(CHK.recheck(*low)).startswith("price_mismatch:")
            splits += 1
        for s in in_conflict(c):
            side, cert = made(p, budget, list(s))
            assert CHK.recheck(side, cert) is None, (p, budget, s)
            if s:
                fewer = {**side, "named_stages": list(s[1:])}, {**cert, "data": {**cert["data"], "rows": [0, *(i + 1 for i in s[1:])]}}
                assert str(CHK.recheck(*fewer)).startswith("floors_fit:"), (p, budget, s)
            sets += 1
    assert splits > 300 and sets > 50, (splits, sets)


SCRIPT_SABOTAGE = [
    # the factor of a stage applied to its own error
    ("own factor counted", "        d = factor * d + e\n", "        d = factor * (d + e)\n", "split_optimal: program_mismatch"),
    ("floor not checked", "        if e[i] < c.floors[i]:\n", "        if False:\n", "expected floor_broken, got not_best"),
    ("budget met with equality refused", "    if not at_the_end(c, e) <= c.budget:\n", "    if not at_the_end(c, e) < c.budget:\n",
     "split_optimal: over_budget"),
    ("budget not checked", "    if not at_the_end(c, e) <= c.budget:\n", "    if False:\n", "expected over_budget, got not_best"),
    # the subsets without the last stage are not tested, so a stage that is not needed is not seen
    ("one kept set not tested", "for s in combinations(stages, k)]\n    return not", "for s in combinations(stages, k) if stages[0] not in s]\n    return not",
     "expected not_irreducible, got None"),
    ("a set that fits", "    if fits(c, stages):\n", "    if False:\n", "expected floors_fit, got not_irreducible"),
    ("another split of the same budget", "    if top != stated:\n", "    if False:\n", "expected not_best, got"),
    ("program not compared", "        if (numbers(data[\"A\"][i]), Fraction(data[\"b\"][i])) != (row, t):\n", "        if False:\n",
     "expected program_mismatch, got over_budget"),
    ("worth not compared", "    if stated != worth(c, e):\n", "    if False:\n", "expected worth_mismatch, got not_best"),
    ("price not solved again", "        if price < 0 or (other is not None and", "        if price < 0 or (False and", "expected price_mismatch, got"),
    # only corners of the box: a split that spends the whole budget between two of them is not found
    ("points on edges left out", "            if w != 0 and", "            if False and", "split_optimal: not_best"),
    ("planted reason not compared", "ok(why is not None and why.startswith(want + \":\")", "ok(why is None and why != want", "planted split_over_budget"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = sbt.outside("check_imaging_budget")
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = run(sab)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 1 and seen in r.stdout, (label, r.stdout[-900:], r.stderr[-500:])


# ------------------------------------------------------------------------------------------- the other checkers

def tampered(name: str, tmp_path: Path) -> Path:
    """The certificate of a planted entry as a file of its own, hashed anew."""
    base, side, data = next(p[3:] for p in CHK.PLANTED if p[0] == name)
    _, cert = CHK.planted_entry(base, side, data)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(schema.make(cert["spec_id"], "Q", cert["data"])), encoding="utf-8")
    return path


def test_the_lp_recheck_reads_the_same_certificates(tmp_path: Path) -> None:
    lp = ROOT / "python" / "check_lp.py"
    r = run(lp, *sorted(CORPUS.glob("*.json")))
    assert r.returncode == 0 and r.stdout == "PASS=62 FAIL=0\n", r.stdout + r.stderr
    for name, line in (("split_over_budget", "witness x feasible with c.x = v"), ("set_not_minimal", "removing row 2 leaves a feasible system")):
        r = run(lp, tampered(name, tmp_path))
        assert r.returncode == 1 and f"FAIL {name}: {line}" in r.stdout, r.stdout + r.stderr
    # a true certificate of another plan: only the comparison with the stated plan refuses it
    r = run(lp, tampered("weights_of_earlier_stages", tmp_path))
    assert r.returncode == 0 and r.stdout == "PASS=5 FAIL=0\n", r.stdout + r.stderr


def test_z3_confirms_the_certificates_and_refuses_the_set_that_is_not_irreducible(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    z3 = ROOT / "tools" / "independent" / "z3_certs.py"
    r = run(z3, *(x for p in sorted(CORPUS.glob("*.json")) for x in ("--cert", p)))
    assert r.returncode == 0 and r.stdout.endswith("PASS=4 FAIL=0\n"), r.stdout + r.stderr
    r = run(z3, "--cert", tampered("set_not_minimal", tmp_path))
    assert r.returncode == 1 and r.stdout.endswith("PASS=0 FAIL=1\n"), r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- the generator

@pytest.fixture
def regenerate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Callable[[], tuple[int, list[str]]]:
    """Runs `--check` on copies of the corpus and of the module below tmp_path."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    shutil.copy(LEAN, tmp_path / LEAN.name)
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")
    monkeypatch.setattr(GEN, "LEAN", tmp_path / LEAN.name)

    def check() -> tuple[int, list[str]]:
        rc = GEN.main(["--check"])
        return rc, capsys.readouterr().out.splitlines()
    return check


def test_the_corpus_is_what_the_generator_writes() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"4 fixtures checked in {CORPUS}\n", r.stdout + r.stderr


def test_a_changed_number_of_the_corpus_is_stale(tmp_path: Path, regenerate: Callable[[], tuple[int, list[str]]]) -> None:
    """Every line with a number, one at a time."""
    assert regenerate() == (0, [f"4 fixtures checked in {tmp_path / 'corpus'}"])
    n = 0
    for path in sorted((tmp_path / "corpus").iterdir()):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"(?m)^.*\d.*$", text):
            digit = re.search(r"\d", m[0])
            assert digit is not None
            at = m.start() + digit.start()
            path.write_text(text[:at] + str((int(text[at]) + 1) % 10) + text[at + 1:], encoding="utf-8")
            rc, out = regenerate()
            assert rc == 1 and out[0] == f"STALE {path.name}" and len(out) == 2, (path.name, m[0])
            n += 1
        path.write_text(text, encoding="utf-8")
    assert n > 100, n


def test_a_file_too_many_or_too_few_is_stale(tmp_path: Path, regenerate: Callable[[], tuple[int, list[str]]]) -> None:
    (tmp_path / "corpus" / "another.json").write_text("{}", encoding="utf-8")
    (tmp_path / "corpus" / "split_optimal.json").unlink()
    assert regenerate()[1][:2] == ["STALE split_optimal.json", "STALE another.json"]


@pytest.mark.parametrize("old,new,theorem", [
    ("⟨![1, 3, 1], ", "⟨![1, 4, 1], ", "def demo : Plan 3"),
    ("⟨![1, 3, 1], ![1, 1/2, 1/2], ", "⟨![1, 3, 1], ![1, 1/2, 1/3], ", "def demo : Plan 3"),
    ("![3, 2, 2], ![6", "![3, 2, 1], ![6", "def demo : Plan 3"),
    ("![6, 1, 3]⟩", "![6, 1, 2]⟩", "def demo : Plan 3"),
    ("demo.b 6 = ![2, 2, 3/2, 3/2]", "demo.b 6 = ![2, 2, 3/2, 1]", "theorem demo_program"),
    ("demo.bf (5/2) = ![5/2,", "demo.bf (5/2) = ![3/2,", "theorem demo_floor_program"),
    ("![2, 0, 0, 1] (11/2) = true", "![2, 0, 0, 1] (13/2) = true", "theorem demo_split"),
    ("demo.worth e ≤ 27/2 := by", "demo.worth e ≤ 29/2 := by", "theorem demo_best"),
    ("[0, 1, 2] ![1/5,", "[0, 1, 2] ![2/5,", "theorem demo_budget_3 "),
    ("[![1, 0, 1/2],", "[![1, 0, 1/3],", "theorem demo_budget_3_other"),
    ("![1/4, 3/4, 0, 0]", "![1, 3, 0, 0]", "theorem demo_budget_5_2"),
])
def test_a_changed_number_of_the_module_is_stale(tmp_path: Path, regenerate: Callable[[], tuple[int, list[str]]], old: str, new: str,
                                                 theorem: str) -> None:
    (tmp_path / LEAN.name).write_text(PIN.swapped((old, new)), encoding="utf-8")
    rc, out = regenerate()
    assert rc == 1 and len(out) == 2 and out[0].startswith(f"STALE Budget.lean: not there exactly once: {theorem}"), out


def test_the_generator_stops_when_a_producer_finds_other_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    first = GEN.ENTRIES[0]
    with pytest.raises(SystemExit, match="record this as a finding"):
        GEN.render(GEN.PLAN, first._replace(expected={**first.expected, "v": "27/2"}))
    with pytest.raises(SystemExit, match="record this as a finding"):
        GEN.render(GEN.PLAN._replace(gains=GEN.q(6, 1, 2)), first)


# ------------------------------------------------------------------------------------------- the text of the module and its pin

def statements(source: str) -> list[str]:
    """The reader of tests/test_image_dynamics.py ends a statement at the first `:=`. That of a named argument, `(n := n)` in
    `stages_too_dear`, is no end: it is read as another sign and put back."""
    assert "≔" not in source
    return [x.replace("≔", ":=") for x in PIN.source_statements(re.sub(r"\((\w+) :=", r"(\1 ≔", source))]


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*statements(text), PIN.code_line(text)]
    assert f"namespace {SPACE}" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_a_statement_is_pinned_to_its_end() -> None:
    """Up to the proof, not up to the first `:=`: the text after the named argument belongs to the statement."""
    line = next(x for x in PIN.pinned(SOURCE_PIN) if x.startswith("theorem stages_too_dear "))
    assert line.endswith("(P.floor i : ℝ) ≤ e i) ∧ ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ)") and line.count("∃ e") == 2
    theorems = [x for x in PIN.pinned(SOURCE_PIN) if x.startswith("theorem ")]
    assert all(x.count(a) == x.count(b) for x in theorems for a, b in ("()", "[]", "{}", "⟨⟩")), theorems


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def|structure) ([\w.]+)", x))]


def declared_as(name: str) -> str:
    """The declaration of the text that a name of Lean's list belongs to: what Lean makes for a structure (`Plan.mk`, `Plan.rec`)
    or keeps apart from a value (`demo._proof_1`) is listed under a longer name."""
    parts = name.removeprefix(f"{SPACE}.").split(".")
    texts = set(stated_names(PIN.pinned(SOURCE_PIN)))
    return next(x for k in range(len(parts), 0, -1) if (x := ".".join(parts[:k])) in texts)


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    assert len(text) == len(set(text)) == 33
    lines = [x.split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    lean = {name.removeprefix(f"{SPACE}.") for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert set(text) <= lean
    assert {declared_as(x) for x in lean - set(text)} == {"Plan"}       # fields, constructor and recursors of the structure
    explicit, equations, defs = ({name.removeprefix(f"{SPACE}.") for kind, name in lines if kind == what} for what in ("explicit", "equation", "def"))
    assert lean <= explicit
    # what `print_statements` leaves out: helpers that Lean makes for the structure, none of the definitions of the text
    assert defs - equations == {"Plan.noConfusion", "Plan.noConfusionType", "Plan.mk.noConfusion", "Plan.recOn"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declarations whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts
# the module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, list[str], list[tuple[str, str]]]] = [
    ("only factors of at least 0", ["Plan", "demo"], [
        ("  gain : Fin n → ℚ\n", "  gain : Fin n → ℚ\n  pos : ∀ i, 0 ≤ L i\n"), ("![6, 1, 3]⟩", "![6, 1, 3], by decide +kernel⟩")]),
    ("not for the last stage", ["weight_nat"], [("P.L i = L i) (i : Fin n) :", "P.L i = L i) (i : Fin n) (_h : (i : ℕ) + 1 < n) :")]),
    ("best up to one", ["best_split", "demo_best"], [
        ("P.Keeps T e → P.worth e ≤ ((v + P.base : ℚ) : ℝ) := by", "P.Keeps T e → P.worth e ≤ ((v + P.base + 1 : ℚ) : ℝ) := by"),
        ("demo.worth e ≤ 27/2 := by", "demo.worth e ≤ 29/2 := by"),
        ("  have := h3 e he\n  rwa [e2] at this\n", "  have := h3 e he\n  push_cast at this e2 ⊢\n  linarith\n")]),
    ("only larger budgets", ["price_bound"], [("= true) (T' : ℚ) {e", "= true) (T' : ℚ) (_h : T ≤ T') {e")]),
    ("the others fit at any cost", ["stages_too_dear"], [
        ("i ≠ k → (P.floor i : ℝ) ≤ e i) ∧ ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ) := by", "i ≠ k → (P.floor i : ℝ) ≤ e i) := by"),
        ("(ms i).2 hi⟩), h3⟩\n", "(ms i).2 hi⟩)⟩\n")]),
    ("only floors above 0", ["no_split"], [("(h0 : ∀ i, 0 ≤ P.floor i)", "(h0 : ∀ i, 0 < P.floor i)"),
                                           ("(by exact_mod_cast h0 i)", "(by exact_mod_cast (h0 i).le)")]),
    ("right side not stated", ["demo_program"], [(" ∧ demo.b 6 = ![2, 2, 3/2, 3/2] := by", " := by")]),
    ("one budget not stated", ["demo_floor_program"], [(" ∧ demo.bf (5/2) = ![5/2, -1, -1/2, -1/2] := by", " := by")]),
    ("another vector", ["demo_budget_3"], [("[0, 1, 2] ![1/5, 3/5, 1/5, 0]", "[0, 1, 2] ![1, 3, 1, 0]")]),
    ("another vector, second set", ["demo_budget_3_other"], [("[0, 1, 3] ![1/5, 3/5, 0, 1/5]", "[0, 1, 3] ![1, 3, 0, 1]")]),
    ("another point", ["demo_budget_5_2"], [("[![1, 0, 0], ![0, 0, 0]]", "[![1, 0, 0], ![1/2, 0, 0]]")]),
    ("one split only", ["demo_no_split"], [("demo.Keeps 3 e :=\n  no_split demo demo_budget_3 (by decide +kernel)",
                                            "demo.Keeps 3 e ∧ e 0 = 1 :=\n  fun ⟨e, h, _⟩ => no_split demo demo_budget_3 (by decide +kernel) ⟨e, h⟩")]),
    ("refused for its value", ["demo_over_budget_refused"], [("![1/2, 0, 3/2] ![2, 0, 0, 1] (11/2) = false", "![1/6, 0, 3/2] ![2, 0, 0, 1] 5 = false")]),
]
# the other declarations: a change that Lean refuses, or that needs the theorems above changed with it
CHANGED: list[tuple[str, str, str, str]] = [
    ("own factor counted", "∏ j ∈ Ioi i, P.L j", "∏ j ∈ Ici i, P.L j", "Plan.weight"),
    ("weight of the earlier stages", "∏ j ∈ Ioi i, P.L j", "∏ j ∈ Iio i, P.L j", "Plan.weight"),
    ("no ceiling", " ∧ e i ≤ (P.ceil i : ℝ)) ∧", ") ∧", "Plan.Keeps"),
    ("cost below the budget", "* e i ≤ (T : ℝ)\n\n/-- What the allowances", "* e i < (T : ℝ)\n\n/-- What the allowances", "Plan.Keeps"),
    ("worth of the floors", "ℝ := ∑ i, (P.gain i : ℝ) * e i", "ℝ := ∑ i, (P.floor i : ℝ) * e i", "Plan.worth"),
    ("floors without their gains", "ℚ := ∑ i, P.gain i * P.floor i", "ℚ := ∑ i, P.floor i", "Plan.base"),
    ("sign of the ceilings", "Pi.single i 1)", "Pi.single i (-2))", "Plan.A"),
    ("ceiling not shifted", "fun i => P.ceil i - P.floor i\n", "fun i => P.ceil i\n", "Plan.b"),
    ("sign of the floors", "Pi.single i (-1))", "Pi.single i 1)", "Plan.Af"),
    ("budget left out", "vecCons T fun i => -P.floor i", "vecCons 0 fun i => -P.floor i", "Plan.bf"),
    ("row i for stage i", "(i : ℕ) + 1 ∈ rows", "(i : ℕ) ∈ rows", "stages"),
    ("budget row", "theorem A_budget_row (x : Fin n → ℝ) : (LP.rm P.A *ᵥ x) 0 = ", "theorem A_budget_row (x : Fin n → ℝ) : (LP.rm P.A *ᵥ x) 0 ≤ ", "A_budget_row"),
    ("stage row", "(LP.rm P.A *ᵥ x) k.succ = x k := by", "(LP.rm P.A *ᵥ x) k.succ ≤ x k := by", "A_stage_row"),
    ("budget row of the floors", "theorem Af_budget_row (x : Fin n → ℝ) : (LP.rm P.Af *ᵥ x) 0 = ", "theorem Af_budget_row (x : Fin n → ℝ) : (LP.rm P.Af *ᵥ x) 0 ≤ ", "Af_budget_row"),
    ("stage row of the floors", "(LP.rm P.Af *ᵥ x) k.succ = -x k := by", "(LP.rm P.Af *ᵥ x) k.succ ≤ -x k := by", "Af_stage_row"),
    ("one direction only", "P.Keeps T e ↔ LP.Feasible", "P.Keeps T e → LP.Feasible", "keeps_iff"),
    ("worth at most", "= P.worth e - (P.base : ℝ) := by", "≤ P.worth e - (P.base : ℝ) := by", "worth_above_floors"),
    ("some row listed", "y pts = true) : 0 ∈ rows := by", "y pts = true) : rows ≠ [] := by", "budget_row_listed"),
    ("floors met, one direction", "I e ↔\n", "I e →\n", "floors_met_iff"),
    ("another value", "![2, 0, 0, 1] (11/2) = true", "![2, 0, 0, 1] 5 = true", "demo_split"),
    ("floors of any sign", " (h0 : ∀ i, 0 ≤ P.floor i) :\n", " :\n", "no_split"),
    ("exact price", "P.worth e ≤ ((v + P.base + y 0", "P.worth e = ((v + P.base + y 0", "price_bound"),
]


def test_the_tables_change_every_declaration() -> None:
    assert {*(n for _, names, _ in WEAKENED for n in names), *(c[3] for c in CHANGED)} == set(stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("names,changes", [w[1:] for w in WEAKENED] + [([c[3]], [c[1:3]]) for c in CHANGED],
                         ids=[w[0] for w in WEAKENED] + [c[0] for c in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(names: list[str], changes: list[tuple[str, str]]) -> None:
    now = statements(PIN.swapped(*changes))
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now])) == sorted(names)


# ------------------------------------------------------------------------------------------- the module compiles

def lean(name: str, text: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    copy_ = tmp_path / name
    copy_.write_text(text, encoding="utf-8")
    return subprocess.run(["lake", "env", "lean", str(copy_)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)


def print_statements() -> str:
    """The shared text that prints every declaration, without the equations that Lean 4.35.0 refuses to derive: those of some
    helpers it makes for the structure `Plan` itself. Their type and value are printed like the others, and
    `test_the_two_pins_name_the_same_declarations` fixes which they are."""
    line = "    if c matches .defnInfo _ && !n.isInternalDetail then\n"
    shared = str(PIN.PRINT_STATEMENTS)
    assert shared.count(line) == 1
    return shared.replace(line, line.replace(" then", " && (← getEnv).areRealizationsEnabledForConst n then"))


def axioms_in(out: str) -> dict[str, set[str]]:
    name = re.escape(SPACE) + r"\.([\w.]+)"
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in re.finditer(rf"'{name}' depends on axioms: \[([^\]]*)\]", out)}
    return found | {n: set() for n in re.findall(rf"'{name}' does not depend on any axioms", out)}


def read_by_lean(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms of
    every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    asked = "".join(f"\n#print axioms {SPACE}.{n}" for n in names)
    r = lean("BudgetCopy.lean", source + asked + print_statements(), tmp_path)
    out = r.stdout + r.stderr
    found = axioms_in(out)
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(PIN.lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """One direction of `keeps_iff` replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    old = "    exact ⟨fun k => ⟨by linarith [h3 k], by linarith [h2 k]⟩, by linarith⟩\n"
    rc, axioms, _, out = read_by_lean(PIN.swapped((old, "    sorry\n")), tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {"keeps_iff", "best_split", "price_bound", "demo_best"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = read_by_lean(src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = {n for _, names, _ in WEAKENED for n in names}
    assert {declared_as(x.split()[1]) for x in PIN.pinned(ELABORATED_PIN) if x not in stated} == names, out
    assert set(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in statements(src)])) == names


# (claim, the kernel's answer): the numbers of the planted entries, other budgets, and what each condition refuses
AF, POINTS = "IIS.checkIIS demo.Af", "[![1, 1/2, 0], ![0, 1/2, 0], ![1, 0, 0]]"
ANSWERS = [
    ("LP.checkOptimal demo.A (demo.b 6) demo.gain ![1/4, -1/4, 3/2] ![2, 0, 0, 1] (23/4)", False),    # below a floor
    ("LP.checkOptimal demo.A (demo.b 6) demo.gain ![0, 1/2, 3/2] ![2, 0, 0, 1] 5", False),            # fits, is not best
    ("LP.checkOptimal demo.A (demo.b 6) demo.gain ![1/6, 0, 3/2] ![2, 0, 0, 1] (27/2)", False),       # the worth as the value
    ("LP.checkOptimal demo.A (demo.b 6) demo.gain ![1/6, 0, 3/2] ![3, 0, 0, 1] (11/2)", False),       # the price 3
    ("LP.checkOptimal !![1, 1, 3; 1, 0, 0; 0, 1, 0; 0, 0, 1] ![3, 2, 3/2, 3/2] ![6, 1, 3] ![2, 0, 1/3] ![1, 5, 0, 0] 13", True),
    ("decide (demo.A = !![1, 1, 3; 1, 0, 0; 0, 1, 0; 0, 0, 1])", False),                              # ... but not this plan's
    ("LP.checkOptimal demo.A (demo.b 7) demo.gain ![1/2, 0, 3/2] ![2, 0, 0, 1] (15/2)", True),        # one more unit: 2 more
    ("LP.checkOptimal demo.A (demo.b 4) demo.gain ![0, 0, 0] ![3, 0, 0, 0] 0", True),                 # only the floors fit
    (f"{AF} (demo.bf (5/2)) [0, 1, 2] ![1/5, 3/5, 1/5, 0] {POINTS}", False),                          # not irreducible
    (f"{AF} (demo.bf 3) [0, 2, 3] ![1, 0, 1, 1] {POINTS}", False),                                    # a set that fits
    (f"{AF} (demo.bf 3) [1, 2] ![0, 1, 1, 0] [![0, 1/2, 0], ![1, 0, 0]]", False),                     # no budget row
    (f"{AF} (demo.bf 4) [0, 1, 2, 3] ![1, 3, 1, 1] [![1, 1/2, 1/2], ![0, 1/2, 1/2], ![1, 0, 1/2], ![1, 1/2, 0]]", False),
    ("decide (stages (n := 3) [0, 1, 3] = {0, 2})", True),
    ("decide (stages (n := 3) [0, 1, 3] = {0, 1})", False),
    ("decide (demo.weight = ![3, 1, 1] ∧ demo.base = 8)", True),
]
# the hypotheses of the general theorems can be met, and the price is reached: with one more unit the best worth is 31/2
CASES = """
namespace Custodes.Imaging.Budget
open Finset Matrix
theorem price_reached : demo.Keeps 7 ![3/2, 1/2, 2] ∧ demo.worth ![3/2, 1/2, 2] = 31/2 ∧
    ∀ e, demo.Keeps 7 e → demo.worth e ≤ 31/2 := by
  have hw : demo.weight = ![3, 1, 1] := by decide +kernel
  have hb : demo.base = 8 := by decide +kernel
  refine ⟨⟨fun i => ?_, ?_⟩, ?_, fun e he => ?_⟩
  · fin_cases i <;> norm_num [demo]
  · rw [hw]; norm_num [Fin.sum_univ_succ]
  · norm_num [Plan.worth, demo, Fin.sum_univ_succ]
  · have h := price_bound demo demo_split 7 he
    rw [hb] at h
    norm_num at h ⊢
    linarith
theorem named_at_3 : (¬ ∃ e : Fin 3 → ℝ, (∀ i, 0 ≤ e i) ∧ (∀ i ∈ ({0, 2} : Finset (Fin 3)), (demo.floor i : ℝ) ≤ e i) ∧
    ∑ i, (demo.weight i : ℝ) * e i ≤ ((3 : ℚ) : ℝ)) := by
  have h : stages (n := 3) [0, 1, 3] = {0, 2} := by decide +kernel
  exact h ▸ (stages_too_dear demo demo_budget_3_other).1
theorem weight_of_the_first : demo.weight 0 = ∏ j ∈ Ico 1 3, (fun j => if j = 1 then (3 : ℚ) else 1) j :=
  weight_nat demo (fun j => if j = 1 then 3 else 1) (by decide +kernel) 0
end Custodes.Imaging.Budget
"""


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_gives_the_answers_and_refuses_the_opposite_ones(tmp_path: Path) -> None:
    lines = [f"example : ({claim}) = {str(right == says).lower()} := by decide +kernel" for right in (True, False) for claim, says in ANSWERS]
    cases = re.findall(r"^theorem (\w+)", CASES, re.M)
    text = f"{PIN.lean_text()}{CASES}open Custodes {SPACE} Finset\n"
    r = lean("Answers.lean", "\n".join([text, *lines, *(f"#print axioms {SPACE}.{n}" for n in cases)]) + "\n", tmp_path)
    first = text.count("\n") + 2 + len(ANSWERS)          # the line of the first opposite answer
    wrong = [int(x) for x in re.findall(r"Answers\.lean:(\d+):\d+: error", r.stdout)]
    assert wrong == list(range(first, first + len(ANSWERS))), r.stdout + r.stderr
    axioms = axioms_in(r.stdout)
    assert set(axioms) == set(cases) and all(a <= PIN.STANDARD for a in axioms.values()), r.stdout
