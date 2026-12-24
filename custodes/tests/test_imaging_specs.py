"""The imaging certificate kinds Q.img_stack and Q.img_grid (v0.1.9 step 8): the corpus and its generator, the planted
faults on every Python route, the re-check script with each of its conditions taken out in turn, and the statements, the
axioms and the answers of lean/Custodes/Imaging/{Verdict,Grid,Tile}.lean. The fast tests read the modules only as text; the
lean_kernel tests at the end compile them.

The readers of the pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there
by path. A change of a statement or a definition changes both pin files in the same commit. If only a line with a hash
differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from math import prod
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import check_imaging_specs as script  # noqa: E402
import gen_imaging_corpus as gen  # noqa: E402
from custodes_cert import emit, imaging, run, schema, specs, specs_imaging  # noqa: E402

SCRIPT = ROOT / "python" / "check_imaging_specs.py"
CORPUS = ROOT / "python" / "corpus" / "imaging"
FAULTS = ROOT / "python" / "faults" / "imaging"
PINS = Path(__file__).resolve().parent / "fixtures" / "imaging_kernel"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"
MODULES = ("Verdict", "Grid", "Tile")
FAULT_ROWS: list[dict[str, Any]] = gen.toml_loads((FAULTS / "faults.toml").read_text(encoding="utf-8"))["fault"]
MATH = [f for f in FAULT_ROWS if "kernel" in f["refused_by"]]
FORM = [f for f in FAULT_ROWS if "kernel" not in f["refused_by"]]


def read(path: Path) -> dict[str, Any]:
    cert: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return cert


GENUINE = {p.stem: read(p) for p in sorted(CORPUS.glob("*.json"))}
WRONG = {str(f["id"]): read(FAULTS / str(f["file"])) for f in FAULT_ROWS}


def ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(f["id"]) for f in rows]


def decoder_says(cert: dict[str, Any]) -> str | None:
    """The refusal of the Python decoder, or None."""
    try:
        specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
    except schema.SchemaError as e:
        return str(e)
    return None


# ------------------------------------------------------------------------------------------- the corpus and its generator

def test_the_corpus_holds_the_entries_with_their_numbers() -> None:
    """Bound, dominant stage and verdict of every chain, tiles of every grid, as the work order states them."""
    chains = {n: (c["data"]["U"], c["data"]["dominant"], c["data"]["verdict"]) for n, c in GENUINE.items()
              if c["spec_id"] == "Q.img_stack"}
    own = {"stack_pass": ("4", 0, "pass"), "stack_fail": ("4", 0, "fail"), "stack_tie_upper": ("4", 0, "abstain"),
           "stack_tie_lower": ("4", 0, "abstain"), "stack_between": ("4", 0, "abstain"), "stack_listed": ("4", 0, "pass"),
           "stack_start_error": ("5", 0, "pass"), "stack_lossless": ("0", 0, "pass"),
           "stack_swapped_true": ("5", 0, "pass")}
    assert {n: chains[n] for n in own} == own
    small, large = GENUINE["grid_small"]["data"], GENUINE["grid_100001"]["data"]
    assert small == {"W": 10, "H": 7, "x0": [0, 4, 8], "x1": [4, 8, 10], "y0": [0, 4], "y1": [4, 7], "lw": [5], "lh": [4],
                     "fx": ["2"], "fy": ["7/4"]}
    widths = [t - s for s, t in zip(large["x0"], large["x1"])]
    assert (widths.count(256), widths[-1], len(widths) * len(large["y0"])) == (390, 161, 152_881)
    assert (large["W"], large["H"], large["fx"], large["fy"]) == (100_001, 100_001, ["100001/25000"], ["100001/25000"])


@pytest.mark.parametrize("name", GENUINE)
def test_a_genuine_certificate_passes_the_python_routes(name: str) -> None:
    cert = GENUINE[name]
    schema.validate(cert)
    assert decoder_says(cert) is None and script.recheck(cert) is None


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copies of the two folders, which the generator then reads in place of the real ones."""
    out, faults = tmp_path / "corpus", tmp_path / "faults"
    shutil.copytree(CORPUS, out)
    shutil.copytree(FAULTS, faults)
    monkeypatch.setattr(gen, "OUT", out)
    monkeypatch.setattr(gen, "FAULTS", faults)
    return out, faults


def test_the_generated_files_are_current(capsys: pytest.CaptureFixture[str]) -> None:
    assert gen.main(["--check"]) == 0, capsys.readouterr().out


def test_the_check_names_a_changed_a_missing_and_a_stray_file(folders: tuple[Path, Path],
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    out, faults = folders
    assert gen.main(["--check"]) == 0
    capsys.readouterr()

    def said(change: Callable[[], object]) -> list[str]:
        change()
        assert gen.main(["--check"]) == 1
        return capsys.readouterr().out.splitlines()[:-1]

    one = out / "stack_pass.json"
    whole = one.read_text(encoding="utf-8")
    assert said(lambda: one.write_text(whole.replace('"M": "2"', '"M": "3"'), encoding="utf-8")) == ["STALE stack_pass.json"]
    assert said(lambda: one.write_text(whole.replace("\n", "\r\n"), encoding="utf-8", newline="")) == ["STALE stack_pass.json"]
    assert said(one.unlink) == ["STALE stack_pass.json"]
    one.write_text(whole, encoding="utf-8", newline="\n")
    assert said(lambda: (out / "other.json").write_text("{}", encoding="utf-8")) == ["STRAY other.json"]
    (out / "other.json").unlink()
    assert said(lambda: (faults / "grid_gap.json").unlink()) == ["STALE grid_gap.json"]
    assert said(lambda: (faults / "note.txt").write_text("", encoding="utf-8")) == ["STALE grid_gap.json", "STRAY note.txt"]
    assert gen.main([]) == 0                    # written anew, only the stray file is left
    capsys.readouterr()
    assert said(lambda: None) == ["STRAY note.txt"]


CHAIN_ENTRY = """[[entry]]
name = "read_and_round"
spec_id = "Q.img_stack"
claim_kind = "error_budget"
slide = "flat100_gray8"
slide_sha256 = "00"
reader = "none"
d0 = "0"
kind = ["other", "round"]
e_source = ["measured", "proved"]
e = ["1", "1/2"]
L = ["1", "3"]
kernel = [[], ["-1/2", "2", "-1/2"]]
M = "2"
t = "5"
scope = "listed_inputs"
source = "constructed (synthetic slide)"
citation_status = "constructed"
stages = ["read, L 1", "sharpen and round, L 3"]
clamp = false
width = 8
claim = "a chain"
assumptions = "none"
scope_text = "this slide only"
checked_by = "check_imaging_specs.py"
expected_verdict = "pass"
"""
GRID_ENTRY = """[[entry]]
name = "edges"
spec_id = "Q.img_grid"
W = 70
H = 45
x0 = [0, 16, 32, 48, 64]
x1 = [16, 32, 48, 64, 70]
y0 = [0, 16, 32]
y1 = [16, 32, 45]
lw = [35]
lh = [23]
fx = ["2"]
fy = ["45/23"]
source = "constructed (synthetic slide)"
citation_status = "constructed"
claim = "a grid"
assumptions = "none"
scope_text = "this grid only"
"""


def test_the_second_source_of_entries_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gen, "ENTRIES", tmp_path / "entries.toml")
    before = gen.files()
    (tmp_path / "entries.toml").write_text(CHAIN_ENTRY + GRID_ENTRY, encoding="utf-8")
    after = gen.files()
    assert before == {p: t for p, t in after.items() if p in before}
    new = {p.name: t for p, t in after.items() if p not in before}
    assert set(new) == {"read_and_round.json", "read_and_round.meta.toml", "edges.json", "edges.meta.toml"}
    data = json.loads(new["read_and_round.json"])["data"]
    assert (data["n"], data["U"], data["dominant"], data["verdict"], data["kernel"][0]) == (2, "7/2", 0, "pass", [])
    assert json.loads(new["edges.json"])["data"]["fy"] == ["45/23"]
    side = gen.toml_loads(new["read_and_round.meta.toml"])
    assert list(side) == ["spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected",
                          "expected_verdict", "claim_kind", "slide", "slide_sha256", "reader", "stages", "clamp", "width",
                          "checked_by"]
    assert (side["scope"], side["clamp"], side["width"], side["stages"][1]) == ("this slide only", False, 8, "sharpen and round, L 3")
    assert list(gen.toml_loads(new["edges.meta.toml"])) == ["spec_id", "source", "citation_status", "assumptions", "claim",
                                                             "scope", "expected"]


@pytest.mark.parametrize("old,new,said", [
    ('e = ["1", "1/2"]\n', 'e = ["0", "1/2"]\n', "read_and_round: no certificate for this chain: measured_exceeds_bound"),
    ('"listed_inputs"', '"all_inputs"', "read_and_round: no certificate for this chain: scope_exceeds_evidence"),
    ('L = ["1", "3"]', 'L = ["1", "2"]', "read_and_round: no certificate for this chain: factor_understated"),
    ('expected_verdict = "pass"', 'expected_verdict = "fail"', "read_and_round: the verdict is pass, the entry expects fail"),
    ('kind = ["other", "round"]', 'kind = ["other"]', "read_and_round: zip"),
    ('fy = ["45/23"]', 'fy = ["2"]', "edges: level_factor_mismatch: level 0 has fy = 2, not 45/23"),
    ("x0 = [0, 16,", "x0 = [0, 15,", "edges: tile_overlap: tile column 1 starts at 15"),
    ("H = 45\n", "", "edges: 'H'"),
    ('name = "edges"', 'name = "stack_pass"', "stack_pass: the name is used twice"),
], ids=["reader's error left out", "scope", "factor", "verdict", "one kind missing", "row factor", "overlap", "no height",
        "name taken"])
def test_a_wrong_entry_stops_the_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str,
                                           said: str) -> None:
    text = CHAIN_ENTRY + GRID_ENTRY
    assert text.count(old) == 1
    (tmp_path / "entries.toml").write_text(text.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(gen, "ENTRIES", tmp_path / "entries.toml")
    with pytest.raises(SystemExit) as e:
        gen.files()
    assert str(e.value).startswith(said)


# ------------------------------------------------------------------------------------------- the planted faults

def test_the_faults_are_the_ones_of_the_work_order() -> None:
    reasons = {str(f["id"]): str(f["reason_recheck"]) for f in MATH}
    assert reasons == {
        "stack_swapped_order": "bound_mismatch", "stack_last_stage_dropped": "bound_mismatch",
        "stack_factor_understated": "factor_understated", "stack_round_without_error": "rounding_error_understated",
        "stack_scope_exceeds_evidence": "scope_exceeds_evidence", "stack_proved_without_theorem": "source_not_supported",
        "stack_measured_exceeds_bound": "measured_exceeds_bound", "stack_dominant_wrong": "dominant_mismatch",
        "stack_dominant_not_first": "dominant_mismatch", "stack_tie_claimed_pass": "verdict_mismatch",
        "stack_tie_claimed_fail": "verdict_mismatch", "grid_gap": "tile_gap", "grid_overlap": "tile_overlap",
        "grid_empty_column": "tile_empty", "grid_end_short": "grid_end_mismatch", "grid_row_overlap": "tile_overlap",
        "grid_factor_rounded": "level_factor_mismatch", "grid_row_factor": "level_factor_mismatch"}
    assert {str(f["reason_recheck"]) for f in FORM} == {"malformed"} and len(FORM) == 8


@pytest.mark.parametrize("fault", FAULT_ROWS, ids=ids(FAULT_ROWS))
def test_a_planted_fault_is_refused_for_its_reason(fault: dict[str, Any]) -> None:
    cert = WRONG[fault["id"]]
    schema.validate(cert)                       # re-hashed: what is wrong is the claim, not the fingerprint
    why = script.recheck(cert)
    assert why is not None and why.startswith(f"{fault['reason_recheck']}: ")
    said = decoder_says(cert)
    if "schema" in fault["refused_by"]:
        assert said is not None and fault["reason_schema"] in said
    else:
        assert said is None                     # the numbers are wrong, not the form: the kernel must see them


def test_the_script_plants_the_same_faults() -> None:
    """Its literal table and the files of python/faults/imaging hold the same data under the same names."""
    planted = {f"{stem.split('_')[0]}_{name}": (want, script.corrupt(GENUINE[stem], change)["data"])
               for stem, name, want, change in script.PLANTED}
    assert planted == {str(f["id"]): (f["reason_recheck"], WRONG[f["id"]]["data"]) for f in FAULT_ROWS}


def test_the_verdict_reason_is_worded_as_the_fixtures_expect() -> None:
    assert script.recheck(WRONG["stack_tie_claimed_pass"]) == "verdict_mismatch: reported 'pass', decided 'abstain'"


# ------------------------------------------------------------------------------------------- the re-check script

def script_with(*changes: tuple[str, str]) -> ModuleType:
    """The script with each first text, which stands in it once, replaced by the second."""
    text = SCRIPT.read_text(encoding="utf-8")
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    mod = ModuleType("check_imaging_specs_changed")
    mod.__file__ = str(SCRIPT)
    exec(compile(text, str(SCRIPT), "exec", dont_inherit=True), mod.__dict__)
    return mod


def outcome(mod: ModuleType, capsys: pytest.CaptureFixture[str], *args: Path) -> tuple[object, str]:
    before, sys.argv = sys.argv, [str(SCRIPT), *map(str, args)]
    capsys.readouterr()
    try:
        with pytest.raises(SystemExit) as e:
            mod.main()
    finally:
        sys.argv = before
    return e.value.code, capsys.readouterr().out


def test_the_script_passes_and_counts_the_same_twice(capsys: pytest.CaptureFixture[str]) -> None:
    first, second = (outcome(script_with(), capsys) for _ in range(2))
    assert first == second and first[0] == 0
    assert re.fullmatch(r"PASS=\d+ FAIL=0\n", first[1])


def test_the_script_reads_single_certificates(capsys: pytest.CaptureFixture[str]) -> None:
    assert outcome(script_with(), capsys, CORPUS / "stack_pass.json", CORPUS / "grid_small.json") == (0, "PASS=2 FAIL=0\n")
    code, out = outcome(script_with(), capsys, FAULTS / "grid_gap.json", CORPUS / "grid_small.json")
    assert code == 1 and out.startswith("FAIL: imaging certificate grid_gap.json: tile_gap: ") and out.endswith("PASS=1 FAIL=1\n")
    assert script.recheck({"spec_id": "Q.det", "data": {}}) == "out_of_scope: not an imaging certificate"
    assert script.recheck([]) == "out_of_scope: not an imaging certificate"


# (condition of python/faults/conditions.toml, the change that takes it out, the faults that then pass)
CONDITIONS: list[tuple[str, tuple[str, str], set[str]]] = [
    ("bound_exact", ("    if total != upper:\n", "    if False:\n"), {"stack_swapped_order", "stack_last_stage_dropped"}),
    ("factor_covers_kernel", ("        if w and sum(map(abs, w)) > factor:\n", "        if False:\n"), {"stack_factor_understated"}),
    ("rounding_covered", (" and e < HALF:\n", " and False:\n"), {"stack_round_without_error"}),
    ("scope_covered", ('    if scope == "all_inputs" and "measured" in source:\n', "    if False:\n"), {"stack_scope_exceeds_evidence"}),
    ("source_supported", ("        if label not in LABELS:\n", "        if False:\n"), {"stack_proved_without_theorem"}),
    ("measured_within_bound", ("    if measured > upper:\n", "    if False:\n"), {"stack_measured_exceeds_bound"}),
    ("dominant_first_largest", ("    if dominant != first:\n", "    if False:\n"), {"stack_dominant_wrong", "stack_dominant_not_first"}),
    ("verdict_matches", ("    if verdict != decided:\n", "    if False:\n"), {"stack_tie_claimed_pass", "stack_tie_claimed_fail"}),
    ("x_partition", ('(("tile column", "W", "x0", "x1"), ("tile row", "H", "y0", "y1"))', '(("tile row", "H", "y0", "y1"),)'), {"grid_gap", "grid_overlap", "grid_empty_column", "grid_end_short"}),
    ("y_partition", (', ("tile row", "H", "y0", "y1")):', ",):"), {"grid_row_overlap"}),
    ("x_factor", ('(("fx", "W", "lw"), ("fy", "H", "lh"))', '(("fy", "H", "lh"),)'), {"grid_factor_rounded"}),
    ("y_factor", (', ("fy", "H", "lh")):', ",):"), {"grid_row_factor"}),
]


@pytest.mark.parametrize("change,passing", [c[1:] for c in CONDITIONS], ids=[c[0] for c in CONDITIONS])
def test_without_one_condition_exactly_its_faults_pass(change: tuple[str, str], passing: set[str]) -> None:
    weak = script_with(change)
    assert {n for n, c in WRONG.items() if weak.recheck(c) is None} == passing
    assert all(weak.recheck(c) is None for c in GENUINE.values())


def test_the_table_takes_out_the_condition_of_every_fault() -> None:
    assert sorted(n for _, _, names in CONDITIONS for n in names) == sorted(ids(MATH))


@pytest.mark.parametrize("change,seen", [
    (("e * prod(factors[i + 1:])", "e * prod(factors[i + 2:])"), "checkStack_sound"),
    (('"round": HALF,', '"round": Fr(0),'), "checkStack_sound"),
    (("sum(map(abs, weights), Fr(0))", "abs(sum(weights, Fr(0)))"), "checkStack_sound"),
    (("(1 if mark < size else 0)", "1"), "chainOK"),
    ((" and all(s < t for s, t in zip(starts, ends)) and list", " and list"), "chainOK"),
    (("worst == 2,", "worst == 3,"), "the largest error of the real chain is 2"),
    (('"measured_exceeds_bound", {"M": "5",', '"measured_exceeds_bound", {"M": "4",'), "planted fault stack_pass/measured_exceeds_bound"),
], ids=["a factor left out", "free rounding", "signed weights", "beyond the end", "empty cells", "another M", "no fault"])
def test_a_changed_script_reports_it(change: tuple[str, str], seen: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = outcome(script_with(change), capsys)
    assert code == 1 and f"FAIL: {seen}" in out


# ------------------------------------------------------------------------------------------- one form for both Python routes

def stack_with(**change: object) -> dict[str, Any]:
    return script.corrupt(GENUINE["stack_pass"], change)


def grid_with(**change: object) -> dict[str, Any]:
    return script.corrupt(GENUINE["grid_small"], change)


def chain_of(n: int, weights: int) -> dict[str, Any]:
    """n stages, the first one with `weights` weights, the others with one."""
    return chain_with([weights, *[1] * (n - 1)][:n])


def chain_with(sizes: list[int], equal: bool = False) -> dict[str, Any]:
    """Rounding stages; stage i has sizes[i] weights, fractions with the denominator 256 and none of them 0, whose absolute
    values add up to its factor; with `equal` each stage is the plain mean of its pixels. The kinds of weights cost Lean
    different amounts: weights of 0 are read faster, and written without their type 400 weights of changing sign were read
    within its default limit where 188 positive ones were not. So the limit is tested with both."""
    kernel = [[Fraction(1, size) if equal else Fraction((j % 9 + 1) * (-1) ** j, 256) for j in range(size)] for size in sizes]
    factors = [sum(map(abs, k), Fraction(0)) for k in kernel]
    parts = [Fraction(1, 2) * prod(factors[i + 1:]) for i in range(len(sizes))]
    n, bound = len(sizes), sum(parts, Fraction(0))
    return stack_with(n=n, kind=["round"] * n, e_source=["proved"] * n, e=["1/2"] * n, L=list(map(str, factors)),
                      kernel=[[str(w) for w in k] for k in kernel], U=str(bound), M="0", t=str(bound + 1),
                      dominant=parts.index(max(parts)) if parts else 0)


def cut_of(columns: int, levels: int) -> dict[str, Any]:
    return grid_with(W=columns, H=1, x0=[*range(columns)], x1=[*range(1, columns + 1)], y0=[0], y1=[1],
                     lw=[1] * levels, lh=[1] * levels, fx=[str(columns)] * levels, fy=["1"] * levels)


OUT_OF_ORDER = [grid_with(x0=[4, 0, 8], x1=[8, 4, 10]), grid_with(y0=[4, 0], y1=[7, 4])]     # every tile once


def without(cert: dict[str, Any], key: str) -> dict[str, Any]:
    c = copy.deepcopy(cert)
    del c["data"][key]
    return c


LARGEST = 2 ** 53 - 1
# the most weights, 400 in all: in one stage, in 4, in 20 and spread over as many stages as there may be
MOST = [[400], [100] * 4, [20] * 20, [7] * 16 + [6] * 48]
NO_WEIGHTS: list[list[str]] = [[], [], []]
WELL_FORMED = {
    "64 stages": chain_of(64, 1), **{f"{sum(s)} weights in {len(s)} stages": chain_with(s) for s in MOST},
    **{f"{sum(s)} equal weights in {len(s)} stages": chain_with(s, equal=True) for s in MOST},
    "4096 columns": cut_of(4096, 0),
    "32 levels": cut_of(1, 32), "no level": cut_of(3, 0),
    "largest size": grid_with(W=LARGEST, x0=[0], x1=[LARGEST], lw=[LARGEST], fx=["1"]),
    "no weights": stack_with(kernel=NO_WEIGHTS),
}
MALFORMED = {
    "no stage": chain_of(0, 1), "65 stages": chain_of(65, 1), **{f"{sum(s) + 1} weights in {len(s)} stages": chain_with([*s[:-1], s[-1] + 1]) for s in MOST},
    "n too small": stack_with(n=2),
    "n as text": stack_with(n="3"), "n true": chain_of(1, 1) | {"data": {**chain_of(1, 1)["data"], "n": True}},
    "a stage more": stack_with(L=["1", "3", "1", "1"]), "weights no list": stack_with(kernel=["1", ["1"], ["1"]]),
    "kind no text": stack_with(kind=[1, "round", "round"]), "source unknown": stack_with(e_source=["guessed", "proved", "proved"]),
    "scope unknown": stack_with(scope="everywhere"), "verdict unknown": stack_with(verdict="Pass"),
    "verdict null": stack_with(verdict=None), "dominant 64": stack_with(dominant=64), "dominant -1": stack_with(dominant=-1),
    "d0 negative": stack_with(d0="-1"), "L negative": stack_with(L=["1", "-3", "1"]), "U negative": stack_with(U="-4"),
    "M negative": stack_with(M="-2"), "t negative": stack_with(t="-5"), "t number": stack_with(t=5),
    "t decimal": stack_with(t="5.0"), "t padded": stack_with(t=" 5"), "t with sign": stack_with(t="+5"),
    "t -0": stack_with(t="-0"), "t over 0": stack_with(t="5/0"), "t 05": stack_with(t="05"), "t 5/1": stack_with(t="5/1"),
    "t in other digits": stack_with(t="\u0665"), "weight not reduced": stack_with(kernel=[["2/2"], [], []]),
    "chain without a scope": without(GENUINE["stack_pass"], "scope"), "chain with a note": stack_with(note="1"),
    "4097 columns": cut_of(4097, 0), "33 levels": cut_of(1, 33), "no columns": grid_with(x0=[], x1=[]),
    "W 0": grid_with(W=0), "H 0": grid_with(H=0), "size too large": grid_with(W=LARGEST + 1), "W as text": grid_with(W="10"),
    "start negative": grid_with(x0=[-1, 4, 8]), "end too large": grid_with(x1=[4, 8, LARGEST + 1]),
    "column without a start": grid_with(x0=[0, 4]), "level height 0": grid_with(lh=[0]), "level without a height": grid_with(lh=[]),
    "level without a factor": grid_with(fy=[]), "factor number": grid_with(fx=[2]),
    "grid without rows": without(GENUINE["grid_small"], "y0"), "grid with a note": grid_with(note="1"),
}


def rehashed(cert: dict[str, Any]) -> dict[str, Any]:
    """The certificate with the hash of its own data: with the old one every route refuses it before it reads a number."""
    return schema.make(cert["spec_id"], cert["field"], cert["data"])


@pytest.mark.parametrize("name", [n for n in {**WELL_FORMED, **MALFORMED} if "weights in" in n])
def test_the_limit_on_the_weights_is_what_the_whole_route_reads(name: str) -> None:
    if name in WELL_FORMED:
        assert "checkStack" in emit.emit(rehashed(WELL_FORMED[name]))[0]
    else:
        with pytest.raises(schema.SchemaError, match="^kernel holds more than 400 weights$"):
            emit.emit(rehashed(MALFORMED[name]))


@pytest.mark.parametrize("name", WELL_FORMED)
def test_both_python_routes_accept_the_limits(name: str) -> None:
    assert decoder_says(WELL_FORMED[name]) is None and script.recheck(WELL_FORMED[name]) is None


@pytest.mark.parametrize("name", MALFORMED)
def test_both_python_routes_refuse_a_wrong_form(name: str) -> None:
    why = script.recheck(MALFORMED[name])
    assert decoder_says(MALFORMED[name]) is not None and why is not None and why.startswith("malformed: ")


@pytest.mark.parametrize("sizes", MOST, ids=[f"{len(s)} stages" for s in MOST])
def test_one_weight_too_many_has_one_name(sizes: list[int]) -> None:
    cert = chain_with([sizes[0] + 1, *sizes[1:]])
    assert decoder_says(cert) == "kernel holds more than 400 weights"
    assert script.recheck(cert) == "malformed: kernel holds more than 400 weights"


@pytest.mark.parametrize("cert,reason", [
    (stack_with(dominant=3), "dominant_mismatch"),                      # no such stage
    (stack_with(dominant=63), "dominant_mismatch"),
    (OUT_OF_ORDER[0], "tile_gap"),
    (grid_with(x1=[4, 8, 11]), "grid_end_mismatch"),
    (grid_with(x0=[0, 4, 8, 10], x1=[4, 8, 10, 10]), "tile_empty"),
    (grid_with(x0=[0, 6, 4], x1=[6, 4, 10]), "tile_empty"),             # counted alone, every column once
    (grid_with(fx=["-2"]), "level_factor_mismatch"),
    (stack_with(kernel=[[], ["-1/2", "2", "-1/2"], []], t="9/2", verdict="abstain"), "verdict_mismatch"),
], ids=["dominant 3", "dominant 63", "out of order", "too long", "empty at the end", "backwards", "negative factor", "no weights"])
def test_a_wrong_value_is_left_to_the_kernel(cert: dict[str, Any], reason: str) -> None:
    why = script.recheck(cert)
    assert decoder_says(cert) is None and why is not None and why.startswith(f"{reason}: ")


def test_a_chain_starts_exact_and_speaks_of_all_inputs_if_nothing_else_is_said() -> None:
    stage = imaging.Stage("other", "declared", Fraction(1), Fraction(2), ())
    d = specs_imaging.QImgStack.produce([stage], Fraction(0), Fraction(5))
    assert (d["d0"], d["scope"], d["U"], d["verdict"]) == ("0", "all_inputs", "1", "pass")


@pytest.mark.parametrize("source", ["proved", "declared", "measured"])
@pytest.mark.parametrize("kind", ["exact", "round", "other"])
def test_each_kind_of_stage_has_its_sources(kind: str, source: str) -> None:
    """All nine pairs, about the listed inputs only, so that no other condition refuses one of them."""
    cert = stack_with(kind=[kind, "round", "round"], e_source=[source, "proved", "proved"], scope="listed_inputs")
    why = script.recheck(cert)
    assert decoder_says(cert) is None
    if (kind, source) in {("exact", "proved"), ("round", "proved"), ("round", "measured"), ("other", "declared"), ("other", "measured")}:
        assert why is None
    else:
        assert why == f"source_not_supported: stage 0 of kind {kind} with an error called {source}"


# ------------------------------------------------------------------------------------------- the text of the modules and its pin

def load_readers(module: str) -> ModuleType:
    """A copy of tests/test_image_dynamics.py of its own, whose readers of the module's text (`lean_text`, `swapped`) read
    this module."""
    path = Path(__file__).resolve().with_name("test_image_dynamics.py")
    spec = importlib.util.spec_from_file_location(f"pin_readers_for_imaging_{module.lower()}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    setattr(mod, "LEAN", ROOT / "lean" / "Custodes" / "Imaging" / f"{module}.lean")
    return mod


PIN = {m: load_readers(m) for m in MODULES}
needs_mathlib: pytest.MarkDecorator = PIN["Verdict"].needs_mathlib
STANDARD: set[str] = PIN["Verdict"].STANDARD


def statements(source: str) -> list[str]:
    """The shared reader ends a theorem at the first `:=`. That of a changed entry, `{ demo with t := 4 }`, is no end: it is
    read as another sign and put back."""
    assert "≔" not in source
    text = re.sub(r"\{ \w+ with [^{}]*\}", lambda m: m[0].replace(":=", "≔"), source)
    return [x.replace("≔", ":=") for x in PIN["Verdict"].source_statements(text)]


def text_lines(module: str, source: str) -> list[str]:
    """The lines of the text pin for one module, each with the module's name in front."""
    return [f"{module}: {x}" for x in (*statements(source), PIN[module].code_line(source))]


def pinned(path: Path, module: str) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith(f"{module}: ")]


def differences(now: list[str], pin: list[str]) -> dict[str, list[str]]:
    return {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


@pytest.mark.parametrize("module", MODULES)
def test_every_statement_in_the_text_is_the_pinned_one(module: str) -> None:
    now, pin = text_lines(module, PIN[module].lean_text()), pinned(SOURCE_PIN, module)
    assert f"{module}: namespace Custodes.Imaging" in now
    assert now == pin, differences(now, pin)


def test_the_pins_hold_nothing_else() -> None:
    for path in (SOURCE_PIN, ELABORATED_PIN):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines == [x for m in MODULES for x in pinned(path, m)]


@pytest.mark.parametrize("module", MODULES)
def test_a_theorem_is_pinned_up_to_its_proof(module: str) -> None:
    """In the text without comments, `:=` and a proof stand behind every pinned theorem, and all its brackets are closed: no
    theorem is cut at an inner `:=`."""
    text = re.sub(r"\s+", " ", PIN[module].without_comments(PIN[module].lean_text()))
    theorems = [x.removeprefix(f"{module}: ") for x in pinned(SOURCE_PIN, module) if x.startswith(f"{module}: theorem ")]
    assert theorems
    for x in theorems:
        assert f"{x} := " in text and all(x.count(a) == x.count(b) for a, b in ("()", "[]", "{}", "⟨⟩")), x


NAMED = r"^\w+: (?:noncomputable )?(?:theorem|def|abbrev|structure|inductive) ([\w.]+)"


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.match(NAMED, x))]


@pytest.mark.parametrize("module,count", [("Verdict", 41), ("Grid", 13), ("Tile", 5)])
def test_the_two_pins_name_the_same_declarations(module: str, count: int) -> None:
    text = stated_names(pinned(SOURCE_PIN, module))
    assert len(text) == len(set(text)) == count
    lines = [x.removeprefix(f"{module}: ").replace("Custodes.Imaging.", "", 1).split()[:2] for x in pinned(ELABORATED_PIN, module)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert set(text) <= lean
    # what Lean makes for a type by itself (constructor, fields, recursors), and the equation of a recursive definition
    types = [m[1] for x in pinned(SOURCE_PIN, module) if (m := re.match(r"\w+: (?:structure|inductive) (\w+)", x))]
    made = {n for n in lean - set(text) if n.split(".")[0] not in types and not n.startswith("inst")}
    assert made == ({"chainOK.eq_def"} if module == "Grid" else set())
    assert lean <= {name for kind, name in lines if kind == "explicit"}


@pytest.mark.parametrize("module", MODULES)
def test_the_text_has_no_open_proof_and_no_quotation_mark(module: str) -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN[module].lean_text())


# (module, label, the declarations whose pins must differ, the changes): other statements with their proofs repaired. Lean
# accepts each module with all of its changes at once and with the standard axioms (a lean_kernel test below), so only the
# pins tell. In most of them the changed statement says less.
CHANGED: list[tuple[str, str, list[str], list[tuple[str, str]]]] = [
    ("Verdict", "clamps that keep 0", ["Stage.Obeys"], [
        ("(∀ r q, |φ r - φ q| ≤ |r - q|) ∧\n", "(∀ r q, |φ r - φ q| ≤ |r - q|) ∧ φ 0 = 0 ∧\n"),
        ("obtain ⟨h, φ, hi, hφ, hf,", "obtain ⟨h, φ, hi, hφ, _, hf,"), ("fun r q => le_rfl, rfl,\n", "fun r q => le_rfl, rfl, rfl,\n")]),
    ("Verdict", "runs that start alike", ["Run"], [
        ("  start : dist (y 0) (x 0) ≤ d₀\n", "  start : y 0 = x 0 ∧ 0 ≤ d₀\n"),
        ("(hl ▸ hi)) hrun.start\n", "(hl ▸ hi)) (by rw [hrun.start.1, dist_self]; exact hrun.start.2)\n"),
        ("  · rw [dist_self]; exact_mod_cast hb.1.1.1.2\n", "  · exact ⟨rfl, by exact_mod_cast hb.1.1.1.2⟩\n")]),
    ("Verdict", "at most the sum", ["bound_eq_terms"], [
        ("s.length =\n      d₀ * (s.map", "s.length ≤\n      d₀ * (s.map"), ("termQ s i := by\n", "termQ s i := by\n  apply le_of_eq\n")]),
    ("Verdict", "up to the budget", ["StackClaim"], [
        ("(x c.stages.length) < (c.t : ℝ)) ∧\n", "(x c.stages.length) ≤ (c.t : ℝ)) ∧\n"),
        ("fun hp => hU.trans_lt (by exact_mod_cast hv1 hp)", "fun hp => (hU.trans_lt (by exact_mod_cast hv1 hp)).le")]),
    ("Verdict", "only budgets above 0", ["checkStack"], [("decide (0 ≤ c.t)", "decide (0 < c.t)")]),
    ("Verdict", "images without samples", ["checkStack_inhabited"], [
        ("      (∀ i, 0 < m i) ∧ (∀ i (hi", "      (∀ i (hi"), ("fun _ => 0, fun _ => 0, fun _ => one_pos, fun i hi", "fun _ => 0, fun _ => 0, fun i hi")]),
    ("Verdict", "sound for passes only", ["checkStack_sound"], [
        ("(h : checkStack c = true) : StackClaim c", "(h : checkStack c = true) (_hp : c.verdict = .pass) : StackClaim c")]),
    ("Verdict", "a larger budget", ["demo"], [("  4, 2, 5, 0, .allInputs, .pass⟩\n", "  4, 2, 6, 0, .allInputs, .pass⟩\n")]),
    ("Verdict", "refused for its budget", ["demo_tie_refused"], [
        ("theorem demo_tie_refused : checkStack { demo with t := 4 }", "theorem demo_tie_refused : checkStack { demo with t := 3 }")]),
    ("Verdict", "refused for its bound", ["stack_scope_exceeds_evidence_refused"], [
        ("checkStack { demo with stages := [⟨.otherStage, .measured, 1, 1, [1]⟩", "checkStack { demo with stages := [⟨.otherStage, .measured, 2, 1, [1]⟩")]),
    ("Grid", "nonempty images", ["chainOK_complete"], [("(haw : a ≤ w)\n", "(haw : a ≤ w) (_h0 : 0 < w)\n"),
                                                        ("(hp : ∀ p, a ≤ p → p < w → ∃ z ∈ cs, z.1 ≤ p ∧ p < z.2) : chainOK a w cs = true := by\n",
                                                         "(hp : ∀ p, a ≤ p → p < w → ∃ z ∈ cs, z.1 ≤ p ∧ p < z.2) : chainOK a w cs = true := by\n  clear _h0\n")]),
    ("Grid", "positions left out", ["GridClaim"], [
        ("(∀ z ∈ c.xs, z.1 < z.2 ∧ z.2 ≤ c.W) ∧ (∀ z ∈ c.ys, z.1 < z.2 ∧ z.2 ≤ c.H) ∧\n", "(∀ z ∈ c.xs, z.1 < z.2 ∧ z.2 ≤ c.W) ∧\n"),
        ("fun z hz => (hx2 z hz).2, fun z hz => (hy2 z hz).2, fun l", "fun z hz => (hx2 z hz).2, fun l")]),
    ("Grid", "sound for one level", ["checkGrid_sound"], [
        ("(h : checkGrid c = true) : GridClaim c", "(h : checkGrid c = true) (_h1 : c.levels.length = 1) : GridClaim c")]),
    ("Grid", "at least as large", ["level_comp"], [(" = (W : ℚ) / (b : ℚ) := by\n", " ≤ (W : ℚ) / (b : ℚ) := by\n  apply le_of_eq\n")]),
    ("Grid", "less than a pixel", ["level_drift"], [("* 24999 = 24999 / 25000", "* 24999 < 1")]),
    ("Grid", "another gap", ["demoGrid_gap_refused"], [("[(0, 4), (5, 8), (8, 10)]", "[(0, 4), (4, 8), (9, 10)]")]),
    ("Tile", "only its length", ["checkTile_sound"], [
        ("u.length = n ∧ v.length = n ∧ ∀ i : ℕ, u[i]? = v[i]? := by\n", "u.length = n ∧ v.length = n := by\n"), ("⟨h1, h1, fun _ => rfl⟩", "⟨h1, h1⟩")]),
    ("Tile", "whole numbers only", ["image_eq_of_tiles"], [("{α : Type*} (u v : Fin W → Fin H → α)", "(u v : Fin W → Fin H → ℕ)")]),
    ("Tile", "a shorter tile", ["tile_changed_refused"], [("(List.range 15 ++ [16])", "(List.range 15)")]),
]


@pytest.mark.parametrize("module,names,changes", [(m, n, c) for m, _, n, c in CHANGED], ids=[f"{m}: {x}" for m, x, _, _ in CHANGED])
def test_another_statement_is_seen_in_the_text(module: str, names: list[str], changes: list[tuple[str, str]]) -> None:
    now = text_lines(module, PIN[module].swapped(*changes))
    assert stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in now]) == names


# (module, a text in it, what it becomes, the declaration that states it): changes that make a definition wrong or weaker
@pytest.mark.parametrize("module,old,new,name", [
    ("Verdict", "if U < t then .pass", "if U ≤ t then .pass", "verdictQ"),
    ("Verdict", "else if t < M then .fail", "else if t ≤ M then .fail", "verdictQ"),
    ("Verdict", "(decide (c.scope = .listedInputs) || c.stages.all (fun s => decide (s.src ≠ .measured))) &&\n", "", "checkStack"),
    ("Verdict", " && c.stages.all Stage.ok &&\n", " &&\n", "checkStack"),
    ("Verdict", ".sum ≤ 400)", ".sum ≤ 401)", "checkStack"),
    ("Verdict", " && decide (c.M ≤ c.U) &&\n", " &&\n", "checkStack"),
    ("Verdict", "      | .otherStage, .declared => true\n", "      | .otherStage, _ => true\n", "Stage.ok"),
    ("Verdict", "decide (1 / 2 ≤ s.e)", "decide (0 ≤ s.e)", "Stage.ok"),
    ("Verdict", "(s.kernel.isEmpty || checkFactor s.kernel s.L)", "true", "Stage.ok"),
    ("Verdict", "((s.drop (i + 1)).map Stage.L).prod", "((s.drop i).map Stage.L).prod", "termQ"),
    ("Verdict", "≤ 1 / 2) ∧ g = fun", "≤ 0) ∧ g = fun", "Stage.Obeys"),
    ("Verdict", "    (s.src = .declared → ∀ v, dist (g v) (f v) ≤ (s.e : ℝ)) ∧\n", "", "Stage.Obeys"),
    ("Verdict", "(s.kernel ≠ [] → ∃ (σ", "(s.kernel = [] → ∃ (σ", "Stage.Ideal"),
    ("Verdict", "  actual : ∀ i < n, y (i + 1) = g i (y i)", "  actual : ∀ i < n, y (i + 1) = f i (y i)", "Run"),
    ("Verdict", "abbrev Img (m : ℕ) := Fin m → ℝ", "abbrev Img (m : ℕ) := Fin m → ℚ", "Img"),
    ("Verdict", "  dominant : ℕ\n", "  dominant : ℤ\n", "StackCert"),
    ("Verdict", "  c.M ≤ c.U ∧ (c.verdict", "  (c.verdict", "StackClaim"),
    ("Grid", "decide (s = a) && decide (s < t)", "decide (s = a)", "chainOK"),
    ("Grid", "| a, w, [] => decide (a = w)", "| a, w, [] => decide (a ≤ w)", "chainOK"),
    ("Grid", " ∧ l.fy * (l.h : ℚ) = (c.H : ℚ)))\n", "))\n", "checkGrid"),
    ("Grid", "∃! ij : Fin", "∃ ij : Fin", "GridClaim"),
    ("Tile", " && decide (u = v)", "", "checkTile"),
])
def test_a_wrong_definition_is_seen_in_the_text(module: str, old: str, new: str, name: str) -> None:
    now = text_lines(module, PIN[module].swapped((old, new)))
    assert stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the modules compile

def lean_run(path: Path) -> tuple[int, str]:
    r = subprocess.run(["lake", "env", "lean", str(path)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def axioms_in(out: str) -> dict[str, set[str]]:
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.Imaging\.([\w.]+)' depends on axioms: \[([^\]]*)\]", out)}
    return found | {n: set() for n in re.findall(r"'Custodes\.Imaging\.([\w.]+)' does not depend on any axioms", out)}


def by_lean(module: str, source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (its .olean is not used, those of its imports are). Returns Lean's exit
    code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem ([\w.]+)", source, re.M)
    path = tmp_path / f"{module}Copy.lean"
    path.write_text(source + "".join(f"\n#print axioms Custodes.Imaging.{n}" for n in names) + str(PIN["Verdict"].PRINT_STATEMENTS), encoding="utf-8")
    code, out = lean_run(path)
    axioms = axioms_in(out)
    assert set(axioms) == set(names) and len(names) == len(set(names)) > 0, out
    return code, axioms, [f"{module}: {x}" for x in re.findall(r"^STATED (.*)$", out, re.M)], out


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_the_lean_module_compiles_with_standard_axioms_only(module: str, tmp_path: Path) -> None:
    code, axioms, stated, out = by_lean(module, PIN[module].lean_text(), tmp_path)
    assert code == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - STANDARD) for n, a in axioms.items() if a - STANDARD} == {}, out
    assert stated == pinned(ELABORATED_PIN, module), differences(stated, pinned(ELABORATED_PIN, module))


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_other_statements_that_lean_accepts_are_caught(module: str, tmp_path: Path) -> None:
    """Every row of CHANGED for the module at once: Lean accepts it with the standard axioms, and both pins name each change."""
    rows = [(names, changes) for m, _, names, changes in CHANGED if m == module]
    src = PIN[module].swapped(*(change for _, changes in rows for change in changes))
    code, axioms, stated, out = by_lean(module, src, tmp_path)
    assert code == 0 and all(a <= STANDARD for a in axioms.values()), out
    names = sorted(n for row, _ in rows for n in row)
    gone = {x.split()[2].removeprefix("Custodes.Imaging.") for x in pinned(ELABORATED_PIN, module) if x not in stated}
    text = stated_names(pinned(SOURCE_PIN, module))
    # each line that differs belongs to a changed declaration, as itself, as a side proof of it, or as what Lean makes for a
    # structure: a changed field of `Run` shows in `Run.mk` and `Run.start`, not in the line of `Run`
    assert {next(t for t in sorted(text, key=len, reverse=True) if n == t or n.startswith(f"{t}.")) for n in gone} == set(names), out
    assert sorted(stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in text_lines(module, src)])) == names


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The end of the main proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    src = PIN["Verdict"].swapped(("  exact lt_of_lt_of_le (by exact_mod_cast hv2 hp) hM\n", "  sorry\n"))
    code, axioms, _, out = by_lean("Verdict", src, tmp_path)
    assert code == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"checkStack_sound"}, out


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> None:
    """The import header of the two kinds, which the wiring step writes into emit.IMPORTS."""
    for spec_id, module in (("Q.img_stack", "Verdict"), ("Q.img_grid", "Grid")):
        monkeypatch.setitem(emit.IMPORTS, spec_id, ("Custodes.Matrix.Transport", f"Custodes.Imaging.{module}"))


@pytest.mark.usefixtures("wired")
def test_the_emitted_text() -> None:
    src, name = emit.emit(GENUINE["stack_listed"])
    assert "import Custodes.Matrix.Transport\nimport Custodes.Imaging.Verdict\n" in src and name in f"{src.split('namespace ')[1].split()[0]}.result"
    body = src[src.index("def c "):src.index("\nend ")]
    assert body == (
        "def c : Custodes.Imaging.StackCert := ⟨0, [⟨.otherStage, .measured, 1, 1, [(1 : ℚ)]⟩, "
        "⟨.roundStage, .proved, 1/2, 3, [(-1/2 : ℚ), (2 : ℚ), (-1/2 : ℚ)]⟩, ⟨.roundStage, .proved, 1/2, 1, [(1/4 : ℚ), (1/2 : ℚ), (1/4 : ℚ)]⟩], "
        "4, 2, 5, 0, .listedInputs, .pass⟩\n\n"
        "theorem cert : Custodes.Imaging.checkStack c = true := by decide +kernel\n\n"
        "theorem result : Custodes.Imaging.StackClaim c :=\n  Custodes.Imaging.checkStack_sound cert\n")
    src, _ = emit.emit(GENUINE["grid_small"])
    assert src[src.index("def c "):src.index("\nend ")] == (
        "def c : Custodes.Imaging.GridCert := ⟨10, 7, [(0, 4), (4, 8), (8, 10)], [(0, 4), (4, 7)], [⟨5, 4, 2, 7/4⟩]⟩\n\n"
        "theorem cert : Custodes.Imaging.checkGrid c = true := by decide +kernel\n\n"
        "theorem result : Custodes.Imaging.GridClaim c :=\n  Custodes.Imaging.checkGrid_sound cert\n")


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_decides_every_certificate_and_fault(tmp_path: Path) -> None:
    """Every genuine certificate and every limit with its emitted claim, every fault of the numbers as `= false`; then the
    same faults as `= true`, each of which must be an error."""
    parts = ["import Custodes.Imaging.Verdict", "import Custodes.Imaging.Grid", "set_option maxRecDepth 1000000"]
    refused: list[str] = []
    for i, (name, cert) in enumerate({**GENUINE, **WELL_FORMED, **{f: WRONG[f] for f in ids(MATH)}}.items()):
        text = specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
        if name in WRONG:
            define, check = text.split("\n\n")[0], text.split("theorem cert : ")[1].split(" = true")[0]
            text = f"{define}\ntheorem refused : {check} = false := by decide +kernel\n"
            refused.append(f"example : {check.removesuffix(' c')} C{i}.c = true := by decide +kernel")
        parts.append(f"namespace C{i}\n{text}end C{i}")
    path = tmp_path / "Certificates.lean"
    for i, cert in enumerate(OUT_OF_ORDER):
        text = specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
        define, check = text.split("\n\n")[0], text.split("theorem cert : ")[1].split(" = true")[0]
        parts.append(f"namespace O{i}\n{define}\ntheorem refused : {check} = false := by decide +kernel\nend O{i}")
    accepted = "\n".join(parts)
    path.write_text(accepted + "\n" + "\n".join(refused) + "\n", encoding="utf-8")
    code, out = lean_run(path)
    first = accepted.count("\n") + 2
    assert code == 1 and [int(x) for x in re.findall(r"Certificates\.lean:(\d+):\d+: error", out)] == [*range(first, first + len(MATH))], out
    assert ": warning" not in out and len(refused) == len(MATH) == 18


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.usefixtures("wired")
@pytest.mark.parametrize("name,verdict", [("stack_tie_upper", "ACCEPT"), ("grid_small", "ACCEPT"), ("stack_tie_claimed_pass", "REJECT"),
                                          ("grid_gap", "REJECT"), ("stack_kind_unknown", "ERROR"),
                                          *[(f"{sum(s)} {kind}weights in {len(s)} stages", "ACCEPT") for kind in ("", "equal ") for s in MOST],
                                          *[(f"{sum(s) + 1} weights in {len(s)} stages", "ERROR") for s in MOST]])
def test_the_whole_kernel_route(name: str, verdict: str) -> None:
    v = run.run_cert(rehashed({**GENUINE, **WRONG, **WELL_FORMED, **MALFORMED}[name]))
    assert v["verdict"] == verdict and v["max_heartbeats"] is None, v
    why = "kernel holds more than 400 weights" if "weights" in name else "kind[1] must be one of"
    assert verdict != "ERROR" or str(v["reason"]).startswith(f"schema: {why}"), v


def test_the_specs_are_registered_with_one_text_for_every_certificate() -> None:
    kinds = {"Q.img_stack": ("checkStack", "StackClaim"), "Q.img_grid": ("checkGrid", "GridClaim")}
    assert set(specs_imaging.SPECS) == set(kinds)
    for spec_id, (check, claim) in kinds.items():
        s = specs.get(spec_id)
        assert (s.field, s.check, s.sound, s.statement) == (
            "Q", f"Custodes.Imaging.{check} c", f"Custodes.Imaging.{check}_sound", f"Custodes.Imaging.{claim} c")
        assert s is specs_imaging.SPECS[spec_id] and specs.PRODUCERS[spec_id] is specs_imaging.PRODUCERS[spec_id]
