"""The imaging corpus end to end (v0.1.9 step 12): thirteen entries, one or more for every kind of claim in
docs/imaging/REQUIREMENTS.md, from a synthetic slide to a certificate (tools/imaging/run_corpus.py, entries.toml, and the
files that python/gen_imaging_corpus.py makes from them).

What each certificate and each line of a run must hold is written here by hand, from the exact numbers of the work order,
not read from the program. Eleven entries run without a decoder, so CI runs them too; the two that need one run in the
imaging environment and are skipped where it is missing (CUSTODES_TEST_IMAGING_VENV names another folder for it). The
kernel decides all certificates of the folder in tests/test_imaging_specs.py."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
import check_imaging_specs as script  # noqa: E402
import gen_imaging_corpus as gen  # noqa: E402
from custodes_cert import imaging, imaging_rules, schema, specs  # noqa: E402
from tools.imaging import gen_slides, measure, readers, run_corpus  # noqa: E402
from tools.imaging.gen_slides import Raw, Refused  # noqa: E402

CORPUS = ROOT / "python" / "corpus" / "imaging"
REQUIREMENTS = ROOT / "docs" / "imaging" / "REQUIREMENTS.md"
VENV = Path(os.environ.get("CUSTODES_TEST_IMAGING_VENV") or Path.home() / ".venvs" / "imaging")
needs_decoders = pytest.mark.skipif(not (VENV / "bin" / "python").exists(), reason="imaging environment not installed")
Capture = pytest.CaptureFixture[str]
Patch = pytest.MonkeyPatch

# ------------------------------------------------------------------------------------------- what the files must hold

KEYS = ("kind", "e_source", "e", "L", "kernel", "U", "M", "t", "dominant", "scope", "verdict")
SHARPEN, BLUR = ["-1/2", "2", "-1/2"], ["1/4", "1/2", "1/4"]
READ = (["other"], ["measured"])
CHAIN = (["other", "round", "round"], ["measured", "proved", "proved"], ["1", "1/2", "1/2"], ["1", "3", "1"],
         [["1"], SHARPEN, BLUR], "4", "2")
THREE = (["round"] * 3, ["proved"] * 3, ["1/2"] * 3, ["1"] * 3)
ONE = (["round"], ["proved"], ["1/2"], ["1"])
STACKS: dict[str, tuple[Any, ...]] = {
    "lossless_copy": (*READ, ["0"], ["1"], [["1"]], "0", "0", "1", 0, "listed_inputs", "pass"),
    "lossy_tile": (*READ, ["154"], ["1"], [["1"]], "154", "154", "155", 0, "listed_inputs", "pass"),
    "pyramid_chained": (*THREE, [["1/2", "1/2"]] * 3, "3/2", "7/8", "1", 0, "all_inputs", "abstain"),
    "pyramid_from_base": (*ONE, [["1/8"] * 8], "1/2", "1/8", "1", 0, "all_inputs", "pass"),
    "chain_pass": (*CHAIN, "5", 0, "listed_inputs", "pass"),
    "chain_fail": (*CHAIN, "3/2", 0, "listed_inputs", "fail"),
    "chain_abstain": (*CHAIN, "3", 0, "listed_inputs", "abstain"),
    "chain_composed": (["other", "round"], ["measured", "proved"], ["1", "1/2"], ["1", "3/2"],
                       [["1"], ["-1/8", "1/4", "3/4", "1/4", "-1/8"]], "2", "1", "3", 0, "listed_inputs", "pass"),
    "shifts_rounded_each": (*THREE, [["1"]] * 3, "3/2", "3/2", "1", 0, "all_inputs", "fail"),
    "shifts_rounded_once": (*ONE, [["1"]], "1/2", "1/2", "1", 0, "all_inputs", "pass"),
    "budget_split": (["other"] * 3, ["declared"] * 3, ["7/6", "1/2", "2"], ["1", "3", "1"], [[], [], []], "6", "0", "13/2", 0,
                     "all_inputs", "pass"),
}
GRID = {"W": 70, "H": 45, "x0": [0, 16, 32, 48, 64], "x1": [16, 32, 48, 64, 70], "y0": [0, 16, 32], "y1": [16, 32, 45]}
DATA: dict[str, dict[str, object]] = {
    **{name: {"n": len(row[2]), "d0": "0", **dict(zip(KEYS, row, strict=True))}
       for name, row in STACKS.items()},
    "grid_edges": {**GRID, "lw": [], "lh": [], "fx": [], "fy": []},
    "level_factors": {**GRID, "lw": [35], "lh": [23], "fx": ["2"], "fy": ["45/23"]},
}
# name: kind of claim, slide, the start of the sha256 of the sidecar. The sidecar holds every text of the entry; when a hash
# differs, read the diff of the sidecar before the new one goes in here
SIDES = {
    "lossless_copy": ("pixel_equality", "ramp_gray16", "a1af0d04b6e27e4c"),
    "lossy_tile": ("stage_error", "checker_rgb8", "78088efa1ccf32cb"),
    "pyramid_chained": ("pyramid_level", "impulse_gray8", "26f7cc4686f2e8ff"),
    "pyramid_from_base": ("pyramid_level", "impulse_gray8", "eb851a7266a63a23"),
    "grid_edges": ("tile_grid", "edges_gray8", "3fbe5c1ec9a6b681"),
    "level_factors": ("level_factor", "edges_gray8", "31bf9f23b772896d"),
    "chain_pass": ("error_budget", "flat100_gray8", "c72320d6a066b538"),
    "chain_fail": ("error_budget", "flat100_gray8", "c0fc02e107cc1ac5"),
    "chain_abstain": ("error_budget", "flat100_gray8", "ffe7bf243dd67d3b"),
    "chain_composed": ("composed_bound", "flat100_gray8", "c469a86edb3766d3"),
    "shifts_rounded_each": ("design_rule", "flat0_gray8", "f78f45abeba42d48"),
    "shifts_rounded_once": ("design_rule", "flat0_gray8", "308d1e33e949639c"),
    "budget_split": ("budget_split", "none", "49d54826a002c82d"),
}
TILES = "widths [16, 16, 16, 16, 6], heights [16, 16, 13], 15 tiles"
LINES = {
    "lossless_copy": "U = 0, M = 0, M <= U, t = 1, pass",
    "lossy_tile": "U = 154, M = 154, M <= U, t = 155, pass",
    "pyramid_chained": "U = 3/2, M = 7/8, M <= U, t = 1, abstain",
    "pyramid_from_base": "U = 1/2, M = 1/8, M <= U, t = 1, pass",
    "grid_edges": f"{TILES}, no level",
    "level_factors": f"{TILES}, level 35 x 23 with the factors 2 and 45/23",
    "chain_pass": "U = 4, M = 2, M <= U, t = 5, pass",
    "chain_fail": "U = 4, M = 2, M <= U, t = 3/2, fail",
    "chain_abstain": "U = 4, M = 2, M <= U, t = 3, abstain",
    "chain_composed": "U = 2, M = 1, M <= U, t = 3, pass",
    "shifts_rounded_each": "U = 3/2, M = 3/2, M <= U, t = 1, fail",
    "shifts_rounded_once": "U = 1/2, M = 1/2, M <= U, t = 1, pass",
    "budget_split": "U = 6, M = 0, M <= U, t = 13/2, pass",
}
DECODER = {"lossless_copy": "tifffile", "lossy_tile": "PIL"}    # the entries that need one, and which is asked for first
RAW = [name for name in LINES if name not in DECODER]


def cert(name: str, folder: Path = CORPUS) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return out


def sidecar(name: str, folder: Path = CORPUS) -> dict[str, Any]:
    return gen.toml_loads((folder / f"{name}.meta.toml").read_text(encoding="utf-8"))


def entries() -> dict[str, dict[str, Any]]:
    return {e["name"]: e for e in gen.toml_loads(gen.ENTRIES.read_text(encoding="utf-8"))["entry"]}


def test_the_entries_are_the_thirteen_of_the_work_order() -> None:
    assert gen.ENTRIES.read_text(encoding="utf-8").startswith(
        "# The inputs of the thirteen imaging certificates that start from a slide. tools/imaging/run_corpus.py writes this\n"
        "# file, python/gen_imaging_corpus.py reads it. Not edited by hand: run_corpus.py --check measures everything again.\n\n")
    assert list(entries()) == list(run_corpus.RECIPES) == list(LINES)
    assert set(LINES) == set(DATA) == set(SIDES) and len(LINES) == 13


@pytest.mark.parametrize("name", LINES)
def test_a_certificate_and_its_sidecar_hold_what_is_written_here(name: str) -> None:
    c, side = cert(name), sidecar(name)
    schema.validate(c)
    assert c["data"] == DATA[name] and c["spec_id"] == side["spec_id"] == ("Q.img_stack" if name in STACKS else "Q.img_grid")
    assert script.recheck(c) is None
    kind, slide, digest = SIDES[name]
    assert (side["claim_kind"], side["slide"]) == (kind, slide)
    assert side["slide_sha256"] == gen_slides.REFERENCE.get(slide, "none")
    assert hashlib.sha256((CORPUS / f"{name}.meta.toml").read_bytes()).hexdigest()[:16] == digest


@pytest.mark.parametrize("name", ["chain_abstain", "chain_composed"])
def test_a_composed_bound_holds_for_the_plan_in_the_files(name: str) -> None:
    """Read from certificate and sidecar alone. Without the words about the clamp or the row length, the value is refused."""
    side, value = sidecar(name), {"chain_abstain": "5/2", "chain_composed": "2"}[name]
    words = {k: side[k] for k in ("border", "width", "clamp")}
    assert (side["composed_bound"], words) == (value, {"border": "ring", "width": 8, "clamp": False})
    imaging_rules.check_composed(run_corpus.plan({**cert(name)["data"], **words}), F(value))
    with pytest.raises(imaging_rules.Refused, match="^composed_bound_mismatch: "):
        imaging_rules.check_composed(run_corpus.plan({**cert(name)["data"], **words}), F(value) + 1)
    if name == "chain_abstain":
        for word in ("width", "clamp"):
            with pytest.raises(imaging_rules.Refused, match="computed 4$"):
                imaging_rules.check_composed(run_corpus.plan({**cert(name)["data"], **words, word: None}), F(value))


def test_a_stage_of_kind_other_keeps_its_stated_factor() -> None:
    e: dict[str, Any] = {"d0": "1", "kind": ["other"], "e_source": ["declared"], "e": ["1/2"], "L": ["2"], "kernel": [["1"]]}
    assert run_corpus.plan(e) == imaging_rules.Chain(F(1), (
        imaging_rules.Stage("other", "other", factor=F(2), e=F(1, 2), e_source="declared"),))
    assert imaging_rules.composed_bound(run_corpus.plan(e)) == F(5, 2)


def test_a_rounding_stage_keeps_the_source_of_its_error() -> None:
    e: dict[str, Any] = {"d0": "0", "kind": ["round"], "e_source": ["measured"], "e": ["1/8"], "L": ["1"], "kernel": [["1"]]}
    assert run_corpus.plan(e) == imaging_rules.Chain(F(0), (
        imaging_rules.Stage("round", "stencil", (F(1),), factor=F(1), rounded=True, e=F(1, 8), e_source="measured"),))


def test_one_kernel_stands_for_sharpening_and_blurring() -> None:
    two = [run_corpus.stencil(*SHARPEN), run_corpus.stencil(*BLUR)]
    one = [run_corpus.stencil(*run_corpus.COMPOSED)]
    for at in range(8):         # every unit row of 8 samples, so every row
        row = Raw(8, 1, 1, 8, tuple(int(p == at) for p in range(8)))
        assert measure.apply(two, row) == measure.apply(one, row)


# ------------------------------------------------------------------------------------------- the run

def test_the_images_that_the_texts_describe() -> None:
    """The constructed reader, what each run ends with, and the claims beside those of the single stages."""
    assert run_corpus.read_step().out == Raw(8, 1, 1, 8, (100,) * 6 + (101, 101))
    ends = {"pyramid_chained": (1,), "pyramid_from_base": (0,), "shifts_rounded_each": (3,) * 8, "shifts_rounded_once": (2,) * 8,
            "chain_pass": (101, 100, 100, 100, 100, 101, 102, 102), "chain_composed": (100,) * 6 + (101, 101)}
    built = {name: run_corpus.RECIPES[name]() for name in RAW}
    assert {name: built[name].images["chain_actual.raw"].samples for name in ends} == ends
    kinds = {name: [c["claim"] for c in b.claims if c["claim"] != "stage_error"] for name, b in built.items()}
    assert {n: k for n, k in kinds.items() if k} == {
        "pyramid_chained": ["pyramid_level"], "pyramid_from_base": ["pyramid_level"], "grid_edges": ["tile_grid"],
        "level_factors": ["tile_grid", "level_factor"]}
    assert {n: len(b.claims) - len(kinds[n]) for n, b in built.items() if n in STACKS} == {
        n: 0 if n == "budget_split" else len(STACKS[n][2]) + 1 for n in STACKS if n in RAW}
    for name, ideal, source, bound in (("pyramid_chained", "halvings", "previous_level", "3/2"),
                                       ("pyramid_from_base", "block_mean", "base", "1/2")):
        claim = built[name].claims[-1]
        assert [claim[k] for k in ("steps", "ideal", "source", "bound")] == [3, ideal, source, bound]


def test_each_stage_and_each_run_is_measured_against_the_ideal_that_its_text_names() -> None:
    """The maps, by hand, and the error against them, also where 1/2 is on record: on a flat slide a wrong filter
    leaves M as it is."""
    sharpen, blur = ({"map": "stencil", "axis": "x", "kernel": k, "border": "ring"} for k in (SHARPEN, BLUR))
    halve, mean = {"map": "blocks", "size": 2}, {"map": "blocks", "size": 8}
    shift = {"map": "affine", "factor": "1", "offset": "1/2"}
    three: list[Any] = [([], "1"), ([sharpen], "1/2"), ([blur], "1/2"), ([sharpen, blur], "2")]
    want: dict[str, list[Any]] = {
        "pyramid_chained": [([halve], "1/2"), ([halve], "1/2"), ([halve], "1/2"), ([halve] * 3, "7/8")],
        "pyramid_from_base": [([mean], "1/8"), ([mean], "1/8")],
        "chain_pass": three, "chain_fail": three, "chain_abstain": three,
        "chain_composed": [([], "1"), ([sharpen, blur], "1/8"), ([sharpen, blur], "1")],
        "shifts_rounded_each": [([shift], "1/2"), ([shift], "1/2"), ([shift], "1/2"), ([shift] * 3, "3/2")],
        "shifts_rounded_once": [([shift] * 3, "1/2"), ([shift] * 3, "1/2")]}
    assert set(want) == set(RAW) & set(STACKS) - {"budget_split"}
    for name, rows in want.items():
        claims = [c for c in run_corpus.RECIPES[name]().claims if c["claim"] == "stage_error"]
        assert [(c["ideal"], c["e"]) for c in claims] == rows, name


def test_each_run_starts_from_the_slide_that_its_entry_names() -> None:
    """Also the level of a pyramid and the claim about it: a mean that rounds to 0 hides another slide."""
    for name in RAW:
        built = run_corpus.RECIPES[name]()
        if built.entry["slide"] != "none":
            slide = gen_slides.slide(built.entry["slide"])
            starts = {k: v == slide for k, v in built.images.items()
                      if k in ("stage_0_input.raw", "chain_input.raw", "base.raw", "slide.raw")}
            assert starts and all(starts.values()), (name, starts)


def test_what_is_asked_of_the_decoders(monkeypatch: Patch) -> None:
    """Two stand-ins for the readers show the file and the settings they get; a sample that comes back changed is refused."""
    ramp, checker = gen_slides.slide("ramp_gray16"), gen_slides.slide("checker_rgb8")
    asked: list[object] = []
    back = [ramp]

    def agree(data: bytes) -> Raw:
        asked.append(data)
        return back[-1]

    def read(data: bytes, reader: str) -> readers.Reading:
        return readers.Reading(ramp, reader, "1.0")

    def lossy_copy(raw: Raw, quality: int, full_chroma: bool) -> readers.Reading:
        asked.append((raw, quality, full_chroma))
        return readers.Reading(checker, "pillow", "1.0, a library")
    for stand_in in (agree, read, lossy_copy):
        monkeypatch.setattr(readers, stand_in.__name__, stand_in)
    entry, line = run_corpus.build("lossless_copy")
    assert (line, entry["reader"]) == (LINES["lossless_copy"], "tifffile 1.0 and pillow 1.0")
    entry, line = run_corpus.build("lossy_tile")
    assert (line, entry["reader"]) == ("U = 0, M = 0, M <= U, t = 1, pass", "pillow 1.0, a library")
    assert asked == [gen_slides.tiff_bytes([ramp], deflate=True), (checker, 90, False)]
    back.append(replace(ramp, samples=(1, *ramp.samples[1:])))
    unconfirmed("lossless_copy", "FAIL 3 pixel_equality: ")


@pytest.fixture
def no_decoder(monkeypatch: Patch) -> None:
    """As in the environment of the gates, wherever this test runs."""
    for module in ("tifffile", "PIL"):
        monkeypatch.setitem(sys.modules, module, None)


@pytest.fixture
def raw_only(monkeypatch: Patch, tmp_path: Path) -> Path:
    """The eleven entries that need no decoder, with an entries.toml of their own, as `run_corpus.py` writes it."""
    path = tmp_path / "entries.toml"
    monkeypatch.setattr(run_corpus, "RECIPES", {n: run_corpus.RECIPES[n] for n in RAW})
    monkeypatch.setattr(gen, "ENTRIES", path)
    assert run_corpus.main([]) == 0
    return path


def run(capsys: Capture, *args: str) -> tuple[int, list[str]]:
    capsys.readouterr()
    code = run_corpus.main(args)
    return code, capsys.readouterr().out.splitlines()


@pytest.mark.usefixtures("no_decoder")
def test_without_a_decoder_eleven_entries_are_measured_again(capsys: Capture, monkeypatch: Patch, tmp_path: Path) -> None:
    code, out = run(capsys, "--check")
    assert out == [f"NOT CARRIED OUT {n}: decoder not installed ({DECODER[n]})" if n in DECODER else f"ok {n}: {LINES[n]}"
                   for n in LINES] + ["13 entries, 0 differences, 2 not carried out"]
    assert code == 2
    monkeypatch.setattr(gen, "ENTRIES", tmp_path / "entries.toml")
    assert run(capsys) == (2, ["NOT CARRIED OUT: decoder not installed (tifffile); nothing written"])
    assert not gen.ENTRIES.exists()


@needs_decoders
def test_all_entries_are_measured_again_with_the_decoders() -> None:
    r = subprocess.run([str(VENV / "bin" / "python"), "-I", "-B", str(ROOT / "tools" / "imaging" / "run_corpus.py"), "--check"],
                       capture_output=True, text=True, timeout=300)
    assert r.stdout.splitlines() == [f"ok {n}: {x}" for n, x in LINES.items()] + ["13 entries, 0 differences"], r.stderr
    assert (r.returncode, r.stderr) == (0, "")


def test_the_run_writes_the_file_that_it_checks(raw_only: Path, capsys: Capture) -> None:
    whole = {n: e for n, e in entries().items()}
    assert run(capsys, "--check") == (0, [f"ok {n}: {LINES[n]}" for n in RAW] + ["11 entries, 0 differences"])
    assert run(capsys) == (0, [f"wrote {raw_only}: 11 entries; now run python/gen_imaging_corpus.py"])
    committed = gen.toml_loads((ROOT / "tools" / "imaging" / "entries.toml").read_text(encoding="utf-8"))["entry"]
    assert whole == {e["name"]: e for e in committed if e["name"] in RAW}


@pytest.mark.parametrize("old,new,said", [
    ('M = "7/8"\n', 'M = "3/4"\n', "DIFFERENCE pyramid_chained: M: the file says 3/4, the run gives 7/8"),
    ('M = "7/8"\n', "", "DIFFERENCE pyramid_chained: M: the file says None, the run gives 7/8"),
    ('t = "5"\n', 't = "5"\nnote = "x"\n', "DIFFERENCE chain_pass: note: the file says x, the run gives None"),
    ('M = "2"\nt = "3/2"\n', 'M = "1"\nt = "2"\n',
     "DIFFERENCE chain_fail: M: the file says 1, the run gives 2; t: the file says 2, the run gives 3/2"),
    ('slide_sha256 = "14b8', 'slide_sha256 = "24b8', "DIFFERENCE grid_edges: slide_hash_mismatch: edges_gray8"),
    ('name = "chain_fail"', 'name = "chain_fails"', "DIFFERENCE chain_fail: entry_missing"),
    ('name = "chain_fail"', 'name = "chain_fails"', "DIFFERENCE chain_fails: no run makes this entry"),
    ("# The inputs", "# Some inputs", "DIFFERENCE entries.toml: the text is not the one this program writes"),
    ("# The inputs", "# Your inputs", "DIFFERENCE entries.toml: the text is not the one this program writes"),
], ids=["number", "line gone", "line more", "two numbers", "hash", "missing", "stray", "comment", "comment, later in order"])
def test_a_changed_file_is_named(raw_only: Path, capsys: Capture, old: str, new: str, said: str) -> None:
    text = raw_only.read_text(encoding="utf-8")
    assert old in text
    raw_only.write_text(text.replace(old, new, 1), encoding="utf-8")
    code, out = run(capsys, "--check")
    differences = [x for x in out if x.startswith("DIFFERENCE ")]
    assert code == 1 and said in differences and out[-1] == f"11 entries, {len(differences)} differences"
    assert len(differences) == (2 if "chain_fails" in new else 1)


# ------------------------------------------------------------------------------------------- the seven faults, each by its reason

def test_a_changed_certificate_or_entry_is_stale(tmp_path: Path, monkeypatch: Patch, capsys: Capture) -> None:
    out = tmp_path / "corpus"
    shutil.copytree(CORPUS, out)
    monkeypatch.setattr(gen, "OUT", out)
    text = (out / "chain_pass.json").read_text(encoding="utf-8")
    (out / "chain_pass.json").write_text(text.replace('"M": "2"', '"M": "3"'), encoding="utf-8")
    assert gen.main(["--check"]) == 1 and capsys.readouterr().out.splitlines()[:-1] == ["STALE chain_pass.json"]
    (out / "chain_pass.json").write_text(text, encoding="utf-8")
    changed_entries(tmp_path, monkeypatch, "chain_pass", 't = "5"', 't = "9/2"')
    assert gen.main(["--check"]) == 1 and capsys.readouterr().out.splitlines()[:-1] == ["STALE chain_pass.json"]


def changed_entries(tmp_path: Path, monkeypatch: Patch, name: str, old: str, new: str) -> None:
    """The generator reads a copy of entries.toml with one change in the entry `name`."""
    head, mark, rest = (ROOT / "tools" / "imaging" / "entries.toml").read_text(encoding="utf-8").partition(f'name = "{name}"\n')
    entry, sep, tail = rest.partition("\n[[entry]]\n")
    assert mark and entry.count(old) == 1
    (tmp_path / "entries.toml").write_text(head + mark + entry.replace(old, new) + sep + tail, encoding="utf-8")
    monkeypatch.setattr(gen, "ENTRIES", tmp_path / "entries.toml")


@pytest.mark.parametrize("reference_too", [False, True], ids=["slide", "slide and reference"])
def test_a_changed_sample_of_a_slide_is_refused(raw_only: Path, monkeypatch: Patch, capsys: Capture, reference_too: bool) -> None:
    other = Raw(8, 1, 1, 8, (0,) * 6 + (1, 1))
    monkeypatch.setitem(gen_slides.SLIDES, "impulse_gray8", lambda: other)
    if reference_too:
        monkeypatch.setitem(gen_slides.REFERENCE, "impulse_gray8", gen_slides.raw_sha256(other))
        monkeypatch.setitem(run_corpus.RECIPES, "pyramid_chained", run_corpus.RECIPES["pyramid_from_base"])
        del run_corpus.RECIPES["pyramid_from_base"]
    before = raw_only.read_text(encoding="utf-8")
    code, out = run(capsys, "--check")
    assert code == 1 and "DIFFERENCE pyramid_chained: slide_hash_mismatch" in " ".join(out)
    if not reference_too:
        assert "DIFFERENCE pyramid_from_base: slide_hash_mismatch (impulse_gray8)" in out
        assert run(capsys) == (1, ["REFUSED slide_hash_mismatch: impulse_gray8; nothing written"])
        assert raw_only.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("digit", ["0", "f"])
def test_a_hash_on_either_side_of_the_right_one_is_refused(monkeypatch: Patch, digit: str) -> None:
    monkeypatch.setitem(gen_slides.REFERENCE, "impulse_gray8", digit * 64)
    refused("pyramid_from_base", exact="slide_hash_mismatch: impulse_gray8")


# (entry, change in entries.toml, the same change in the certificate, reason)
WRONG: list[tuple[str, str, str, dict[str, object], str]] = [
    ("chain_pass", 'e = ["1", "1/2", "1/2"]', 'e = ["0", "1/2", "1/2"]', {"e": ["0", "1/2", "1/2"], "U": "1", "dominant": 1},
     "measured_exceeds_bound"),
    ("lossy_tile", 'scope = "listed_inputs"', 'scope = "all_inputs"', {"scope": "all_inputs"}, "scope_exceeds_evidence"),
    ("level_factors", 'fy = ["45/23"]', 'fy = ["2"]', {"fy": ["2"]}, "level_factor_mismatch"),
]


@pytest.mark.parametrize("name,old,new,data,reason", WRONG, ids=[w[-1] for w in WRONG])
def test_a_wrong_claim_is_refused_by_generator_and_check(name: str, old: str, new: str, data: dict[str, object], reason: str,
                                                         tmp_path: Path, monkeypatch: Patch) -> None:
    changed_entries(tmp_path, monkeypatch, name, old, new)
    with pytest.raises(SystemExit, match=f"^{name}: .*{reason}"):
        gen.files()
    wrong = schema.make(cert(name)["spec_id"], "Q", {**cert(name)["data"], **data})
    specs.get(wrong["spec_id"]).render(wrong["data"], None, "auto")     # the form is right, so it reaches the kernel
    assert str(script.recheck(wrong)).startswith(f"{reason}: ")


def refusals(folder: Path) -> set[str]:
    """What is wrong with the sidecars of the entries: a kind of claim that no entry has, or an entry without its reader."""
    sides = {n: sidecar(n, folder) for n in LINES if (folder / f"{n}.meta.toml").is_file()}
    kinds = re.findall(r"^\| `(\w+)` \|", REQUIREMENTS.read_text(encoding="utf-8"), re.M)
    assert len(kinds) == 9
    out = {f"claim_kind_without_entry: {k}" for k in set(kinds) - {s.get("claim_kind") for s in sides.values()}}
    out |= {f"claim_kind_unknown: {n}" for n, s in sides.items() if s.get("claim_kind") not in kinds}
    return out | {f"reader_missing: {n}" for n, s in sides.items() if not s.get("reader") and not s.get("tolerance")}


def test_every_kind_of_claim_has_an_entry_and_every_entry_names_its_reader(tmp_path: Path) -> None:
    assert refusals(CORPUS) == set()
    folder = tmp_path / "corpus"
    for kind in {kind for kind, _, _ in SIDES.values()}:
        shutil.copytree(CORPUS, folder)
        for name in (n for n, (k, _, _) in SIDES.items() if k == kind):
            (folder / f"{name}.meta.toml").unlink()
        assert refusals(folder) == {f"claim_kind_without_entry: {kind}"}
        shutil.rmtree(folder)
    shutil.copytree(CORPUS, folder)
    path = folder / "lossy_tile.meta.toml"
    path.write_text(re.sub(r"^reader = .*\n", "", path.read_text(encoding="utf-8"), flags=re.M), encoding="utf-8")
    assert refusals(folder) == {"reader_missing: lossy_tile"}


# ------------------------------------------------------------------------------------------- what the run itself refuses

def refused(name: str, *, exact: str) -> None:
    with pytest.raises((Refused, SystemExit)) as e:
        run_corpus.build(name)
    assert (f"{e.value.reason}: {e.value.where}" if isinstance(e.value, Refused) else str(e.value)) == exact


def unconfirmed(name: str, said: str) -> None:
    with pytest.raises(Refused, match="^claim_not_confirmed$") as e:
        run_corpus.build(name)
    assert e.value.where.startswith(f"{name}: {said}")


def test_a_measurement_that_the_second_program_does_not_confirm_is_refused(monkeypatch: Patch) -> None:
    """tools/imaging/measure.py says 1/8 too little for the last claim, the one of the whole chain."""
    true: Callable[..., measure.Claim] = measure.measure_stage

    def less(name: str, *rest: Any) -> measure.Claim:
        claim = true(name, *rest)
        return {**claim, "e": str(F(str(claim["e"])) - F(1, 8))} if name == "chain" else claim
    monkeypatch.setattr(measure, "measure_stage", less)
    unconfirmed("pyramid_chained", "FAIL 4 stage_error: stage_error_understated: 7/8 at ")


def test_a_stage_with_more_error_than_on_record_is_refused(monkeypatch: Patch) -> None:
    monkeypatch.setattr(run_corpus, "HALF", F(1, 4))        # rounds at 3/4, and has 1/4 on record
    refused("shifts_rounded_once", exact="own_error_above_record: shifts_rounded_once, stage 0: measured 1/2, on record 1/4")


def test_without_an_answer_of_the_second_program_nothing_is_confirmed(tmp_path: Path, monkeypatch: Patch) -> None:
    monkeypatch.setattr(run_corpus, "CHECKER", tmp_path / "gone.py")
    with pytest.raises(Refused, match="^claim_not_confirmed$") as e:
        run_corpus.build("chain_pass")
    assert e.value.where.startswith("chain_pass: ") and "gone.py" in e.value.where


def test_a_wrong_cut_is_refused(monkeypatch: Patch) -> None:
    def cells(size: int, tile: int) -> tuple[list[int], list[int]]:
        return [0, tile + 1], [tile, size]
    monkeypatch.setattr(imaging, "cells", cells)
    refused("grid_edges", exact="claim_not_confirmed: grid_edges: FAIL 1 tile_grid: tile_gap: columns [16, 17) lie in no tile, "
            "45 pixels")


def test_a_wrong_composed_bound_is_refused() -> None:
    built = run_corpus.RECIPES["chain_pass"]()
    with pytest.raises(imaging_rules.Refused, match="stated 4, computed 5/2$"):
        run_corpus.with_composed_bound(built, "4")


def test_an_unexpected_verdict_is_a_difference(raw_only: Path, monkeypatch: Patch, capsys: Capture) -> None:
    built = run_corpus.RECIPES["chain_pass"]()
    monkeypatch.setitem(run_corpus.RECIPES, "chain_pass", lambda: replace(built, entry={**built.entry, "expected_verdict": "fail"}))
    code, out = run(capsys, "--check")
    assert code == 1 and out[-1] == "11 entries, 1 differences"
    assert any(x.startswith("DIFFERENCE chain_pass: chain_pass: the verdict is pass, the entry expects fail") for x in out)


@pytest.mark.parametrize("budget", ["5", "7"])
def test_allowances_that_miss_the_budget_are_refused(tmp_path: Path, monkeypatch: Patch, budget: str) -> None:
    text = run_corpus.BUDGET.read_text(encoding="utf-8")
    assert text.count('budget = "6"') == 1
    monkeypatch.setattr(run_corpus, "BUDGET", tmp_path / "split.toml")
    run_corpus.BUDGET.write_text(text.replace('budget = "6"', f'budget = "{budget}"'), encoding="utf-8")
    refused("budget_split", exact=f"budget_not_met: the allowances cost 6, the budget is {budget}")


def test_a_factor_without_an_allowance_is_refused(tmp_path: Path, monkeypatch: Patch) -> None:
    text = run_corpus.BUDGET.read_text(encoding="utf-8")
    assert text.count('factors = ["1", "3", "1"]') == 1
    monkeypatch.setattr(run_corpus, "BUDGET", tmp_path / "split.toml")
    run_corpus.BUDGET.write_text(text.replace('factors = ["1", "3", "1"]', 'factors = ["1", "3", "1", "5"]'), encoding="utf-8")
    with pytest.raises(ValueError, match="zip"):
        run_corpus.build("budget_split")


def test_the_second_program_runs_apart_from_this_one(monkeypatch: Patch) -> None:
    """-I: neither the folder of the run nor PYTHONPATH reaches it; -B: it leaves no file in the tree."""
    asked: list[list[str]] = []
    real = cast("Callable[..., subprocess.CompletedProcess[str]]", subprocess.run)

    def noted(args: list[str], **more: Any) -> subprocess.CompletedProcess[str]:
        asked.append(args)
        return real(args, **more)
    monkeypatch.setattr(subprocess, "run", noted)
    run_corpus.build("grid_edges")
    assert [a[:4] for a in asked] == [[sys.executable, "-I", "-B", str(ROOT / "python" / "check_imaging.py")]]


def test_the_help_says_what_the_run_does(capsys: Capture) -> None:
    with pytest.raises(SystemExit) as e:
        run_corpus.main(["--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert e.value.code == 0
    assert " Every kind of imaging claim, from a synthetic slide to its certificate. options: " in said
    assert said.endswith(" --check run everything again and compare with entries.toml")


def test_what_a_run_has_measured_is_not_changed_later() -> None:
    step = run_corpus.read_step()
    for thing, field in ((step, "e"), (run_corpus.RECIPES["grid_edges"](), "claims")):
        with pytest.raises(FrozenInstanceError):
            setattr(thing, field, None)


def test_no_check_script_and_no_generator_names_a_decoder() -> None:
    files = [*sorted((ROOT / "python").glob("check_*.py")), ROOT / "python" / "gen_imaging_corpus.py"]
    assert len(files) > 10
    assert [p.name for p in files if re.search(r"tifffile|\bPIL\b", p.read_text(encoding="utf-8"))] == []
