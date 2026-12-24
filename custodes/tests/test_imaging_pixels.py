"""Exact pixel checks (v0.1.9 step 7): the checker python/check_imaging.py with its 17 planted false claims, the producer
tools/imaging/measure.py, and the two against each other.

The checker reads .raw files only. Its claims files are written here with a small writer of this file, by the producer,
and in memory. Every refusal is compared with its named reason, and for the main faults with the place and the numbers
too. The producer and the checker share no line; on 200 random images with random maps they must give the same error and
the same sum. Every check that can be weakened is weakened in a copy outside the checkout (tools/sabotage_tmp.py), and
the copy must then print the line of the fault it misses."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402
from tools.imaging import measure  # noqa: E402
from tools.imaging.gen_slides import Raw, Refused, levels, raw_bytes, raw_sha256, slide  # noqa: E402

SCRIPT = ROOT / "python" / "check_imaging.py"
MEASURE = ROOT / "tools" / "imaging" / "measure.py"
Claim = dict[str, object]


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_imaging_under_test")


def run(*args: object, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=300, cwd=cwd)


def why(claim: object, images: Mapping[str, bytes]) -> str:
    """What the checker says about a claim on images in memory: "" when it accepts."""
    def source(path: str) -> BytesIO:
        return BytesIO(images[path])
    return CHK.decide(claim, CHK.Files(source)) or ""


def ref(path: str, data: bytes) -> Claim:
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]


def gray(width: int, height: int, samples: Sequence[int], bits: int = 8) -> bytes:
    """A raw file with one channel, written without the project's own writer."""
    return b"raw/1 %d %d 1 %d\n" % (width, height, bits) + b"".join(s.to_bytes(bits // 8, "big") for s in samples)


# ------------------------------------------------------------------------------------------- the built-in cases

PLANTED = {   # name -> what the checker says, word for word
    "px_sample_changed": "pixel_mismatch: column 1, row 1, channel 0: 5 and 6",
    "px_shape": "shape_mismatch: 4 x 3, channels 1, bits 8 and 3 x 4, channels 1, bits 8",
    "px_hash": "slide_hash_mismatch: 'count_changed' has "
               + hashlib.sha256(gray(4, 3, [*range(11), 12])).hexdigest() + ", the claim says '"
               + hashlib.sha256(gray(4, 3, range(12))).hexdigest() + "'",
    "px_error_understated": "stage_error_understated: 1/2 at column 0, row 0, channel 0, the claim says 1/4",
    "px_error_overstated": "stage_error_overstated: 1/2 at column 0, row 0, channel 0, the claim says 1, measured",
    "px_source_missing": "e_source_missing: e_source",
    "px_source_unknown": "e_source_unknown: 'estimated' is none of measured, declared, proved",
    "px_border": "stage_error_understated: 1 at column 7, row 0, channel 0, the claim says 1/2",
    "px_chained_no_bound": "chained_level_without_bound: a level that was rounded more than once states its bound",
    "px_chained_called_base": "level_error_understated: 7/8 from halvings at column 0, row 0, channel 0, the bound is 1/2",
    "px_other_ideal": "level_error_understated: 43 from block_mean at column 1, row 0, channel 0, the bound is 1",
    "px_overlap": "tile_overlap: columns [3, 4) lie in two tiles, 7 pixels",
    "px_gap": "tile_gap: columns [4, 5) lie in no tile, 7 pixels",
    "px_areas_add_up": "tile_overlap: columns [3, 4) lie in two tiles, 7 pixels",
    "px_tile_sample": "tile_mismatch: tile 4 (column 1, row 1 of the grid), image and tile at column 6, row 5, channel 0: 56 and 99",
    "px_factor_rounded": "level_factor_mismatch: 4, not 100001/25000; off by 24999/25000 pixel at column 24999",
    "px_factor_row": "level_factor_mismatch: 2, not 45/23; off by 22/23 pixel at row 22",
}


def test_the_script_passes_with_its_counts_alone_and_twice(tmp_path: Path) -> None:
    shutil.copy(SCRIPT, tmp_path / SCRIPT.name)
    for r in (run(SCRIPT), run(SCRIPT), run("-I", SCRIPT.name, cwd=tmp_path)):
        assert (r.returncode, r.stdout, r.stderr) == (0, "PASS=31 FAIL=0\n", "")
    assert run(SCRIPT, "a", "b").returncode == 2


def test_the_script_loads_as_the_baseline_test_loads_it(capsys: pytest.CaptureFixture[str]) -> None:
    """tests/test_scripts.py runs each check script as a module that is not in sys.modules, where a dataclass fails."""
    spec = importlib.util.spec_from_file_location("check_imaging_not_registered", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "check_imaging_not_registered" not in sys.modules and (mod.npass, mod.nfail) == (0, 0) and callable(mod.main)
    assert capsys.readouterr() == ("", "")


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    images, hashes = CHK.built_in()
    # every built-in number: the tables, and the images they name
    files = sorted((name, data.hex(), hashes[name]) for name, data in images.items())
    assert digest([CHK.GENUINE, CHK.PLANTED, files]) == "59c0047c4facea81"
    assert [row[0] for row in CHK.PLANTED] == list(PLANTED) and len(CHK.GENUINE) == 13
    for name, _how, want, claim in CHK.PLANTED:
        got = why(CHK.complete(claim, hashes), images)
        assert got == PLANTED[name] and got.startswith(want + ":")
    for name, claim in CHK.GENUINE:
        assert why(CHK.complete(claim, hashes), images) == "", name
    # the audit reads the table as a literal
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    table = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign) and ast.unparse(n.target) == "PLANTED")
    assert table is not None and ast.literal_eval(table) == CHK.PLANTED


WEAK = [   # what is weakened, the text, its replacement, the line that the copy must print
    ("equality on the first row only", "        for y in range(a.height):\n", "        for y in range(1):\n",
     "planted px_sample_changed/sample_5_is_6: expected pixel_mismatch, got None"),
    ("shape not compared", "    if (a.width, a.height, a.channels, a.bits) != (b.width, b.height, b.channels, b.bits):\n",
     "    if False:\n", "planted px_shape/same_samples_other_shape: expected shape_mismatch, got value_malformed"),
    ("hash not compared", "            if state.hexdigest() != digest:\n", "            if False:\n",
     "planted px_hash/file_changed_after_the_claim: expected slide_hash_mismatch, got None"),
    ("abs dropped", "[abs(a * ideal.den - v) for", "[(a * ideal.den - v) for",
     "16 to 8 bits, every value: stage_sum_mismatch: the differences add up to 0, the claim says 4210560/257"),
    ("border rule ignored", 'return i % size if border == "ring" else min(max(i, 0), size - 1)', "return i % size",
     "planted px_border/ring_called_edge: expected stage_error_understated, got None"),
    ("a smaller error allowed", "    if error > e:\n", "    if False:\n",
     "planted px_error_understated/half_the_error: expected stage_error_understated, got stage_error_overstated"),
    ("a larger error called measured", '    if source == "measured" and error != e:\n', "    if False:\n",
     "planted px_error_overstated/a_bound_called_measured: expected stage_error_overstated, got None"),
    ("e_source not read", 'source = word(got["e_source"], ("measured", "declared", "proved"), "e_source_unknown")',
     'source = "measured"', "planted px_source_unknown/error_called_estimated: expected e_source_unknown, got None"),
    ("e_source may be missing", '"claim input actual ideal e e_source", "sum")\n    source = word(got["e_source"],',
     '"claim input actual ideal e", "sum e_source")\n    source = word(got.get("e_source", "measured"),',
     "planted px_source_missing/error_without_its_source: expected e_source_missing, got None"),
    ("bound of a chained level not required", '    if source == "previous_level" and "bound" not in got:\n', "    if False:\n",
     "planted px_chained_no_bound/rounded_three_times_no_bound: expected chained_level_without_bound, got level_error"),
    ("bound of a level not compared", "    if error > bound:\n", "    if False:\n",
     "planted px_chained_called_base/rounded_three_times_called_once: expected level_error_understated, got None"),
    ("one ideal for both names", 'if kind == "halvings" else [1 << steps]', 'if kind else [1 << steps]',
     "planted px_other_ideal/halvings_called_block_mean: expected level_error_understated, got None"),
    ("overlap test dropped", "        if start < at:\n", "        if False:\n",
     "planted px_overlap/second_column_starts_at_3: expected tile_overlap, got None"),
    ("gap test dropped", "        if start > at:\n", "        if False:\n",
     "planted px_gap/second_column_starts_at_5: expected tile_gap, got None"),
    ("tiles not compared", "                    if want != have:\n", "                    if False:\n",
     "planted px_tile_sample/one_sample_of_one_tile: expected tile_mismatch, got None"),
    ("factor rounded", "        exact = Fraction(n, m)\n", "        exact = Fraction(round(Fraction(n, m)))\n",
     "planted px_factor_rounded/4_for_100001_to_25000: expected level_factor_mismatch, got None"),
]


@pytest.mark.parametrize("what,old,new,seen", WEAK, ids=[w[0] for w in WEAK])
def test_a_weakened_checker_fails(what: str, old: str, new: str, seen: str) -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.count(old) == 1, what
    copy = sbt.outside("check_imaging_" + re.sub(r"\W", "_", what))
    copy.write_text(sbt.stub(text.replace(old, new), SCRIPT), encoding="utf-8")
    r = run(copy)
    assert r.returncode == 1 and f"FAIL {seen}" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- files of claims

def claims_file(folder: Path, claims: object, images: Mapping[str, bytes]) -> Path:
    for path, data in images.items():
        (folder / path).write_bytes(data)
    out = folder / "claims.json"
    out.write_text(json.dumps({"format": "imaging-pixels/1", "claims": claims}), encoding="utf-8")
    return out


def test_the_example_set_passes_until_one_byte_changes(tmp_path: Path) -> None:
    folder = tmp_path / "set"
    r = run(MEASURE, "--claims", folder)
    assert r.returncode == 0 and r.stdout == f"wrote {folder / 'claims.json'}: 13 claims, 39 images\n", r.stderr
    kinds = ["pixel_equality"] + ["stage_error"] * 5 + ["pyramid_level"] * 3 + ["tile_grid"] * 2 + ["level_factor"] * 2
    r = run(SCRIPT, folder / "claims.json")
    assert r.returncode == 0 and r.stderr == ""
    assert r.stdout.splitlines() == [*(f"ok {i} {kind}" for i, kind in enumerate(kinds, 1)), "PASS=13 FAIL=0"]
    claims = json.loads((folder / "claims.json").read_text(encoding="utf-8"))["claims"]
    assert digest(claims) == "c07ca48ba18c0e17"
    assert [(c["e"], c["sum"]) for c in claims[1:6]] == [("1", "2"), ("1/2", "2"), ("1/2", "2"), ("2", "6"), ("128/257", "4210560/257")]
    assert [c.get("bound") for c in claims[6:9]] == ["3/2", None, "1"] and len(claims[10]["tiles"]) == 15
    raw = folder / "sharpen_actual.raw"
    raw.write_bytes(raw.read_bytes()[:-1] + b"\x65")
    r = run(SCRIPT, folder / "claims.json")
    assert r.returncode == 1 and r.stdout.splitlines()[-1] == "PASS=12 FAIL=1"
    assert "FAIL 3 stage_error: slide_hash_mismatch: 'sharpen_actual.raw' has " in r.stdout


COUNT, WRONG = gray(4, 3, range(12)), gray(4, 3, [0, 1, 2, 3, 4, 6, 6, 7, 8, 9, 10, 11])
IMPULSE, ONE, GRID = gray(8, 1, [0] * 7 + [1]), gray(1, 1, [1]), gray(10, 7, range(70))
EQUAL: Claim = {"claim": "pixel_equality", "a": ref("a.raw", COUNT), "b": ref("b.raw", WRONG)}
CHAINED: Claim = {"claim": "pyramid_level", "base": ref("i.raw", IMPULSE), "level": ref("one.raw", ONE), "steps": 3,
                  "ideal": "halvings", "source": "previous_level"}
TILED: Claim = {"claim": "tile_grid", "image": ref("g.raw", GRID), "columns": [[0, 4], [4, 8], [8, 10]], "rows": [[0, 4], [4, 7]]}
FACTOR: Claim = {"claim": "level_factor", "base_size": [100001, 70], "level_size": [25000, 35], "factor": ["100001/25000", "2"]}
IMAGES = {"a.raw": COUNT, "b.raw": WRONG, "i.raw": IMPULSE, "one.raw": ONE, "g.raw": GRID}


@pytest.mark.parametrize("wrong,right,reason", [
    (EQUAL, {**EQUAL, "b": EQUAL["a"]}, "pixel_mismatch"),
    (CHAINED, {**CHAINED, "bound": "7/8"}, "chained_level_without_bound"),
    ({**TILED, "columns": [[0, 4], [3, 8], [8, 10]]}, TILED, "tile_overlap"),
    ({**FACTOR, "factor": ["4", "2"]}, FACTOR, "level_factor_mismatch")], ids=lambda x: x if isinstance(x, str) else "")
def test_the_four_faults_of_the_plan_as_files(tmp_path: Path, wrong: Claim, right: Claim, reason: str) -> None:
    r = run(SCRIPT, claims_file(tmp_path, [right, wrong], IMAGES))
    first, second, last = r.stdout.splitlines()
    assert r.returncode == 1 and first == f"ok 1 {right['claim']}" and last == "PASS=1 FAIL=1"
    assert second.startswith(f"FAIL 2 {wrong['claim']}: {reason}: ")


FORMS = [   # the text of a claims file that is refused as a whole, and the reason
    ('{"format": "imaging-pixels/1", "claims": [{"claim": "level_factor", "claim": "tile_grid"}]}', "key_doubled: 'claim'"),
    ('{"format": "imaging-pixels/1", "format": "imaging-pixels/1", "claims": []}', "key_doubled: 'format'"),
    ('{"format": "imaging-pixels/1", "claims": []}', "claims_malformed: no claim in the file"),
    ('{"format": "imaging-pixels/2", "claims": [1]}', "format_unknown"), ('{"format": "imaging-pixels/1"}', "key_missing: claims"),
    ('{"format": "imaging-pixels/1", "claims": [1], "note": ""}', "key_unknown: 'note'"), ("[]", "value_malformed"),
    ('{"format": "imaging-pixels/1", "claims": {}}', "value_malformed"), ("{", "claims_malformed"), ("[" * 100_000, "claims_malformed"),
]


@pytest.mark.parametrize("text,reason", FORMS, ids=[str(i) for i in range(len(FORMS))])
def test_a_file_of_another_form_is_refused(tmp_path: Path, text: str, reason: str) -> None:
    (tmp_path / "c.json").write_text(text, encoding="utf-8")
    r = run(SCRIPT, tmp_path / "c.json")
    assert r.returncode == 1 and r.stdout.startswith(f"FAIL c.json: {reason}{'' if ':' in reason else ':'}"), r.stderr
    assert r.stdout.endswith("\nPASS=0 FAIL=1\n")
    assert run(SCRIPT, tmp_path / "no.json").stdout.startswith("FAIL no.json: claims_malformed: ")


def test_a_path_stays_below_the_folder_of_the_claims(tmp_path: Path) -> None:
    folder = tmp_path / "set"
    (folder / "sub").mkdir(parents=True)
    (tmp_path / "out.raw").write_bytes(COUNT)
    (folder / "sub" / "in.raw").write_bytes(COUNT)
    (folder / "link.raw").symlink_to(tmp_path / "out.raw")
    (folder / "good_link.raw").symlink_to(folder / "sub" / "in.raw")
    files = CHK.Files(CHK.below(folder))

    def said(path: object) -> str:
        claim = {"claim": "pixel_equality", "a": {**ref("", COUNT), "path": path}, "b": ref("sub/in.raw", COUNT)}
        return CHK.decide(claim, files) or ""
    assert said("sub/in.raw") == said("./sub/in.raw") == said("good_link.raw") == ""
    for path in ("../out.raw", "sub/../../out.raw", "sub/../sub/in.raw", str(tmp_path / "out.raw"),
                 str(folder / "sub" / "in.raw"), "link.raw"):
        assert said(path).startswith(f"path_outside: '{path[:70]}")
    assert said("sub/no.raw") == "file_missing: 'sub/no.raw'" and said("sub") == "file_missing: 'sub'"
    (folder / "circle.raw").symlink_to("circle.raw")
    assert said("circle.raw").startswith("file_missing: ")
    # no claim writes a line of the output, and none ends the run
    claims = [{"claim": kind, "a": {"path": path, "sha256": ""}, "b": 0}
              for kind in ("pixel_equality", "x\nok 9") for path in ("x\nok 9", "../\udc80")]
    r = run(SCRIPT, claims_file(folder, claims, {}))
    assert r.returncode == 1 and [x.split(":")[0] for x in r.stdout.splitlines()] == [
        "FAIL 1 pixel_equality", "FAIL 2 pixel_equality", "FAIL 3 claim", "FAIL 4 claim", "PASS=0 FAIL=4"]
    assert said("a\0b").startswith("value_malformed: ") and said(1).startswith("value_malformed: ")


@pytest.mark.parametrize("data", [
    b"raw/1 2 1 1 8\n\0", b"raw/1 2 1 1 8\n\0\0\0", b"raw/1 1 1 1 16\n\0", b"raw/2 1 1 1 8\n\0", b"raw/1 1 1 2 8\n\0\0",
    b"raw/1 1 1 1 12\n\0\0", b"raw/1 0 1 1 8\n", b"raw/1 01 1 1 8\n\0", b"raw/1  1 1 1 8\n\0", b"raw/1 1 1 1 8", b"raw/1 1 1 1 8\r\n\0",
    b"raw/1 -1 -1 1 8\n\0", b"", b"xraw/1 1 1 1 8\n\0", b"raw/1 1 1 1 8 \n\0"])
def test_a_file_that_is_no_raw_file_is_refused(data: bytes) -> None:
    good = b"raw/1 1 1 1 8\n\0"
    assert why({"claim": "pixel_equality", "a": ref("a", good), "b": ref("a", good)}, {"a": good}) == ""
    assert why({"claim": "pixel_equality", "a": ref("a", data), "b": ref("a", data)}, {"a": data}).startswith("raw_malformed: 'a': ")


# ------------------------------------------------------------------------------------------- the form of a claim

READ = gray(8, 1, [100] * 6 + [101] * 2)
STAGE: Claim = {"claim": "stage_error", "input": ref("a", gray(8, 1, [100] * 8)), "actual": ref("b", READ), "ideal": [], "e": "1",
                "sum": "2", "e_source": "measured"}
STAGE_FILES = {"a": gray(8, 1, [100] * 8), "b": READ}
STENCIL: Claim = {"map": "stencil", "axis": "x", "kernel": ["0", "1", "0"], "border": "ring"}
LEVEL: Claim = {**CHAINED, "bound": "7/8"}
MALFORMED: list[tuple[object, str]] = [
    ({**STAGE, "note": ""}, "key_unknown: 'note'"), ({k: v for k, v in STAGE.items() if k != "e"}, "key_missing: e"),
    ({**STAGE, "claim": "stage_errors"}, "claim_unknown"), ({**STAGE, "claim": ["stage_error"]}, "claim_unknown"),
    ({"a": 1}, "key_missing: claim"), (7, "value_malformed"), (None, "value_malformed"),
    *(({**STAGE, "e": e}, "fraction_malformed") for e in (
        "2/2", "1.0", "+1", " 1", "1 ", "01", "-0", "0/1", "1/0", "1/-1", "1e0", "", "\u0661", "1\n", 1, 1.0, None, True)),
    ({**STAGE, "sum": 2}, "fraction_malformed: sum is a canonical fraction as a string, not 2"),
    ({**STAGE, "e_source": None}, "e_source_unknown"),
    ({**STAGE, "e": "1" * 5000}, "value_malformed"),
    ({**STAGE, "input": "a"}, "value_malformed"), ({**STAGE, "input": {"path": "a"}}, "key_missing: sha256"),
    ({**STAGE, "input": {**ref("a", b""), "size": 1}}, "key_unknown: 'size'"),
    ({**STAGE, "input": {"path": "a", "sha256": 1}}, "value_malformed"),
    ({**STAGE, "ideal": "identity"}, "value_malformed: ideal is a list, not 'identity'"),
    ({**STAGE, "ideal": ["identity"]}, "value_malformed"),
    ({**STAGE, "ideal": [{}]}, "key_missing: map"), ({**STAGE, "ideal": [{"map": "gamma"}]}, "map_unknown"),
    ({**STAGE, "ideal": [{**STENCIL, "border": "mirror"}]}, "map_unknown"),
    ({**STAGE, "ideal": [{**STENCIL, "axis": "z"}]}, "map_unknown"),
    ({**STAGE, "ideal": [{k: v for k, v in STENCIL.items() if k != "border"}]}, "key_missing: border"),
    ({**STAGE, "ideal": [{**STENCIL, "kernel": ["1", "0"]}]}, "map_unknown"),
    ({**STAGE, "ideal": [{**STENCIL, "kernel": []}]}, "map_unknown"),
    ({**STAGE, "ideal": [{**STENCIL, "kernel": [1]}]}, "fraction_malformed: a weight is a canonical fraction as a string, not 1"),
    ({**STAGE, "ideal": [{**STENCIL, "size": 1}]}, "key_unknown"),
    ({**STAGE, "ideal": [{"map": "affine", "factor": "1"}]}, "key_missing: offset"),
    ({**STAGE, "ideal": [{"map": "affine", "factor": 0.5, "offset": "0"}]}, "fraction_malformed: factor is "),
    ({**STAGE, "ideal": [{"map": "affine", "factor": "1", "offset": "1/2/3"}]}, "fraction_malformed: offset is "),
    ({**STAGE, "ideal": [{"map": "table", "entries": [0] * 256}]}, "fraction_malformed: an entry is "),
    ({**STAGE, "ideal": [{"map": "table", "entries": "0"}]}, "value_malformed: entries is a list"),
    ({**STAGE, "ideal": [{**STENCIL, "kernel": "1"}]}, "value_malformed: kernel is a list"),
    ({**STAGE, "ideal": [{"map": "table", "entries": ["0"] * 255}]}, "map_unknown"),
    ({**STAGE, "ideal": [{"map": "table", "entries": ["0"] * 257}]}, "map_unknown"),
    ({**STAGE, "ideal": [STENCIL, {"map": "table", "entries": ["0"] * 100}]}, "map_unknown: a table without an entry for 100"),
    ({**STAGE, "ideal": [{"map": "affine", "factor": "1/3", "offset": "0"}, {"map": "table", "entries": ["0"] * 256}]},
     "map_unknown: a table without an entry for 100/3"),
    ({**STAGE, "ideal": [{"map": "affine", "factor": "-1", "offset": "0"}, {"map": "table", "entries": ["0"] * 256}]},
     "map_unknown: a table without an entry for -100"),
    ({**STAGE, "ideal": [{"map": "blocks", "size": 0}]}, "value_malformed: size is a whole number from 1 on, not 0"),
    ({**STAGE, "ideal": [{"map": "blocks", "size": "2"}]}, "value_malformed"),
    ({**STAGE, "ideal": [{"map": "blocks", "size": 2}]}, "shape_mismatch"),
    ({**LEVEL, "ideal": "mean"}, "ideal_unknown: 'mean' is none of block_mean, halvings"),
    ({**LEVEL, "source": "level_2"}, "source_unknown"),
    ({**LEVEL, "steps": -1}, "value_malformed: steps is a whole number from 0 on, not -1"),
    ({**LEVEL, "steps": 3.0}, "value_malformed"), ({**LEVEL, "steps": True}, "value_malformed"),
    ({**LEVEL, "bound": 1}, "fraction_malformed: bound is "),
    ({**LEVEL, "steps": 2}, "level_size_mismatch: 1 x 1, not 2 x 1"), ({**LEVEL, "bound": "6/7"}, "level_error_understated"),
    ({**TILED, "columns": [[0, 4], [4, 4], [4, 10]]}, "tile_empty"),
    ({**TILED, "columns": [[0, 4], [8, 4], [4, 10]]}, "tile_empty"),
    ({**TILED, "columns": [[0, 4], [4, 11]]}, "tile_outside"), ({**TILED, "columns": [[-1, 4], [4, 10]]}, "tile_outside"),
    ({**TILED, "columns": [[0, 4], [4, 9]]}, "tile_gap: columns [9, 10) lie in no tile, 7 pixels"),
    ({**TILED, "columns": []}, "tile_gap"),
    ({**TILED, "rows": [[1, 7]]}, "tile_gap: rows [0, 1) lie in no tile, 10 pixels"),
    ({**TILED, "columns": [[0, 10], [2, 4]]}, "tile_overlap: columns [2, 4) lie in two tiles, 14 pixels"),
    ({**TILED, "rows": [[0, 7], [0, 7]]}, "tile_overlap: rows [0, 7) lie in two tiles, 70 pixels"),
    ({**TILED, "columns": [[0, 4, 1], [4, 10]]}, "value_malformed"),
    ({**TILED, "columns": [[0, 4.0], [4, 10]]}, "value_malformed: columns is a whole number, not 4.0"),
    ({**TILED, "columns": [[False, 4], [4, 10]]}, "value_malformed"),
    ({**TILED, "tiles": 6}, "value_malformed: tiles is a list"),
    ({**TILED, "tiles": []}, "tile_count_mismatch: 0 tiles for 3 columns and 2 rows"),
    ({**TILED, "tiles": [ref("g.raw", GRID)] * 6}, "tile_mismatch: tile 0 (column 0, row 0 of the grid) is 10 x 7, channels 1, bits 8, "
                                                   "its place is 4 x 4, channels 1, bits 8"),
    ({**FACTOR, "level_size": [0, 35]}, "value_malformed"), ({**FACTOR, "level_size": [25000]}, "value_malformed"),
    ({**FACTOR, "factor": ["2"]}, "value_malformed: factor is a list of 2, not ['2']"),
    ({**FACTOR, "factor": [4, 2]}, "fraction_malformed: a factor is "),
]


@pytest.fixture
def digits_of_a_plain_interpreter() -> Iterator[None]:
    """The checker runs as a program of its own, where Python reads whole numbers of at most 4300 digits. custodes_cert, which other
    tests load, lifts that limit for the whole process."""
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(before)


@pytest.mark.parametrize("claim,reason", MALFORMED, ids=[f"{i}-{m[1].split(':')[0]}" for i, m in enumerate(MALFORMED)])
def test_a_malformed_claim_is_refused_by_name(claim: object, reason: str, digits_of_a_plain_interpreter: None) -> None:
    images = {**STAGE_FILES, **IMAGES}
    assert [why(good, images) for good in (STAGE, LEVEL, TILED, FACTOR)] == [""] * 4
    got = why(claim, images)
    assert got.startswith(reason) and got.split(": ")[0] == reason.split(":")[0] and ": " in got


# ------------------------------------------------------------------------------------------- what each kind decides

def test_equality_looks_at_every_sample_and_at_the_form() -> None:
    color = Raw(2, 2, 3, 16, tuple(range(300, 312)))
    data = raw_bytes(color)
    same = {"claim": "pixel_equality", "a": ref("a", data), "b": ref("a", data)}
    assert why(same, {"a": data}) == ""
    for i in range(12):
        other = raw_bytes(Raw(2, 2, 3, 16, tuple(s + (j == i) for j, s in enumerate(color.samples))))
        assert why({**same, "b": ref("b", other)}, {"a": data, "b": other}) == (
            f"pixel_mismatch: column {i // 3 % 2}, row {i // 6}, channel {i % 3}: {300 + i} and {301 + i}")
    one, wide, deep = gray(6, 1, [0] * 6), raw_bytes(Raw(2, 1, 3, 8, (0,) * 6)), gray(6, 1, [0] * 6, bits=16)
    for other in (wide, deep):
        assert why({**same, "a": ref("a", one), "b": ref("b", other)}, {"a": one, "b": other}).startswith("shape_mismatch: 6 x 1, ")


def test_a_bound_may_be_larger_and_a_measured_error_may_not() -> None:
    for source, e, reason in (("measured", "1", ""), ("measured", "2", "stage_error_overstated"),
                              ("measured", "1/2", "stage_error_understated"), ("declared", "2", ""),
                              ("proved", "2", ""), ("declared", "1", ""), ("proved", "1", ""),
                              ("declared", "1/2", "stage_error_understated"), ("proved", "-1", "stage_error_understated")):
        assert why({**STAGE, "e": e, "e_source": source}, STAGE_FILES).split(":")[0] == reason
    for source in ("measured", "declared", "proved"):   # a stated sum is exact, whatever the source
        for total in ("1", "3"):
            assert why({**STAGE, "sum": total, "e_source": source}, STAGE_FILES) == (
                f"stage_sum_mismatch: the differences add up to 2, the claim says {total}")
    assert why({k: v for k, v in STAGE.items() if k != "sum"}, STAGE_FILES) == ""


def test_the_place_that_is_named_is_the_first_one_with_the_largest_error() -> None:
    flat, off = Raw(3, 3, 3, 8, (9,) * 27), [9] * 27
    off[13], off[16], off[25] = 10, 5, 13        # row 1: channel 1 of columns 1 and 2, row 2: channel 1 of column 2
    a, b = raw_bytes(flat), raw_bytes(Raw(3, 3, 3, 8, tuple(off)))
    claim = {**STAGE, "input": ref("a", a), "actual": ref("b", b), "sum": "9"}
    assert why({**claim, "e": "4"}, {"a": a, "b": b}) == ""
    assert why({**claim, "e": "1"}, {"a": a, "b": b}) == (
        "stage_error_understated: 4 at column 2, row 1, channel 1, the claim says 1")


def test_a_table_after_another_map_and_the_smallest_sizes() -> None:
    """Later in an ideal a table needs an entry for every value that arrives, and no more."""
    given = Raw(3, 1, 1, 8, (0, 10, 20))
    maps: list[Claim] = [{"map": "affine", "factor": "1/10", "offset": "0"}, {"map": "table", "entries": ["7", "5/2", "1"]}]
    assert measure.apply(maps, given) == [7, Fraction(5, 2), 1]
    actual = Raw(3, 1, 1, 8, (7, 3, 1))
    claim = measure.measure_stage("t", given, actual, maps)
    assert claim["e"] == claim["sum"] == "1/2"
    assert why(claim, {"t_input.raw": raw_bytes(given), "t_actual.raw": raw_bytes(actual)}) == ""
    for factor in ("1/20", "-1/10", "3/20"):    # a value between two entries, below the first, above the last
        with pytest.raises(Refused, match="^map_unknown$"):
            measure.apply([{**maps[0], "factor": factor}, maps[1]], given)
        assert why({**claim, "ideal": [{**maps[0], "factor": factor}, maps[1]]},
                   {"t_input.raw": raw_bytes(given), "t_actual.raw": raw_bytes(actual)}).startswith("map_unknown: ")
    assert why({"claim": "level_factor", "base_size": [2, 1], "level_size": [1, 1], "factor": ["2", "1"]}, {}) == ""


def test_a_table_has_no_entry_below_its_first() -> None:
    """The one value without an entry is -1: a table read from its end would answer it with the last entry."""
    given, last_for_first = Raw(3, 1, 1, 8, (0, 1, 2)), Raw(3, 1, 1, 8, (9, 5, 7))
    maps: list[Claim] = [{"map": "affine", "factor": "1", "offset": "-1"}, {"map": "table", "entries": ["5", "7", "9"]}]
    with pytest.raises(Refused, match="^map_unknown$"):
        measure.apply(maps, given)
    a, b = raw_bytes(given), raw_bytes(last_for_first)
    claim = {**STAGE, "input": ref("a", a), "actual": ref("b", b), "ideal": maps, "e": "0", "sum": "0"}
    assert why(claim, {"a": a, "b": b}) == "map_unknown: a table without an entry for -1"
    assert why({**claim, "ideal": [{**maps[0], "offset": "0"}, maps[1]], "e": "4", "sum": "8"}, {"a": a, "b": b}) == ""


def test_an_ideal_has_at_most_64_maps() -> None:
    """64 maps of each kind are decided; one more is refused by name, in both files, before an image is opened."""
    given = Raw(3, 2, 1, 8, (0, 10, 20, 30, 40, 50))
    data, table = raw_bytes(given), [str(v) for v in range(256)]
    stencils: list[measure.Map] = [{**STENCIL, "axis": axis, "border": border} for axis in "xy" for border in ("ring", "edge")]
    for m in (*stencils, {"map": "affine", "factor": "1", "offset": "0"}, {"map": "table", "entries": table}, {"map": "blocks", "size": 1}):
        claim = measure.measure_stage("s", given, given, [m] * 64)
        assert claim["e"] == claim["sum"] == "0" and why(claim, {"s_input.raw": data, "s_actual.raw": data}) == ""
        for n in (65, 1200):
            assert why({**claim, "ideal": [m] * n}, {}) == f"ideal_too_long: {n} maps, at most 64"
            with pytest.raises(Refused, match="^ideal_too_long$"):
                measure.apply([m] * n, given)


def test_a_claim_nested_too_deep_is_no_missing_file() -> None:
    deep: list[object] = []
    for _ in range(200_000):
        deep = [deep]
    assert why(deep, {}).startswith("value_malformed: ")
    assert why({**STAGE, "e": deep}, STAGE_FILES).startswith("value_malformed: ")


def test_the_place_and_the_direction_of_a_kernel() -> None:
    """Entry j of a kernel of width 2r + 1 weighs the sample j - r places to the right or down; both borders, both axes."""
    v = [1, 2, 4, 8]
    shifted = {("ring", 0): [8, 1, 2, 4], ("ring", 2): [2, 4, 8, 1], ("edge", 0): [1, 1, 2, 4], ("edge", 2): [2, 4, 8, 8]}
    for (border, j), want in shifted.items():
        for axis, size in (("x", (4, 1)), ("y", (1, 4))):
            m = {"map": "stencil", "axis": axis, "kernel": [str(int(i == j)) for i in range(3)], "border": border}
            a, b = gray(*size, v), gray(*size, want)
            claim = {**STAGE, "input": ref("a", a), "actual": ref("b", b), "ideal": [m], "e": "0", "sum": "0"}
            assert why(claim, {"a": a, "b": b}) == ""
            assert measure.apply([m], Raw(*size, 1, 8, tuple(v))) == want


def test_a_level_against_both_ideals() -> None:
    """Two halvings are not the mean of four when a side leaves 3 modulo 4; a level may be rounded half up or half to even."""
    def half_up(x: Fraction) -> int:
        return int(x + Fraction(1, 2))
    for width in range(1, 41):
        base = Raw(width, 1, 1, 16, tuple(i * i for i in range(width)))
        halved, mean = (measure.apply([{"map": "blocks", "size": s}] * k, base) for s, k in ((2, 2), (4, 1)))
        assert (halved != mean) == (width % 4 == 3)
        for ideal, exact in (("halvings", halved), ("block_mean", mean)):
            for samples in (tuple(round(x) for x in exact), tuple(half_up(x) for x in exact)):
                level = Raw(len(exact), 1, 1, 16, samples)
                claim: Claim = {"claim": "pyramid_level", "base": measure.named("a", base), "level": measure.named("b", level),
                                "steps": 2, "ideal": ideal, "source": "base"}
                assert why(claim, {"a": raw_bytes(base), "b": raw_bytes(level)}) == ""
    dark, light = gray(3, 3, [0] * 9), raw_bytes(Raw(1, 1, 3, 8, (0, 0, 0)))
    claim = {**LEVEL, "base": ref("a", dark), "level": ref("b", light), "bound": "9"}
    assert why(claim, {"a": dark, "b": light}).startswith("shape_mismatch: ")
    for steps in (0, 2, 5, 10 ** 30):     # none at all, and more than there is to halve
        small = dark if steps == 0 else gray(1, 1, [0])
        for ideal in ("halvings", "block_mean"):
            assert why({**claim, "level": ref("b", small), "steps": steps, "ideal": ideal, "bound": "0"}, {"a": dark, "b": small}) == ""


def test_the_geometry_of_a_whole_slide() -> None:
    """100,001 pixels in tiles of 256: 390 full columns and one of 161. No image of this size is made."""
    wide = CHK.cut(100001, 256)
    assert len(wide) == 391 and wide[389:] == [[99584, 99840], [99840, 100001]]
    assert CHK.intervals(wide, "columns", 100001, 100001) == [(a, b) for a, b in wide]
    assert CHK.refusal(lambda: CHK.intervals(wide[:7] + wide[8:], "columns", 100001, 100001)) == (
        "tile_gap: columns [1792, 2048) lie in no tile, 25600256 pixels")


def test_a_grid_in_any_order_and_with_its_tiles() -> None:
    images, hashes = CHK.built_in()
    claim = CHK.complete(CHK.GENUINE[9][1], hashes)
    assert claim["claim"] == "tile_grid" and why(claim, images) == ""
    turned = {**claim, "columns": claim["columns"][::-1], "rows": claim["rows"][::-1], "tiles": claim["tiles"][::-1]}
    assert why(turned, images) == ""
    assert why({**claim, "tiles": claim["tiles"][::-1]}, images).startswith("tile_mismatch: tile 0 ")
    assert why({**claim, "tiles": claim["tiles"][:5]}, images).startswith("tile_count_mismatch: 5 tiles")
    deep = gray(4, 4, [10 * y + x for y in range(4) for x in range(4)], bits=16)
    assert why({**claim, "tiles": [ref("deep", deep), *claim["tiles"][1:]]}, {**images, "deep": deep}).startswith("tile_mismatch: tile 0 ")
    color = Raw(3, 2, 3, 8, tuple(range(18)))
    parts = {"left": Raw(2, 2, 3, 8, (0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14)), "right": Raw(1, 2, 3, 8, (6, 7, 8, 15, 16, 17)),
             "wrong": Raw(1, 2, 3, 8, (6, 7, 8, 15, 0, 17)), "image": color}
    data = {name: raw_bytes(raw) for name, raw in parts.items()}
    claim = {"claim": "tile_grid", "image": ref("image", data["image"]), "columns": [[0, 2], [2, 3]], "rows": [[0, 2]]}
    assert why({**claim, "tiles": [ref(n, data[n]) for n in ("left", "right")]}, data) == ""
    assert why({**claim, "tiles": [ref(n, data[n]) for n in ("left", "wrong")]}, data) == (
        "tile_mismatch: tile 1 (column 1, row 0 of the grid), image and tile at column 2, row 1, channel 1: 16 and 0")


# ------------------------------------------------------------------------------------------- the producer

def random_maps(rng: random.Random, bits: int) -> list[measure.Map]:
    def q() -> str:
        return str(Fraction(rng.randint(-6, 6), rng.randint(1, 5)))
    make: dict[str, Callable[[], measure.Map]] = {
        "stencil": lambda: {"map": "stencil", "axis": rng.choice("xy"), "kernel": [q() for _ in range(rng.choice((1, 3, 5, 9)))],
                            "border": rng.choice(("ring", "edge"))},
        "affine": lambda: {"map": "affine", "factor": q(), "offset": q()},
        "blocks": lambda: {"map": "blocks", "size": rng.randint(1, 4)}}
    maps = [make[rng.choice(list(make))]() for _ in range(rng.randint(0, 3))]
    if bits == 8 and rng.random() < 0.3:
        entries = [str(rng.randint(0, 255)) for _ in range(256)]
        maps = [{"map": "table", "entries": entries}] * rng.randint(1, 2) + maps
    return maps


def test_producer_and_checker_agree_on_random_images() -> None:
    rng = random.Random(2026)
    kinds: set[object] = set()
    for _ in range(200):
        w, h, c, bits, out_bits = rng.randint(1, 7), rng.randint(1, 7), rng.choice((1, 3)), rng.choice((8, 16)), rng.choice((8, 16))
        given = Raw(w, h, c, bits, tuple(rng.randrange(1 << bits) for _ in range(w * h * c)))
        maps = random_maps(rng, bits)
        kinds |= {(m["map"], m.get("axis"), m.get("border")) for m in maps}
        for m in maps:
            if m["map"] == "blocks":
                w, h = -(-w // cast_int(m["size"])), -(-h // cast_int(m["size"]))
        near = [round(x) + rng.randint(-1, 1) for x in measure.apply(maps, given)]
        actual = Raw(w, h, c, out_bits, tuple(min(max(v, 0), (1 << out_bits) - 1) for v in near))
        claim = measure.measure_stage("s", given, actual, maps)
        images = {"s_input.raw": raw_bytes(given), "s_actual.raw": raw_bytes(actual)}
        assert why(claim, images) == "", claim
        e, total, little = Fraction(str(claim["e"])), Fraction(str(claim["sum"])), Fraction(1, 10 ** 9 + 7)
        assert why({**claim, "e": str(e + little)}, images).startswith("stage_error_overstated: ")
        assert why({**claim, "e": str(e + little), "e_source": "declared"}, images) == ""
        assert why({**claim, "e": str(e - little), "e_source": "declared"}, images).startswith("stage_error_understated: ")
        assert why({**claim, "sum": str(total + little)}, images).startswith("stage_sum_mismatch: ")
    assert kinds == {("table", None, None), ("affine", None, None), ("blocks", None, None),
                     *(("stencil", axis, border) for axis in "xy" for border in ("ring", "edge"))}


def cast_int(value: object) -> int:
    assert isinstance(value, int)
    return value


def test_levels_of_random_images_fit_their_ideal_and_nothing_tighter() -> None:
    rng = random.Random(7)
    for _ in range(60):
        w, h, c, steps = rng.randint(1, 13), rng.randint(1, 13), rng.choice((1, 3)), rng.randint(1, 4)
        base = Raw(w, h, c, 8, tuple(rng.randrange(256) for _ in range(w * h * c)))
        for chained, ideal, maps in ((True, "halvings", [{"map": "blocks", "size": 2}] * steps),
                                     (False, "block_mean", [{"map": "blocks", "size": 2 ** steps}])):
            level = levels(base, steps, chained)[-1]
            exact = measure.largest_error(level, measure.apply(maps, base))
            assert exact <= (Fraction(steps, 2) if chained else Fraction(1, 2))
            claim: Claim = {"claim": "pyramid_level", "base": measure.named("a", base), "level": measure.named("b", level),
                            "steps": steps, "ideal": ideal, "source": "previous_level", "bound": str(exact)}
            images = {"a": raw_bytes(base), "b": raw_bytes(level)}
            assert why(claim, images) == ""
            assert why({**claim, "bound": str(exact - Fraction(1, 10 ** 9))}, images).startswith("level_error_understated: ")


def test_the_measured_numbers_of_the_small_chain() -> None:
    sharpen, blur = ({"map": "stencil", "axis": "x", "kernel": kernel, "border": "ring"}
                     for kernel in (["-1/2", "2", "-1/2"], ["1/4", "1/2", "1/4"]))
    given, read = slide("flat100_gray8"), Raw(8, 1, 1, 8, (100,) * 6 + (101,) * 2)
    sharp, blurred = Raw(8, 1, 1, 8, (100,) * 6 + (102,) * 2), Raw(8, 1, 1, 8, (101, 100, 100, 100, 100, 101, 102, 102))
    half = Fraction(1, 2)
    assert measure.apply([sharpen], read) == [100 - half, 100, 100, 100, 100, 100 - half, 101 + half, 101 + half]
    assert measure.largest_error(sharp, measure.apply([sharpen], read)) == half
    assert measure.largest_error(blurred, measure.apply([blur], sharp)) == half
    assert measure.summed_error(sharp, measure.apply([sharpen], read)) == 2 == measure.summed_error(read, measure.apply([], given))
    assert measure.largest_error(blurred, measure.apply([sharpen, blur], given)) == 2
    assert measure.measure_stage("sharpen", read, sharp, [sharpen]) == {
        "claim": "stage_error", "input": {"path": "sharpen_input.raw", "sha256": raw_sha256(read)},
        "actual": {"path": "sharpen_actual.raw", "sha256": raw_sha256(sharp)}, "ideal": [sharpen], "e": "1/2", "sum": "2",
        "e_source": "measured"}


def test_dropping_the_low_byte_is_no_rounding() -> None:
    ramp = slide("ramp_gray16")
    cut = Raw(256, 256, 1, 8, tuple(v // 256 for v in ramp.samples))
    assert measure.largest_error(cut, measure.apply([{"map": "affine", "factor": "1/257", "offset": "0"}], ramp)) == Fraction(255, 257)


NOT_MEASURED: list[tuple[list[Claim], str]] = [
    ([{"map": "gamma"}], "map_unknown"), ([{}], "map_unknown"), ([{**STENCIL, "border": "mirror"}], "map_unknown"),
    ([{**STENCIL, "axis": "z"}], "map_unknown"), ([{**STENCIL, "kernel": ["1", "1"]}], "map_unknown"),
    ([{**STENCIL, "kernel": "1"}], "map_unknown"), ([{**STENCIL, "size": 1}], "map_unknown"),
    ([{**STENCIL, "kernel": [1.0]}], "fraction_malformed"),
    ([{"map": "affine", "factor": 0.5, "offset": "0"}], "fraction_malformed"),
    ([{"map": "affine", "factor": "0.5", "offset": "0"}], "fraction_malformed"),
    ([{"map": "affine", "factor": "1/0", "offset": "0"}], "fraction_malformed"),
    ([{"map": "affine", "factor": "1", "offset": "x"}], "fraction_malformed"),
    ([{"map": "blocks", "size": 0}], "map_unknown"), ([{"map": "blocks", "size": "2"}], "map_unknown"),
    ([{"map": "table", "entries": ["0"] * 255}], "map_unknown"),
    ([STENCIL, {"map": "table", "entries": ["0"] * 100}], "map_unknown"),
    ([{"map": "blocks", "size": 2}], "shape_mismatch")]


@pytest.mark.parametrize("maps,reason", NOT_MEASURED, ids=[f"{i}-{m[1]}" for i, m in enumerate(NOT_MEASURED)])
def test_the_producer_refuses_what_it_cannot_measure(maps: list[Claim], reason: str) -> None:
    flat = slide("flat100_gray8")
    with pytest.raises(Refused, match=f"^{reason}$"):
        measure.measure_stage("x", flat, flat, maps)


def test_the_producer_refuses_images_of_another_size() -> None:
    a, b, c = (Raw(w, h, n, 8, (0,) * 12) for w, h, n in ((4, 3, 1), (3, 4, 1), (4, 1, 3)))
    for other in (b, c):
        with pytest.raises(Refused, match="^shape_mismatch$"):
            measure.measure_stage("x", a, other, [])
    with pytest.raises(Refused, match="^shape_mismatch$"):
        measure.largest_error(a, [Fraction(0)] * 11)


# ------------------------------------------------------------------------------------------- what the two files may use

def test_producer_and_checker_are_independent_and_exact() -> None:
    for path, own in ((SCRIPT, set[str]()), (MEASURE, {"tools"})):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = list(ast.walk(tree))
        names = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names} | {
            n.module or "." * n.level for n in nodes if isinstance(n, ast.ImportFrom)}
        assert {n.split(".")[0] for n in names} - set(sys.stdlib_module_names) == own, names
        assert {n for n in names if n.startswith("tools")} == ({"tools.imaging.gen_slides"} if own else set())
        # no number with a decimal point, no call that makes one, no division sign on plain whole numbers in the checker
        assert not [n.lineno for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, (float, complex))]
        assert not {n.id for n in nodes if isinstance(n, ast.Name)} & {"float", "complex", "importlib", "__import__", "eval", "exec"}
        if not own:
            divided = [ast.unparse(n) for n in nodes if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)]
            assert divided == ["root / path"] and not [n for n in nodes if isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Div)]


def test_the_words_the_checker_leaves_out_and_the_sentence_it_keeps() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"tifffile|\bPIL\b|numpy|float", text)
    sentence = "These checks are about the listed files. They say nothing about other images, decoders or displays."
    document = (ROOT / "docs" / "imaging" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    assert sentence in text and sentence in document
    assert set(CHK.KINDS) == set(re.findall(r"^\| `([a-z_]+)` \|.*exact Python check", document, re.M))
