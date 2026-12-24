"""The imaging family of tools/independent/z3_certs.py (v0.1.9 step 8): Z3 confirms the corpus, refutes every planted
fault on the numbers for its own reason, refuses every fault of form, and each of its conditions, taken out in a copy, lets
exactly its fault through. No Lean here."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from custodes_cert import schema  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

Z3 = ROOT / "tools" / "independent" / "z3_certs.py"
FAULTS = ROOT / "python" / "faults" / "imaging"
FIX = ROOT / "tools" / "independent" / "fixtures" / "z3"
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # this run's sabotage copies (unique, D6)
OVER, UNDER, FORCED = "a chain of errors ends above U", "no chain of errors ends at U", "the data force"
WANT = {"stack_swapped_order": OVER, "stack_last_stage_dropped": UNDER, "stack_factor_understated": "above its factor 1",
        "stack_round_without_error": "rounds, which costs up to 1/2", "stack_scope_exceeds_evidence": "about all inputs",
        "stack_proved_without_theorem": "cannot have an error of source proved",
        "stack_measured_exceeds_bound": "the measured error 5 is above U = 4",
        "stack_dominant_wrong": "not the first largest summand", "stack_dominant_not_first": "not the first largest summand",
        "stack_tie_claimed_pass": FORCED, "stack_tie_claimed_fail": FORCED,
        "grid_gap": "lies in no cell", "grid_overlap": "lies in two cells", "grid_empty_column": "from 4 to 4 is empty",
        "grid_end_short": "lies in no cell", "grid_row_overlap": "a pixel of the y axis lies in two cells",
        "grid_factor_rounded": "not the factor 4", "grid_row_factor": "not the factor 2"}
FORM = ("stack_error_negative", "stack_weights_missing", "stack_kind_unknown", "stack_error_decimal",
        "stack_error_not_reduced", "grid_row_end_missing", "grid_level_width_zero", "grid_factor_not_reduced")
NEW = {"img_bound_not_reached": UNDER, "img_between_claimed_fail": FORCED, "img_cell_leaves_image": "leaves the image of size 10",
       "img_cells_shuffled": "the x cells are not listed in their order",
       "img_factor_inverted": "not the factor 4/7"}


def z3_lines(tool: Path, *certs: Path) -> dict[str, str]:
    """The line of the tool for each certificate, by the stem of its file."""
    r = subprocess.run([sys.executable, str(tool), *[a for c in certs for a in ("--cert", str(c))]], capture_output=True,
                       text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    out = {c.stem: ln for c in certs for ln in r.stdout.splitlines() if f"/{c.stem}.json " in ln}
    assert set(out) == {c.stem for c in certs}, r.stdout + r.stderr
    return out


def test_z3_confirms_the_corpus() -> None:
    got = z3_lines(Z3, *sorted((ROOT / "python" / "corpus" / "imaging").glob("*.json")))
    assert len(got) >= 11 and all(ln.startswith("CONFIRMED imaging") for ln in got.values()), got


def test_z3_refutes_or_refuses_every_fault_for_its_own_reason() -> None:
    assert {p.stem for p in FAULTS.glob("*.json")} == {*WANT, *FORM}
    got = z3_lines(Z3, *sorted(FAULTS.glob("*.json")), *[FIX / f"{n}.json" for n in NEW])
    for name, why in {**WANT, **NEW}.items():
        assert got[name].startswith("REFUTED") and why in got[name], got[name]
    for name in FORM:
        assert got[name].startswith("REFUSED") and "malformed_imaging" in got[name], got[name]


def test_z3_knows_the_sources_of_each_kind_of_stage(tmp_path: Path) -> None:
    """All nine pairs in the first stage, about the listed inputs only, so that no other condition refuses one of them."""
    known = {("exact", "proved"), ("round", "proved"), ("round", "measured"), ("other", "declared"), ("other", "measured")}
    pairs = [(k, s) for k in ("exact", "round", "other") for s in ("proved", "declared", "measured")]
    for kind, source in pairs:
        cert = json.loads((ROOT / "python" / "corpus" / "imaging" / "stack_pass.json").read_text(encoding="utf-8"))
        cert["data"]["kind"][0], cert["data"]["e_source"][0], cert["data"]["scope"] = kind, source, "listed_inputs"
        (tmp_path / f"{kind}_{source}.json").write_text(json.dumps(schema.make("Q.img_stack", "Q", cert["data"])), encoding="utf-8")
    got = z3_lines(Z3, *[tmp_path / f"{k}_{s}.json" for k, s in pairs])
    assert {p for p in pairs if got["_".join(p)].startswith("CONFIRMED imaging")} == known, got
    for kind, source in {*pairs} - known:
        line = got[f"{kind}_{source}"]
        assert line.startswith("REFUTED") and f"stage 0 of kind {kind} cannot have an error of source {source}" in line, line


def test_z3_reads_at_most_400_weights(tmp_path: Path) -> None:
    """The limit of the decoder, with weights that the factor 1 covers, none of them 0."""
    paths: list[Path] = []
    for n in (394, 395):        # the two other stages list 3 weights each
        cert = json.loads((ROOT / "python" / "corpus" / "imaging" / "stack_pass.json").read_text(encoding="utf-8"))
        cert["data"]["kernel"][0] = [f"1/{n}"] * n
        paths.append(tmp_path / f"weights_{n}.json")
        paths[-1].write_text(json.dumps(schema.make("Q.img_stack", "Q", cert["data"])), encoding="utf-8")
    got = z3_lines(Z3, *paths)
    assert got["weights_394"].startswith("CONFIRMED imaging"), got
    assert got["weights_395"].startswith("REFUSED") and "kernel holds more than 400 weights" in got["weights_395"], got


# (text in the tool, its replacement, the faults that then pass)
CUT = [
    ("        if source[i] not in IMG_KNOWN[kind[i]]:\n", "        if False:\n", ["stack_proved_without_theorem"]),
    ('        if (kind[i], source[i]) == ("round", "proved") and e[i] < Fraction(1, 2):\n', "        if False:\n",
     ["stack_round_without_error"]),
    ('    if scope == "all_inputs" and "measured" in source:\n', "    if False:\n", ["stack_scope_exceeds_evidence"]),
    ("        if kernel[i]:\n", "        if False:\n", ["stack_factor_understated"]),
    ('    if _is_sat(ctx, zand([*chain, end > rv(U, ctx)], ctx), "QF_LRA"):\n', "    if False:\n", ["stack_swapped_order"]),
    ('    if not _is_sat(ctx, zand([*chain, zeq(end, rv(U, ctx))], ctx), "QF_LRA"):\n', "    if False:\n",
     ["stack_last_stage_dropped", "img_bound_not_reached"]),
    ("    if M > U:\n", "    if False:\n", ["stack_measured_exceeds_bound"]),
    ("    if dominant != summand.index(max(summand)):\n", "    if False:\n",
     ["stack_dominant_wrong", "stack_dominant_not_first"]),
    ("    return claimed == decided, detail if", "    return True, detail if",
     ["stack_tie_claimed_pass", "stack_tie_claimed_fail", "img_between_claimed_fail"]),
    ("        if not a < b <= size:\n", "        if False:\n", ["grid_empty_column", "img_cell_leaves_image"]),
    ('    if _is_sat(ctx, zand([*image, z3.Not(zor(inside, ctx))], ctx), "QF_LRA"):\n', "    if False:\n",
     ["grid_gap", "grid_end_short"]),
    ("    if _is_sat(ctx, zand([*image, z3.PbGe([(c, 1) for c in inside], 2)], ctx)):\n", "    if False:\n",
     ["grid_overlap", "grid_row_overlap"]),
    ("    if starts != sorted(starts):", "    if False:", ["img_cells_shuffled"]),
    ('            if _is_sat(ctx, zand([exact, zne(r, rv(factor[axis][k], ctx))], ctx), "QF_LRA"):\n', "            if False:\n",
     ["grid_factor_rounded", "grid_row_factor", "img_factor_inverted"]),
]


@pytest.mark.parametrize("old,new,passed", CUT, ids=[c[2][0] for c in CUT])
def test_each_condition_of_z3_catches_exactly_its_faults(tmp_path: Path, old: str, new: str, passed: list[str]) -> None:
    src = Z3.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    cut = tmp_path / f"z3_certs_{passed[0]}_{SBT}_sabotage_tmp.py"
    cut.write_text(sbt.stub(src.replace(old, new), Z3), encoding="utf-8")
    try:
        got = z3_lines(cut, *[FAULTS / f"{n}.json" for n in WANT], *[FIX / f"{n}.json" for n in NEW])
    finally:
        cut.unlink()
    assert sorted(n for n, ln in got.items() if ln.startswith("CONFIRMED")) == sorted(passed)


def test_the_new_faults_are_in_the_manifest() -> None:
    man = (FIX / "faults.toml").read_text(encoding="utf-8")
    for name in NEW:
        assert f'id = "z3_{name}"\nkind = "cert"\nfile = "{name}.json"\nexpect = "disagree"\n' in man, name
