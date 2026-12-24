#!/usr/bin/env python3
"""Write the imaging corpus (certificate kinds Q.img_stack and Q.img_grid) and its planted faults.

    python/corpus/imaging/<name>.json       the certificate, produced by the untrusted custodes_cert.imaging
    python/corpus/imaging/<name>.meta.toml  provenance, outside the hashed certificate
    python/faults/imaging/<id>.json         a planted fault: a re-hashed certificate that is wrong in one place
    python/faults/imaging/faults.toml       each fault, the layers that must refuse it, and the named reason

    python python/gen_imaging_corpus.py [--check]

--check makes every text in memory and fails if a file on disk differs or is missing, or if one of the two folders
holds a file that nothing here produces.

The entries have two sources: the literals below, and tools/imaging/entries.toml, if that file exists. Both have the
same form, `[[entry]]` in the file:

    name, spec_id   the stem of the files and the certificate kind
    inputs          Q.img_stack: d0, kind, e_source, e, L, kernel, M, t, scope as in the certificate;
                    Q.img_grid: every data key of the certificate (whole numbers for sizes and cells)
    expected_verdict (Q.img_stack), expected (left out: ACCEPT), scope_text and any other key: the sidecar

The number of stages, the bound U, the dominant stage and the verdict are never in an entry: they are computed here, and
the run stops if the verdict is not the expected one, or if python/check_imaging_specs.py refuses the certificate.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction as F
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_imaging_specs  # noqa: E402
from custodes_cert import imaging, schema, specs, specs_imaging  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("gen_imaging_corpus.py needs Python 3.11+ (tomllib)")

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "imaging"
FAULTS = HERE / "faults" / "imaging"
ENTRIES = HERE.parent / "tools" / "imaging" / "entries.toml"

Entry = dict[str, Any]
STACK_INPUTS = ("d0", "kind", "e_source", "e", "L", "kernel", "M", "t", "scope")
FIRST_KEYS = ("source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict")

SHARPEN, BLUR = ["-1/2", "2", "-1/2"], ["1/4", "1/2", "1/4"]
CHAIN: Entry = {
    "spec_id": "Q.img_stack", "d0": "0", "kind": ["other", "round", "round"],
    "e_source": ["declared", "proved", "proved"], "e": ["1", "1/2", "1/2"], "L": ["1", "3", "1"],
    "kernel": [["1"], SHARPEN, BLUR], "M": "2", "t": "5", "scope": "all_inputs"}
MEASURED = ("M = 2 is the largest error of the rounded chain on a ring of 8 samples over all 6,561 start errors of -1, 0 "
            "and 1; the first own error of 1 is ")
DECLARED = MEASURED + "declared, not proved"
ALL = "every input whose stages are as recorded; nothing about a program or a file"
CUT = "the listed cells and level sizes; nothing about pixel contents"


def grid(width: int, height: int, tile: int, levels: Sequence[tuple[int, int]]) -> Entry:
    return {"spec_id": "Q.img_grid", **specs.produce("Q.img_grid", width, height, tile, levels)["data"]}


SMALL = grid(10, 7, 4, [(5, 4)])
SLIDE = grid(100_001, 100_001, 256, [(25_000, 25_000)])


def entry(name: str, base: Entry, change: Entry, claim: str, assumptions: str, scope: str, verdict: str = "") -> Entry:
    return {"name": name, **base, **change, "source": "constructed", "citation_status": "constructed",
            "assumptions": assumptions, "claim": claim, "scope_text": scope,
            **({"expected_verdict": verdict} if verdict else {})}


OWN: list[Entry] = [
    entry("stack_pass", CHAIN, {}, "reader, sharpening, blurring, each rounded: the error is at most 4, below 5",
          DECLARED, ALL, "pass"),
    entry("stack_fail", CHAIN, {"t": "3/2"}, "a run with an error of 2 or more is above the budget of 3/2",
          DECLARED, ALL, "fail"),
    entry("stack_tie_upper", CHAIN, {"t": "4"}, "the budget equals the bound of 4: neither pass nor fail",
          DECLARED, ALL, "abstain"),
    entry("stack_tie_lower", CHAIN, {"t": "2"}, "the budget equals the measured error of 2: neither pass nor fail",
          DECLARED, ALL, "abstain"),
    entry("stack_between", CHAIN, {"t": "3"}, "the budget of 3 lies between the measured error 2 and the bound 4",
          DECLARED, ALL, "abstain"),
    entry("stack_listed", CHAIN, {"e_source": ["measured", "proved", "proved"], "scope": "listed_inputs"},
          "the same bound of 4, below 5, with the reader's error measured", MEASURED + "measured on the listed inputs",
          "runs whose intermediate images are the listed inputs", "pass"),
    entry("stack_start_error", CHAIN, {"d0": "1/3", "t": "6"},
          "a start error of 1/3 is enlarged threefold: the bound is 5, below 6", DECLARED, ALL, "pass"),
    entry("stack_lossless", CHAIN, {"kind": ["exact"], "e_source": ["proved"], "e": ["0"], "L": ["1"], "kernel": [["1"]],
                                    "M": "0", "t": "1"},
          "one stage without an error of its own: the error is 0", "the stage changes no sample", ALL, "pass"),
    entry("stack_swapped_true", CHAIN, {"L": ["1", "1", "3"], "kernel": [["1"], BLUR, SHARPEN], "t": "6"},
          "blurring before sharpening: the bound is 5, not 4, and below 6", DECLARED, ALL, "pass"),
    entry("grid_small", SMALL, {}, "10 by 7 pixels in tiles of 4, and a level of 5 by 4 with the factors 2 and 7/4",
          "none", CUT),
    entry("grid_100001", SLIDE, {}, "100,001 by 100,001 pixels in 152,881 tiles of 256, the last ones 161 wide or high, "
          "and a level of 25,000 by 25,000 with the factor 100001/25000", "none", CUT),
]


def load() -> list[Entry]:
    """The entries of both sources. A name is used once."""
    more: list[Entry] = toml_loads(ENTRIES.read_text(encoding="utf-8"))["entry"] if ENTRIES.is_file() else []
    out = [*OWN, *more]
    names = [e["name"] for e in out]
    for n in names:
        if names.count(n) > 1:
            raise SystemExit(f"{n}: the name is used twice")
    return out


def certificate(e: Entry) -> schema.Cert:
    """The certificate of one entry, made by the producer and accepted by the independent re-check."""
    name, spec_id = e["name"], e["spec_id"]
    try:
        if spec_id == "Q.img_stack":
            stages = [imaging.Stage(k, s, F(a), F(b), tuple(map(F, w)))
                      for k, s, a, b, w in zip(e["kind"], e["e_source"], e["e"], e["L"], e["kernel"], strict=True)]
            cert = specs.produce(spec_id, stages, F(e["M"]), F(e["t"]), F(e["d0"]), e["scope"])
        else:
            cert = schema.make(spec_id, "Q", {k: e[k] for k in specs_imaging.GRID_KEYS})
    except (ValueError, KeyError) as err:
        raise SystemExit(f"{name}: {err}") from None
    why = check_imaging_specs.recheck(cert)
    if why:
        raise SystemExit(f"{name}: {why}")
    if cert["data"].get("verdict") != e.get("expected_verdict"):
        raise SystemExit(f"{name}: the verdict is {cert['data'].get('verdict')}, the entry expects "
                         f"{e.get('expected_verdict')}: record this as a finding, do not overwrite it")
    return cert


def toml_value(v: object) -> str:
    """Texts, truth values, whole numbers and lists of these. JSON writes them as TOML reads them."""
    return json.dumps(v, ensure_ascii=False)


def sidecar(e: Entry) -> str:
    inputs = STACK_INPUTS if e["spec_id"] == "Q.img_stack" else specs_imaging.GRID_KEYS
    meta: Entry = {"expected": "ACCEPT", **{k: v for k, v in e.items() if k not in (*inputs, "name", "spec_id", "scope_text")}}
    meta["scope"] = e["scope_text"]
    order = [*(k for k in FIRST_KEYS if k in meta), *(k for k in meta if k not in FIRST_KEYS)]
    return (f"# provenance for {e['name']}.json (not part of the hashed certificate)\n"
            f"spec_id = {toml_value(e['spec_id'])}\n" + "".join(f"{k} = {toml_value(meta[k])}\n" for k in order))


# ---------------------------------------------------------------- planted faults
# (id, corpus certificate it is made from, changed entries of the data, reason, why). A reason of the re-checks means
# that the numbers are wrong and every deciding layer refuses the fault; "malformed" means that the form is wrong: the
# decoder and the Rust form check refuse it before anything is decided, with the text in the last field.
Fault = tuple[str, str, Mapping[str, object], str, str, str]
FAULT_LIST: list[Fault] = [
    ("stack_swapped_order", "stack_pass", {"L": ["1", "1", "3"], "kernel": [["1"], BLUR, SHARPEN]}, "bound_mismatch",
     "blurring moved before sharpening while U stays 4: the bound of this order is 5", ""),
    ("stack_last_stage_dropped", "stack_pass",
     {"n": 2, "kind": ["other", "round"], "e_source": ["declared", "proved"], "e": ["1", "1/2"], "L": ["1", "3"],
      "kernel": [["1"], SHARPEN]}, "bound_mismatch", "the last stage left out while U stays 4: the bound is 7/2", ""),
    ("stack_factor_understated", "stack_pass", {"L": ["1", "1", "1"], "U": "2"}, "factor_understated",
     "sharpening called a stage with factor 1: its absolute weights add up to 3", ""),
    ("stack_round_without_error", "stack_pass", {"e": ["1", "0", "1/2"], "U": "7/2"}, "rounding_error_understated",
     "a rounding stage called free of error: rounding costs up to 1/2", ""),
    ("stack_scope_exceeds_evidence", "stack_pass", {"e_source": ["measured", "proved", "proved"]},
     "scope_exceeds_evidence", "an error measured on some inputs used for a claim about all inputs", ""),
    ("stack_proved_without_theorem", "stack_pass", {"e_source": ["proved", "proved", "proved"]}, "source_not_supported",
     "the error of a stage of kind other called proved: no theorem gives it", ""),
    ("stack_measured_exceeds_bound", "stack_pass", {"M": "5", "t": "6"}, "measured_exceeds_bound",
     "a measured error of 5 above the bound of 4: no chain that fits the record has such a run", ""),
    ("stack_dominant_wrong", "stack_pass", {"dominant": 1}, "dominant_mismatch",
     "stage 1 named although stage 0 adds 3 to the bound and stage 1 only 1/2", ""),
    ("stack_dominant_not_first", "stack_pass", {"e": ["1/6", "1/2", "1/2"], "U": "3/2", "M": "1", "dominant": 1},
     "dominant_mismatch", "three equal summands of 1/2 and stage 1 named: the first one is stage 0", ""),
    ("stack_tie_claimed_pass", "stack_pass", {"t": "4"}, "verdict_mismatch",
     "a budget equal to the bound claimed as pass: equality abstains", ""),
    ("stack_tie_claimed_fail", "stack_pass", {"t": "2", "verdict": "fail"}, "verdict_mismatch",
     "a budget equal to the measured error claimed as fail: equality abstains", ""),
    ("grid_gap", "grid_small", {"x0": [0, 5, 8]}, "tile_gap", "column 4 lies in no tile", ""),
    ("grid_overlap", "grid_small", {"x0": [0, 3, 8]}, "tile_overlap", "column 3 lies in two tiles", ""),
    ("grid_empty_column", "grid_small", {"x0": [0, 4, 4, 8], "x1": [4, 4, 8, 10]}, "tile_empty",
     "a tile column from 4 to 4 holds no pixel", ""),
    ("grid_end_short", "grid_small", {"x1": [4, 8, 9]}, "grid_end_mismatch", "the last tile ends before column 9", ""),
    ("grid_row_overlap", "grid_small", {"y0": [0, 3]}, "tile_overlap", "row 3 lies in two tiles", ""),
    ("grid_factor_rounded", "grid_100001", {"fx": ["4"]}, "level_factor_mismatch",
     "the factor 100001/25000 rounded to 4: at column 24,999 it is off by 24999/25000 of a pixel", ""),
    ("grid_row_factor", "grid_small", {"fy": ["2"]}, "level_factor_mismatch", "the row factor 7/4 rounded to 2", ""),
    ("stack_error_negative", "stack_pass", {"e": ["-1", "1/2", "1/2"]}, "malformed", "an error below 0",
     "e[0] must be nonnegative"),
    ("stack_weights_missing", "stack_pass", {"kernel": [["1"], SHARPEN]}, "malformed",
     "three stages with only two lists of weights", "kernel must be a list of 3 entries"),
    ("stack_kind_unknown", "stack_pass", {"kind": ["other", "rounding", "round"]}, "malformed",
     "a kind of stage that does not exist", "kind[1] must be one of"),
    ("stack_error_decimal", "stack_pass", {"e": ["1", "0.5", "1/2"]}, "malformed", "a decimal instead of the fraction 1/2",
     "not a canonical rational string"),
    ("stack_error_not_reduced", "stack_pass", {"e": ["1", "2/4", "1/2"]}, "malformed", "1/2 written as 2/4",
     "rational not in lowest terms"),
    ("grid_row_end_missing", "grid_small", {"y1": [4]}, "malformed", "two tile rows with only one end",
     "y1 must be a list of 2 entries"),
    ("grid_level_width_zero", "grid_small", {"lw": [0]}, "malformed", "a level without columns",
     "lw[0] must be an integer in [1,"),
    ("grid_factor_not_reduced", "grid_small", {"fx": ["4/2"]}, "malformed", "the factor 2 written as 4/2",
     "rational not in lowest terms"),
]
FAULTS_HEAD = """# Planted faults for the imaging certificates (python/gen_imaging_corpus.py writes this file).
# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's message (schema: the
# SchemaError text, also refused by the Rust form check; recheck: a FAIL line of python/check_imaging_specs.py, the same
# reason as in rust/custodes-check/src/recheck/imaging.rs; z3: REFUTED from tools/independent/z3_certs.py; the kernel
# verdict is REJECT). tools/f0_faults.py runs every layer but Z3.
# The conditions each fault breaks: python/faults/conditions.toml.
"""


def fault_files(certs: Mapping[str, schema.Cert]) -> dict[Path, str]:
    out: dict[Path, str] = {}
    index = FAULTS_HEAD
    for fid, base, change, reason, why, schema_text in FAULT_LIST:
        cert = schema.make(certs[base]["spec_id"], "Q", {**certs[base]["data"], **change})
        got = check_imaging_specs.recheck(cert)
        if got is None or not got.startswith(f"{reason}: "):
            raise SystemExit(f"{fid}: the re-check says {got}, the fault is planted as {reason}")
        out[FAULTS / f"{fid}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        layers = {"schema": schema_text, "recheck": reason} if schema_text else {"recheck": reason, "z3": "REFUTED"}
        refused = [*layers] if schema_text else ["kernel", *layers]
        index += (f"\n[[fault]]\nid = {toml_value(fid)}\nfile = {toml_value(fid + '.json')}\n"
                  f"spec_id = {toml_value(cert['spec_id'])}\nrefused_by = {toml_value(refused)}\n"
                  + "".join(f"reason_{k} = {toml_value(r)}\n" for k, r in layers.items()) + f"why = {toml_value(why)}\n")
    out[FAULTS / "faults.toml"] = index
    return out


def files() -> dict[Path, str]:
    """Every file of the two folders with its text."""
    out: dict[Path, str] = {}
    certs: dict[str, schema.Cert] = {}
    for e in load():
        certs[e["name"]] = cert = certificate(e)
        out[OUT / f"{e['name']}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        out[OUT / f"{e['name']}.meta.toml"] = sidecar(e)
    return {**out, **fault_files(certs)}


def main(argv: list[str]) -> int:
    want = files()
    if "--check" not in argv:
        for path, text in want.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{len(want)} files written in {OUT} and {FAULTS}")
        return 0
    bad = 0
    for path, text in want.items():
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            print(f"STALE {path.name}")
            bad += 1
    for path in sorted({*OUT.glob("*"), *FAULTS.glob("*")} - set(want)):
        print(f"STRAY {path.name}")
        bad += 1
    print(f"{len(want)} files checked in {OUT} and {FAULTS}, {bad} wrong")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
