#!/usr/bin/env python3
"""Write the minimal-infeasibility corpus (irreducible infeasible subsystems, on F1) and its planted faults.

    python/corpus/iis/<name>.json       the certificate, produced by the untrusted custodes_cert.iis
    python/corpus/iis/<name>.meta.toml  provenance, outside the hashed certificate (v0.1.6 section 1b)
    python/faults/iis/<id>.json         a planted fault: a well-formed, re-hashed certificate for a
                                        corrupted claim or witness
    python/faults/iis/faults.toml       each fault, the layers that must refuse it, and the named reason

    python python/gen_iis_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Where a sidecar states
`expected_value` (the IIS the source or the construction names), the producer's rows must match it, so a
disagreement is visible rather than silently overwritten. `all_iis` in a sidecar is every IIS of the
system, found by brute force over all row subsets when the corpus is written: it is provenance, not part of
the certificate, which never states that its IIS is unique or smallest. Every citation is unvalidated
(`inherited`) until the citation-ledger pass of step 18.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import iis, schema, specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "iis"
FAULTS = HERE / "faults" / "iis"
QMat = list[list[F]]


def mat(*rows: tuple[object, ...]) -> QMat:
    return [[F(str(v)) for v in r] for r in rows]


def q(*v: object) -> list[F]:
    return [F(str(x)) for x in v]


# x0 + x1 >= 3, x0 <= 1, x1 <= 1: every two rows feasible, all three not
S3_A, S3_b = mat((-1, -1), (1, 0), (0, 1)), q(-3, 1, 1)
# the same plus two harmless rows (x0 <= 5, x0 - x1 <= 2): the IIS {0, 1, 2} is the only one
S5_A, S5_b = S3_A + mat((1, 0), (1, -1)), S3_b + q(5, 2)
# x0 >= 2, x0 <= 1, x0 <= 0: two IISs, {0, 1} and {0, 2}
TWO_A, TWO_b = mat((-1,), (1,), (1,)), q(-2, 1, 0)
# python/corpus/lp/farkas_two_rows: x0 - x1 <= -2, -x0 + x1 <= 1
FK_A, FK_b = mat((1, -1), (-1, 1)), q(-2, 1)
# the 3-dimensional Klee-Minty cube (python/corpus/lp/klee_minty_3, optimum 10000) with the objective
# 100 x0 + 10 x1 + x2 >= 10001 added as a fourth row
KM_A, KM_b = mat((1, 0, 0), (20, 1, 0), (200, 20, 1), (-100, -10, -1)), q(1, 100, 10000, -10001)
# Beale's cycling program (python/corpus/lp/beale_cycling, optimum 1/20) with its objective >= 1/10 added
BE_A = mat(("1/4", -60, "-1/25", 9), ("1/2", -90, "-1/50", 3), (0, 0, 1, 0), ("-3/4", 150, "-1/50", 6))
BE_b = q(0, 0, 1, "-1/10")

METHOD = ("J. Gleeson and J. Ryan, Identifying minimally infeasible subsystems of inequalities, ORSA Journal on "
          "Computing 2(1) (1990), 61-63; J. W. Chinneck and E. W. Dravnieks, Locating minimal infeasible "
          "constraint sets in linear programs, ORSA Journal on Computing 3(2) (1991), 157-168 (the deletion "
          "filter)")
KM = ("V. Klee and G. J. Minty, How good is the simplex algorithm?, in O. Shisha (ed.), Inequalities III, Academic "
      "Press, 1972, 159-175; this scaling as in V. Chvatal, Linear Programming, W. H. Freeman, 1983")
BEALE = "E. M. L. Beale, Cycling in the dual simplex algorithm, Naval Research Logistics Quarterly 2 (1955), 269-275"
SCOPE = ("this set of rows is infeasible with x >= 0 and every row of it is needed; the certificate does not state "
         "that it is the only IIS of the system, nor the smallest")

# (name, A, b, rows or None (the deletion filter finds them), sidecar)
Fixture = tuple[str, QMat, list[F], list[int] | None, dict[str, str]]

FIXTURES: list[Fixture] = [
    ("three_rows_pairwise_feasible", S3_A, S3_b, None, {
        "source": "constructed; method: " + METHOD, "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "x0 + x1 >= 3, x0 <= 1, x1 <= 1 have no common point with x >= 0, and every two of them do",
        "scope": SCOPE, "expected": "ACCEPT", "expected_value": "[0, 1, 2]"}),
    ("unique_iis_in_five_rows", S5_A, S5_b, None, {
        "source": "constructed; method: " + METHOD, "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "rows 0, 1, 2 (x0 + x1 >= 3, x0 <= 1, x1 <= 1) are an IIS of the five-row system; rows 3 and 4 "
                 "(x0 <= 5, x0 - x1 <= 2) are in no IIS",
        "scope": SCOPE + "; uniqueness is recorded in all_iis, outside the certificate",
        "expected": "ACCEPT", "expected_value": "[0, 1, 2]"}),
    ("several_iis_first", TWO_A, TWO_b, [0, 1], {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "x0 >= 2 and x0 <= 1 (rows 0, 1) are an IIS of a system with two IISs",
        "scope": SCOPE + "; the other IIS, rows 0 and 2, has its own certificate (several_iis_second)",
        "expected": "ACCEPT", "expected_value": "[0, 1]"}),
    ("several_iis_second", TWO_A, TWO_b, [0, 2], {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "x0 >= 2 and x0 <= 0 (rows 0, 2) are an IIS of a system with two IISs",
        "scope": SCOPE + "; the other IIS, rows 0 and 1, has its own certificate (several_iis_first)",
        "expected": "ACCEPT", "expected_value": "[0, 2]"}),
    ("farkas_two_rows_iis", FK_A, FK_b, None, {
        "source": "constructed (python/corpus/lp/farkas_two_rows.json)", "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "x0 - x1 <= -2 and -x0 + x1 <= 1 are an IIS: together infeasible, each alone feasible",
        "scope": SCOPE, "expected": "ACCEPT", "expected_value": "[0, 1]"}),
    ("klee_minty_3_objective_cut", KM_A, KM_b, None, {
        "source": KM + "; method: " + METHOD, "citation_status": "inherited",
        "assumptions": "the Klee-Minty cube's optimum 10000 (python/corpus/lp/klee_minty_3.json); x >= 0 fixed",
        "claim": "with 100 x0 + 10 x1 + x2 >= 10001 added, the rows found by the deletion filter are an IIS",
        "scope": SCOPE, "expected": "ACCEPT"}),
    ("beale_objective_cut", BE_A, BE_b, None, {
        "source": BEALE + "; method: " + METHOD, "citation_status": "inherited",
        "assumptions": "Beale's program's optimum 1/20 (python/corpus/lp/beale_cycling.json); x >= 0 fixed",
        "claim": "with Beale's objective >= 1/10 added, the rows found by the deletion filter are an IIS",
        "scope": SCOPE, "expected": "ACCEPT"}),
    ("one_row_boundary", mat((1,)), q(-1), None, {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "x >= 0 is a fixed background, never removed",
        "claim": "x0 <= -1 alone is an IIS: infeasible with x0 >= 0, and removing it leaves the empty system, "
                 "whose point is x0 = 0",
        "scope": "boundary case: one row; " + SCOPE, "expected": "ACCEPT", "expected_value": "[0]"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(name: str, A: QMat, b: list[F], rows: list[int] | None, meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce("Q.lp_iis", A, b) if rows is None else specs.produce("Q.lp_iis", A, b, rows)
    got = str(cert["data"]["rows"])
    if "expected_value" in meta and got != meta["expected_value"]:
        raise SystemExit(f"{name}: the producer found {got}, the source states {meta['expected_value']}: "
                         "record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = \"Q.lp_iis\"\n"
    tm += "".join(f"{k} = {toml_str(val)}\n" for k, val in meta.items())
    tm += f"all_iis = {toml_str(str(iis.all_iis(A, b)))}\n"
    return js, tm


# ---------------------------------------------------------------- planted faults
# (id, data, refused_by, reasons per layer, why). Layers: "schema" (the Python decoder, and the Rust schema arm
# once integrated), "kernel" (decide +kernel on the emitted Lean file: REJECT), "recheck" (python/check_lp.py:
# a FAIL line containing the reason). Every certificate is re-hashed, so the corruption is what is caught,
# never the stale sha256.
Fault = tuple[str, dict[str, object], list[str], dict[str, str], str]


def enc(v: list[F]) -> list[str]:
    return [schema.enc_q(t) for t in v]


def encm(A: QMat) -> list[list[str]]:
    return [enc(r) for r in A]


S3_GOOD: dict[str, object] = {"A": encm(S3_A), "b": enc(S3_b), "rows": [0, 1, 2], "farkas": ["1/3", "1/3", "1/3"],
                              "points": [["0", "0"], ["3", "0"], ["1", "2"]]}


def s3(**kw: object) -> dict[str, object]:
    return {**S3_GOOD, **kw}


def faults() -> list[Fault]:
    S4_A, S4_b = S5_A[:4], S5_b[:4]
    return [
        ("iis_not_minimal",
         {"A": encm(S4_A), "b": enc(S4_b), "rows": [0, 1, 2, 3], "farkas": ["1/3", "1/3", "1/3", "0"],
          "points": [["0", "0"], ["3", "0"], ["1", "2"], ["1", "1"]]},
         ["kernel", "recheck"], {"recheck": "removing row 3 leaves a feasible system"},
         "rows 0-3 with row 3 (x0 <= 5) redundant: infeasible but not minimal; the point for row 3's deletion "
         "cannot exist, and the planted (1, 1) violates the kept row x0 + x1 >= 3"),
        ("iis_farkas_tie_zero", s3(farkas=["0", "0", "0"]),
         ["kernel", "recheck"], {"recheck": "Farkas b.y < 0"},
         "a true IIS with the zero vector as Farkas witness: y >= 0, y^T A = 0, b.y = 0; only the strict "
         "b.y < 0 refuses it"),
        ("iis_bad_farkas", s3(farkas=["1", "1", "0"]),
         ["kernel", "recheck"], {"recheck": "Farkas y^T A >= 0"},
         "a true IIS with y = (1, 1, 0): y^T A = (0, -1), b.y = -2; only y^T A >= 0 refuses it"),
        ("iis_farkas_outside_rows",
         {"A": encm(TWO_A), "b": enc(TWO_b), "rows": [0, 1], "farkas": ["1", "0", "1"], "points": [["0"], ["2"]]},
         ["kernel", "recheck"], {"recheck": "Farkas y = 0 outside the listed rows"},
         "rows {0, 1} are an IIS, but y = (1, 0, 1) is the Farkas vector of the other IIS {0, 2}: valid for the "
         "whole system, with support outside the claimed rows; only the support check refuses it"),
        ("iis_negative_farkas_feasible",
         {"A": [["1"], ["1"]], "b": ["1", "2"], "rows": [0, 1], "farkas": ["1", "-1"], "points": [["0"], ["0"]]},
         ["kernel", "recheck"], {"recheck": "Farkas y >= 0"},
         "x0 <= 1, x0 <= 2 is feasible; y = (1, -1) has y^T A = 0 and b.y = -1 < 0, so only the sign of y is "
         "wrong in the witness (the re-check also decides the claim false without it). On an actual IIS a "
         "Farkas vector supported on it cannot have a negative entry (none in 4000 random systems; with one "
         "negative entry it is impossible), so no true-claim sign fault exists"),
        ("iis_point_violates_kept", s3(points=[["0", "0"], ["0", "0"], ["1", "2"]]),
         ["kernel", "recheck"], {"recheck": "point 1 (row 1 removed) satisfies every kept row"},
         "a true IIS; the point for row 1's deletion is (0, 0), which violates the kept row x0 + x1 >= 3 (a "
         "point that violates only the deleted row is what every valid point does, and is accepted)"),
        ("iis_point_negative", s3(points=[["-1", "0"], ["3", "0"], ["1", "2"]]),
         ["kernel", "recheck"], {"recheck": "point 0 (row 0 removed) has 2 entries, x >= 0"},
         "a true IIS; the point for row 0's deletion is (-1, 0): it satisfies the kept rows but not the fixed "
         "background x >= 0"),
        ("iis_feasible_claim", s3(rows=[1, 2], farkas=["0", "1", "1"], points=[["0", "0"], ["0", "0"]]),
         ["kernel", "recheck"], {"recheck": "the listed rows are infeasible with x >= 0"},
         "rows 1, 2 (x0 <= 1, x1 <= 1) are feasible: the claim is false; y = (0, 1, 1) has b.y = 2"),
        ("iis_point_missing", s3(points=[["0", "0"], ["3", "0"]]),
         ["schema", "recheck"], {"schema": "points must list one point per row of rows (3 points)",
                                 "recheck": "one point per listed row (3)"},
         "two points for three rows"),
        ("iis_row_out_of_range", s3(rows=[0, 1, 3]),
         ["schema", "recheck"], {"schema": "rows[2] must be an integer in [0, 3)",
                                 "recheck": "rows are integers in [0, 3)"},
         "row index 3 in a three-row system (the kernel's checkIIS also refuses it, but the decoder stops it "
         "first)"),
        ("iis_rows_repeated", s3(rows=[0, 1, 1, 2], points=[["0", "0"], ["3", "0"], ["3", "0"], ["1", "2"]]),
         ["schema", "recheck"], {"schema": "rows must be strictly increasing",
                                 "recheck": "rows are strictly increasing (distinct)"},
         "row 1 listed twice"),
        ("iis_point_wrong_length", s3(points=[["0", "0", "0"], ["3", "0"], ["1", "2"]]),
         ["schema", "recheck"], {"schema": "expected length 2, got 3",
                                 "recheck": "point 0 (row 0 removed) has 2 entries"},
         "a point with three coordinates in a two-variable system"),
    ]


def fault_files() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    idx = ("# Planted faults for the minimal-infeasibility certificates (python/gen_iis_corpus.py writes this file).\n"
           "# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's\n"
           "# message (schema: the SchemaError text; recheck: a FAIL line of python/check_lp.py; the kernel\n"
           "# verdict is REJECT). tools/iis_faults.py runs every layer.\n")
    for fid, data, layers, reasons, why in faults():
        cert = schema.make("Q.lp_iis", "Q", dict(data))
        out.append((FAULTS / f"{fid}.json", json.dumps(cert, indent=1, ensure_ascii=False) + "\n"))
        idx += f"\n[[fault]]\nid = {toml_str(fid)}\nfile = {toml_str(fid + '.json')}\nspec_id = \"Q.lp_iis\"\n"
        idx += "refused_by = [" + ", ".join(toml_str(x) for x in layers) + "]\n"
        idx += "".join(f"reason_{k} = {toml_str(r)}\n" for k, r in sorted(reasons.items()))
        idx += f"why = {toml_str(why)}\n"
    out.append((FAULTS / "faults.toml", idx))
    return out


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files: list[tuple[Path, str]] = []
    for name, A, b, rows, meta in FIXTURES:
        js, tm = render(name, A, b, rows, meta)
        files += [(OUT / f"{name}.json", js), (OUT / f"{name}.meta.toml", tm)]
    files += fault_files()
    bad = 0
    for path, text in files:
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"STALE {path.name}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(FIXTURES)} fixtures and {len(files) - 2 * len(FIXTURES) - 1} faults "
          f"{'checked' if check else 'written'} in {OUT} and {FAULTS}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
