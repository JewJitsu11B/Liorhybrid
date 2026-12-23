#!/usr/bin/env python3
"""Write the sidecars of python/corpus/readings: seven entries for theorems of lean/Custodes/Semiotics/Readings.lean, each a
<name>.meta.toml that holds its numbers itself. There is no certificate file beside them.

    python python/gen_readings.py [--check]

--check regenerates in memory and prints STALE <file> for every file that differs, is missing or is not made here, and for a
Lean module in which a number of the table below does not stand as it does here, exactly once.

The table is stated by hand and computed nowhere here: python/check_readings.py decides it, and shares nothing with this file.
Overlaps are pairs (i, j) of communities. A relabeling of the readings 0, 1, 2 is `r k`, x to x - k, or `sr k`, x to k - x,
counted modulo 3; `1` changes nothing."""
from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "readings"
LEAN = HERE.parent / "lean" / "Custodes" / "Semiotics" / "Readings.lean"
SHIPPED = HERE.parent / "lean" / "Custodes" / "Algebra" / "NonAbelianExamples.lean"     # circle, circle_g, circle_hol

# The first sentence of every `scope`: step 13a looks for it, character by character.
SCOPE = ("This is about the stated table of relabelings only: it does not say what the sign means, that any community reads it "
         "so, or why.")
ORDER = ("the relabeling of the edge (i, j) carries what stands at j into the terms of i; a product along a path is taken from "
         "left to right and carries what stands at the end of the path back to its start")
OFFSETS = "the values are the offsets t_j - t_i on the overlaps 01, 02, 12, in this order"
SCALE = "three communities; one sign; readings on a cyclic scale of the stated length; the offsets as stated"
THREE = ("three communities; one sign; the readings 0, 1, 2; the table of relabelings as stated; r k turns x into x - k, sr k "
         "turns x into k - x, modulo 3")
TRIANGLE = ((0, 1), (1, 2), (0, 2))


@dataclass(frozen=True)
class Entry:
    """One sidecar. `place` is the length of the scale or the edges; `decl` is the theorem, `limit` ends the scope."""
    name: str
    decl: str
    kind: str
    place: Mapping[str, object]
    values: Sequence[int | str]
    witness: Mapping[str, object]
    verdict: str
    claim: str
    limit: str


TABLE = [
    Entry("scale_coherent", "scale_coherent", "scale", {"length": 5}, [1, 3, 2], {"positions": [0, 1, 3]}, "one_reading_exists",
          "the offsets (1, 3, 2) on the overlaps 01, 02, 12 come from one cyclic scale of length 5: the positions (0, 1, 3) give "
          "them",
          "The positions are one choice; a shift of all three by the same amount gives another."),
    Entry("scale_slogan", "scale_slogan", "scale", {"length": 5}, [1, 0, 0],
          {"triangle_sum": 1, "without_01": [0, 0, 0], "without_02": [0, 1, 1], "without_12": [0, 1, 0]}, "no_common_reading",
          "the offsets (1, 0, 0) on the overlaps 01, 02, 12 of a cyclic scale of length 5 fit one scale two at a time, and all "
          "three fit none",
          "Three communities only."),
    Entry("scale_length_3", "scale_length_matters", "scale", {"length": 3}, [1, -1, 1], {"positions": [0, 1, 2]},
          "one_reading_exists",
          "the offsets (1, -1, 1) on the overlaps 01, 02, 12 come from one cyclic scale of length 3: the positions (0, 1, 2) give "
          "them",
          "The same three offsets come from no scale of length 5 (scale_length_5)."),
    Entry("scale_length_5", "scale_length_matters", "scale", {"length": 5}, [1, -1, 1], {"triangle_sum": 3}, "no_common_reading",
          "the offsets (1, -1, 1) on the overlaps 01, 02, 12 come from no cyclic scale of length 5",
          "The same three offsets come from one scale of length 3 (scale_length_3)."),
    Entry("perm_coherent", "perm_coherent", "relabeling", {"edges": TRIANGLE}, ["r2", "sr2", "sr0"],
          {"relabeling": ["1", "r1", "sr0"], "reading": [1, 0, 2]}, "one_reading_exists",
          "the relabelings (r2, sr2, sr0) on the overlaps 01, 12, 02 come from one relabeling of each community, (1, r1, sr0), "
          "and (1, 0, 2) is a global reading",
          "It is not claimed that this relabeling or this reading is the only one."),
    Entry("perm_slogan", "perm_slogan", "relabeling", {"edges": TRIANGLE}, ["sr0", "sr1", "1"],
          {"loop": "r1", "without_01": [0, 1, 0], "without_12": [0, 0, 0], "without_02": [2, 1, 0]}, "no_common_reading",
          "the relabelings (sr0, sr1, 1) on the overlaps 01, 12, 02 have a common reading two overlaps at a time and none on all "
          "three: the loop 0, 1, 2, 0 is r1, which keeps no reading",
          "That nobody understands the sign is not claimed."),
    Entry("perm_loop_with_reading", "perm_loop_with_reading", "relabeling", {"edges": TRIANGLE}, ["sr0", "1", "1"],
          {"loop": "sr0", "common_relabelings": 0, "global_readings": [[0, 0, 0]]}, "one_reading_exists",
          "the relabelings (sr0, 1, 1) on the overlaps 01, 12, 02 come from no relabeling of the communities, since the loop "
          "0, 1, 2, 0 is sr0, and still exactly one global reading exists, (0, 0, 0)",
          "That the communities come to use this reading is not claimed."),
]


# ------------------------------------------------------------------------------------------- text, shared with gen_histories.py

def toml_value(v: object) -> str:
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, Mapping):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in cast(Mapping[str, object], v).items()) + " }"
    return "[" + ", ".join(map(toml_value, cast(Sequence[object], v))) + "]"


def sidecar(e: Entry, family: str, module: str, order: str, assumptions: str) -> str:
    """The text of one sidecar. `module` is the path of the Lean module below the folder custodes."""
    meta: dict[str, object] = {
        "family": family, "module": module, "decl": f"{module.removeprefix('lean/').removesuffix('.lean').replace('/', '.')}.{e.decl}",
        "kind": e.kind, **e.place, "values": e.values, "witness": e.witness, "order": order, "source": "constructed",
        "citation_status": "constructed", "assumptions": assumptions, "claim": e.claim, "scope": f"{SCOPE} {e.limit}",
        "expected": "ACCEPT", "expected_verdict": e.verdict}
    return f"# provenance for a theorem of {module}; there is no certificate file\n" + "".join(
        f"{k} = {toml_value(v)}\n" for k, v in meta.items())


def lean_value(v: object, one: str = "1") -> str:
    """`sr0` as Lean writes it, `sr 0`; `one` is how the module writes the relabeling 1."""
    return one if v == "1" else re.sub(r"^(s?r)(\d)$", r"\1 \2", str(v))


def vector(xs: Sequence[object]) -> str:
    return "![" + ", ".join(map(lean_value, xs)) + "]"


def table(edges: Sequence[tuple[int, int]], values: Sequence[object], one: str = "1") -> str:
    """A table of relabelings as Lean writes it."""
    return "[" + ", ".join(f"({e}, {lean_value(v, one)})" for e, v in zip(edges, values, strict=True)) + "]\n"


def write_or_check(argv: list[str], out: Path, files: dict[str, str], lean: list[tuple[Path, str]]) -> int:
    """Writes `files` below `out`, or with --check compares them, and the pieces of text in `lean` with their modules."""
    stale: list[str] = []
    if "--check" in argv:
        on_disk = {p.name: p.read_bytes() for p in out.iterdir()} if out.is_dir() else {}
        stale = sorted(name for name in {*files, *on_disk} if name not in files or on_disk.get(name) != files[name].encode())
        text = {path: path.read_text(encoding="utf-8") for path in {path for path, _ in lean}}
        stale += sorted({path.name for path, piece in lean if text[path].count(piece) != 1})
    else:
        out.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (out / name).write_text(content, encoding="utf-8", newline="\n")
    print("".join(f"STALE {name}\n" for name in stale) + f"{len(files)} sidecars {'checked' if '--check' in argv else 'written'} in {out}")
    return 1 if stale else 0


# ------------------------------------------------------------------------------------------- this corpus

def render() -> dict[str, str]:
    return {f"{e.name}.meta.toml": sidecar(e, "semiotics_readings", "lean/Custodes/Semiotics/Readings.lean", *(
        (OFFSETS, SCALE) if e.kind == "scale" else (ORDER, THREE))) for e in TABLE}


def shown(e: Entry, key: str) -> Sequence[object]:
    """A list of the witness."""
    v = e.witness[key]
    assert isinstance(v, Sequence)
    return cast(Sequence[object], v)


def left_out(e: Entry, *overlaps: str) -> str:
    """The witnesses with one overlap left out, as a comment of the module lists them."""
    return f"For overlap {', '.join(overlaps)} left out: " + ("`t` = " if e.kind == "scale" else "") + ", ".join(
        "".join(map(str, shown(e, f"without_{k}"))) for k in overlaps) + "."


def lean_pieces() -> list[tuple[Path, str]]:
    """Every piece of a statement, or of a comment, that holds numbers of the table."""
    coherent, slogan, three, five, common, circle, kept = TABLE
    named = "List ((Fin 3 × Fin 3) × DihedralGroup 3) := "
    own = [f"theorem scale_coherent : scaleD0 5 *ᵥ {vector(shown(coherent, 'positions'))} = {vector(coherent.values)} :=",
           f"({vector(slogan.values)} : Fin 3 → ZMod 5)", f"scaleD0 5 *ᵥ t = {vector(slogan.values)} :=",
           left_out(slogan, "01", "02", "12"),
           f"scaleD0 3 *ᵥ t = {vector(three.values)})", f"scaleD0 5 *ᵥ t = {vector(five.values)} :=",
           f"def triangle : Nerve 3 := ⟨{list(TRIANGLE)}, [(0, 1, 2)]⟩\n",
           f"def coherentTbl : {named}{table(TRIANGLE, common.values)}", f"def keptTbl : {named}{table(TRIANGLE, kept.values)}",
           f"({vector(shown(common, 'reading'))} : Fin 3 → ZMod 3) :=", f"(h := {vector(shown(common, 'relabeling'))})",
           left_out(circle, "01", "12", "02"),
           *(f"IsGlobal circle (ofTable keptTbl) ρ ↔ ρ = {vector(cast(Sequence[object], x))} :=" for x in shown(kept, "global_readings"))]
    in_order = sorted(zip(TRIANGLE, circle.values, strict=True))
    shipped = [f"def circle : Nerve 3 := ⟨{list(TRIANGLE)}, []⟩\n",
               f"def circle_g_tbl : {named}{table([e for e, _ in in_order], [v for _, v in in_order], 'r 0')}",
               f"theorem circle_hol : hol circle_g 0 circle_loop = {lean_value(circle.witness['loop'])} :="]
    return [(LEAN, x) for x in own] + [(SHIPPED, x) for x in shipped]


def main(argv: list[str]) -> int:
    return write_or_check(argv, OUT, render(), lean_pieces())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
