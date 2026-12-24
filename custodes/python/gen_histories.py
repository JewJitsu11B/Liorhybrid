#!/usr/bin/env python3
"""Write the sidecars of python/corpus/histories: three entries for theorems of lean/Custodes/Semiotics/Histories.lean, each a
<name>.meta.toml that holds its numbers itself. There is no certificate file beside them.

    python python/gen_histories.py [--check]

--check regenerates in memory and prints STALE <file> for every file that differs, is missing or is not made here, and for the
Lean module when a number of the table below does not stand in it as it does here, exactly once.

The table is stated by hand and computed nowhere here: python/check_histories.py decides it, and shares nothing with this file.
Two histories lead from state 0 to state 3, through 1 and through 2. The form of the entries and the writing of the files are
those of gen_readings.py."""
from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_readings import ORDER, Entry, lean_value, shown, sidecar, table, vector, write_or_check  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "histories"
LEAN = HERE.parent / "lean" / "Custodes" / "Semiotics" / "Histories.lean"

FOUR = ("four states; two histories, 0, 1, 3 and 0, 2, 3; one sign; the readings 0, 1, 2; the table of relabelings as stated; r k "
        "turns x into x - k, sr k turns x into k - x, modulo 3")
SQUARE = ((0, 1), (1, 3), (0, 2), (2, 3))
PATHS: Mapping[str, object] = {"first": [0, 1, 3], "second": [0, 2, 3], "loop": [0, 1, 3, 2, 0]}
NOT_WHICH = "Which history took place is not claimed, nor that a difference is an error."


def entry(name: str, values: list[int | str], witness: Mapping[str, object], verdict: str, claim: str) -> Entry:
    return Entry(name, name, "histories", {"edges": SQUARE}, values, {**PATHS, **witness}, verdict, claim, NOT_WHICH)


TABLE = [
    entry("histories_agree", ["sr0", "sr1", "r2", "r2"],
          {"first_product": "r1", "second_product": "r1", "loop_product": "1", "alike": [0, 1, 2],
           "relabeling": ["1", "sr0", "r1", "r2"]}, "carried_alike",
          "the history 0, 1, 3 with the steps (sr0, sr1) and the history 0, 2, 3 with the steps (r2, r2) carry every reading alike: "
          "the products are r1 and r1, the loop 0, 1, 3, 2, 0 is 1, and the table comes from one relabeling of each state, "
          "(1, sr0, r1, r2)"),
    entry("same_steps_other_order", ["sr0", "sr1", "sr1", "sr0"],
          {"first_product": "r1", "second_product": "r2", "loop_product": "r2", "alike": [], "global_readings": []},
          "not_carried_alike",
          "the history 0, 1, 3 with the steps (sr0, sr1) and the history 0, 2, 3 with the steps (sr1, sr0) carry no reading alike: "
          "the products are r1 and r2, the loop 0, 1, 3, 2, 0 is r2, and there is no global reading"),
    entry("histories_one_reading", ["sr0", "r1", "1", "1"],
          {"first_product": "sr1", "second_product": "1", "loop_product": "sr1", "alike": [2], "global_readings": [[2, 1, 2, 2]]},
          "one_carried_alike",
          "the history 0, 1, 3 with the steps (sr0, r1) and the history 0, 2, 3 with the steps (1, 1) carry exactly one reading "
          "alike, the reading 2: the products are sr1 and 1, the loop 0, 1, 3, 2, 0 is sr1, and exactly one global reading exists, "
          "(2, 1, 2, 2)"),
]


def render() -> dict[str, str]:
    return {f"{e.name}.meta.toml": sidecar(e, "semiotics_histories", "lean/Custodes/Semiotics/Histories.lean", ORDER, FOUR)
            for e in TABLE}


def steps(path: Sequence[object]) -> str:
    """A path as the module writes it: each next state, and whether the edge is walked forward."""
    return "[" + ", ".join(f"({b}, {str((a, b) in SQUARE).lower()})" for a, b in zip(path, path[1:])) + "]"


def lean_pieces() -> list[tuple[Path, str]]:
    """Every piece of a statement that holds numbers of the table."""
    first, second, loop = (cast(Sequence[object], PATHS[k]) for k in ("first", "second", "loop"))
    out = [f"def square : Nerve 4 := ⟨{list(SQUARE)}, []⟩\n",
           f"def histA : List (Fin 4 × Bool) := {steps(first)}\n", f"def histB : List (Fin 4 × Bool) := {steps(second)}\n",
           f"theorem histories_form_a_loop : histA ++ rev 0 histB = {steps(loop)} ∧"]
    for e, name in zip(TABLE, ("agreeTbl", "orderTbl", "oneTbl"), strict=True):
        a, b, product = (lean_value(e.witness[f"{k}_product"]) for k in ("first", "second", "loop"))
        out += [f"def {name} : List ((Fin 4 × Fin 4) × DihedralGroup 3) := {table(SQUARE, e.values)}",
                f" hol (ofTable {name}) 0 (histA ++ rev 0 histB) = {product} ∧"]
        if name != "oneTbl":
            out += [f" hol (ofTable {name}) 0 histA = {a} ∧", f" hol (ofTable {name}) 0 histB = {b} ∧"]
    agree, _, one = TABLE
    out += [f"(h := {vector(shown(agree, 'relabeling'))})",
            f" hol (ofTable oneTbl) 0 histA = {lean_value(one.values[0])} * {lean_value(one.values[1])} ∧",
            *(f" 0 histB • x ↔ x = {x}) ∧" for x in shown(one, "alike")),
            *(f" ρ ↔ ρ = {vector(cast(Sequence[object], x))} :=" for x in shown(one, "global_readings"))]
    return [(LEAN, x) for x in out]


def main(argv: list[str]) -> int:
    return write_or_check(argv, OUT, render(), lean_pieces())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
