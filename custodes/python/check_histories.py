#!/usr/bin/env python3
"""Independent exact re-check of the histories in python/corpus/histories: do two histories with the same start and the same
end carry a reading alike, and are the numbers of the entry right?

No code is shared with the generator or with lean/Custodes/Semiotics/Histories.lean, and no rule for products is used:

  step         a relabeling of the readings 0, 1, 2 is the list of its images (`r k` sends x to x - k, `sr k` sends x to k - x,
               modulo 3). The one on the edge (i, j) turns what stands at j into what stands at i; an edge walked backward is
               undone
  history      a path of states. A reading at its end is taken back step by step to its start, last step first; the product of
               the path is the list of what 0, 1 and 2 become
  alike        the readings that both histories take back to the same one
  global       a reading for each of the four states that every edge agrees with, by going through all 81
  theorems     `agree_iff_loop_one` and `alike_iff` on all 1296 tables of the square, with what the loop says about global
               readings there: one exists exactly when the loop keeps a reading

An entry is one sidecar. `recheck` returns None or a named reason. The entries of the corpus must pass, and each false one of
PLANTED must be refused for its named reason. A claim must be, word for word, the sentence made here from what was decided. The
texts `order`, `source`, `citation_status`, `assumptions` and `scope` are not read here; the tests pin them.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_histories.py
"""
from __future__ import annotations

import copy
import sys
from collections.abc import Iterable, Sequence
from itertools import product
from pathlib import Path
from typing import Any, cast

if sys.version_info >= (3, 11):
    import tomllib

    def read_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:
    def read_toml(text: str) -> dict[str, Any]:
        raise RuntimeError(f"reading a sidecar ({len(text)} characters) needs Python 3.11 or newer (tomllib)")

CORPUS = Path(__file__).resolve().parent / "corpus" / "histories"
FAMILY, MODULE = "semiotics_histories", "lean/Custodes/Semiotics/Histories.lean"

Images = tuple[int, ...]                    # a relabeling or a product: what 0, 1, 2 become
Table = dict[tuple[int, int], Images]       # edge -> relabeling
Side = dict[str, Any]

RELABELINGS: dict[str, Images] = {"1": (0, 1, 2), **{f"r{k}": tuple((x - k) % 3 for x in range(3)) for k in (1, 2)},
                                  **{f"sr{k}": tuple((k - x) % 3 for x in range(3)) for k in range(3)}}
NAME = {images: name for name, images in RELABELINGS.items()}
SQUARE = ((0, 1), (1, 3), (0, 2), (2, 3))
FIRST, SECOND = [0, 1, 3], [0, 2, 3]
# verdict -> the theorem, how many readings are carried alike, and the words of the claim
VERDICTS = {"carried_alike": ("histories_agree", 3, "carry every reading alike"),
            "not_carried_alike": ("same_steps_other_order", 0, "carry no reading alike"),
            "one_carried_alike": ("histories_one_reading", 1, "carry exactly one reading alike, the reading {}")}
WITNESS = {"first", "second", "loop", "first_product", "second_product", "loop_product", "alike"}
# the keys of an entry; one more or one less is refused
KEYS = {"family", "module", "decl", "kind", "edges", "values", "witness", "order", "source", "citation_status", "assumptions", "claim",
        "scope", "expected", "expected_verdict"}
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- histories

def step_back(g: Table, i: int, j: int, x: int) -> int:
    """What the reading x at j is at i."""
    if (i, j) in g:
        return g[i, j][x]
    return g[j, i].index(x)


def taken_back(g: Table, path: Sequence[int], x: int) -> int:
    for i, j in reversed(list(zip(path, path[1:]))):
        x = step_back(g, i, j, x)
    return x


def carried(g: Table, path: Sequence[int]) -> Images:
    return tuple(taken_back(g, path, x) for x in range(3))


def global_readings(g: Table) -> list[Images]:
    return [x for x in product(range(3), repeat=4) if all(x[i] == f[x[j]] for (i, j), f in g.items())]


def is_loop(path: Sequence[int], first: Sequence[int], second: Sequence[int]) -> bool:
    """The first history forward, then the second one backward."""
    return path[0] == path[-1] and list(path) == [*first, *list(second)[-2::-1]]


# ------------------------------------------------------------------------------------------- entries

def shown(xs: Iterable[object]) -> str:
    return f"({', '.join(map(str, xs))})"


def decide(side: Side) -> str | None:
    w = side["witness"]
    edges = [(i, j) for i, j in side["edges"]]
    if edges != list(SQUARE) or len(side["values"]) != len(edges):
        return f"edge_without_transition: the edges {edges} with {len(side['values'])} relabelings, not the four of the square"
    if w["first"] != FIRST or w["second"] != SECOND:
        return f"other_histories: {w['first']} and {w['second']}"
    if not is_loop(w["loop"], FIRST, SECOND):
        return f"not_a_loop: {shown(w['loop'])} is not the first history forward and the second one backward"
    g: Table = {e: RELABELINGS[x] for e, x in zip(edges, side["values"])}
    a, b, around = carried(g, FIRST), carried(g, SECOND), carried(g, w["loop"])
    for key, true in (("first_product", a), ("second_product", b), ("loop_product", around)):
        if RELABELINGS[w[key]] != true:
            return f"{'loop' if key == 'loop_product' else 'product'}_mismatch: the {key} is {NAME[true]}, not {w[key]}"
    alike = [x for x in range(3) if a[x] == b[x]]
    theorem, many, words = VERDICTS[side["expected_verdict"]]
    if w["alike"] != alike or len(alike) != many:
        return f"count_mismatch: the readings carried alike are {alike}, not {w['alike']} for {side['expected_verdict']}"
    claim = (f"the history 0, 1, 3 with the steps {shown(side['values'][:2])} and the history 0, 2, 3 with the steps "
             f"{shown(side['values'][2:])} {words.format(*alike)}: the products are {NAME[a]} and {NAME[b]}, the loop 0, 1, 3, 2, 0 is "
             f"{NAME[around]}")
    for key in sorted(set(w) - WITNESS):
        if key == "relabeling":
            h = [RELABELINGS[x] for x in w[key]]
            if len(h) != 4 or any(f[h[j][x]] != h[i][x] for (i, j), f in g.items() for x in range(3)):
                return f"relabeling_misses_edge: {shown(w[key])}"
            claim += f", and the table comes from one relabeling of each state, {shown(w[key])}"
        elif key == "global_readings":
            found = global_readings(g)
            if sorted(tuple(x) for x in cast(list[list[int]], w[key])) != found:
                return f"reading_mismatch: the global readings are {found}, not {w[key]}"
            claim += (", and there is no global reading" if not found else f", and exactly one global reading exists, {shown(found[0])}"
                      if len(found) == 1 else f", and the global readings are {', '.join(map(shown, found))}")
        else:
            return f"malformed: the witness {key}"
    if side["claim"] != claim:
        return f"claim_mismatch: decided is: {claim}"
    if (side["decl"], side["family"], side["module"]) != (f"Custodes.Semiotics.Histories.{theorem}", FAMILY, MODULE):
        return f"theorem_mismatch: {side['decl']} in {side['module']} for {side['expected_verdict']}"
    return None


def recheck(side: Side) -> str | None:
    """None when the entry is decided true, else its named reason."""
    try:
        if side["kind"] != "histories" or side["expected"] != "ACCEPT" or side["expected_verdict"] not in VERDICTS:
            return f"unknown_claim: {side['kind']}, {side['expected_verdict']}, expected {side['expected']}"
        wrong = set(side) ^ KEYS
        return f"malformed: the keys {sorted(wrong)}" if wrong else decide(side)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
        return f"malformed: {type(e).__name__}: {e}"


def altered(side: Side, changes: dict[str, Any]) -> Side:
    """A copy with other values; the changes of the witness are put into it key by key."""
    out = copy.deepcopy(side)
    for key, v in changes.items():
        out[key] = {**out[key], **v} if key == "witness" else v
    return out


def corpus() -> dict[str, Side]:
    return {p.name.removesuffix(".meta.toml"): read_toml(p.read_text(encoding="utf-8")) for p in sorted(CORPUS.glob("*.meta.toml"))}


# The false entries: (name, what is wrong, named reason, (the entry it is made from, what is changed in it)). The first three
# fields are read by tools/audit/feature_audit.py.
PLANTED: list[tuple[str, str, str, tuple[str, dict[str, Any]]]] = [
    ("other_order_as_the_same", "loop_offered_as_1", "loop_mismatch", ("same_steps_other_order", {"witness": {"loop_product": "1"}})),
    ("steps_from_right_to_left", "loop_offered_as_sr2", "loop_mismatch", ("histories_one_reading", {"witness": {"loop_product": "sr2"}})),
    ("one_reading_as_none", "no_reading_offered_as_carried_alike", "count_mismatch",
     ("histories_one_reading", {"expected_verdict": "not_carried_alike", "witness": {"alike": []}})),
    ("path_as_a_loop", "path_0_1_3_offered_as_a_loop", "not_a_loop", ("histories_agree", {"witness": {"loop": [0, 1, 3]}}))]


def check_theorems() -> None:
    """On all 1296 tables of the square."""
    loop = [0, 1, 3, 2, 0]
    one = same = alike = kept = True
    for fs in product(NAME, repeat=4):
        g: Table = dict(zip(SQUARE, fs))
        a, b, around = carried(g, FIRST), carried(g, SECOND), carried(g, loop)
        one &= (a == b) == (around == RELABELINGS["1"])
        same &= all(around[b[x]] == a[x] for x in range(3))
        alike &= all((a[x] == b[x]) == (around[b[x]] == b[x]) for x in range(3))
        kept &= bool(global_readings(g)) == any(around[x] == x for x in range(3))
    ok(one, "agree_iff_loop_one: the products are the same exactly when the loop is 1")
    ok(same, "hol_loop: the loop is the first product after the second one undone")
    ok(alike, "alike_iff: a reading is carried alike exactly when the loop keeps what the second history makes of it")
    ok(kept, "a global reading exists exactly when the loop keeps a reading")


def main() -> None:
    entries = corpus()
    ok(set(entries) == {theorem for theorem, _, _ in VERDICTS.values()} and len(list(CORPUS.iterdir())) == len(VERDICTS),
       f"the entries of {CORPUS.name}: {sorted(entries)}")
    for name, side in entries.items():
        why = recheck(side)
        ok(why is None, f"{name}: {why}")
    check_theorems()
    for name, how, want, (stem, changes) in PLANTED:
        why = recheck(altered(entries[stem], changes)) if stem in entries else "no such entry"
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
