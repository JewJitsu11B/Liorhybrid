#!/usr/bin/env python3
"""Independent exact re-check of the readings in python/corpus/readings: does a stated table of relabelings have a common
reading, and are the numbers of the entry right?

No code is shared with the generator or with lean/Custodes/Semiotics/Readings.lean, and no rule for products is used:

  scale        three communities on a cyclic scale. Offsets c on the overlaps 01, 02, 12 come from one scale when some positions
               t have t_j - t_i = c_ij on every overlap. Decided by going through all positions
  relabeling   three communities and three readings. A relabeling is the list of its images of 0, 1, 2 (`r k` sends x to x - k,
               `sr k` sends x to k - x, modulo 3), and a product is the one applied after the other. The one on the edge (i, j)
               turns the reading of j into that of i. "No reading" is decided by going through all 27 assignments, "no common
               relabeling" through all 216
  theorems     `scale_iff` for all offsets on scales of length 1 to 6; the general theorems about loops on all 216 triangles, with
               the converse that holds there: a global reading exists exactly when the loop keeps a reading

An entry is one sidecar. `recheck` returns None or a named reason. The entries of the corpus must pass, and each false one of
PLANTED must be refused for its named reason. A claim must be, word for word, the sentence made here from what was decided. The
texts `order`, `source`, `citation_status`, `assumptions` and `scope` are not read here; the tests pin them.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_readings.py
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

CORPUS = Path(__file__).resolve().parent / "corpus" / "readings"
FAMILY, MODULE = "semiotics_readings", "lean/Custodes/Semiotics/Readings.lean"

Images = tuple[int, ...]                    # a relabeling: the images of 0, 1, 2
Edge = tuple[int, int]
Side = dict[str, Any]

RELABELINGS: dict[str, Images] = {"1": (0, 1, 2), **{f"r{k}": tuple((x - k) % 3 for x in range(3)) for k in (1, 2)},
                                  **{f"sr{k}": tuple((k - x) % 3 for x in range(3)) for k in range(3)}}
NAME = {images: name for name, images in RELABELINGS.items()}
SCALE_OVERLAPS: tuple[Edge, ...] = ((0, 1), (0, 2), (1, 2))
TRIANGLE: tuple[Edge, ...] = ((0, 1), (1, 2), (0, 2))
# theorem -> kind and the verdicts it can support
THEOREMS = {"scale_coherent": ("scale", {"one_reading_exists"}), "scale_slogan": ("scale", {"no_common_reading"}),
            "scale_length_matters": ("scale", {"one_reading_exists", "no_common_reading"}),
            "perm_coherent": ("relabeling", {"one_reading_exists"}), "perm_slogan": ("relabeling", {"no_common_reading"}),
            "perm_loop_with_reading": ("relabeling", {"one_reading_exists"})}
# the keys of an entry; one more or one less is refused
KEYS = {"family", "module", "decl", "kind", "values", "witness", "order", "source", "citation_status", "assumptions", "claim",
        "scope", "expected", "expected_verdict"}
ENTRIES = {"scale_coherent", "scale_slogan", "scale_length_3", "scale_length_5", "perm_coherent", "perm_slogan",
           "perm_loop_with_reading"}
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- a cyclic scale

def missed(t: Sequence[int], c: Sequence[int], p: int, skip: Edge | None = None) -> Edge | None:
    """The first overlap, but `skip`, on which the positions t do not give the offset c."""
    return next((e for e, x in zip(SCALE_OVERLAPS, c) if e != skip and (t[e[1]] - t[e[0]] - x) % p), None)


def one_scale(c: Sequence[int], p: int) -> list[Images]:
    return [t for t in product(range(p), repeat=3) if missed(t, c, p) is None]


def around(c: Sequence[int], p: int) -> int:
    """What the offsets add up to around the triangle: 0 to 1, 1 to 2, and back from 2 to 0."""
    return (c[0] + c[2] - c[1]) % p


# ------------------------------------------------------------------------------------------- relabelings

def after(f: Images, g: Images) -> Images:
    """First g, then f."""
    return tuple(f[g[x]] for x in range(3))


def back(f: Images) -> Images:
    return tuple(f.index(x) for x in range(3))


def unread(g: dict[Edge, Images], reading: Sequence[int], skip: Edge | None = None) -> Edge | None:
    """The first edge, but `skip`, on which the relabeling does not turn the reading of j into that of i."""
    return next((e for e, f in g.items() if e != skip and reading[e[0]] != f[reading[e[1]]]), None)


def global_readings(g: dict[Edge, Images]) -> list[Images]:
    return [x for x in product(range(3), repeat=3) if unread(g, x) is None]


def undone(g: dict[Edge, Images], h: Sequence[Images]) -> Edge | None:
    """The first edge on which relabeling each community i by h[i] does not give the table: g = h_i after the inverse of h_j."""
    return next(((i, j) for (i, j), f in g.items() if after(f, h[j]) != h[i]), None)


def common_relabelings(g: dict[Edge, Images]) -> int:
    return sum(undone(g, h) is None for h in product(NAME, repeat=3))


def loop(g: dict[Edge, Images]) -> Images:
    """Around 0, 1, 2, 0: what the reading at the end becomes at the start."""
    return after(after(g[0, 1], g[1, 2]), back(g[0, 2]))


# ------------------------------------------------------------------------------------------- entries

def numbers(xs: Any, below: int | None = None) -> list[int]:
    """Three whole numbers, from 0 to `below` - 1 if that is given."""
    given = cast(list[object], xs) if isinstance(xs, list) else []
    good = [x for x in given if type(x) is int and (below is None or 0 <= x < below)]
    if len(given) != 3 or len(good) != 3:
        raise ValueError(f"not three numbers of the right size: {xs}")
    return good


def shown(xs: Iterable[object]) -> str:
    return f"({', '.join(map(str, xs))})"


def edge(key: str) -> Edge:
    """The overlap named in the key `without_01`."""
    return int(key[-2]), int(key[-1])


def recheck_scale(side: Side) -> str | None:
    p, c, w = side["length"], numbers(side["values"]), dict(side["witness"])
    if type(p) is not int or p < 1:
        raise ValueError(f"no length: {p}")
    fits, total = one_scale(c, p), around(c, p)
    if side["expected_verdict"] == "no_common_reading":
        if fits:
            return f"correction_exists: the positions {shown(fits[0])} give the offsets {shown(c)} at length {p}"
        if "triangle_sum" not in w:
            return "witness_missing: triangle_sum"
    elif "positions" not in w:
        return "witness_missing: positions" if fits else f"no_correction: none of {p ** 3} positions gives {shown(c)} at length {p}"
    elif total:
        return f"not_a_cocycle: the offsets {shown(c)} add up to {total} around the triangle, not to 0"
    for key, v in w.items():
        if key == "triangle_sum":
            if type(v) is not int or v != total:
                return f"sum_mismatch: the offsets add up to {total}, not to {v}"
        elif key == "positions" or key in ("without_01", "without_02", "without_12"):
            e = missed(numbers(v, p), c, p, None if key == "positions" else edge(key))
            if e is not None:
                return f"correction_misses_overlap: {key} {shown(v)} on the overlap {e[0]}{e[1]}"
        else:
            return f"malformed: the witness {key}"
    if (why := pairs_missing(w)) is not None:
        return why
    table = f"the offsets {shown(c)} on the overlaps 01, 02, 12"
    if side["expected_verdict"] == "one_reading_exists":
        return other_claim(side, f"{table} come from one cyclic scale of length {p}: the positions {shown(w['positions'])} give them")
    if "without_01" in w:
        return other_claim(side, f"{table} of a cyclic scale of length {p} fit one scale two at a time, and all three fit none")
    return other_claim(side, f"{table} come from no cyclic scale of length {p}")


def recheck_relabeling(side: Side) -> str | None:
    edges, names, w = [(i, j) for i, j in side["edges"]], side["values"], dict(side["witness"])
    if not edges:
        return "no_overlap: without an overlap every reading is a global one, and nothing is claimed"
    if len(set(edges)) != len(edges) or not set(edges) <= set(TRIANGLE) or len(names) > len(edges):
        raise ValueError(f"not the overlaps of three communities: {edges}")
    g: dict[Edge, Images] = {e: RELABELINGS[x] for e, x in zip(edges, names)}
    for i, j in TRIANGLE:
        if (i, j) not in g:
            return f"edge_without_transition: no relabeling on the overlap {i}{j}"
    found = global_readings(g)
    if side["expected_verdict"] == "no_common_reading":
        if found:
            return f"global_reading_exists: {shown(found[0])}, {len(found)} in all"
        if "loop" not in w:
            return "witness_missing: loop"
    elif not w.get("reading") and not w.get("global_readings"):
        return "witness_missing: a reading" if found else "no_global_reading: none of 27 assignments"
    for key, v in w.items():
        if key == "loop":
            if RELABELINGS[v] != loop(g):
                return f"loop_mismatch: the loop is {NAME[loop(g)]}, not {v}"
        elif key == "relabeling":
            e = undone(g, [RELABELINGS[x] for x in v]) if len(v) == 3 else edges[0]
            if e is not None:
                return f"relabeling_misses_overlap: {shown(v)} on the overlap {e[0]}{e[1]}"
        elif key == "common_relabelings":
            n = common_relabelings(g)
            if type(v) is not int or v != n:
                return f"count_mismatch: {n} common relabelings, not {v}"
        elif key in ("reading", "global_readings", "without_01", "without_12", "without_02"):
            for x in v if key == "global_readings" else [v]:
                e = unread(g, numbers(x, 3), edge(key) if key.startswith("without") else None)
                if e is not None:
                    return f"reading_misses_overlap: {key} {shown(x)} on the overlap {e[0]}{e[1]}"
            if key == "global_readings" and sorted(tuple(x) for x in cast(list[list[int]], v)) != found:
                return f"count_mismatch: {len(found)} global readings, not {len(v)}"
        else:
            return f"malformed: the witness {key}"
    if (why := pairs_missing(w)) is not None:
        return why
    table = f"the relabelings {shown(names)} on the overlaps {', '.join(f'{i}{j}' for i, j in edges)}"
    around_it = f"the loop 0, 1, 2, 0 is {NAME[loop(g)]}"
    if side["expected_verdict"] == "no_common_reading":
        if "without_01" not in w:
            return "witness_missing: 0 of 3 pairs of overlaps"
        return other_claim(side, f"{table} have a common reading two overlaps at a time and none on all three: {around_it}, which keeps "
                                 "no reading")
    if "relabeling" in w and "reading" in w:
        return other_claim(side, f"{table} come from one relabeling of each community, {shown(w['relabeling'])}, and "
                                 f"{shown(w['reading'])} is a global reading")
    if w.get("common_relabelings") != 0 or "loop" not in w or len(w.get("global_readings", [])) != 1:
        return "witness_missing: a reading with a relabeling of each community, or the loop, no such relabeling and the only reading"
    return other_claim(side, f"{table} come from no relabeling of the communities, since {around_it}, and still exactly one global "
                             f"reading exists, {shown(found[0])}")


def pairs_missing(w: dict[str, Any]) -> str | None:
    """Two at a time means each of the three pairs of overlaps."""
    n = sum(key.startswith("without_") for key in w)
    return None if n in (0, 3) else f"witness_missing: {n} of 3 pairs of overlaps"


def other_claim(side: Side, decided: str) -> str | None:
    return None if side["claim"] == decided else f"claim_mismatch: decided is: {decided}"


def recheck(side: Side) -> str | None:
    """None when the entry is decided true, else its named reason."""
    try:
        kind, verdict = side["kind"], side["expected_verdict"]
        if not any(kind == k and verdict in vs for k, vs in THEOREMS.values()) or side["expected"] != "ACCEPT":
            return f"unknown_claim: {kind}, {verdict}, expected {side['expected']}"
        wrong = set(side) ^ (KEYS | {"length" if kind == "scale" else "edges"})
        if wrong:
            return f"malformed: the keys {sorted(wrong)} of a {kind} entry"
        why = recheck_scale(side) if kind == "scale" else recheck_relabeling(side)
        theorem = THEOREMS.get(side["decl"].removeprefix("Custodes.Semiotics.Readings."), ("", set[str]()))
        if why is None and (theorem[0] != kind or verdict not in theorem[1] or (side["family"], side["module"]) != (FAMILY, MODULE)):
            return f"theorem_mismatch: {side['decl']} in {side['module']} for {kind}, {verdict}"
        return why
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
    ("offsets_1_3_3", "offered_as_one_scale", "not_a_cocycle", ("scale_coherent", {"values": [1, 3, 3]})),
    ("positions_0_1_4", "offered_for_offsets_1_3_2", "correction_misses_overlap",
     ("scale_coherent", {"witness": {"positions": [0, 1, 4]}})),
    ("offsets_at_length_3", "offered_as_obstructed", "correction_exists", ("scale_length_5", {"length": 3})),
    ("offsets_at_length_5", "offered_as_one_scale", "no_correction",
     ("scale_length_5", {"expected_verdict": "one_reading_exists"})),
    ("loop_not_one", "offered_as_no_global_reading", "global_reading_exists", ("perm_slogan", {"values": ["sr0", "1", "1"]})),
    ("reading_0_0_1", "offered_as_the_global_reading", "reading_misses_overlap",
     ("perm_loop_with_reading", {"witness": {"global_readings": [[0, 0, 1]]}})),
    ("table_without_02", "overlap_left_out_of_the_table", "edge_without_transition", ("perm_slogan", {"values": ["sr0", "sr1"]})),
    ("one_community", "no_overlap_offered_as_a_positive_case", "no_overlap", ("perm_coherent", {"edges": [], "values": []}))]


def check_theorems() -> None:
    for p in range(1, 7):
        bad = [c for c in product(range(p), repeat=3) if bool(one_scale(c, p)) != (around(c, p) == 0)]
        ok(not bad, f"scale_iff at length {p}: {bad[:3]}")
    kept = {name: sum(f[x] == x for x in range(3)) for name, f in RELABELINGS.items()}
    ok(len(NAME) == 6 and kept == {"1": 3, "r1": 0, "r2": 0, "sr0": 1, "sr1": 1, "sr2": 1}
       and all(after(f, g) in NAME for f, g in product(NAME, repeat=2))
       and all((x == RELABELINGS["1" if k == 0 else f"r{k}"][y]) == ((y - x) % 3 == k) for k, x, y in product(range(3), repeat=3)),
       "the six relabelings")
    seen, carried, gauge, kept_one = [0, 0, 0], True, True, True
    for fs in product(NAME, repeat=3):
        g = dict(zip(TRIANGLE, fs))
        around_it, found, common = loop(g), global_readings(g), common_relabelings(g)
        carried &= all(x[0] == around_it[x[0]] for x in found)
        gauge &= (common > 0) == (around_it == RELABELINGS["1"])
        kept_one &= bool(found) == any(around_it[x] == x for x in range(3))
        seen[0 if common else 1 if found else 2] += 1
    ok(carried, "hol_reads: a global reading is kept by the loop, on all 216 triangles")
    ok(gauge, "a common relabeling exists exactly when the loop is 1, on all 216 triangles")
    ok(kept_one, "a global reading exists exactly when the loop keeps a reading, on all 216 triangles")
    ok(seen == [36, 108, 72], f"216 triangles: {seen} with a common relabeling, with a reading only, with none")


def main() -> None:
    entries = corpus()
    ok(set(entries) == ENTRIES and len(list(CORPUS.iterdir())) == len(ENTRIES), f"the entries of {CORPUS.name}: {sorted(entries)}")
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
