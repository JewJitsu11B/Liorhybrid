"""Independent exact check of the imaging certificates (lean/Custodes/Imaging/Verdict.lean and Grid.lean).

Shares no code with custodes_cert. Three parts, all with whole numbers and fractions only:

  1. the statements on random instances: chains of stages whose ideal and actual runs are really computed stay within
     the bound, and lists of cells pass exactly when every pixel lies in one cell (counted pixel by pixel);
  2. every certificate of python/corpus/imaging is decided anew from its data. The bound is the closed form (the start
     error times all factors, plus each own error times the factors of the later stages), not the stage by stage
     recurrence of the kernel; the cells are decided by counting how many of them cover each stretch of pixels;
  3. planted faults, each a corpus certificate changed in one place, are refused for their named reason.

A refusal reads `<reason>: <detail>`. The reasons, in the order in which they are tested:

    Q.img_stack  bound_mismatch, factor_understated, rounding_error_understated, scope_exceeds_evidence,
                 source_not_supported, measured_exceeds_bound, dominant_mismatch, verdict_mismatch
    Q.img_grid   tile_gap, tile_overlap, tile_empty, grid_end_mismatch (columns, then rows), level_factor_mismatch
    both         malformed (keys, words, lengths, ranges, spelling of numbers)

    python python/check_imaging_specs.py                 (everything)
    python python/check_imaging_specs.py cert.json ...   (decide only these certificates)
"""
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction as Fr
from itertools import accumulate, product
from math import floor, prod
from pathlib import Path
from typing import cast

CORPUS = Path(__file__).resolve().parent / "corpus" / "imaging"
HALF = Fr(1, 2)
STACK_KEYS = {"n", "d0", "kind", "e_source", "e", "L", "kernel", "U", "M", "t", "dominant", "scope", "verdict"}
GRID_KEYS = {"W", "H", "x0", "x1", "y0", "y1", "lw", "lh", "fx", "fy"}
LARGEST = 2 ** 53 - 1       # sizes and positions of pixels
# the errors a theorem gives (proved), a run gave (measured) or the author states (declared), for each kind of stage
LABELS = {("exact", "proved"), ("round", "proved"), ("round", "measured"), ("other", "declared"), ("other", "measured")}
npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


# ---------------------------------------------------------------- reading a certificate

def as_obj(v: object) -> dict[str, object] | None:
    """v as a JSON object (values unchecked), or None."""
    return cast("dict[str, object]", v) if isinstance(v, dict) else None


def rows(v: object, what: str, lo: int, hi: int) -> list[object]:
    if not isinstance(v, list) or not lo <= len(cast("list[object]", v)) <= hi:
        raise ValueError(f"{what} is not a list of {lo} to {hi} entries")
    return cast("list[object]", v)


def whole(v: object, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise ValueError(f"{what} is not a whole number from {lo} to {hi}")
    return v


def fraction(v: object, what: str, least: int | None = 0) -> Fr:
    """A canonical fraction; at least `least`, unless that is None."""
    if not isinstance(v, str) or not re.fullmatch(r"-?[0-9]+(/[0-9]*[1-9][0-9]*)?", v) or str(Fr(v)) != v:
        raise ValueError(f"{what} is not a canonical fraction")
    if least is not None and Fr(v) < least:
        raise ValueError(f"{what} is negative")
    return Fr(v)


def word(v: object, what: str, words: Sequence[str]) -> str:
    if not isinstance(v, str) or v not in words:
        raise ValueError(f"{what} is not one of {', '.join(words)}")
    return v


# ---------------------------------------------------------------- deciding a chain of stages

def summands(errors: Sequence[Fr], factors: Sequence[Fr]) -> list[Fr]:
    """What each stage adds to the bound: its own error times the factors of the later stages."""
    return [e * prod(factors[i + 1:]) for i, e in enumerate(errors)]


def stack_reason(d: dict[str, object]) -> str | None:
    n = whole(d["n"], "n", 1, 64)
    kind = [word(v, "kind", ("exact", "round", "other")) for v in rows(d["kind"], "kind", n, n)]
    source = [word(v, "e_source", ("proved", "declared", "measured")) for v in rows(d["e_source"], "e_source", n, n)]
    errors = [fraction(v, "e") for v in rows(d["e"], "e", n, n)]
    factors = [fraction(v, "L") for v in rows(d["L"], "L", n, n)]
    lists = rows(d["kernel"], "kernel", n, n)
    if sum(len(cast("list[object]", v)) for v in lists if isinstance(v, list)) > 400:
        raise ValueError("kernel holds more than 400 weights")
    weights = [[fraction(w, "kernel", None) for w in rows(v, "kernel", 0, 400)] for v in lists]
    start, upper, measured, budget = (fraction(d[k], k) for k in ("d0", "U", "M", "t"))
    dominant = whole(d["dominant"], "dominant", 0, 63)
    scope = word(d["scope"], "scope", ("all_inputs", "listed_inputs"))
    verdict = word(d["verdict"], "verdict", ("pass", "fail", "abstain"))

    parts = summands(errors, factors)
    total = start * prod(factors) + sum(parts)
    if total != upper:
        return f"bound_mismatch: U reported {upper}, recomputed {total}"
    for i, (w, factor) in enumerate(zip(weights, factors)):
        if w and sum(map(abs, w)) > factor:
            return f"factor_understated: stage {i} has L = {factor}, its weights add up to {sum(map(abs, w))}"
    for i, e in enumerate(errors):
        if (kind[i], source[i]) == ("round", "proved") and e < HALF:
            return f"rounding_error_understated: stage {i} rounds, which costs up to 1/2, with e = {e}"
    if scope == "all_inputs" and "measured" in source:
        return f"scope_exceeds_evidence: the error of stage {source.index('measured')} is known on listed inputs only"
    for i, label in enumerate(zip(kind, source)):
        if label not in LABELS:
            return f"source_not_supported: stage {i} of kind {label[0]} with an error called {label[1]}"
    if measured > upper:
        return f"measured_exceeds_bound: M = {measured} is above U = {upper}"
    first = parts.index(max(parts))
    if dominant != first:
        return f"dominant_mismatch: reported stage {dominant}, the first largest summand is stage {first}"
    decided = "pass" if upper < budget else "fail" if measured > budget else "abstain"
    if verdict != decided:
        return f"verdict_mismatch: reported {verdict!r}, decided {decided!r}"
    return None


# ---------------------------------------------------------------- deciding a grid

def covered_once(size: int, starts: Sequence[int], ends: Sequence[int]) -> bool:
    """Every pixel from 0 to size - 1 lies in exactly one cell, and no cell reaches a pixel beyond: counted over each
    stretch between two neighboring marks."""
    change = Counter(starts)
    change.subtract(Counter(ends))
    marks = sorted({0, size, *starts, *ends})
    return all(count == (1 if mark < size else 0) for mark, count in zip(marks, accumulate(change[m] for m in marks)))


def axis_reason(what: str, size: int, starts: Sequence[int], ends: Sequence[int]) -> str | None:
    """Whether the cells cut the axis is decided by counting; the reason names the first cell out of place."""
    if covered_once(size, starts, ends) and all(s < t for s, t in zip(starts, ends)) and list(starts) == sorted(starts):
        return None
    for i, (s, t, before) in enumerate(zip(starts, ends, [0, *ends])):
        if s != before:
            return (f"{'tile_gap' if s > before else 'tile_overlap'}: {what} {i} starts at {s}, "
                    f"the one before ends at {before}")
        if s >= t:
            return f"tile_empty: {what} {i} runs from {s} to {t}"
    return f"grid_end_mismatch: the last {what} ends at {ends[-1]}, the size is {size}"


def grid_reason(d: dict[str, object]) -> str | None:
    size = {k: whole(d[k], k, 1, LARGEST) for k in ("W", "H")}
    cells = {k: [whole(v, k, 0, LARGEST) for v in rows(d[k], k, 1, 4096)] for k in ("x0", "x1", "y0", "y1")}
    if len(cells["x0"]) != len(cells["x1"]) or len(cells["y0"]) != len(cells["y1"]):
        raise ValueError("a cell without a start or without an end")
    level = {k: [whole(v, k, 1, LARGEST) for v in rows(d[k], k, 0, 32)] for k in ("lw", "lh")}
    factor = {k: [fraction(v, k, None) for v in rows(d[k], k, 0, 32)] for k in ("fx", "fy")}
    if len({len(level["lw"]), len(level["lh"]), len(factor["fx"]), len(factor["fy"])}) != 1:
        raise ValueError("a level without a size or without a factor")
    for what, w, lo, hi in (("tile column", "W", "x0", "x1"), ("tile row", "H", "y0", "y1")):
        why = axis_reason(what, size[w], cells[lo], cells[hi])
        if why:
            return why
    for k in range(len(level["lw"])):
        for f, w, part in (("fx", "W", "lw"), ("fy", "H", "lh")):
            if factor[f][k] != Fr(size[w], level[part][k]):
                return f"level_factor_mismatch: level {k} has {f} = {factor[f][k]}, not {size[w]}/{level[part][k]}"
    return None


KINDS: dict[object, tuple[set[str], Callable[[dict[str, object]], str | None]]] = {
    "Q.img_stack": (STACK_KEYS, stack_reason), "Q.img_grid": (GRID_KEYS, grid_reason)}


def recheck(cert: object) -> str | None:
    """None if the certificate's claim holds, else the named reason it is refused."""
    c = as_obj(cert)
    if c is None or c.get("spec_id") not in KINDS:
        return "out_of_scope: not an imaging certificate"
    keys, reason = KINDS[c["spec_id"]]
    data = as_obj(c.get("data"))
    if data is None or set(data) != keys:
        return f"malformed: the data keys are not {', '.join(sorted(keys))}"
    try:
        return reason(data)
    except ValueError as e:
        return f"malformed: {e}"


# ---------------------------------------------------------------- the statements on random instances

def nearest(x: Fr) -> Fr:
    return Fr(floor(x + HALF))


def run_chain(seed: int) -> None:
    """A random chain on a ring of 5 samples: its actual run stays within the bound of its record."""
    rng = random.Random(seed)
    ring, n = range(5), rng.randint(1, 4)
    ideal = [Fr(rng.randint(-20, 20), 2) for _ in ring]
    start = Fr(rng.randint(0, 3), 2)
    actual = [v + start * rng.choice((-1, 0, 1)) for v in ideal]
    errors: list[Fr] = []
    factors: list[Fr] = []
    for _ in range(n):
        weights = [Fr(rng.randint(-3, 3), rng.choice((1, 2, 4))) for _ in range(3)]
        low, high = (Fr(-6), Fr(6)) if rng.random() < 0.3 else (Fr(-10 ** 9), Fr(10 ** 9))      # with a clamp, or none

        def stage(v: Sequence[Fr], own: Callable[[Fr], Fr]) -> list[Fr]:
            sums = [sum((weights[j] * v[(p + j - 1) % 5] for j in range(3)), Fr(0)) for p in ring]
            return [min(max(own(x), low), high) for x in sums]

        kind = rng.choice(("exact", "round", "other"))
        e = {"exact": Fr(0), "round": HALF, "other": Fr(rng.randint(0, 4), 3)}[kind]
        shift = e * rng.choice((-1, 1)) if kind == "other" else Fr(0)
        ideal = stage(ideal, lambda x: x)
        actual = stage(actual, nearest if kind == "round" else lambda x: x + shift)
        errors.append(e)
        factors.append(sum(map(abs, weights), Fr(0)))
    worst = max(abs(a - b) for a, b in zip(actual, ideal))
    total = start * prod(factors) + sum(summands(errors, factors))
    ok(worst <= total, f"checkStack_sound, chain {seed}: the error {worst} is above the bound {total}")


def run_instance() -> None:
    """The chain of the instance, rounded after sharpening and after blurring, on a ring of 8 samples: over all start
    errors of -1, 0 and 1 the largest final error is 2, the M of the corpus, and the bound is 4."""
    def step(y: list[int], w: tuple[int, int, int], d: int) -> list[int]:
        return [(2 * (w[0] * y[p - 1] + w[1] * y[p] + w[2] * y[(p + 1) % 8]) + d) // (2 * d) for p in range(8)]
    worst = max(max(map(abs, step(step(list(y), (-1, 4, -1), 2), (1, 2, 1), 4))) for y in product((-1, 0, 1), repeat=8))
    ok(worst == 2, f"the largest error of the real chain is {worst}, the corpus states 2")
    ok(sum(summands([Fr(1), HALF, HALF], [Fr(1), Fr(3), Fr(1)])) == 4, "the bound of the instance is 4")


def run_cells(seed: int) -> None:
    """Random cells: the count over stretches agrees with counting each pixel, and a cut passes with its own reason."""
    rng = random.Random(1000 + seed)
    size = rng.randint(1, 12)
    cuts = [0, *sorted(rng.sample(range(1, size), rng.randint(0, min(4, size - 1)))), size]
    starts, ends = cuts[:-1], cuts[1:]
    if rng.random() < 0.7:          # one mark moved, which mostly makes a gap or an overlap
        marks = rng.choice((starts, ends))
        marks[rng.randrange(len(marks))] = rng.randint(0, size + 1)
    if rng.random() < 0.3:          # an empty cell, which holds no pixel and leaves the count of each one as it was
        at = rng.randrange(len(starts))
        starts.insert(at, starts[at])
        ends.insert(at, starts[at])
    each = [sum(s <= p < t for s, t in zip(starts, ends)) for p in range(size + 2)]
    right = each == [1] * size + [0, 0] and all(s < t for s, t in zip(starts, ends)) and starts == sorted(starts)
    ok((axis_reason("cell", size, starts, ends) is None) == right, f"chainOK, size {size}, cells {starts} to {ends}")


# ---------------------------------------------------------------- planted faults

# (corpus certificate, name of the fault, the reason the re-check must give, the changed entries of the data)
PLANTED: list[tuple[str, str, str, dict[str, object]]] = [
    ("stack_pass", "swapped_order", "bound_mismatch",
     {"L": ["1", "1", "3"], "kernel": [["1"], ["1/4", "1/2", "1/4"], ["-1/2", "2", "-1/2"]]}),
    ("stack_pass", "last_stage_dropped", "bound_mismatch",
     {"n": 2, "kind": ["other", "round"], "e_source": ["declared", "proved"], "e": ["1", "1/2"], "L": ["1", "3"],
      "kernel": [["1"], ["-1/2", "2", "-1/2"]]}),
    ("stack_pass", "factor_understated", "factor_understated", {"L": ["1", "1", "1"], "U": "2"}),
    ("stack_pass", "round_without_error", "rounding_error_understated", {"e": ["1", "0", "1/2"], "U": "7/2"}),
    ("stack_pass", "scope_exceeds_evidence", "scope_exceeds_evidence", {"e_source": ["measured", "proved", "proved"]}),
    ("stack_pass", "proved_without_theorem", "source_not_supported", {"e_source": ["proved", "proved", "proved"]}),
    ("stack_pass", "measured_exceeds_bound", "measured_exceeds_bound", {"M": "5", "t": "6"}),
    ("stack_pass", "dominant_wrong", "dominant_mismatch", {"dominant": 1}),
    ("stack_pass", "dominant_not_first", "dominant_mismatch",
     {"e": ["1/6", "1/2", "1/2"], "U": "3/2", "M": "1", "dominant": 1}),
    ("stack_pass", "tie_claimed_pass", "verdict_mismatch", {"t": "4"}),
    ("stack_pass", "tie_claimed_fail", "verdict_mismatch", {"t": "2", "verdict": "fail"}),
    ("stack_pass", "error_negative", "malformed", {"e": ["-1", "1/2", "1/2"]}),
    ("stack_pass", "weights_missing", "malformed", {"kernel": [["1"], ["-1/2", "2", "-1/2"]]}),
    ("stack_pass", "kind_unknown", "malformed", {"kind": ["other", "rounding", "round"]}),
    ("stack_pass", "error_decimal", "malformed", {"e": ["1", "0.5", "1/2"]}),
    ("stack_pass", "error_not_reduced", "malformed", {"e": ["1", "2/4", "1/2"]}),
    ("grid_small", "gap", "tile_gap", {"x0": [0, 5, 8]}),
    ("grid_small", "overlap", "tile_overlap", {"x0": [0, 3, 8]}),
    ("grid_small", "empty_column", "tile_empty", {"x0": [0, 4, 4, 8], "x1": [4, 4, 8, 10]}),
    ("grid_small", "end_short", "grid_end_mismatch", {"x1": [4, 8, 9]}),
    ("grid_small", "row_overlap", "tile_overlap", {"y0": [0, 3]}),
    ("grid_100001", "factor_rounded", "level_factor_mismatch", {"fx": ["4"]}),
    ("grid_small", "row_factor", "level_factor_mismatch", {"fy": ["2"]}),
    ("grid_small", "row_end_missing", "malformed", {"y1": [4]}),
    ("grid_small", "level_width_zero", "malformed", {"lw": [0]}),
    ("grid_small", "factor_not_reduced", "malformed", {"fx": ["4/2"]}),
]


def corrupt(cert: object, change: dict[str, object]) -> dict[str, object]:
    """A deep copy of `cert` with the entries of `change` in its data."""
    c = as_obj(json.loads(json.dumps(cert)))
    data = as_obj(c.get("data")) if c is not None else None
    assert c is not None and data is not None
    c["data"] = {**data, **change}
    return c


def once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check_certificates(paths: Sequence[Path]) -> None:
    for p in paths:
        why = recheck(json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=once))
        ok(why is None, f"imaging certificate {p.name}: {why}")


def main() -> None:
    if len(sys.argv) > 1:       # decide only the given certificates
        check_certificates([Path(a) for a in sys.argv[1:]])
    else:
        for seed in range(300):
            run_chain(seed)
            run_cells(seed)
        run_instance()
        found = sorted(CORPUS.glob("*.json"))
        ok(bool(found), f"no certificate in {CORPUS}")
        check_certificates(found)
        for stem, name, want, change in PLANTED:
            base = CORPUS / f"{stem}.json"
            if not base.is_file():
                ok(False, f"planted fault {stem}/{name}: no certificate {base.name}")
                continue
            why = recheck(corrupt(json.loads(base.read_text(encoding="utf-8")), change))
            ok(why is not None and why.startswith(f"{want}: "),
               f"planted fault {stem}/{name}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
