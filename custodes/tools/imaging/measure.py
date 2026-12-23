"""Measures the error of an image stage exactly and writes it down as a claim that python/check_imaging.py decides.

  measure.py --claims DIR    write an example set: raw files and DIR/claims.json, one claim or more of each kind

`apply` gives the exact ideal of a stage as fractions, `largest_error` and `summed_error` compare it with what the stage
gave, `measure_stage` makes the finished `stage_error` claim with `e_source = "measured"`. An ideal is a list of maps in
the form of the claims file, with fractions as canonical strings; python/check_imaging.py describes the four maps.

Rule for the caller: the ideal of a stage is applied to the input that really arrived at that stage (`y i` of the theorem
`stack_bound`), never to the ideal input. Otherwise the number is no error `e` of that theorem: a stage that gets a
damaged input and works without error would be charged with the damage, or a wrong one would show 0.

A measured error is a fact about these images and no bound for others. The arithmetic is done sample by sample with
fractions, for images of some hundred thousand samples; the checker shares no line with this file and is faster.
Standard library only; runs in the main environment and in the imaging environment.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import floor
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the custodes/ folder; `python -I` leaves it out
from tools.imaging.gen_slides import Raw, Refused, levels, raw_bytes, raw_sha256, slide  # noqa: E402

Map = Mapping[str, object]
Claim = dict[str, object]
KEYS = {"stencil": {"map", "axis", "kernel", "border"}, "affine": {"map", "factor", "offset"}, "table": {"map", "entries"},
        "blocks": {"map", "size"}}
MOST_MAPS = 64      # in one ideal; the checker refuses a longer one


# ---- the exact ideal ----

def _number(text: object) -> Fraction:
    """A canonical fraction string; anything else, a number of Python included, is refused."""
    try:
        q = Fraction(text) if isinstance(text, str) else None
    except (ValueError, ZeroDivisionError):
        q = None
    if q is None or str(q) != text:
        raise Refused("fraction_malformed", repr(text))
    return q


def _numbers(value: object) -> list[Fraction]:
    if not isinstance(value, (list, tuple)):
        raise Refused("map_unknown", repr(value))
    return [_number(x) for x in cast("Sequence[object]", value)]


def _stencil(m: Map, v: list[Fraction], w: int, h: int, c: int) -> list[Fraction]:
    kernel, axis, border = _numbers(m["kernel"]), m["axis"], m["border"]
    if len(kernel) % 2 == 0 or axis not in ("x", "y") or border not in ("ring", "edge"):
        raise Refused("map_unknown", repr(dict(m)))
    r, n = len(kernel) // 2, w if axis == "x" else h
    out: list[Fraction] = []
    for i in range(len(v)):
        y, x, k = i // (w * c), i // c % w, i % c
        total = Fraction(0)
        for j, weight in enumerate(kernel):
            p = (x if axis == "x" else y) + j - r
            p = p % n if border == "ring" else 0 if p < 0 else n - 1 if p >= n else p
            total += weight * v[((y * w + p) if axis == "x" else (p * w + x)) * c + k]
        out.append(total)
    return out


def _table(m: Map, v: list[Fraction], size: int | None) -> list[Fraction]:
    entries = _numbers(m["entries"])
    if size is not None and len(entries) != size or any(x.denominator != 1 or not 0 <= x < len(entries) for x in v):
        raise Refused("map_unknown", f"a table with {len(entries)} entries")
    return [entries[x.numerator] for x in v]


def _blocks(m: Map, v: list[Fraction], w: int, h: int, c: int) -> tuple[list[Fraction], int, int]:
    s = m["size"]
    if type(s) is not int or s < 1:
        raise Refused("map_unknown", repr(dict(m)))
    sums: dict[tuple[int, int, int], Fraction] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for i, x in enumerate(v):
        at = i // (w * c) // s, i // c % w // s, i % c
        sums[at] = sums.get(at, Fraction(0)) + x
        counts[at] = counts.get(at, 0) + 1
    return [sums[at] / counts[at] for at in sorted(sums)], (w + s - 1) // s, (h + s - 1) // s


def _ideal(maps: Sequence[Map], raw: Raw) -> tuple[list[Fraction], int, int]:
    """The samples of the exact ideal with its width and height."""
    if len(maps) > MOST_MAPS:
        raise Refused("ideal_too_long", f"{len(maps)} maps, at most {MOST_MAPS}")
    v, w, h, c = [Fraction(s) for s in raw.samples], raw.width, raw.height, raw.channels
    for i, m in enumerate(maps):
        kind = m.get("map")
        if not isinstance(kind, str) or set(m) != KEYS.get(kind):
            raise Refused("map_unknown", repr(dict(m)))
        if kind == "stencil":
            v = _stencil(m, v, w, h, c)
        elif kind == "affine":
            factor, offset = _number(m["factor"]), _number(m["offset"])
            v = [factor * x + offset for x in v]
        elif kind == "table":
            v = _table(m, v, 2 ** raw.bits if i == 0 else None)
        else:
            v, w, h = _blocks(m, v, w, h, c)
    return v, w, h


def apply(maps: Sequence[Map], raw: Raw) -> list[Fraction]:
    """The maps applied to `raw` in turn, without any rounding; row by row, channels side by side."""
    return _ideal(maps, raw)[0]


# ---- errors and claims ----

def _apart(actual: Raw, ideal: Sequence[Fraction]) -> list[Fraction]:
    if len(actual.samples) != len(ideal):
        raise Refused("shape_mismatch", f"{len(actual.samples)} samples, {len(ideal)} in the ideal")
    return [abs(a - x) for a, x in zip(actual.samples, ideal)]


def largest_error(actual: Raw, ideal: Sequence[Fraction]) -> Fraction:
    """The largest absolute difference between what a stage gave and its exact ideal."""
    return max(_apart(actual, ideal))


def summed_error(actual: Raw, ideal: Sequence[Fraction]) -> Fraction:
    """The sum of all absolute differences."""
    return sum(_apart(actual, ideal), Fraction(0))


def named(path: str, raw: Raw) -> Claim:
    """How a claim names an image: its path beside the claims file, and the hash of its samples."""
    return {"path": path, "sha256": raw_sha256(raw)}


def measure_stage(name: str, given: Raw, actual: Raw, maps: Sequence[Map]) -> Claim:
    """The finished `stage_error` claim about the files `<name>_input.raw` (`given`) and `<name>_actual.raw` (`actual`).
    `given` is the input that really arrived at the stage, never the ideal input (see the top of this file)."""
    ideal, width, height = _ideal(maps, given)
    if (actual.width, actual.height, actual.channels) != (width, height, given.channels):
        raise Refused("shape_mismatch", name)
    return {"claim": "stage_error", "input": named(f"{name}_input.raw", given), "actual": named(f"{name}_actual.raw", actual),
            "ideal": [dict(m) for m in maps], "e": str(largest_error(actual, ideal)), "sum": str(summed_error(actual, ideal)),
            "e_source": "measured"}


def write_claims(folder: Path, claims: Sequence[Mapping[str, object]], images: Mapping[str, Raw]) -> Path:
    """Writes each image under its path below `folder`, and the claims as `claims.json`; the path of that file."""
    for path, raw in images.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(raw_bytes(raw))
    out = folder / "claims.json"
    out.write_text(json.dumps({"format": "imaging-pixels/1", "claims": list(claims)}, indent=1) + "\n", encoding="utf-8")
    return out


# ---- the example set ----

def _rounded(maps: Sequence[Map], raw: Raw, bits: int) -> Raw:
    """A stage that computes its ideal and rounds once, half up."""
    v, w, h = _ideal(maps, raw)
    return Raw(w, h, raw.channels, bits, tuple(floor(x + Fraction(1, 2)) for x in v))


def _part(raw: Raw, left: int, right: int, top: int, bottom: int) -> Raw:
    rows = (raw.samples[(y * raw.width + left) * raw.channels:(y * raw.width + right) * raw.channels] for y in range(top, bottom))
    return Raw(right - left, bottom - top, raw.channels, raw.bits, tuple(s for row in rows for s in row))


def examples() -> tuple[list[Claim], dict[str, Raw]]:
    """The claims of the example set and their images. A grid of 100,001 x 100,001 pixels is only a built-in case of the
    checker, since its image would be a file of 10^10 bytes."""
    claims: list[Claim] = []
    images: dict[str, Raw] = {}

    def keep(path: str, raw: Raw) -> Claim:
        images[path] = raw
        return named(path, raw)

    def stage(name: str, given: Raw, actual: Raw, *maps: Map) -> None:
        claims.append(measure_stage(name, given, actual, maps))
        images.update({f"{name}_input.raw": given, f"{name}_actual.raw": actual})

    sharpen: Map = {"map": "stencil", "axis": "x", "kernel": ["-1/2", "2", "-1/2"], "border": "ring"}
    blur: Map = {"map": "stencil", "axis": "x", "kernel": ["1/4", "1/2", "1/4"], "border": "ring"}
    to_8_bits: Map = {"map": "affine", "factor": "1/257", "offset": "0"}
    count = keep("count.raw", Raw(4, 3, 1, 8, tuple(range(12))))
    claims.append({"claim": "pixel_equality", "a": count, "b": count})
    gray, ramp = slide("flat100_gray8"), slide("ramp_gray16")
    read = Raw(8, 1, 1, 8, (*gray.samples[:6], 101, 101))      # a reader that raises two neighbors by 1
    sharp = _rounded([sharpen], read, 8)
    blurred = _rounded([blur], sharp, 8)
    stage("reader", gray, read)
    stage("sharpen", read, sharp, sharpen)
    stage("blur", sharp, blurred, blur)
    stage("end_to_end", gray, blurred, sharpen, blur)
    stage("16_to_8", ramp, _rounded([to_8_bits], ramp, 8), to_8_bits)

    def smaller(name: str, base: Raw, steps: int, ideal: str, bound: str | None) -> None:
        level = levels(base, steps, chained=bound is not None)[-1]
        claim: Claim = {"claim": "pyramid_level", "base": keep(f"{name}.raw", base), "steps": steps, "ideal": ideal,
                        "level": keep(f"{name}_{ideal}_{steps}.raw", level), "source": "previous_level" if bound else "base"}
        claims.append({**claim, "bound": bound} if bound else claim)

    def tiled(name: str, raw: Raw, tile: int) -> None:
        columns, rows = ([[i, min(i + tile, n)] for i in range(0, n, tile)] for n in (raw.width, raw.height))
        tiles = [keep(f"{name}/{top}_{left}.raw", _part(raw, left, right, top, bottom))
                 for top, bottom in rows for left, right in columns]
        claims.append({"claim": "tile_grid", "image": keep(f"{name}.raw", raw), "columns": columns, "rows": rows, "tiles": tiles})

    smaller("impulse", slide("impulse_gray8"), 3, "halvings", "3/2")
    smaller("impulse", slide("impulse_gray8"), 3, "block_mean", None)
    smaller("seven", Raw(7, 1, 1, 8, (0,) * 6 + (255,)), 2, "halvings", "1")
    tiled("grid", Raw(10, 7, 1, 8, tuple(range(70))), 4)
    tiled("edges", slide("edges_gray8"), 16)
    for large, small in (((100001, 100001), (25000, 25000)), ((70, 45), (35, 23))):
        claims.append({"claim": "level_factor", "base_size": list(large), "level_size": list(small),
                       "factor": [str(Fraction(n, m)) for n, m in zip(large, small)]})
    return claims, images


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measures stage errors exactly and writes claims for python/check_imaging.py.")
    ap.add_argument("--claims", type=Path, metavar="DIR", required=True, help="write the example set to DIR")
    folder: Path = ap.parse_args(argv).claims
    claims, images = examples()
    print(f"wrote {write_claims(folder, claims, images)}: {len(claims)} claims, {len(images)} images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
