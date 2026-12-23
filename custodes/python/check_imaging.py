#!/usr/bin/env python3
"""Exact decisions about whole images given as raw samples: equality, the error of a stage, a pyramid level, a tile grid,
the factor between two levels. Whole numbers and fractions only, standard library only, no image decoder.

    python python/check_imaging.py                  the built-in cases: 14 true claims, 17 planted false ones
    python python/check_imaging.py CLAIMS.json      one line per claim of the file, `ok` or `FAIL` with the named reason

These checks are about the listed files. They say nothing about other images, decoders or displays.

An image is a .raw file: the ASCII line `raw/1 <width> <height> <channels> <bits>`, then the samples row by row from the
top, channels side by side, one byte each at 8 bits, two bytes with the high byte first at 16 bits. A file of claims is
{"format": "imaging-pixels/1", "claims": [...]}. A claim names an image by {"path": ..., "sha256": ...}; the path is
relative to the folder of the claims file and stays below it (no `..`), and the hash of the file is compared before a
sample is used. Fractions are canonical strings ("7/8", "0", "-1/2"); a JSON number is taken only for a size or a place.
The keys of each kind are a closed list. What is decided, and what is not said:

  pixel_equality  a, b: same size, channels and bits, every sample equal. Nothing about the files they came from.
  stage_error     input, actual, ideal, e, e_source, and sum if given: the largest difference between `actual` and the exact
                  ideal applied to `input` is e when e_source is `measured`, and at most e when it is `declared` or `proved`.
                  All differences add up to exactly `sum`, whatever the source. No bound for other images.
  pyramid_level   base, level, steps, ideal, source, bound: the level is ceil(W / 2^steps) x ceil(H / 2^steps), and every
                  sample is within `bound` of the ideal: `block_mean` (means over blocks of 2^steps) or `halvings` (exact
                  halvings in turn), blocks cut off at the right and lower border. At two steps they differ when a side
                  leaves 3 modulo 4.
                  Without `bound` it is 1/2, which only a level with source `base` may leave out. Not how it was made.
  tile_grid       image, columns, rows, and tiles if given: the intervals [start, end) of columns and of rows cover the image
                  without gap or overlap, and each tile holds the samples of its place. Tiles are listed row by row, in
                  the order of the two lists. Nothing about the order or speed in which tiles arrive.
  level_factor    base_size, level_size, factor: the two factors are exactly W / w and H / h. Not that a viewer uses them.

The ideal of a stage is a list of at most 64 maps, applied in turn without rounding; the empty list is the identity:

  {"map": "stencil", "axis": "x" or "y", "kernel": [...], "border": "ring" or "edge"}
      odd width, centered: entry j of a kernel of width 2r + 1 weighs the sample j - r places to the right (or down).
      ring: the row (or column) is closed; edge: the border sample is repeated.
  {"map": "affine", "factor": q, "offset": q}
  {"map": "table", "entries": [...]}   entry v is the value for sample v: as the first map 2^bits entries; as a later one
                                       every value that arrives must be a whole number with an entry
  {"map": "blocks", "size": s}         means over s x s blocks, cut off at the right and lower border

Files are read by rows, except for the hash, which is read in blocks. The producer tools/imaging/measure.py shares no line
with this script. Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran, 2 for a wrong call.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import lcm
from operator import add, mul
from pathlib import Path, PurePosixPath
from typing import BinaryIO, NamedTuple, cast

FORMAT = "imaging-pixels/1"
HALF = Fraction(1, 2)
MOST_MAPS = 64          # in one ideal; every map adds calls inside calls, and Python ends those near 1,000
HEAD = re.compile(rb"raw/1 ([1-9][0-9]*) ([1-9][0-9]*) ([13]) (8|16)\n")
FRACTION = re.compile(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?")
Object = dict[str, object]
Source = Callable[[str], BinaryIO]          # the path in a claim -> its bytes, opened for reading
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


class Refusal(Exception):
    """A claim is not accepted: one fixed word, then what was found."""

    def __init__(self, reason: str, found: str) -> None:
        super().__init__(f"{reason}: {found}")


# ------------------------------------------------------------------------------------------- the form of a claim

def shown(value: object) -> str:
    """A value from outside, short and with every line break escaped, so that no claim can write a line of this output."""
    return repr(value)[:80]


def an_object(value: object) -> Object:
    if not isinstance(value, dict):
        raise Refusal("value_malformed", f"an object is needed, not {shown(value)}")
    return cast(Object, value)


def entry(value: object, key: str) -> object:
    got = an_object(value)
    if key not in got:
        raise Refusal("key_missing", key)
    return got[key]


def fields(value: object, needed: str, optional: str = "") -> Object:
    """`value` as an object with exactly the needed keys, and perhaps the optional ones."""
    got = an_object(value)
    for key in got:
        if key not in needed.split() + optional.split():
            raise Refusal("key_unknown", shown(key))
    for key in needed.split():
        if key not in got:
            raise Refusal("e_source_missing" if key == "e_source" else "key_missing", key)
    return got


def items(value: object, what: str, count: int | None = None) -> list[object]:
    if not isinstance(value, list):
        raise Refusal("value_malformed", f"{what} is a list, not {shown(value)}")
    got = cast("list[object]", value)
    if count is not None and len(got) != count:
        raise Refusal("value_malformed", f"{what} is a list of {count}, not {shown(got)}")
    return got


def whole(value: object, what: str, least: int | None = None) -> int:
    if type(value) is not int or least is not None and value < least:
        start = "" if least is None else f" from {least} on"
        raise Refusal("value_malformed", f"{what} is a whole number{start}, not {shown(value)}")
    return value


def fraction(value: object, what: str) -> Fraction:
    if isinstance(value, str) and FRACTION.fullmatch(value):
        got = Fraction(value)
        if str(got) == value:
            return got
    raise Refusal("fraction_malformed", f"{what} is a canonical fraction as a string, not {shown(value)}")


def word(value: object, words: tuple[str, ...], reason: str) -> str:
    if not isinstance(value, str) or value not in words:
        raise Refusal(reason, f"{shown(value)} is none of {', '.join(words)}")
    return value


# ------------------------------------------------------------------------------------------- raw files

class Image(NamedTuple):
    """A raw file whose hash, head line and length have been checked."""
    path: str
    source: Source
    head: int           # bytes before the first sample
    width: int
    height: int
    channels: int
    bits: int

    def open(self) -> BinaryIO:
        return self.source(self.path)

    def size(self) -> str:
        return f"{self.width} x {self.height}, channels {self.channels}, bits {self.bits}"

    def read(self, file: BinaryIO, x: int, y: int, count: int) -> bytes:
        """The bytes of `count` pixels of row y, from column x on."""
        pixel = self.channels * self.bits // 8
        file.seek(self.head + (y * self.width + x) * pixel)
        return file.read(count * pixel)

    def samples(self, data: bytes) -> list[int]:
        return list(data) if self.bits == 8 else list(struct.unpack(f">{len(data) // 2}H", data))

    def first_difference(self, one: bytes, two: bytes) -> tuple[int, str]:
        """For two unequal pieces of a row: the pixel where they first differ, and channel and values in words."""
        for i, (a, b) in enumerate(zip(self.samples(one), self.samples(two), strict=True)):
            if a != b:
                return i // self.channels, f"channel {i % self.channels}: {a} and {b}"
        raise ArithmeticError("no difference")


class Files:
    """The images that claims name. A file is checked once, before the first sample is used."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.checked: dict[tuple[str, str], Image] = {}

    def image(self, value: object) -> Image:
        got = fields(value, "path sha256")
        path, digest = got["path"], got["sha256"]
        if not isinstance(path, str) or not isinstance(digest, str):
            raise Refusal("value_malformed", "path and sha256 are strings")
        if (path, digest) not in self.checked:
            self.checked[path, digest] = self.check(path, digest)
        return self.checked[path, digest]

    def check(self, path: str, digest: str) -> Image:
        with self.source(path) as file:
            state = sha256()
            while block := file.read(1 << 20):
                state.update(block)
            if state.hexdigest() != digest:
                raise Refusal("slide_hash_mismatch", f"{shown(path)} has {state.hexdigest()}, the claim says {shown(digest)}")
            length = file.tell()
            file.seek(0)
            line = file.readline(100)
        head = HEAD.fullmatch(line)
        if head is None:
            raise Refusal("raw_malformed", f"{shown(path)}: head line {shown(line)}")
        width, height, channels, bits = map(int, head.groups())
        if length != len(line) + width * height * channels * bits // 8:
            raise Refusal("raw_malformed", f"{shown(path)}: {length - len(line)} bytes of samples for {width} x "
                                           f"{height}, channels {channels}, bits {bits}")
        return Image(path, self.source, len(line), width, height, channels, bits)


def below(folder: Path) -> Source:
    """Opens files by their path relative to `folder`, and none outside it, also not through a link."""
    root = folder.resolve()

    def source(path: str) -> BinaryIO:
        full = (root / path).resolve()
        if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts or not full.is_relative_to(root):
            raise Refusal("path_outside", shown(path))
        if not full.is_file():
            raise Refusal("file_missing", shown(path))
        return full.open("rb")
    return source


# ------------------------------------------------------------------------------------------- exact images

class Plane(NamedTuple):
    """An image of exact numbers over one common denominator: sample i of row y is row(y)[i] / den."""
    width: int
    height: int
    channels: int
    den: int
    row: Callable[[int], list[int]]


def plane(image: Image, file: BinaryIO) -> Plane:
    def row(y: int) -> list[int]:
        return image.samples(image.read(file, 0, y, image.width))
    return Plane(image.width, image.height, image.channels, 1, row)


def over_common(numbers: list[Fraction]) -> tuple[list[int], int]:
    """The numbers as whole numbers over their least common denominator."""
    den = lcm(*(q.denominator for q in numbers))
    return [q.numerator * (den // q.denominator) for q in numbers], den


def stencil(p: Plane, axis: str, kernel: list[Fraction], border: str) -> Plane:
    weights, den = over_common(kernel)
    size = p.width if axis == "x" else p.height
    reach = range(-(len(kernel) // 2), len(kernel) // 2 + 1)
    look = lru_cache(maxsize=len(kernel))(p.row)

    def place(i: int) -> int:
        return i % size if border == "ring" else min(max(i, 0), size - 1)
    taken = [[place(x + d) * p.channels + c for x in range(p.width) for c in range(p.channels)] for d in reach
             ] if axis == "x" else []

    def row(y: int) -> list[int]:
        if axis == "x":
            here = p.row(y)
            lines = [[here[i] for i in one] for one in taken]
        else:
            lines = [look(place(y + d)) for d in reach]
        return [sum(map(mul, weights, near)) for near in zip(*lines, strict=True)]
    return Plane(p.width, p.height, p.channels, p.den * den, row)


def affine(p: Plane, factor: Fraction, offset: Fraction) -> Plane:
    den = lcm(p.den * factor.denominator, offset.denominator)
    times = factor.numerator * (den // (p.den * factor.denominator))
    plus = offset.numerator * (den // offset.denominator)

    def row(y: int) -> list[int]:
        return [times * v + plus for v in p.row(y)]
    return Plane(p.width, p.height, p.channels, den, row)


def table(p: Plane, entries: list[Fraction]) -> Plane:
    values, den = over_common(entries)

    def row(y: int) -> list[int]:
        out: list[int] = []
        for v in p.row(y):
            if v % p.den or not 0 <= v // p.den < len(values):
                raise Refusal("map_unknown", f"a table without an entry for {Fraction(v, p.den)}")
            out.append(values[v // p.den])
        return out
    return Plane(p.width, p.height, p.channels, den, row)


def blocks(p: Plane, size: int) -> Plane:
    """Means over blocks of size x size pixels, cut off at the right and lower border."""
    wide, high = ({min(size, n - i) for i in range(0, n, size)} for n in (p.width, p.height))
    share = lcm(*(a * b for a in wide for b in high))      # a multiple of the number of pixels of every block

    def row(y: int) -> list[int]:
        total = p.row(y * size)
        bottom = min((y + 1) * size, p.height)
        for j in range(y * size + 1, bottom):
            total = list(map(add, total, p.row(j)))
        out: list[int] = []
        for x in range(0, p.width, size):
            times = share // ((bottom - y * size) * min(size, p.width - x))
            for c in range(p.channels):
                out.append(times * sum(total[x * p.channels + c:(x + size) * p.channels:p.channels]))
        return out
    return Plane(-(-p.width // size), -(-p.height // size), p.channels, p.den * share, row)


MAPS = {"stencil": "map axis kernel border", "affine": "map factor offset", "table": "map entries", "blocks": "map size"}


def apply_map(p: Plane, value: object, bits: int | None) -> Plane:
    """One map of an ideal; `bits` are those of the input for the first map, None for a later one."""
    kind = word(entry(value, "map"), tuple(MAPS), "map_unknown")
    got = fields(value, MAPS[kind])
    if kind == "stencil":
        axis, border = word(got["axis"], ("x", "y"), "map_unknown"), word(got["border"], ("ring", "edge"), "map_unknown")
        kernel = [fraction(w, "a weight") for w in items(got["kernel"], "kernel")]
        if len(kernel) % 2 == 0:
            raise Refusal("map_unknown", f"a kernel of even width {len(kernel)}")
        return stencil(p, axis, kernel, border)
    if kind == "affine":
        return affine(p, fraction(got["factor"], "factor"), fraction(got["offset"], "offset"))
    if kind == "table":
        entries = [fraction(v, "an entry") for v in items(got["entries"], "entries")]
        if bits is not None and len(entries) != 1 << bits:
            raise Refusal("map_unknown", f"a table with {len(entries)} entries for an input with {bits} bits")
        return table(p, entries)
    return blocks(p, whole(got["size"], "size", 1))


def largest_error(actual: Plane, ideal: Plane) -> tuple[Fraction, Fraction, str]:
    """The largest absolute difference, the sum of all, and where the largest is. `actual` holds whole numbers."""
    worst, total, where = -1, 0, ""
    for y in range(actual.height):
        apart = [abs(a * ideal.den - v) for a, v in zip(actual.row(y), ideal.row(y), strict=True)]
        total += sum(apart)
        top = max(apart)
        if top > worst:
            pixel, c = divmod(apart.index(top), actual.channels)
            worst, where = top, f"column {pixel}, row {y}, channel {c}"
    return Fraction(worst, ideal.den), Fraction(total, ideal.den), where


# ------------------------------------------------------------------------------------------- the five kinds

def pixel_equality(claim: object, files: Files) -> None:
    got = fields(claim, "claim a b")
    a, b = files.image(got["a"]), files.image(got["b"])
    if (a.width, a.height, a.channels, a.bits) != (b.width, b.height, b.channels, b.bits):
        raise Refusal("shape_mismatch", f"{a.size()} and {b.size()}")
    with a.open() as one, b.open() as two:
        for y in range(a.height):
            left, right = a.read(one, 0, y, a.width), b.read(two, 0, y, b.width)
            if left != right:
                x, found = a.first_difference(left, right)
                raise Refusal("pixel_mismatch", f"column {x}, row {y}, {found}")


def stage_error(claim: object, files: Files) -> None:
    got = fields(claim, "claim input actual ideal e e_source", "sum")
    source = word(got["e_source"], ("measured", "declared", "proved"), "e_source_unknown")
    e = fraction(got["e"], "e")
    total = fraction(got["sum"], "sum") if "sum" in got else None
    maps = items(got["ideal"], "ideal")
    if len(maps) > MOST_MAPS:
        raise Refusal("ideal_too_long", f"{len(maps)} maps, at most {MOST_MAPS}")
    given, actual = files.image(got["input"]), files.image(got["actual"])
    with given.open() as one, actual.open() as two:
        ideal = plane(given, one)
        for i, value in enumerate(maps):
            ideal = apply_map(ideal, value, given.bits if i == 0 else None)
        if (actual.width, actual.height, actual.channels) != (ideal.width, ideal.height, ideal.channels):
            raise Refusal("shape_mismatch", f"the stage gave {actual.size()}, its ideal is {ideal.width} x {ideal.height}, "
                                            f"channels {ideal.channels}")
        error, added, where = largest_error(plane(actual, two), ideal)
    if error > e:
        raise Refusal("stage_error_understated", f"{error} at {where}, the claim says {e}")
    if source == "measured" and error != e:
        raise Refusal("stage_error_overstated", f"{error} at {where}, the claim says {e}, measured")
    if total is not None and added != total:
        raise Refusal("stage_sum_mismatch", f"the differences add up to {added}, the claim says {total}")


def pyramid_level(claim: object, files: Files) -> None:
    got = fields(claim, "claim base level steps ideal source", "bound")
    kind = word(got["ideal"], ("block_mean", "halvings"), "ideal_unknown")
    source = word(got["source"], ("base", "previous_level"), "source_unknown")
    if source == "previous_level" and "bound" not in got:
        raise Refusal("chained_level_without_bound", "a level that was rounded more than once states its bound")
    bound = fraction(got["bound"], "bound") if "bound" in got else HALF
    steps = whole(got["steps"], "steps", 0)
    base, level = files.image(got["base"]), files.image(got["level"])
    steps = min(steps, max(base.width, base.height).bit_length())      # one pixel is left by then, and stays
    size = -(-base.width >> steps), -(-base.height >> steps)
    if (level.width, level.height) != size:
        raise Refusal("level_size_mismatch", f"{level.width} x {level.height}, not {size[0]} x {size[1]}")
    if level.channels != base.channels:
        raise Refusal("shape_mismatch", f"{base.size()} and {level.size()}")
    with base.open() as one, level.open() as two:
        ideal = plane(base, one)
        for block in [2] * steps if kind == "halvings" else [1 << steps]:
            ideal = blocks(ideal, block)
        error, _, where = largest_error(plane(level, two), ideal)
    if error > bound:
        raise Refusal("level_error_understated", f"{error} from {kind} at {where}, the bound is {bound}")


def intervals(value: object, what: str, size: int, across: int) -> list[tuple[int, int]]:
    """The intervals as listed, after a check that they cover [0, size) once; `across` is the other side of the image."""
    out: list[tuple[int, int]] = []
    for pair in items(value, what):
        start, end = (whole(v, what) for v in items(pair, f"an interval of {what}", 2))
        if end <= start:
            raise Refusal("tile_empty", f"{what} [{start}, {end})")
        if start < 0 or end > size:
            raise Refusal("tile_outside", f"{what} [{start}, {end}) of an image with {size}")
        out.append((start, end))
    at = 0
    for start, end in sorted(out):
        if start < at:
            twice = min(at, end)
            raise Refusal("tile_overlap", f"{what} [{start}, {twice}) lie in two tiles, {(twice - start) * across} pixels")
        if start > at:
            raise Refusal("tile_gap", f"{what} [{at}, {start}) lie in no tile, {(start - at) * across} pixels")
        at = end
    if at != size:
        raise Refusal("tile_gap", f"{what} [{at}, {size}) lie in no tile, {(size - at) * across} pixels")
    return out


def tile_grid(claim: object, files: Files) -> None:
    got = fields(claim, "claim image columns rows", "tiles")
    image = files.image(got["image"])
    columns = intervals(got["columns"], "columns", image.width, image.height)
    rows = intervals(got["rows"], "rows", image.height, image.width)
    if "tiles" not in got:
        return
    tiles = items(got["tiles"], "tiles")
    if len(tiles) != len(columns) * len(rows):
        raise Refusal("tile_count_mismatch", f"{len(tiles)} tiles for {len(columns)} columns and {len(rows)} rows")
    with image.open() as everything:
        for n, value in enumerate(tiles):
            (left, right), (top, bottom) = columns[n % len(columns)], rows[n // len(columns)]
            tile, place = files.image(value), f"tile {n} (column {n % len(columns)}, row {n // len(columns)} of the grid)"
            if (tile.width, tile.height, tile.channels, tile.bits) != (right - left, bottom - top, image.channels, image.bits):
                raise Refusal("tile_mismatch", f"{place} is {tile.size()}, its place is {right - left} x {bottom - top}, "
                                               f"channels {image.channels}, bits {image.bits}")
            with tile.open() as part:
                for y in range(top, bottom):
                    want, have = image.read(everything, left, y, right - left), tile.read(part, 0, y - top, right - left)
                    if want != have:
                        x, found = image.first_difference(want, have)
                        raise Refusal("tile_mismatch", f"{place}, image and tile at column {left + x}, row {y}, {found}")


def level_factor(claim: object, files: Files) -> None:
    got = fields(claim, "claim base_size level_size factor")
    large, small = ([whole(v, f"an entry of {key}", 1) for v in items(got[key], key, 2)] for key in ("base_size", "level_size"))
    factors = [fraction(v, "a factor") for v in items(got["factor"], "factor", 2)]
    for what, n, m, factor in zip(("column", "row"), large, small, factors, strict=True):
        exact = Fraction(n, m)
        if factor != exact:
            raise Refusal("level_factor_mismatch", f"{factor}, not {exact}; off by {abs(factor - exact) * (m - 1)} pixel "
                                                   f"at {what} {m - 1}")


KINDS: dict[str, Callable[[object, Files], None]] = {
    "pixel_equality": pixel_equality, "stage_error": stage_error, "pyramid_level": pyramid_level, "tile_grid": tile_grid,
    "level_factor": level_factor}


def refusal(run: Callable[[], object]) -> str | None:
    """None when `run` ends without a refusal, else the reason and what was found."""
    try:
        run()
    except Refusal as no:
        return str(no)
    except (ValueError, RecursionError) as error:  # thousands of digits, a path no system takes; lists nested too deep
        return f"value_malformed: {error}"
    except (OSError, RuntimeError) as error:       # the latter: a circle of links, up to Python 3.12
        return f"file_missing: {error}"
    return None


def decide(claim: object, files: Files) -> str | None:
    """None when the claim is true of its files, else `<reason>: <what was found>`."""
    return refusal(lambda: KINDS[word(entry(claim, "claim"), tuple(KINDS), "claim_unknown")](claim, files))


# ------------------------------------------------------------------------------------------- a file of claims

def once(pairs: list[tuple[str, object]]) -> Object:
    out = dict(pairs)
    if len(out) != len(pairs):
        names = [key for key, _ in pairs]
        raise Refusal("key_doubled", shown(next(key for key in names if names.count(key) > 1)))
    return out


def read_claims(path: Path) -> list[object]:
    try:
        value: object = json.loads(path.read_bytes(), object_pairs_hook=once)
    except (OSError, ValueError, RecursionError) as error:
        raise Refusal("claims_malformed", str(error)) from None
    got = fields(value, "format claims")
    word(got["format"], (FORMAT,), "format_unknown")
    claims = items(got["claims"], "claims")
    if not claims:
        raise Refusal("claims_malformed", "no claim in the file")
    return claims


def kind_of(claim: object) -> str:
    kind = cast(Object, claim).get("claim") if isinstance(claim, dict) else None
    return kind if isinstance(kind, str) and kind in KINDS else "claim"


def check_file(path: Path) -> None:
    claims: list[object] = []
    why = refusal(lambda: claims.extend(read_claims(path)))
    if why is not None:
        ok(False, f"{path.name}: {why}")
    files = Files(below(path.parent))
    for n, claim in enumerate(claims, 1):
        name = f"{n} {kind_of(claim)}"
        why = decide(claim, files)
        ok(why is None, f"{name}: {why}")
        if why is None:
            print(f"ok {name}")


# ------------------------------------------------------------------------------------------- the built-in cases
# An image stands here by its name; `complete` puts path and hash in its place.

SHARPEN: Object = {"map": "stencil", "axis": "x", "kernel": ["-1/2", "2", "-1/2"], "border": "ring"}
BLUR: Object = {"map": "stencil", "axis": "x", "kernel": ["1/4", "1/2", "1/4"], "border": "ring"}
GRID_TILES: list[object] = ["grid_0_0", "grid_0_1", "grid_0_2", "grid_1_0", "grid_1_1", "grid_1_2"]


def cut(size: int, step: int) -> list[list[int]]:
    return [[i, min(i + step, size)] for i in range(0, size, step)]


def packed(width: int, height: int, channels: int, bits: int, samples: list[int]) -> bytes:
    return (f"raw/1 {width} {height} {channels} {bits}\n".encode("ascii")
            + struct.pack(f">{len(samples)}{'B' if bits == 8 else 'H'}", *samples))


def built_in() -> tuple[dict[str, bytes], dict[str, str]]:
    """The small images, and their hashes at the time the claims were written."""
    grid, edges = list(range(70)), [(3 * x + 5 * y) % 256 for y in range(45) for x in range(70)]
    out = {
        "count": packed(4, 3, 1, 8, list(range(12))),
        "count_6": packed(4, 3, 1, 8, [0, 1, 2, 3, 4, 6, 6, 7, 8, 9, 10, 11]),
        "count_turned": packed(3, 4, 1, 8, list(range(12))),
        "count_changed": packed(4, 3, 1, 8, list(range(12))),
        "gray": packed(8, 1, 1, 8, [100] * 8),
        "read": packed(8, 1, 1, 8, [100, 100, 100, 100, 100, 100, 101, 101]),
        "sharp": packed(8, 1, 1, 8, [100, 100, 100, 100, 100, 100, 102, 102]),
        "blurred": packed(8, 1, 1, 8, [101, 100, 100, 100, 100, 101, 102, 102]),
        "ramp_16": packed(256, 256, 1, 16, list(range(65536))),
        "ramp_8": packed(256, 256, 1, 8, [(2 * v + 257) // 514 for v in range(65536)]),
        "impulse": packed(8, 1, 1, 8, [0, 0, 0, 0, 0, 0, 0, 1]),
        "one": packed(1, 1, 1, 8, [1]),
        "zero": packed(1, 1, 1, 8, [0]),
        "seven": packed(7, 1, 1, 8, [0, 0, 0, 0, 0, 0, 255]),
        "seven_level_2": packed(2, 1, 1, 8, [0, 128]),
        "grid": packed(10, 7, 1, 8, grid),
        "edges": packed(70, 45, 1, 8, edges)}
    for name, samples, width, columns, rows in (("grid", grid, 10, [[0, 4], [4, 8], [8, 10]], [[0, 4], [4, 7]]),
                                                ("edges", edges, 70, cut(70, 16), cut(45, 16))):
        for r, (top, bottom) in enumerate(rows):
            for c, (left, right) in enumerate(columns):
                part = [samples[y * width + x] for y in range(top, bottom) for x in range(left, right)]
                out[f"{name}_{r}_{c}"] = packed(right - left, bottom - top, 1, 8, part)
    out["grid_1_1_changed"] = packed(4, 3, 1, 8, [44, 45, 46, 47, 54, 55, 99, 57, 64, 65, 66, 67])
    hashes = {name: sha256(data).hexdigest() for name, data in out.items()}
    out["count_changed"] = packed(4, 3, 1, 8, [*range(11), 12])        # after its hash was taken
    return out, hashes


def complete(claim: Object, hashes: dict[str, str]) -> Object:
    """The claim with path and hash in the place of each image name."""
    out = dict(claim)
    for key in ("a", "b", "input", "actual", "base", "level", "image"):
        if key in out:
            out[key] = {"path": out[key], "sha256": hashes[str(out[key])]}
    if "tiles" in out:
        out["tiles"] = [{"path": name, "sha256": hashes[str(name)]} for name in cast("list[object]", out["tiles"])]
    return out


GENUINE: list[tuple[str, Object]] = [
    ("an image and itself", {"claim": "pixel_equality", "a": "count", "b": "count"}),
    ("reader", {"claim": "stage_error", "input": "gray", "actual": "read", "ideal": [], "e": "1", "sum": "2",
                "e_source": "measured"}),
    ("sharpen", {"claim": "stage_error", "input": "read", "actual": "sharp", "ideal": [SHARPEN], "e": "1/2", "sum": "2",
                 "e_source": "measured"}),
    ("blur", {"claim": "stage_error", "input": "sharp", "actual": "blurred", "ideal": [BLUR], "e": "1/2", "sum": "2",
              "e_source": "measured"}),
    ("end to end", {"claim": "stage_error", "input": "gray", "actual": "blurred", "ideal": [SHARPEN, BLUR], "e": "2",
                    "e_source": "measured"}),
    ("16 to 8 bits, every value", {"claim": "stage_error", "input": "ramp_16", "actual": "ramp_8", "e": "128/257",
                                   "ideal": [{"map": "affine", "factor": "1/257", "offset": "0"}], "sum": "4210560/257",
                                   "e_source": "measured"}),
    ("level 3, rounded three times", {"claim": "pyramid_level", "base": "impulse", "level": "one", "steps": 3, "ideal": "halvings",
                                      "source": "previous_level", "bound": "3/2"}),
    ("level 3 from level 0", {"claim": "pyramid_level", "base": "impulse", "level": "zero", "steps": 3, "ideal": "block_mean",
                              "source": "base"}),
    ("width 7, two halvings", {"claim": "pyramid_level", "base": "seven", "level": "seven_level_2", "steps": 2,
                               "ideal": "halvings", "source": "previous_level", "bound": "1"}),
    ("grid 10 x 7", {"claim": "tile_grid", "image": "grid", "columns": [[0, 4], [4, 8], [8, 10]], "rows": [[0, 4], [4, 7]],
                     "tiles": GRID_TILES}),
    ("grid 70 x 45", {"claim": "tile_grid", "image": "edges", "columns": cut(70, 16), "rows": cut(45, 16),
                      "tiles": [f"edges_{r}_{c}" for r in range(3) for c in range(5)]}),
    ("factor of 100,001 to 25,000", {"claim": "level_factor", "base_size": [100001, 100001], "level_size": [25000, 25000],
                                     "factor": ["100001/25000", "100001/25000"]}),
    ("factors of 70 x 45 to 35 x 23", {"claim": "level_factor", "base_size": [70, 45], "level_size": [35, 23],
                                       "factor": ["2", "45/23"]})]

# The false claims: (name, what is wrong, named reason, the claim), a literal that tools/audit/feature_audit.py reads.
PLANTED: list[tuple[str, str, str, Object]] = [
    ("px_sample_changed", "sample_5_is_6", "pixel_mismatch", {"claim": "pixel_equality", "a": "count", "b": "count_6"}),
    ("px_shape", "same_samples_other_shape", "shape_mismatch", {"claim": "pixel_equality", "a": "count", "b": "count_turned"}),
    ("px_hash", "file_changed_after_the_claim", "slide_hash_mismatch",
     {"claim": "pixel_equality", "a": "count_changed", "b": "count_changed"}),
    ("px_error_understated", "half_the_error", "stage_error_understated",
     {"claim": "stage_error", "input": "read", "actual": "sharp", "e": "1/4", "e_source": "measured",
      "ideal": [{"map": "stencil", "axis": "x", "kernel": ["-1/2", "2", "-1/2"], "border": "ring"}]}),
    ("px_error_overstated", "a_bound_called_measured", "stage_error_overstated",
     {"claim": "stage_error", "input": "read", "actual": "sharp", "e": "1", "e_source": "measured",
      "ideal": [{"map": "stencil", "axis": "x", "kernel": ["-1/2", "2", "-1/2"], "border": "ring"}]}),
    ("px_source_missing", "error_without_its_source", "e_source_missing",
     {"claim": "stage_error", "input": "gray", "actual": "read", "ideal": [], "e": "1"}),
    ("px_source_unknown", "error_called_estimated", "e_source_unknown",
     {"claim": "stage_error", "input": "gray", "actual": "read", "ideal": [], "e": "1", "e_source": "estimated"}),
    ("px_border", "ring_called_edge", "stage_error_understated",
     {"claim": "stage_error", "input": "read", "actual": "sharp", "e": "1/2", "e_source": "measured",
      "ideal": [{"map": "stencil", "axis": "x", "kernel": ["-1/2", "2", "-1/2"], "border": "edge"}]}),
    ("px_chained_no_bound", "rounded_three_times_no_bound", "chained_level_without_bound",
     {"claim": "pyramid_level", "base": "impulse", "level": "one", "steps": 3, "ideal": "halvings", "source": "previous_level"}),
    ("px_chained_called_base", "rounded_three_times_called_once", "level_error_understated",
     {"claim": "pyramid_level", "base": "impulse", "level": "one", "steps": 3, "ideal": "halvings", "source": "base"}),
    ("px_other_ideal", "halvings_called_block_mean", "level_error_understated",
     {"claim": "pyramid_level", "base": "seven", "level": "seven_level_2", "steps": 2, "ideal": "block_mean",
      "source": "previous_level", "bound": "1"}),
    ("px_overlap", "second_column_starts_at_3", "tile_overlap",
     {"claim": "tile_grid", "image": "grid", "columns": [[0, 4], [3, 8], [8, 10]], "rows": [[0, 4], [4, 7]]}),
    ("px_gap", "second_column_starts_at_5", "tile_gap",
     {"claim": "tile_grid", "image": "grid", "columns": [[0, 4], [5, 8], [8, 10]], "rows": [[0, 4], [4, 7]]}),
    ("px_areas_add_up", "one_overlap_and_one_gap", "tile_overlap",
     {"claim": "tile_grid", "image": "grid", "columns": [[0, 4], [3, 8], [9, 10]], "rows": [[0, 4], [4, 7]]}),
    ("px_tile_sample", "one_sample_of_one_tile", "tile_mismatch",
     {"claim": "tile_grid", "image": "grid", "columns": [[0, 4], [4, 8], [8, 10]], "rows": [[0, 4], [4, 7]],
      "tiles": ["grid_0_0", "grid_0_1", "grid_0_2", "grid_1_0", "grid_1_1_changed", "grid_1_2"]}),
    ("px_factor_rounded", "4_for_100001_to_25000", "level_factor_mismatch",
     {"claim": "level_factor", "base_size": [100001, 100001], "level_size": [25000, 25000], "factor": ["4", "4"]}),
    ("px_factor_row", "2_for_45_to_23", "level_factor_mismatch",
     {"claim": "level_factor", "base_size": [70, 45], "level_size": [35, 23], "factor": ["2", "2"]})]


def check_built_in() -> None:
    images, hashes = built_in()
    files = Files(lambda name: BytesIO(images[name]))
    for name, claim in GENUINE:
        why = decide(complete(claim, hashes), files)
        ok(why is None, f"{name}: {why}")
    # geometry only: no image of this size is made here
    wide = cut(100001, 256)
    why = refusal(lambda: (intervals(wide, "columns", 100001, 100001), intervals(wide, "rows", 100001, 100001)))
    ok(why is None and (len(wide) ** 2, wide[-1]) == (152881, [99840, 100001]), f"grid 100,001 x 100,001: {why}")
    for name, how, want, claim in PLANTED:
        why = decide(complete(claim, hashes), files)
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")


def main() -> None:
    if len(sys.argv) > 2:
        print("usage: check_imaging.py [CLAIMS.json]", file=sys.stderr)
        sys.exit(2)
    if len(sys.argv) == 2:
        check_file(Path(sys.argv[1]))
    else:
        check_built_in()
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
