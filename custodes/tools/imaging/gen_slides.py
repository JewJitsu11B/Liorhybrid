"""Synthetic slides whose every sample is known, and TIFF files of them written without any decoder library.

  gen_slides.py --check        make every slide twice, compare its hash with REFERENCE; one line per slide
  gen_slides.py --write DIR    write every slide as DIR/<name>.raw (the format of `raw_bytes`)

A slide is a formula, not a picture: `slide(name)` gives the same samples on every machine and in every version of
Python. Its identity is `raw_sha256`, the hash of its samples, never the hash of an image file, whose bytes depend on
the program that wrote it. Nothing here says anything about data from a real scanner.

`tiff_bytes` writes a plain TIFF file with struct and zlib alone. So no reader in readers.py ever reads what its own
library wrote, a damaged file can be made on purpose, and the main environment can write a file without a decoder.

Standard library only; runs in the main environment and in the imaging environment. The other imaging tools take
`Raw`, `Refused` and the slides from here. Exit codes: 0 done, 1 a slide differs from its reference hash.
"""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


class Refused(ValueError):
    """A refusal by name. `reason` is one fixed word that a test or a later step can compare; `where` says which file
    or slide it is about, when there is one."""

    def __init__(self, reason: str, where: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.where = where


@dataclass(frozen=True)
class Raw:
    """An image as its samples: whole numbers from 0 to 2^bits - 1, row by row from the top, channels side by side."""
    width: int
    height: int
    channels: int   # 1 or 3
    bits: int       # 8 or 16
    samples: tuple[int, ...]

    def __post_init__(self) -> None:
        if (min(self.width, self.height) < 1 or self.channels not in (1, 3)
                or len(self.samples) != self.width * self.height * self.channels):
            raise Refused("sample_count")
        if self.bits not in (8, 16) or any(type(s) is not int or not 0 <= s < 1 << self.bits for s in self.samples):
            raise Refused("sample_out_of_range")


def raw_bytes(raw: Raw) -> bytes:
    """The .raw format: the ASCII line `raw/1 <width> <height> <channels> <bits>`, then the samples, one byte each at
    8 bits, two bytes with the high byte first at 16 bits."""
    head = f"raw/1 {raw.width} {raw.height} {raw.channels} {raw.bits}\n".encode("ascii")
    return head + _packed(raw.samples, raw.bits, ">")


def raw_sha256(raw: Raw) -> str:
    """The hash of a slide: sha256 of `raw_bytes`."""
    return sha256(raw_bytes(raw)).hexdigest()


def _packed(samples: Sequence[int], bits: int, order: str) -> bytes:
    return struct.pack(f"{order}{len(samples)}{'B' if bits == 8 else 'H'}", *samples)


# ---- the slides ----

def _grid(width: int, height: int, at: Callable[[int, int], tuple[int, ...]]) -> tuple[int, ...]:
    """`at` gives the channels of the pixel in column x and row y."""
    return tuple(s for y in range(height) for x in range(width) for s in at(x, y))


def _checker(x: int, y: int) -> int:
    return 255 * ((x + y) % 2)


def _chart(x: int, y: int) -> tuple[int, ...]:
    """Patch i = 9 (y div 8) + x div 8; its channels are the digits of i in base 3, highest first."""
    i = 9 * (y // 8) + x // 8
    return tuple((0, 128, 255)[digit] for digit in (i // 9, i // 3 % 3, i % 3))


def _noise(count: int) -> tuple[int, ...]:
    """A stated rule on whole numbers, so that no version of a library changes the slide. The start value 7 is no
    sample: the first one comes after one step."""
    out: list[int] = []
    x = 7
    for _ in range(count):
        x = (1103515245 * x + 12345) % 2 ** 31
        out.append(x >> 16 & 255)
    return tuple(out)


SLIDES: dict[str, Callable[[], Raw]] = {
    "ramp_gray16": lambda: Raw(256, 256, 1, 16, _grid(256, 256, lambda x, y: (256 * y + x,))),
    "checker_gray8": lambda: Raw(97, 61, 1, 8, _grid(97, 61, lambda x, y: (_checker(x, y),))),
    "checker_rgb8": lambda: Raw(96, 64, 3, 8, _grid(96, 64, lambda x, y: (_checker(x, y), 255 - _checker(x, y),
                                                                          _checker(x, y)))),
    "lines_gray8": lambda: Raw(70, 45, 1, 8, _grid(70, 45, lambda x, y: (255 if x == 23 or y == 17 else 0,))),
    "chart_rgb8": lambda: Raw(72, 24, 3, 8, _grid(72, 24, _chart)),
    "edges_gray8": lambda: Raw(70, 45, 1, 8, _grid(70, 45, lambda x, y: ((3 * x + 5 * y) % 256,))),
    "noise_rgb8": lambda: Raw(97, 61, 3, 8, _noise(97 * 61 * 3)),
    "impulse_gray8": lambda: Raw(8, 1, 1, 8, (0,) * 7 + (1,)),
    "flat0_gray8": lambda: Raw(8, 1, 1, 8, (0,) * 8),
    "flat100_gray8": lambda: Raw(8, 1, 1, 8, (100,) * 8),
}

# written down once from an independent computation, never by this program: a changed formula is refused, not recorded
REFERENCE: dict[str, str] = {
    "ramp_gray16": "89b50384111a1c976943153a1f6499b8800e5670d2635e3d284e0843600ba2b5",
    "checker_gray8": "49f968e758307d61f1930238c8919efb2bd812a4ef51a1a0fd6a4012e4da7542",
    "checker_rgb8": "5729c88f8d5ceb0a5d4bb339c4db6923f9cd3342356bb3157887cb7dbc184b06",
    "lines_gray8": "5452730aa93757ac7520312b34d54b051f074cfcf3219a26026ab151362ded8a",
    "chart_rgb8": "86f67d0935138b67ab570edb1e4952630d782a23d8432c0dd215185b4da81726",
    "edges_gray8": "14b8b3d681b23c9dae3bf8363e843f7c8733c5ec8aa53050917b6e0f63819365",
    "noise_rgb8": "09fcea21946c5876f7f97f38de34710a217331defd9e1a1e638937fd8304d11a",
    "impulse_gray8": "19915f23ff44effe06d051570fadae4f05fad21d4ec0b7d94a980d1dcaa949db",
    "flat0_gray8": "0e1299b3bf389d7dd20a307607b4dde4f8103be65316a8a45ccc12f992778e6a",
    "flat100_gray8": "4bd0731f4fa018ba848a36530a16acbcaeee9a4df90fb987d10bb05128c6e3f5",
}


def slide(name: str) -> Raw:
    """The slide with this name, made anew."""
    if name not in SLIDES:
        raise Refused("unknown_slide", name)
    return SLIDES[name]()


# ---- the smaller levels of a slide ----

def _reduced(raw: Raw, step: int) -> Raw:
    """Means over blocks of step x step pixels, each channel by itself, blocks cut off at the right and lower border,
    rounded once, half up."""
    out: list[int] = []
    for top in range(0, raw.height, step):
        rows = range(top, min(top + step, raw.height))
        for left in range(0, raw.width, step):
            columns = range(left, min(left + step, raw.width))
            size = len(rows) * len(columns)
            for c in range(raw.channels):
                total = sum(raw.samples[(y * raw.width + x) * raw.channels + c] for y in rows for x in columns)
                out.append((2 * total + size) // (2 * size))
    return Raw(-(-raw.width // step), -(-raw.height // step), raw.channels, raw.bits, tuple(out))


def levels(raw: Raw, count: int, chained: bool) -> list[Raw]:
    """The levels 1 to `count` below `raw`, which is level 0 and not in the list; each halves the size of the one
    before. With `chained` every level is made from the one before it, so the rounding adds up; without, every level
    is made from level 0 and rounded once."""
    out: list[Raw] = []
    for k in range(1, count + 1):
        out.append(_reduced(out[-1] if out else raw, 2) if chained else _reduced(raw, 2 ** k))
    return out


# ---- TIFF files, made with struct and zlib only ----

TagValue = tuple[int, Sequence[int]]                    # field type of the TIFF format, then the numbers
_FIELD = {1: "B", 2: "B", 3: "H", 4: "I", 7: "B", 8: "h"}   # field type -> struct code


def _pieces(raw: Raw, tile: int, strip: int, order: str) -> list[bytes]:
    """The tiles (filled up with zeros at the right and lower border) or, with `strip` rows each, the strips."""
    w, h, c = raw.width, raw.height, raw.channels
    boxes = ([(0, y, w, min(strip, h - y)) for y in range(0, h, strip)] if strip else
             [(x, y, tile, tile) for y in range(0, h, tile) for x in range(0, w, tile)])
    out: list[bytes] = []
    for left, top, wide, high in boxes:
        piece: list[int] = []
        for y in range(top, top + high):
            row = raw.samples[(y * w + left) * c:(y * w + min(left + wide, w)) * c] if y < h else ()
            piece += [*row, *[0] * (wide * c - len(row))]
        out.append(_packed(piece, raw.bits, order))
    return out


def tiff_bytes(images: Sequence[Raw], tile: int = 16, strip: int = 0, deflate: bool = False, big_endian: bool = False,
               tags: Mapping[int, TagValue | None] | None = None, *, sub: Raw | None = None,
               edit_plain: Callable[[int, bytes], bytes] | None = None,
               edit_stored: Callable[[int, bytes], bytes] | None = None) -> bytes:
    """A TIFF file with one top-level directory per image, in square tiles of `tile` pixels, or in strips of `strip`
    rows when `strip` is not 0; plain or deflate; either byte order. The first image is the full one, the others are
    marked as reduced (NewSubfileType 1). The data of an image stand before its directory, so a file that is cut
    short anywhere loses its last directory.

    The rest plants faults. `tags` replaces or adds entries of every directory (None takes one out). `sub` is an image
    whose directory hangs below the first one (SubIFD). `edit_plain` changes the bytes of tile or strip number i
    before they are compressed, `edit_stored` the bytes as they stand in the file; an empty result is a missing tile,
    stored as offset 0 and length 0."""
    order = ">" if big_endian else "<"
    out = bytearray((b"MM" if big_endian else b"II") + struct.pack(order + "HI", 42, 0))

    def place(data: bytes) -> int:
        out.extend(b"\0" * (len(out) % 2))   # the format wants even offsets
        at = len(out)
        out.extend(data)
        return at

    def directory(raw: Raw, reduced: bool, extra: Mapping[int, TagValue | None]) -> int:
        """Writes data and directory of one image; the place of the directory."""
        offsets: list[int] = []
        counts: list[int] = []
        for i, piece in enumerate(_pieces(raw, tile, strip, order)):
            piece = edit_plain(i, piece) if edit_plain else piece
            piece = zlib.compress(piece) if deflate else piece
            piece = edit_stored(i, piece) if edit_stored else piece
            offsets.append(place(piece) if piece else 0)
            counts.append(len(piece))
        fields: dict[int, TagValue | None] = {
            254: (4, [int(reduced)]), 256: (4, [raw.width]), 257: (4, [raw.height]), 258: (3, [raw.bits] * raw.channels),
            259: (3, [8 if deflate else 1]), 262: (3, [2 if raw.channels == 3 else 1]), 277: (3, [raw.channels])}
        if strip:
            fields.update({273: (4, offsets), 278: (4, [strip]), 279: (4, counts)})
        else:
            fields.update({322: (4, [tile]), 323: (4, [tile]), 324: (4, offsets), 325: (4, counts)})
        fields.update(extra)
        entries: list[bytes] = []
        for code, field in sorted(fields.items()):
            if field is not None:
                kind, numbers = field
                value = struct.pack(f"{order}{len(numbers)}{_FIELD[kind]}", *numbers)
                if len(value) > 4:
                    value = struct.pack(order + "I", place(value))
                entries.append(struct.pack(order + "HHI", code, kind, len(numbers)) + value.ljust(4, b"\0"))
        return place(struct.pack(order + "H", len(entries)) + b"".join(entries) + bytes(4))

    link = 4   # where the place of the next directory is written: first in the header, then behind each directory
    for i, raw in enumerate(images):
        extra: dict[int, TagValue | None] = dict(tags or {})
        if sub is not None and i == 0:
            extra[330] = (4, [directory(sub, True, {})])
        at = directory(raw, i > 0, extra)
        struct.pack_into(order + "I", out, link, at)
        link = len(out) - 4
    return bytes(out)


# ---- command line ----

def check() -> int:
    """One line per slide; 1 if a slide does not have its reference hash both times it is made."""
    bad = 0
    for name in [*SLIDES, *(n for n in REFERENCE if n not in SLIDES)]:
        want = REFERENCE.get(name, "no reference")
        got = [raw_sha256(slide(name)) for _ in range(2)] if name in SLIDES else ["no slide"]
        same = all(g == want for g in got)
        bad += not same
        print(f"ok {name} {want}" if same else f"slide_hash_mismatch {name}: {', '.join(got)}, reference {want}")
    return int(bad > 0)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic slides whose every sample is known.")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--check", action="store_true", help="make every slide twice and compare with the reference")
    what.add_argument("--write", type=Path, metavar="DIR", help="write every slide as DIR/<name>.raw")
    args = ap.parse_args(argv)
    if args.check:
        return check()
    folder: Path = args.write
    folder.mkdir(parents=True, exist_ok=True)
    for name in SLIDES:
        (folder / f"{name}.raw").write_bytes(raw_bytes(slide(name)))
        print(f"wrote {folder / f'{name}.raw'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
