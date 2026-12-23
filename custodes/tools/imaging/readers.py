"""Two readers of TIFF files that give exactly the samples of the file or refuse by name.

  readers.py --self-check                          24 supported forms and a pyramid of 3 levels, read by both readers
  readers.py --read FILE --reader R [--level N]    size and hash of what was read, as one JSON line

The decoders are tifffile and Pillow. They differ in silence on some files (Pillow reads RGB with 16 bits as 8 bits,
turns an image by its orientation tag, inverts white-is-zero) and both fill a missing tile with samples of their own.
A list of such cases would miss the next one, so an allow-list of tags stands in front of both: what is not on it is
refused. Each reader takes the tags from its own library and decodes with its own library; only the decision
(`_form`, `_complete`) is shared.

What this does not say: that a library is right for every file on the list, or that samples on which both readers
agree are the ones that were written. Only the comparison with a known slide (gen_slides.py) says that. A JPEG round
trip (`lossy_copy`) says what one library returned for one image and one setting, and nothing about another.

The decoders live in the imaging environment (requirements-imaging.lock) and are imported inside the functions, so
this module loads without them. No other file of the project imports a decoder (tests/test_imaging_base.py). Start it
as `~/.venvs/imaging/bin/python -I -B tools/imaging/readers.py`. Exit codes: 0 done, 1 refused or a difference,
2 a decoder is not installed.
"""
# pyright: reportMissingModuleSource=false
# (the decoders are not installed where the type checkers run; stubs/PIL and stubs/tifffile declare what is used)
from __future__ import annotations

import argparse
import io
import itertools
import json
import operator
import struct
import sys
import warnings
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, SupportsIndex, TypeVar, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the custodes/ folder; `python -I` leaves it out
from tools.imaging.gen_slides import Raw, Refused, levels, raw_sha256, slide, tiff_bytes  # noqa: E402

if TYPE_CHECKING:
    from tifffile import TiffPage

T = TypeVar("T")
READERS = ("tifffile", "pillow")


@dataclass(frozen=True)
class Reading:
    """An image with the reader that gave it and the version of that library."""
    image: Raw
    reader: str
    version: str


# ---- the decision, shared by both readers ----

# every tag a supported file may hold: size, depth, compression, photometric, description, place and size of strips and
# tiles, orientation, samples, resolution, planes, software, date, predictor, sample format
LISTED = frozenset({254, 256, 257, 258, 259, 262, 270, 273, 274, 277, 278, 279, 282, 283, 284, 296, 305, 306, 317,
                    322, 323, 324, 325, 339})
NO_NUMBERS = frozenset({270, 282, 283, 305, 306})   # text and resolution: nothing depends on them
STRIPS, TILES = frozenset({273, 278, 279}), frozenset({322, 323, 324, 325})
Entry = tuple[int, int, object]                     # a tag, its field type and its value, as a library reports them
Tags = dict[int, tuple[int, ...]]                   # tag -> its whole numbers; () when it holds something else


def _whole(value: object) -> tuple[int, ...]:
    several = isinstance(value, Iterable) and not isinstance(value, (str, bytes))
    try:   # operator.index takes a whole number of any kind (also an enum or a numpy integer) and nothing else
        return tuple(map(operator.index, cast("Iterable[SupportsIndex]", value if several else (value,))))
    except TypeError:
        return ()


def _one(tags: Tags, code: int, default: int | None = None) -> int:
    """The single number of a tag; `default` when the tag is absent."""
    value = tags.get(code, () if default is None else (default,))
    if len(value) != 1:
        raise Refused("unreadable")
    return value[0]


def _directory(data: bytes, at: int) -> tuple[int, int]:
    """From the bytes alone: the number of entries of the directory at `at`, and the place of the next one (0: none)."""
    order = "<" if data[:2] == b"II" else ">"
    count: int = struct.unpack_from(order + "H", data, at)[0]
    after: int = struct.unpack_from(order + "I", data, at + 2 + 12 * count)[0]
    return count, after


def _chain(data: bytes) -> list[int]:
    """From the bytes alone: the place of every top-level directory. Followed before a library is asked, since tifffile
    goes round for ever in a chain that leads back into itself, and gives a shorter list, or one with a wrong place,
    for a file that is cut short. A link that leads out of the file ends in an error, which becomes `unreadable`."""
    if data[:4] not in (b"II*\0", b"MM\0*"):
        raise Refused("unreadable")
    at: int = struct.unpack_from("<I" if data[:2] == b"II" else ">I", data, 4)[0]
    places: dict[int, None] = {}   # in the order of the chain
    while at:
        if at in places:
            raise Refused("unreadable")
        places[at] = None
        at = _directory(data, at)[1]
    if not places:
        raise Refused("unreadable")
    return list(places)


def _form(data: bytes, at: int, entries: Sequence[Entry]) -> tuple[int, int, int, int]:
    """The allow-list. `entries` are the tags of the directory at `at` as one library sees them. Gives width, height,
    channels and bits of an image that both libraries read alike, with all its samples in the file, or refuses."""
    tags: Tags = {code: _whole(value) for code, _, value in entries}
    channels = _one(tags, 277, 1)
    bits = tags.get(258, (1,))
    if 330 in tags:
        raise Refused("subifd_pyramid")
    if _one(tags, 259, 1) not in (1, 8):
        raise Refused("compression_unsupported")
    if _one(tags, 274, 1) != 1:
        raise Refused("orientation_unsupported")
    if _one(tags, 317, 1) != 1:
        raise Refused("predictor_unsupported")
    if _one(tags, 284, 1) != 1:
        raise Refused("planar_unsupported")
    if set(tags.get(339, (1,))) != {1}:
        raise Refused("sample_format_unsupported")
    if channels not in (1, 3) or 338 in tags:
        raise Refused("samples_unsupported")
    if channels == 3 and set(bits) == {16}:
        raise Refused("rgb16_unsupported")
    if bits not in ((8,) * channels, (16,) * channels):
        raise Refused("bits_unsupported")
    if tags.get(262) != ((2,) if channels == 3 else (1,)):
        raise Refused("photometric_unsupported")
    if not LISTED.issuperset(tags):
        raise Refused("tag_unsupported")
    if len(tags) != len(entries) or len(entries) != _directory(data, at)[0]:   # twice there, or left out by the library
        raise Refused("tag_unsupported")
    # numbers as SHORT or LONG: at another type libtiff gives up on the directory, and Pillow returns a black image
    if any(kind not in (3, 4) for code, kind, _ in entries if code not in NO_NUMBERS):
        raise Refused("tag_unsupported")
    # one tag of tiles in a file of strips is enough for either library to read other bytes than the other one
    if STRIPS & tags.keys() and TILES & tags.keys():
        raise Refused("tag_unsupported")
    width, height = _one(tags, 256), _one(tags, 257)
    _complete(data, tags, width, height, channels * bits[0] // 8)
    return width, height, channels, bits[0]


def _complete(data: bytes, tags: Tags, width: int, height: int, pixel: int) -> None:
    """Every tile or strip is there, inside the file, and of its full length after inflating. Both libraries fill up
    what is missing, each in its own way, and say nothing."""
    if 324 in tags:
        wide, high, places, sizes = _one(tags, 322), _one(tags, 323), tags[324], tags.get(325, ())
        number = -(-width // wide) * -(-height // high)
    else:
        wide, high, places, sizes = width, _one(tags, 278, height), tags.get(273, ()), tags.get(279, ())
        number = -(-height // high)
    if not len(places) == len(sizes) == number:
        raise Refused("tile_incomplete")
    for i, (at, size) in enumerate(zip(places, sizes)):
        if at == 0 or size == 0 or at + size > len(data):
            raise Refused("tile_incomplete")
        rows = high if 324 in tags else min(high, height - i * high)
        length = size if _one(tags, 259, 1) == 1 else _inflated(data[at:at + size])
        if length != wide * rows * pixel:
            raise Refused("tile_incomplete")


def _inflated(piece: bytes) -> int:
    """How many bytes a deflate stream gives. A stream with an error, or one that breaks off before its end, is
    damaged. Inflated in parts, so that a damaged stream cannot fill the memory."""
    stream, length = zlib.decompressobj(), 0
    while not stream.eof:
        try:
            part = stream.decompress(piece, 1 << 20)
        except zlib.error:
            raise Refused("tile_damaged") from None
        piece = stream.unconsumed_tail
        if not part and not piece and not stream.eof:
            raise Refused("tile_damaged")
        length += len(part)
    return length


def _pick(level: int, count: int) -> int:
    if not 0 <= level < count:
        raise Refused("level_missing")
    return level


def _named(work: Callable[[], T]) -> T:
    """Runs a library; whatever it raises about a file becomes `unreadable`."""
    try:
        return work()
    except (Refused, ImportError, MemoryError):
        raise
    except Exception as e:
        raise Refused("unreadable") from e


# ---- reader 1: tifffile ----

def _tifffile_pages(data: bytes) -> list[TiffPage]:
    """The directories as this library finds them, which must be the chain in the file. In a file whose text names
    ScanImage it would compute their places from the first few instead of following the links; that is switched off."""
    import tifffile
    chain = _chain(data)
    file = tifffile.TiffFile(io.BytesIO(data), is_scanimage=False)
    pages = list(file.pages)
    if [p.offset for p in pages] != chain:
        raise Refused("unreadable")
    return pages


def _tifffile_read(data: bytes, level: int) -> Reading:
    import tifffile
    pages = _tifffile_pages(data)
    page = pages[_pick(level, len(pages))]
    width, height, channels, bits = _form(data, page.offset, [(t.code, t.dtype, t.value) for t in page.tags])
    a = page.asarray()
    if a.shape != ((height, width) if channels == 1 else (height, width, 3)) or a.dtype.name != f"uint{bits}":
        raise Refused("unreadable")
    return Reading(Raw(width, height, channels, bits, tuple(a.ravel().tolist())), "tifffile", tifffile.__version__)


def _tifffile_count(data: bytes) -> int:
    return len(_tifffile_pages(data))


# ---- reader 2: Pillow ----

_WORD_ORDER = {"L": "B", "RGB": "B", "I;16": "<H", "I;16B": ">H"}   # Pillow's mode -> how `tobytes` writes a sample


def _pillow_directories(data: bytes) -> list[tuple[int, list[Entry]]]:
    """Place and tags of every top-level directory; the tags by Pillow's own class for them. `Image.open` is not asked:
    it raises on a form it does not know, before the tags can be seen, and the refusal would lose its name."""
    from PIL import TiffImagePlugin
    out: list[tuple[int, list[Entry]]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # Pillow only warns where it leaves out a damaged tag
        for at in _chain(data):
            directory = TiffImagePlugin.ImageFileDirectory_v2(data[:8])
            f = io.BytesIO(data)
            f.seek(at)
            directory.load(f)
            out.append((at, [(code, directory.tagtype[code], value) for code, value in directory.items()]))
    return out


def _pillow_read(data: bytes, level: int) -> Reading:
    from PIL import Image, __version__
    directories = _pillow_directories(data)
    width, height, channels, bits = _form(data, *directories[_pick(level, len(directories))])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)   # a large image, not a damaged one
        with Image.open(io.BytesIO(data), formats=("TIFF",)) as image:
            image.seek(level)
            image.load()
            code = _WORD_ORDER.get(image.mode, "")
            if image.size != (width, height) or struct.calcsize(code) * 8 != bits:
                raise Refused("unreadable")
            samples = struct.unpack(f"{code[:-1]}{width * height * channels}{code[-1:]}", image.tobytes())
    return Reading(Raw(width, height, channels, bits, samples), "pillow", __version__)


def _pillow_count(data: bytes) -> int:
    return len(_pillow_directories(data))


# ---- what the other steps call ----

_READ: dict[str, Callable[[bytes, int], Reading]] = {"tifffile": _tifffile_read, "pillow": _pillow_read}
_COUNT: dict[str, Callable[[bytes], int]] = {"tifffile": _tifffile_count, "pillow": _pillow_count}


def read(data: bytes, reader: str, level: int = 0) -> Reading:
    """The samples of one level of a file on the allow-list, or a refusal by name. Level 0 is the first directory."""
    if reader not in _READ:
        raise Refused("unknown_reader", reader)
    return _named(lambda: _READ[reader](data, level))


def count_levels(data: bytes, reader: str) -> int:
    """How many top-level directories the file has, as this reader sees it."""
    if reader not in _COUNT:
        raise Refused("unknown_reader", reader)
    return _named(lambda: _COUNT[reader](data))


def agree(data: bytes, level: int = 0) -> Raw:
    """The samples, when both readers give the same ones; otherwise refused."""
    first, second = (read(data, reader, level).image for reader in READERS)
    if first != second:
        raise Refused("readers_disagree")
    return first


def lossy_copy(raw: Raw, quality: int, full_chroma: bool) -> Reading:
    """What comes back when `raw` is written as JPEG and read again, by Pillow alone. `quality` is Pillow's scale from
    1 to 100; without `full_chroma` the color channels are stored at half the width and height. The version names the
    JPEG library too, since the result depends on it."""
    from PIL import Image, __version__, features
    if raw.bits != 8:
        raise Refused("bits_unsupported")
    if not 1 <= quality <= 100:            # Pillow takes 0 for "not stated" and writes another quality
        raise Refused("quality_unsupported")
    f = io.BytesIO()
    mode = "RGB" if raw.channels == 3 else "L"
    Image.frombytes(mode, (raw.width, raw.height), bytes(raw.samples)).save(
        f, "JPEG", quality=quality, subsampling=0 if full_chroma else 2)
    with Image.open(io.BytesIO(f.getvalue()), formats=("JPEG",)) as back:
        back.load()
        if (back.mode, back.size) != (mode, (raw.width, raw.height)):
            raise Refused("unreadable")
        copy = Raw(raw.width, raw.height, raw.channels, 8, tuple(back.tobytes()))
    turbo = features.version("libjpeg_turbo")
    library = f"libjpeg-turbo {turbo}" if turbo else f"libjpeg {features.version('jpg')}"
    return Reading(copy, "pillow", f"{__version__}, {library}")


# ---- command line ----

def _difference(data: bytes, level: int, want: Raw) -> str:
    """Empty if both readers give exactly `want`, else what they gave."""
    found: list[str] = []
    for reader in READERS:
        try:
            got = read(data, reader, level)
            if got.image != want or got.reader != reader:
                found.append(f"{reader} gives other samples")
        except Refused as e:
            found.append(f"{reader} refuses: {e.reason}")
    return ", ".join(found)


def self_check() -> int:
    """Files made without a decoder from known slides, read back by both readers."""
    forms = list(itertools.product(("edges_gray8", "ramp_gray16", "noise_rgb8"), (0, 7), (False, True), (False, True)))
    bad: list[str] = []
    for name, strip, deflate, big_endian in forms:
        want = slide(name)
        found = _difference(tiff_bytes([want], strip=strip, deflate=deflate, big_endian=big_endian), 0, want)
        form = f"{name}, {'strips' if strip else 'tiles'}, {'deflate' if deflate else 'plain'}, "
        print(f"{'DIFFERENCE' if found else 'ok'} {form}{'high' if big_endian else 'low'} byte first {found}".rstrip())
        bad += [found] if found else []
    exact = len(forms) - len(bad)
    pyramid = [slide("edges_gray8"), *levels(slide("edges_gray8"), 2, chained=False)]
    data, good = tiff_bytes(pyramid), 0
    for i, want in enumerate(pyramid):
        found = _difference(data, i, want)
        print(f"{'DIFFERENCE' if found else 'ok'} pyramid level {i}, {want.width} x {want.height} {found}".rstrip())
        bad += [found] if found else []
        good += not found
    print(f"{exact} of {len(forms)} supported forms exact in both readers, {good} of {len(pyramid)} pyramid levels, "
          f"{len(bad)} differences")
    return int(bool(bad))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two exact readers of TIFF files, behind one allow-list.")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--self-check", action="store_true", help="read the 24 supported forms and a pyramid with both")
    what.add_argument("--read", type=Path, metavar="FILE", help="read one level of a file; prints size and hash")
    ap.add_argument("--reader", choices=READERS, default=READERS[0])
    ap.add_argument("--level", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        if args.self_check:
            return self_check()
        path: Path = args.read
        got = read(path.read_bytes(), args.reader, args.level)
    except Refused as e:
        print(f"REFUSED {e.reason}")
        return 1
    except ImportError as e:
        print(f"NOT CARRIED OUT: decoder not installed ({e.name})", file=sys.stderr)
        return 2
    image = got.image
    print(json.dumps({"width": image.width, "height": image.height, "channels": image.channels, "bits": image.bits,
                      "raw_sha256": raw_sha256(image), "reader": got.reader, "version": got.version}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
