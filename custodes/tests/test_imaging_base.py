"""The imaging base (v0.1.9 step 5): the synthetic slides, the two readers with their allow-list, the preflight of the
decoder environment and the names that later steps take from docs/imaging/REQUIREMENTS.md.

The slides are compared with hashes and counts written here, not with what the generator says about itself. Every fault
is a file made in memory by tools/imaging/gen_slides.py, never by a decoder. The allow-list is tried twice: here
without a decoder, on tags that a small reader of this file takes from the bytes (so CI tries it too), and in the
imaging environment, where each decoder reports the tags itself. Tests of the second kind start that interpreter with
-I -B and are skipped where it is missing; CUSTODES_TEST_IMAGING_VENV names another folder for it. Every check that can
be weakened is weakened in a copy (tools/sabotage_tmp.py), and the copy must then miss its fault."""
from __future__ import annotations

import ast
import base64
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402
from tools.imaging import gen_slides, preflight_imaging, readers  # noqa: E402
from tools.imaging.gen_slides import Raw, Refused, TagValue, levels, raw_bytes, raw_sha256, slide, tiff_bytes  # noqa: E402

TOOLS = ROOT / "tools" / "imaging"
VENV = Path(os.environ.get("CUSTODES_TEST_IMAGING_VENV") or Path.home() / ".venvs" / "imaging")
IMG = [str(VENV / "bin" / "python"), "-I", "-B"]
needs_decoders = pytest.mark.skipif(not (VENV / "bin" / "python").exists(), reason="imaging environment not installed")


def load(text: str, original: Path, name: str) -> ModuleType:
    """`text` as a module that runs under the file name of `original`; written outside the checkout."""
    path = sbt.outside(name)
    path.write_text(sbt.stub(text, original), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = sys.modules[path.stem] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def changed(path: Path, old: str, new: str) -> str:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{text.count(old)} times in {path.name}: {old}"
    return text.replace(old, new)


# ------------------------------------------------------------------------------------------------ the slides

SLIDES = {   # name: size, channels, bits, hash
    "ramp_gray16": (256, 256, 1, 16, "89b50384111a1c976943153a1f6499b8800e5670d2635e3d284e0843600ba2b5"),
    "checker_gray8": (97, 61, 1, 8, "49f968e758307d61f1930238c8919efb2bd812a4ef51a1a0fd6a4012e4da7542"),
    "checker_rgb8": (96, 64, 3, 8, "5729c88f8d5ceb0a5d4bb339c4db6923f9cd3342356bb3157887cb7dbc184b06"),
    "lines_gray8": (70, 45, 1, 8, "5452730aa93757ac7520312b34d54b051f074cfcf3219a26026ab151362ded8a"),
    "chart_rgb8": (72, 24, 3, 8, "86f67d0935138b67ab570edb1e4952630d782a23d8432c0dd215185b4da81726"),
    "edges_gray8": (70, 45, 1, 8, "14b8b3d681b23c9dae3bf8363e843f7c8733c5ec8aa53050917b6e0f63819365"),
    "noise_rgb8": (97, 61, 3, 8, "09fcea21946c5876f7f97f38de34710a217331defd9e1a1e638937fd8304d11a"),
    "impulse_gray8": (8, 1, 1, 8, "19915f23ff44effe06d051570fadae4f05fad21d4ec0b7d94a980d1dcaa949db"),
    "flat0_gray8": (8, 1, 1, 8, "0e1299b3bf389d7dd20a307607b4dde4f8103be65316a8a45ccc12f992778e6a"),
    "flat100_gray8": (8, 1, 1, 8, "4bd0731f4fa018ba848a36530a16acbcaeee9a4df90fb987d10bb05128c6e3f5"),
}


def test_every_slide_has_the_stated_size_and_hash() -> None:
    assert set(gen_slides.SLIDES) == set(gen_slides.REFERENCE) == set(SLIDES)
    for name, (*form, digest) in SLIDES.items():
        raw = slide(name)
        assert [raw.width, raw.height, raw.channels, raw.bits] == form
        assert raw_sha256(raw) == digest == gen_slides.REFERENCE[name], name


def test_the_known_answers() -> None:
    ramp, checker, lines, chart = (slide(n).samples for n in ("ramp_gray16", "checker_gray8", "lines_gray8", "chart_rgb8"))
    assert sorted(ramp) == list(range(65536)) and sum(ramp) == 2_147_450_880
    assert checker.count(255) == 2958 and lines.count(255) == 114
    colors = list(zip(chart[::3], chart[1::3], chart[2::3]))
    assert len(set(colors)) == 27 and {colors.count(c) for c in set(colors)} == {64}


def test_the_raw_format_and_what_the_constructor_refuses() -> None:
    assert raw_bytes(Raw(2, 1, 1, 16, (1, 258))) == b"raw/1 2 1 1 16\n\x00\x01\x01\x02"
    assert raw_bytes(Raw(1, 1, 3, 8, (0, 7, 255))) == b"raw/1 1 1 3 8\n\x00\x07\xff"
    for args, reason in (((2, 1, 1, 8, (0,)), "sample_count"), ((1, 1, 2, 8, (0, 0)), "sample_count"),
                         ((1, 1, 4, 8, (0,) * 4), "sample_count"),
                         ((0, 1, 1, 8, ()), "sample_count"), ((1, 1, 1, 8, (256,)), "sample_out_of_range"),
                         ((1, 1, 1, 16, (65536,)), "sample_out_of_range"), ((1, 1, 1, 8, (-1,)), "sample_out_of_range"),
                         ((1, 1, 1, 12, (0,)), "sample_out_of_range"), ((1, 1, 1, 8, (True,)), "sample_out_of_range")):
        with pytest.raises(Refused, match=f"^{reason}$"):
            Raw(*args)
    with pytest.raises(Refused, match="^unknown_slide$"):
        slide("no_such_slide")


def test_the_levels() -> None:
    edges, impulse = slide("edges_gray8"), slide("impulse_gray8")
    one, two = levels(edges, 2, chained=False)
    assert (one.width, one.height, raw_sha256(one)) == (
        35, 23, "faa053da5287e40a71a7eae55379404aa2fcaf7e3e334109a2d06875802d297e")
    assert (two.width, two.height, raw_sha256(two)) == (
        18, 12, "9b219f66d4cf1da3be91d94bd0abf97f34795f2394f19dd61c8a8094e722b3c5")
    # a single 1 among eight samples: rounded once it is gone (1/8), rounded at each of three halvings it stays 1
    assert [x.samples for x in levels(impulse, 3, chained=False)] == [(0, 0, 0, 1), (0, 0), (0,)]
    assert [x.samples for x in levels(impulse, 3, chained=True)] == [(0, 0, 0, 1), (0, 1), (1,)]
    assert levels(Raw(3, 1, 3, 8, (0, 10, 20, 1, 11, 23, 5, 6, 7)), 1, True)[0].samples == (1, 11, 22, 5, 6, 7)


def test_the_command_checks_and_writes(tmp_path: Path) -> None:
    script = [sys.executable, str(TOOLS / "gen_slides.py")]
    r = subprocess.run([*script, "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.splitlines() == [f"ok {n} {row[-1]}" for n, row in SLIDES.items()], r.stderr
    assert subprocess.run([*script, "--write", str(tmp_path / "out")], capture_output=True).returncode == 0
    assert {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "out").iterdir()} == {
        n: row[-1] for n, row in SLIDES.items()}


@pytest.mark.parametrize("old,new,name", [
    ("(3 * x + 5 * y) % 256", "(3 * x + 5 * y) % 255", "edges_gray8"), ("    x = 7\n", "    x = 8\n", "noise_rgb8"),
    ("x == 23 or y == 17", "x == 23 or y == 18", "lines_gray8"), ("(0,) * 7 + (1,)", "(1,) + (0,) * 7", "impulse_gray8"),
    ("4bd0731f", "4bd0731e", "flat100_gray8")])
def test_a_changed_formula_or_hash_is_refused(old: str, new: str, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    weak = load(changed(TOOLS / "gen_slides.py", old, new), TOOLS / "gen_slides.py", "gen_slides")
    assert weak.check() == 1
    assert [x.split()[1] for x in capsys.readouterr().out.splitlines() if not x.startswith("ok ")] == [f"{name}:"]


# ------------------------------------------------------------------------------------------------ files, good and bad

G, C = slide("edges_gray8"), slide("noise_rgb8")
FIELD = {1: "B", 2: "B", 3: "H", 4: "I", 7: "B", 13: "I"}


def directory(data: bytes, level: int = 0) -> tuple[int, list[tuple[int, int, object]]]:
    """Place and tags of a directory, read from the bytes by the rules of the TIFF format, without the project's code."""
    order = "<" if data[:2] == b"II" else ">"
    at, link = 0, 4
    for _ in range(level + 1):
        at = struct.unpack_from(order + "I", data, link)[0]
        count = struct.unpack_from(order + "H", data, at)[0]
        link = at + 2 + 12 * count
    out: list[tuple[int, int, object]] = []
    for entry in range(at + 2, link, 12):
        code, kind, number = struct.unpack_from(order + "HHI", data, entry)
        form = f"{order}{number}{FIELD[kind]}"
        where = entry + 8 if struct.calcsize(form) <= 4 else struct.unpack_from(order + "I", data, entry + 8)[0]
        out.append((code, kind, struct.unpack_from(form, data, where)))
    return at, out


def tag(data: bytes, code: int) -> tuple[int, ...]:
    value = next(v for c, _, v in directory(data)[1] if c == code)
    assert isinstance(value, tuple)
    return tuple(int(v) for v in value)   # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]


def patched(data: bytes, code: int, at: int, value: int, level: int = 0) -> bytes:
    """The entry of `code` with another number in its first (at = 0, the tag) or second (at = 2, the type) field."""
    order = "<" if data[:2] == b"II" else ">"
    place, tags = directory(data, level)
    out = bytearray(data)
    struct.pack_into(order + "H", out, place + 2 + 12 * [c for c, *_ in tags].index(code) + at, value)
    return bytes(out)


def linked(data: bytes, level: int, to: int) -> bytes:
    """The file with the link behind directory number `level` leading to directory number `to`."""
    place, tags = directory(data, level)
    out = bytearray(data)
    struct.pack_into(("<" if data[:2] == b"II" else ">") + "I", out, place + 2 + 12 * len(tags), directory(data, to)[0])
    return bytes(out)


def scanimage(count: int, behind: int = 0) -> tuple[bytes, list[Raw]]:
    """Equal small images, each directory in front of its data, whose software text begins as ScanImage writes it, with
    `behind` zero bytes at the end. For such a file tifffile computes the places of the directories."""
    images = [Raw(8, 4, 1, 8, tuple((40 * k + i) % 256 for i in range(32))) for k in range(count)]
    out = bytearray(b"II*\0" + struct.pack("<I", 8))
    for k, raw in enumerate(images):
        data = len(out) + 2 + 12 * 10 + 4
        fields = [(254, 4, int(k > 0)), (256, 4, 8), (257, 4, 4), (258, 3, 8), (259, 3, 1), (262, 3, 1), (273, 4, data),
                  (278, 4, 4), (279, 4, 32), (305, 2, 0)]
        for code, kind, number in fields:
            out += struct.pack("<H", len(fields)) if code == 254 else b""
            out += struct.pack("<HHI", code, kind, 4 if kind == 2 else 1) + (b"SI.\0" if kind == 2 else struct.pack("<I", number))
        out += struct.pack("<I", data + 32 if k < count - 1 else 0) + bytes(raw.samples)
    return bytes(out) + bytes(behind), images


def with_a_long_directory(data: bytes, number: int = 4097) -> bytes:
    """One directory more behind the last one, with so many entries that tifffile leaves it out with a log line."""
    place, tags = directory(data)
    out = bytearray(data)
    struct.pack_into("<I", out, place + 2 + 12 * len(tags), len(out))
    entries = b"".join(struct.pack("<HHII", 1000 + i, 3, 1, 0) for i in range(number))
    return bytes(out) + struct.pack("<H", number) + entries + bytes(4)


def on_tile(change: Callable[[bytes], bytes], number: int = 3) -> Callable[[int, bytes], bytes]:
    return lambda i, piece: change(piece) if i == number else piece


def flip(piece: bytes, bit: int = -1) -> bytes:
    bit = len(piece) * 4 if bit < 0 else bit
    return piece[:bit // 8] + bytes([piece[bit // 8] ^ 1 << bit % 8]) + piece[bit // 8 + 1:]


def gray(width: int, height: int, bits: int = 8) -> Raw:
    return Raw(width, height, 1, bits, tuple((31 * i + 7) % 256 for i in range(width * height)))


def faults(big: bool) -> dict[str, tuple[bytes, int, str]]:
    """name: file, level, reason. Where a form can be stated as another form of the same bytes, the file is a sound
    file of that form (RGBA is a gray image four times as wide), so the refusal is about the form and nothing else."""
    def g(tags: dict[int, TagValue | None] | None = None, raw: Raw = G, strip: int = 0, deflate: bool = False) -> bytes:
        return tiff_bytes([raw], strip=strip, deflate=deflate, big_endian=big, tags=tags)

    plain = g()
    pyramid = tiff_bytes([G, *levels(G, 2, False)], deflate=True, big_endian=big, tags={259: (4, [8])})
    strips = g(strip=15)
    rgba: dict[int, TagValue | None] = {256: (4, [20]), 258: (3, [8] * 4), 262: (3, [2]), 277: (3, [4])}
    out = {
        "RGB 16": (g(raw=Raw(20, 9, 3, 16, tuple(range(0, 54000, 100)))), 0, "rgb16_unsupported"),
        "white is zero": (g({262: (3, [0])}), 0, "photometric_unsupported"),
        "palette": (g({262: (3, [3]), 320: (3, [257 * (i % 256) for i in range(768)])}), 0, "photometric_unsupported"),
        "YCbCr": (g({262: (3, [6]), 530: (3, [1, 1])}, C), 0, "photometric_unsupported"),
        "no photometric": (g({262: None}), 0, "photometric_unsupported"),
        "predictor 2": (g({317: (3, [2])}, deflate=True), 0, "predictor_unsupported"),
        "RGBA": (g({**rgba, 338: (3, [2])}, gray(80, 12), 5), 0, "samples_unsupported"),
        "four samples": (g(rgba, gray(80, 12), 5), 0, "samples_unsupported"),
        "gray and alpha": (g({256: (4, [40]), 258: (3, [8, 8]), 277: (3, [2]), 338: (3, [2])}, gray(80, 12), 5), 0,
                           "samples_unsupported"),
        "two samples": (g({256: (4, [40]), 258: (3, [8, 8]), 277: (3, [2])}, gray(80, 12), 5), 0, "samples_unsupported"),
        "RGB with a note on extra samples": (g({338: (3, [0])}, C), 0, "samples_unsupported"),
        "LZW": (g({259: (3, [5])}), 0, "compression_unsupported"),
        "JPEG inside TIFF": (g({259: (3, [7])}, C), 0, "compression_unsupported"),
        "old deflate": (g({259: (3, [32946])}, deflate=True), 0, "compression_unsupported"),
        "pyramid in SubIFDs": (tiff_bytes([G], big_endian=big, sub=levels(G, 1, False)[0]), 0, "subifd_pyramid"),
        "planes apart": (g({257: (4, [12]), 258: (3, [8] * 3), 262: (3, [2]), 277: (3, [3]), 284: (3, [2])},
                           gray(20, 36), 12), 0, "planar_unsupported"),
        "signed samples": (g({339: (3, [2])}), 0, "sample_format_unsupported"),
        "signed samples, 16 bits": (g({339: (3, [2])}, gray(20, 9, 16)), 0, "sample_format_unsupported"),
        "one of three signed": (g({339: (3, [1, 1, 2])}, C), 0, "sample_format_unsupported"),
        "1 bit": (g({256: (4, [80]), 258: (3, [1])}, gray(10, 12), 5), 0, "bits_unsupported"),
        "4 bits": (g({256: (4, [20]), 258: (3, [4])}, gray(10, 12), 5), 0, "bits_unsupported"),
        "32 bits": (g({256: (4, [10]), 258: (3, [32])}, gray(20, 12, 16), 5), 0, "bits_unsupported"),
        "no bits stated": (g({258: None}), 0, "bits_unsupported"),
        "one number of bits for three samples": (g({258: (3, [8])}, C), 0, "bits_unsupported"),
        "unlisted tag 34675": (g({34675: (7, [1, 2, 3, 4, 5])}), 0, "tag_unsupported"),
        "unlisted tag 266": (g({266: (3, [2])}), 0, "tag_unsupported"),
        "strips and tiles": (g({273: (4, [8]), 279: (4, [3150])}), 0, "tag_unsupported"),
        "strips, and lengths of tiles": (g({325: (4, [100])}, strip=16), 0, "tag_unsupported"),
        "strips, and a width of tiles": (g({322: (4, [16])}, strip=16, deflate=True), 0, "tag_unsupported"),
        "a tag twice": (patched(plain, 254, 0, 256), 0, "tag_unsupported"),
        "a tag of no known type": (patched(g({317: (3, [2])}, deflate=True), 317, 2, 99), 0, "tag_unsupported"),
        "a number of another type, level 1": (patched(pyramid, 259, 2, 13, level=1), 1, "tag_unsupported"),
        "missing strip": (tiff_bytes([G], strip=7, big_endian=big, edit_stored=on_tile(lambda b: b"")), 0,
                          "tile_incomplete"),
        "tile outside the file": (g({324: (4, [*tag(plain, 324)[:-1], len(plain) - 9])}), 0, "tile_incomplete"),
        "tile at place 0": (g({324: (4, [0, *tag(plain, 324)[1:]])}), 0, "tile_incomplete"),
        "fewer tiles than the size asks": (g({257: (4, [70])}), 0, "tile_incomplete"),
        "one tile more": (g({257: (4, [30])}), 0, "tile_incomplete"),
        "no lengths": (g({325: None}), 0, "tile_incomplete"),
        "a strip left out of the lists": (g({273: (4, tag(strips, 273)[:2]), 279: (4, tag(strips, 279)[:2])}, strip=15), 0,
                                          "tile_incomplete"),
        "fewer strips than the size asks": (g({257: (4, [60])}, strip=15), 0, "tile_incomplete"),
        "one strip more": (g({257: (4, [30])}, strip=15), 0, "tile_incomplete"),
        "orientation 3": (g({274: (3, [3])}), 0, "orientation_unsupported"),
        "orientation 6": (g({274: (3, [6])}), 0, "orientation_unsupported"),
        "level 1 of a file with one level": (plain, 1, "level_missing"),
        "level -1": (plain, -1, "level_missing"),
        "file cut inside the samples": (plain[:500], 0, "unreadable"),
        "file cut before the directory": (plain[:directory(plain)[0]], 0, "unreadable"),
        "file cut inside the directory": (plain[:-60], 0, "unreadable"),
        "file cut in its last two bytes": (plain[:-2], 0, "unreadable"),
        "last level cut off": (pyramid[:-90], 0, "unreadable"),
        "file cut before its last directory": (pyramid[:directory(pyramid, 2)[0]], 0, "unreadable"),
        "color file cut in its last link": (g({339: (3, [1, 1, 1])}, C)[:-4], 0, "unreadable"),
        "a directory that leads to itself": (linked(plain, 0, 0), 0, "unreadable"),
        "last level leads to the first": (linked(pyramid, 2, 0), 0, "unreadable"),
        "last level leads to the second": (linked(pyramid, 2, 1), 0, "unreadable"),
        "last level leads to itself": (linked(pyramid, 2, 2), 0, "unreadable"),
        "120 directories in a circle": (linked(tiff_bytes([slide("flat0_gray8")] * 120, big_endian=big), 119, 0), 0, "unreadable"),
        "empty file": (b"", 0, "unreadable"),
        "not a TIFF file": (raw_bytes(G), 0, "unreadable"),
        "no size": (g({256: None}), 0, "unreadable"),
    }
    for name, deflate in (("plain", False), ("deflate", True)):
        def tile(plain: Callable[[bytes], bytes] = bytes, stored: Callable[[bytes], bytes] = bytes,
                 deflate: bool = deflate) -> bytes:
            return tiff_bytes([G], deflate=deflate, big_endian=big, edit_plain=on_tile(plain), edit_stored=on_tile(stored))
        out[f"missing tile, {name}"] = (tile(stored=lambda b: b""), 0, "tile_incomplete")
        out[f"short tile, {name}"] = (tile(lambda b: b[:100]), 0, "tile_incomplete")
        out[f"long tile, {name}"] = (tile(lambda b: b + b"\0"), 0, "tile_incomplete")
        if deflate:
            out["deflate tile, one bit flipped"] = (tile(stored=flip), 0, "tile_damaged")
            out["deflate tile, end cut off"] = (tile(stored=lambda b: b[:-9]), 0, "tile_damaged")
    return out


def sound() -> dict[str, tuple[bytes, int, Raw]]:
    """name: file, level, samples. Forms on the allow-list beyond the 24 of `readers.py --self-check`."""
    every = {270: (2, [104, 105, 0]), 274: (3, [1]), 284: (3, [1]), 296: (3, [2]), 305: (2, [120, 0]),
             306: (2, [*b"2026:12:23 00:00:00", 0]), 317: (3, [1]), 339: (3, [1])}
    out: dict[str, tuple[bytes, int, Raw]] = {}
    for name in SLIDES:
        out[f"{name} in tiles"] = (tiff_bytes([slide(name)], big_endian=True), 0, slide(name))
        out[f"{name} in strips"] = (tiff_bytes([slide(name)], strip=100, deflate=True), 0, slide(name))
    for name, raw in (("gray", G), ("color", C)):
        out[f"{name}, every listed tag"] = (tiff_bytes([raw], tags=every), 0, raw)
        out[f"{name}, only the tags it needs"] = (tiff_bytes([raw], strip=raw.height, tags={254: None, 278: None}), 0, raw)
    small = [(Raw(w, h, c, 8, tuple((7 * i + 3) % 256 for i in range(w * h * c)))) for w, h, c in
             ((1, 1, 1), (1, 1, 3), (16, 16, 3), (17, 16, 1), (16, 33, 1), (1, 40, 3), (31, 2, 1))]
    for raw in small:
        for deflate in (False, True):
            out[f"{raw.width} x {raw.height} x {raw.channels}, {deflate}"] = (tiff_bytes([raw], deflate=deflate), 0, raw)
    many = gray(640, 640)
    out["1600 tiles"] = (tiff_bytes([many], tile=16, deflate=True), 0, many)
    chain = [C, *levels(C, 3, chained=True)]
    for behind in (0, 900):
        data, images = scanimage(6, behind)
        out |= {f"ScanImage text, {behind} bytes behind, level {i}": (data, i, raw) for i, raw in enumerate(images)}
    out |= {f"color pyramid, level {i}": (tiff_bytes(chain, deflate=True), i, raw) for i, raw in enumerate(chain)}
    return out


FAULTS = {f"{name}{', high byte first' if big else ''}": row for big in (False, True) for name, row in faults(big).items()}
FAULTS["level 6 of six with a ScanImage text"] = (scanimage(6, 900)[0], 6, "level_missing")
SOUND = sound()


# ------------------------------------------------------------------------------- the allow-list, without a decoder

def decide(mod: ModuleType, data: bytes, level: int) -> str:
    """What the shared decision of `mod` says about a file, on the tags that `directory` finds."""
    try:
        mod._form(data, *directory(data, level))
    except Refused as e:
        return e.reason
    return "accepted"


def decided() -> dict[str, tuple[bytes, int, str]]:
    """The faults that the decision alone has to refuse; the others are for the libraries and the chain of directories."""
    return {n: row for n, row in FAULTS.items() if row[2] not in ("unreadable", "level_missing") and "no known type" not in n}


def test_the_decision_accepts_the_sound_files_and_names_every_fault() -> None:
    assert {n: decide(readers, data, level) for n, (data, level, _) in SOUND.items()} == dict.fromkeys(SOUND, "accepted")
    assert {n: decide(readers, data, level) for n, (data, level, _) in decided().items()} == {
        n: reason for n, (_, _, reason) in decided().items()}


def test_every_tag_of_the_list_is_needed_and_no_other_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = readers.LISTED
    assert listed == {254, *range(256, 260), 262, 270, 273, 274, *range(277, 280), *range(282, 285), 296, 305, 306, 317,
                      *range(322, 326), 339}
    tiles, strips = SOUND["gray, every listed tag"][0], tiff_bytes([G], strip=7, tags={282: (4, [1]), 283: (4, [1])})
    seen = {code for data in (tiles, strips) for code, *_ in directory(data)[1]}
    assert seen == listed
    for code in sorted(listed):
        monkeypatch.setattr(readers, "LISTED", listed - {code})
        assert "tag_unsupported" in (decide(readers, tiles, 0), decide(readers, strips, 0)), code
    monkeypatch.setattr(readers, "LISTED", listed)
    named = {330: "subifd_pyramid", 338: "samples_unsupported"}
    for code in {*range(1, 1100), *range(32768, 35000, 7), 50706, 65000, 65535} - listed:
        assert decide(readers, tiff_bytes([gray(3, 2)], tags={code: (3, [1])}), 0) == named.get(code, "tag_unsupported"), code


def test_the_chain_of_directories_is_followed_in_the_bytes() -> None:
    def chain(mod: ModuleType, data: bytes) -> list[int] | str:
        try:
            places: list[int] = mod._chain(data)
        except Refused as e:
            return e.reason
        except struct.error:
            return "unreadable"   # `read` and `count_levels` give every error of this kind that name
        return places
    pyramid, circle = tiff_bytes([C, *levels(C, 2, False)]), "last level leads to the second"
    assert chain(readers, pyramid) == [directory(pyramid, i)[0] for i in range(3)]
    assert [tag(pyramid, 254), *(dict((c, v) for c, _, v in directory(pyramid, i)[1])[254] for i in (1, 2))] == [(0,), (1,), (1,)]
    for name, (data, _, reason) in FAULTS.items():
        if reason == "unreadable" and "no size" not in name:
            assert chain(readers, data) == "unreadable", name
    weak = load(changed(TOOLS / "readers.py", "        if at in places:\n            raise Refused(\"unreadable\")\n",
                        "        if at in places:\n            break\n"), TOOLS / "readers.py", "readers_circle")
    assert len(chain(weak, FAULTS[circle][0])) == 3


def test_no_flipped_bit_of_a_deflate_stream_changes_a_sample_unnoticed() -> None:
    samples = bytes((3 * i + i // 7) % 256 for i in range(256))
    stream = zlib.compress(samples)
    inflated: Callable[[bytes], int] = getattr(readers, "_inflated")
    harmless: list[int] = []
    for bit in range(8 * len(stream)):
        try:
            assert inflated(flip(stream, bit)) == 256 and zlib.decompress(flip(stream, bit)) == samples
            harmless.append(bit)
        except Refused as e:
            assert e.reason == "tile_damaged"
    # the bits that fill up the last byte before the check sum carry nothing; every other flip is refused
    assert all(8 * (len(stream) - 5) < bit < 8 * (len(stream) - 4) for bit in harmless)
    assert inflated(stream) == 256 and inflated(zlib.compress(bytes(3 << 20))) == 3 << 20


WEAK = [   # what is weakened, the text, its replacement, a fault that then goes unnoticed or loses its name
    ("SubIFD", "if 330 in tags:", "if False:", "pyramid in SubIFDs"),
    ("compression", "if _one(tags, 259, 1) not in (1, 8):", "if False:", "LZW"),
    ("orientation", "if _one(tags, 274, 1) != 1:", "if False:", "orientation 3"),
    ("predictor", "if _one(tags, 317, 1) != 1:", "if False:", "predictor 2"),
    ("planes", "if _one(tags, 284, 1) != 1:", "if False:", "planes apart"),
    ("sample format", "if set(tags.get(339, (1,))) != {1}:", "if False:", "signed samples"),
    ("samples", "if channels not in (1, 3) or 338 in tags:", "if False:", "RGBA"),
    ("extra samples", "if channels not in (1, 3) or 338 in tags:", "if channels not in (1, 3):", "RGB with a note on extra samples"),
    ("RGB 16", "if channels == 3 and set(bits) == {16}:", "if False:", "RGB 16"),
    ("bits", "if bits not in ((8,) * channels, (16,) * channels):", "if False:", "4 bits"),
    ("photometric", "if tags.get(262) != ((2,) if channels == 3 else (1,)):", "if False:", "white is zero"),
    ("list of tags", "if not LISTED.issuperset(tags):", "if False:", "unlisted tag 266"),
    ("every entry once", "if len(tags) != len(entries) or len(entries) != _directory(data, at)[0]:", "if False:", "a tag twice"),
    ("field types", "if any(kind not in (3, 4) for code, kind, _ in entries if code not in NO_NUMBERS):", "if False:",
     "a number of another type, level 1"),
    ("strips or tiles", "if STRIPS & tags.keys() and TILES & tags.keys():", "if False:", "strips and tiles"),
    ("number of tiles", "if not len(places) == len(sizes) == number:", "if False:", "fewer tiles than the size asks"),
    ("number of strips", "        number = -(-height // high)\n", "        number = len(places)\n", "a strip left out of the lists"),
    ("tile inside the file", "if at == 0 or size == 0 or at + size > len(data):", "if False:", "tile outside the file"),
    ("length of a tile", "if length != wide * rows * pixel:", "if False:", "short tile, plain"),
    ("damaged stream", "        except zlib.error:\n            raise Refused(\"tile_damaged\") from None\n",
     "        except zlib.error:\n            return 256\n", "deflate tile, one bit flipped"),
]


@pytest.mark.parametrize("what,old,new,fault", WEAK, ids=[w[0] for w in WEAK])
def test_a_line_taken_out_of_the_decision_is_noticed(what: str, old: str, new: str, fault: str) -> None:
    weak = load(changed(TOOLS / "readers.py", old, new), TOOLS / "readers.py", "readers_" + re.sub(r"\W", "_", what))
    for name in (fault, f"{fault}, high byte first"):
        data, level, reason = FAULTS[name]
        assert decide(readers, data, level) == reason != decide(weak, data, level), name


def test_readers_that_disagree_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The comparison itself, with two stand-ins for the libraries."""
    def stand_in(name: str, add: int) -> Callable[[bytes, int], readers.Reading]:
        image = dataclasses.replace(G, samples=(G.samples[0] + add, *G.samples[1:]))
        return lambda data, level: readers.Reading(image, name, "0")
    weak = load(changed(TOOLS / "readers.py", "    if first != second:\n", "    if False:\n"), TOOLS / "readers.py", "readers_agree")
    for add in (0, 1):
        for mod in (readers, weak):
            monkeypatch.setattr(mod, "_READ", {n: stand_in(n, add * i) for i, n in enumerate(readers.READERS)})
        assert weak.agree(b"") == G
        if add:
            with pytest.raises(Refused, match="^readers_disagree$"):
                readers.agree(b"")
        else:
            assert readers.agree(b"") == G
    with pytest.raises(Refused, match="^unknown_reader$"):
        readers.read(b"", "libtiff")
    with pytest.raises(Refused, match="^unknown_reader$"):
        readers.count_levels(b"", "libtiff")


Spoil = Callable[[str, int, int, Raw], Raw]   # reader, number of the file, level, right image -> what the reader gives


def checked_with(mod: ModuleType, spoil: Spoil, patch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                 names: tuple[str, str] = readers.READERS) -> tuple[int, str]:
    """Exit code and last line of the self-check with two stand-ins, which know the images of every file it makes."""
    files: list[list[Raw]] = []

    def keep(images: list[Raw], **how: object) -> bytes:
        files.append(images)
        return str(len(files) - 1).encode()

    def stand_in(reader: str, name: str) -> Callable[[bytes, int], object]:
        return lambda data, level: mod.Reading(spoil(reader, int(data), level, files[int(data)][level]), name, "0")
    patch.setattr(mod, "tiff_bytes", keep)
    patch.setattr(mod, "_READ", {r: stand_in(r, n) for r, n in zip(readers.READERS, names)})
    code: int = mod.self_check()
    return code, capsys.readouterr().out.splitlines()[-1]


def test_the_self_check_finds_one_wrong_sample(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def wrong(reader: str, file: int, level: int) -> Spoil:
        def spoil(r: str, f: int, i: int, raw: Raw) -> Raw:
            if (r, f, i) != (reader, file, level):
                return raw
            return dataclasses.replace(raw, samples=(*raw.samples[:-1], raw.samples[-1] ^ 1))
        return spoil

    def refusing(r: str, f: int, i: int, raw: Raw) -> Raw:
        if (r, f) == ("pillow", 5):
            raise Refused("unreadable")
        return raw

    def told(forms: int, small: int, bad: int) -> tuple[int, str]:
        return int(bad > 0), (f"{forms} of 24 supported forms exact in both readers, {small} of 3 pyramid levels, "
                              f"{bad} differences")
    right, form, level = wrong("", 0, 0), wrong("pillow", 23, 0), wrong("tifffile", 24, 2)
    assert checked_with(readers, right, monkeypatch, capsys) == told(24, 3, 0)
    assert checked_with(readers, form, monkeypatch, capsys) == told(23, 3, 1)
    assert checked_with(readers, wrong("tifffile", 0, 0), monkeypatch, capsys) == told(23, 3, 1)
    assert checked_with(readers, level, monkeypatch, capsys) == told(24, 2, 1)
    assert checked_with(readers, refusing, monkeypatch, capsys) == told(23, 3, 1)
    # one library asked twice
    assert checked_with(readers, right, monkeypatch, capsys, ("pillow", "pillow")) == told(0, 0, 27)
    path = TOOLS / "readers.py"
    for i, (old, new, spoil) in enumerate((
            ("if got.image != want or got.reader != reader:", "if False:", form),
            ("    return int(bool(bad))\n", "    return 0\n", form),
            ("        bad += [found] if found else []\n    exact", "    exact", form),
            ("        bad += [found] if found else []\n        good", "        good", level))):
        weak = load(changed(path, old, new), path, f"readers_self_check_{i}")
        assert checked_with(weak, spoil, monkeypatch, capsys)[0] == 0


# ------------------------------------------------------------------------------- the two decoders themselves

DRIVER = '''
import importlib.util, io, json, sys
job = json.load(sys.stdin)
sys.path.insert(0, job["root"])
from tools.imaging.gen_slides import Raw, Refused, raw_sha256, slide
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def said(work):
    try: return work()
    except Refused as e: return e.reason
    except Exception as e: return "NO NAME: " + repr(e)
mods = {k: load(p, "mod_" + k) for k, p in job["modules"].items()}
main = mods["main"]
files = {k: (bytes.fromhex(d), level) for k, (d, level) in job["files"].items()}
out = {"files": {k: [said(lambda: raw_sha256(main.read(d, r, level).image)) for r in main.READERS] for k, (d, level) in files.items()}}
out["agree"] = {k: said(lambda: raw_sha256(main.agree(*files[k]))) for k in job["agree"]}
out["count"] = {k: [said(lambda: main.count_levels(files[k][0], r)) for r in main.READERS] for k in job["count"]}
out["weak"] = {k: [said(lambda: raw_sha256(mods[k].read(*(files[f][0], r, files[f][1])).image)) for r in main.READERS]
               for k, f in job["weak"].items()}
'''


def in_imaging(code: str, **job: object) -> dict[str, object]:
    """Runs DRIVER and `code` in the imaging environment; `code` adds to the dictionary `out`."""
    given: dict[str, object] = {"root": str(ROOT), "modules": {"main": str(TOOLS / "readers.py")}, "files": {}, "agree": [],
                                "count": [], "weak": {}, **job}
    r = subprocess.run([*IMG, "-c", f"{DRIVER}\n{code}\nprint(json.dumps(out))"], input=json.dumps(given), capture_output=True, text=True,
                       timeout=120)   # a reader that never answers is a failure too
    assert r.returncode == 0, r.stderr[-3000:]
    out: dict[str, object] = json.loads(r.stdout.splitlines()[-1])
    return out


@needs_decoders
def test_both_decoders_read_the_sound_files_and_refuse_every_fault_by_name() -> None:
    files = {n: (row[0].hex(), row[1]) for n, row in [*SOUND.items(), *FAULTS.items()]}
    assert len(files) == len(SOUND) + len(FAULTS)
    # how many directories each file has; "no size" is a file with one sound directory, of which only the image is refused
    count = {n: 6 if "ScanImage" in n else 4 if "pyramid" in n else 1 for n in SOUND} | {
        n: "unreadable" for n, row in FAULTS.items() if row[2] == "unreadable" and "no size" not in n}
    got = in_imaging("", files=files, agree=list(files), count=list(count))
    want = {n: raw_sha256(raw) for n, (_, _, raw) in SOUND.items()} | {n: reason for n, (_, _, reason) in FAULTS.items()}
    # on this one tifffile raises before its tags can be seen, so its refusal has the general name
    first = {**want, "one of three signed": "unreadable", "one of three signed, high byte first": "unreadable"}
    assert got["files"] == {n: [first[n], w] for n, w in want.items()}
    assert got["agree"] == first
    assert got["count"] == {n: [c, c] for n, c in count.items()}


@needs_decoders
def test_the_directories_tifffile_reports_are_compared_with_the_chain() -> None:
    """tifffile leaves out a directory with more than 4096 entries, and computes places in a ScanImage file. Without
    the two lines against it the count is wrong, and nothing says so."""
    path, modules = TOOLS / "readers.py", {"main": str(TOOLS / "readers.py")}
    compare = "    if [p.offset for p in pages] != chain:\n        raise Refused(\"unreadable\")\n"
    text = changed(path, compare, "")
    for name, weak in (("compare", text), ("places", text.replace(", is_scanimage=False", ""))):
        copy = sbt.outside(f"img_chain_{name}")
        copy.write_text(sbt.stub(weak, path), encoding="utf-8")
        modules[name] = str(copy)
    files = {"long": (with_a_long_directory(tiff_bytes([G])).hex(), 0), "scan": (scanimage(6, 900)[0].hex(), 0)}
    got = in_imaging("out['chain'] = {f: {k: [said(lambda: m.count_levels(files[f][0], r)) for r in m.READERS] for k, m in mods.items()}"
                     " for f in files}", modules=modules, files=files)["chain"]
    assert got == {"long": {"main": ["unreadable", 2], "compare": [1, 2], "places": [1, 2]},
                   "scan": {"main": [6, 6], "compare": [6, 6], "places": [11, 6]}}


@needs_decoders
def test_files_written_by_the_libraries_themselves() -> None:
    got = in_imaging('''
import numpy, tifffile
from PIL import Image
g, c, r = slide("edges_gray8"), slide("noise_rgb8"), slide("ramp_gray16")
def pillow(raw, compression):
    f = io.BytesIO(); image = Image.frombytes("RGB" if raw.channels == 3 else "L", (raw.width, raw.height), bytes(raw.samples))
    image.save(f, "TIFF", compression=compression); return f.getvalue()
def tiff(raw, **kw):
    f = io.BytesIO(); shape = (raw.height, raw.width, 3)[:2 + raw.channels // 3]
    tifffile.imwrite(f, numpy.array(raw.samples, "u%d" % (raw.bits // 8)).reshape(shape), **kw); return f.getvalue()
for name, data in {"Pillow, raw": pillow(g, "raw"), "Pillow, LZW": pillow(g, "tiff_lzw"), "Pillow, JPEG": pillow(c, "jpeg"),
                   "tifffile, gray": tiff(g, tile=(16, 16)), "tifffile, color": tiff(c, photometric="rgb"), "tifffile, 16 bits": tiff(r),
                   "tifffile, deflate": tiff(c, photometric="rgb", tile=(32, 32), compression="zlib"),
                   "tifffile, BigTIFF": tiff(g, bigtiff=True)}.items():
    out["files"][name] = [said(lambda: raw_sha256(main.read(data, x).image)) for x in main.READERS]
''')["files"]
    assert got == {name: [w, w] for name, w in {
        "Pillow, raw": SLIDES["edges_gray8"][-1], "Pillow, LZW": "compression_unsupported", "Pillow, JPEG": "compression_unsupported",
        "tifffile, gray": SLIDES["edges_gray8"][-1], "tifffile, color": SLIDES["noise_rgb8"][-1],
        "tifffile, 16 bits": SLIDES["ramp_gray16"][-1], "tifffile, deflate": SLIDES["noise_rgb8"][-1],
        "tifffile, BigTIFF": "unreadable"}.items()}


# behind a list weakened in this place, at least one library reads this file without a word
SILENT = {"orientation": "orientation 3", "RGB 16": "RGB 16", "photometric": "white is zero", "sample format": "signed samples",
          "length of a tile": "short tile, plain",
          "number of strips": "a strip left out of the lists", "tile inside the file": "tile outside the file",
          "every entry once": "a tag of no known type",
          "predictor": "predictor 2", "list of tags": "unlisted tag 266", "field types": "a number of another type, level 1",
          "strips or tiles": "strips, and lengths of tiles"}


@needs_decoders
def test_the_decoders_show_why_the_list_is_needed() -> None:
    """Behind a weakened copy each of these files gives samples from at least one library, as if it were sound."""
    modules = {"main": str(TOOLS / "readers.py")}
    for what, old, new, _ in WEAK:
        if what in SILENT:
            path = sbt.outside("img_" + re.sub(r"\W", "_", what))
            path.write_text(sbt.stub(changed(TOOLS / "readers.py", old, new), TOOLS / "readers.py"), encoding="utf-8")
            modules[what] = str(path)
    files = {n: (FAULTS[n][0].hex(), FAULTS[n][1]) for n in SILENT.values()}
    got = in_imaging("", modules=modules, files=files, weak=SILENT)["weak"]
    assert isinstance(got, dict) and set(got) == set(SILENT)   # pyright: ignore[reportUnknownArgumentType]
    for what, fault in SILENT.items():
        said = [str(x) for x in got[what]]   # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        assert FAULTS[fault][2] not in said and any(re.fullmatch("[0-9a-f]{64}", x) for x in said), (what, said)


@needs_decoders
def test_a_reader_that_adds_1_to_a_sample_and_the_versions_and_the_jpeg_round_trip() -> None:
    got = in_imaging('''
import dataclasses
d = files["edges"][0]
out["versions"] = [main.read(d, r).version for r in main.READERS] + [main.read(d, r).reader for r in main.READERS]
c, r16 = slide("checker_rgb8"), slide("ramp_gray16")
jpeg = [main.lossy_copy(c, *how) for how in ((90, False), (90, True), (100, True), (90, False))]
out["jpeg"] = [[max(abs(a - b) for a, b in zip(j.image.samples, c.samples)), j.reader, j.version] for j in jpeg]
out["gray"] = main.lossy_copy(slide("flat100_gray8"), 95, False).image.width
out["refused"] = [said(lambda: main.lossy_copy(*how)) for how in ((c, 0, True), (c, 101, True), (r16, 90, True))]
right = main._READ["pillow"]
def plus_one(data, level):
    got = right(data, level); s = got.image.samples
    return dataclasses.replace(got, image=dataclasses.replace(got.image, samples=(s[0] + 1, *s[1:])))
main._READ["pillow"] = plus_one
out["swapped"] = said(lambda: main.agree(d))
out["self-check"] = main.self_check()
''', files={"edges": (tiff_bytes([G]).hex(), 0)})
    lock = {n: v for n, v in preflight_imaging.read_lock((TOOLS / "requirements-imaging.lock").read_text(encoding="utf-8"))}
    assert got["versions"] == [lock["tifffile"], lock["pillow"], "tifffile", "pillow"]
    assert got["self-check"] == 1
    assert got["swapped"] == "readers_disagree" and got["gray"] == 8
    assert got["refused"] == ["quality_unsupported"] * 2 + ["bits_unsupported"]
    jpeg = got["jpeg"]
    assert isinstance(jpeg, list) and jpeg[0] == jpeg[3]
    (halved, reader, version), (full, *_), (best, *_), _ = jpeg   # pyright: ignore[reportUnknownVariableType]
    assert halved > full > best > 0 and reader == "pillow"   # lossy, and different at each setting; no number is a promise
    assert str(version).startswith(lock["pillow"] + ", libjpeg")   # pyright: ignore[reportUnknownArgumentType]


@needs_decoders
def test_the_commands_of_the_readers(tmp_path: Path) -> None:
    script = [*IMG, str(TOOLS / "readers.py")]
    r = subprocess.run([*script, "--self-check"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == (
        "24 of 24 supported forms exact in both readers, 3 of 3 pyramid levels, 0 differences"), r.stdout + r.stderr
    file = tmp_path / "pyramid.tif"
    file.write_bytes(tiff_bytes([G, *levels(G, 1, False)]))
    for reader in readers.READERS:
        r = subprocess.run([*script, "--read", str(file), "--reader", reader, "--level", "1"], capture_output=True, text=True)
        got = json.loads(r.stdout)
        assert r.returncode == 0 and (got["width"], got["height"], got["reader"]) == (35, 23, reader)
        assert got["raw_sha256"] == "faa053da5287e40a71a7eae55379404aa2fcaf7e3e334109a2d06875802d297e"
        r = subprocess.run([*script, "--read", str(file), "--reader", reader, "--level", "2"], capture_output=True, text=True)
        assert (r.returncode, r.stdout) == (1, "REFUSED level_missing\n")


# ------------------------------------------------------------------------------------------------ no decoder elsewhere

DECODERS = {"PIL", "tifffile", "imagecodecs", "openslide", "cv2", "imageio", "skimage", "pydicom", "czifile", "pyvips", "wsidicom"}


def decoders_in(text: str) -> set[str]:
    """The decoder packages a source imports, also through importlib.import_module and __import__ with a fixed name."""
    names: list[str] = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
        elif isinstance(node, ast.Call) and ast.unparse(node.func).rpartition(".")[2] in ("import_module", "__import__", "find_spec"):
            names += [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return {n.partition(".")[0] for n in names} & DECODERS


def test_only_readers_py_imports_a_decoder() -> None:
    files = [*(ROOT / "python").rglob("*.py"), *(ROOT / "gates").glob("*.py"), *(ROOT / "tools").rglob("*.py")]
    found = {p.relative_to(ROOT).as_posix(): d for p in files if (d := decoders_in(p.read_text(encoding="utf-8")))}
    assert found == {"tools/imaging/readers.py": {"PIL", "tifffile"}}
    for planted in ("import PIL.Image", "def f():\n    from PIL import Image", "import os, tifffile as t",
                    "import importlib\nimportlib.import_module('tifffile.tifffile')", "__import__('PIL')"):
        assert decoders_in(planted), planted
    assert not decoders_in("import re\nre.compile('PIL')\nfrom .PIL import x")


def test_the_tools_load_without_a_decoder() -> None:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from tools.imaging import gen_slides, readers, preflight_imaging; "
            "print(sorted({m.partition('.')[0] for m in sys.modules} & {'PIL', 'tifffile', 'numpy'}))")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)], capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (0, "[]\n"), r.stderr


# ------------------------------------------------------------------------------------------------ the preflight

def record_line(name: str, data: bytes) -> str:
    return f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}\n"


class Toy:
    """A wheel, its lock, and an environment in which it is installed, all below tmp_path."""

    def __init__(self, folder: Path) -> None:
        self.wheels, self.lock, self.venv = folder / "wheels", folder / "toy.lock", folder / "venv"
        self.site = self.venv / "lib" / "python3.12" / "site-packages"
        self.files = {"toy_dec/__init__.py": b"x = 1\n", "toy_dec/core.so": bytes(range(256)),
                      "toy_dec-1.0.dist-info/METADATA": b"Name: toy\n"}
        self.wheels.mkdir(parents=True)
        self.wheel = self.write_wheel(self.files)
        self.lock.write_text(f"# toy\ntoy-dec==1.0 --hash=sha256:{hashlib.sha256(self.wheel.read_bytes()).hexdigest()}\n")
        self.install(self.files)
        for extra in ("toy_dec-1.0.dist-info/RECORD", "toy_dec-1.0.dist-info/INSTALLER", "toy_dec-1.0.dist-info/REQUESTED",
                      "pip/__init__.py", "pip-26.dist-info/METADATA", "toy_dec/__pycache__/core.cpython-312.pyc"):
            self.install({extra: b"not compared"})
        python = self.venv / "bin" / "python"
        python.parent.mkdir()
        python.write_text("#!/bin/sh\n[ \"$1 $2\" = \"-I -B\" ] || { echo started with $1 $2; exit 1; }\necho stand-in\n")
        python.chmod(0o755)

    def write_wheel(self, files: dict[str, bytes], name: str = "toy_dec-1.0-py3-none-any.whl") -> Path:
        with zipfile.ZipFile(self.wheels / name, "w") as z:
            for n, data in files.items():
                z.writestr(n, data)
            z.writestr("toy_dec-1.0.dist-info/RECORD",
                       "".join(record_line(n, d) for n, d in files.items()) + "toy_dec-1.0.dist-info/RECORD,,\n")
        return self.wheels / name

    def install(self, files: dict[str, bytes]) -> None:
        for n, data in files.items():
            (self.site / n).parent.mkdir(parents=True, exist_ok=True)
            (self.site / n).write_bytes(data)

    def run(self, mod: ModuleType = preflight_imaging) -> int:
        code: int = mod.main(["--venv", str(self.venv), "--wheels", str(self.wheels), "--lock", str(self.lock)])
        return code


def lock_with(new: str) -> Callable[[Toy], object]:
    return lambda t: t.lock.write_text(t.lock.read_text() + new)


def swap_wheel_and_installed(t: Toy) -> None:
    """Another build of the same version, installed from that wheel: every RECORD agrees with the files."""
    other = {**t.files, "toy_dec/core.so": b"another build"}
    t.write_wheel(other)
    t.install(other)


PLANTED: list[tuple[str, Callable[[Toy], object], str]] = [
    ("lock_line_unpinned", lock_with("other==2.0\n"), "line 3: other==2.0"),
    ("lock_line_unpinned", lock_with(f"other>=2.0 --hash=sha256:{'0' * 64}\n"), "line 3: other>=2.0"),
    ("lock_line_unpinned", lock_with(f"Toy_Dec==1.1 --hash=sha256:{'0' * 64}\n"), "line 3: Toy_Dec==1.1"),
    ("lock_line_unpinned", lambda t: t.lock.write_text("# nothing\n"), "the lock names no package"),
    ("wheel_missing", lambda t: t.wheel.unlink(), "toy-dec==1.0"),
    ("wheel_missing", lock_with(f"other==2.0 --hash=sha256:{'0' * 64}\n"), "other==2.0"),
    ("wheel_changed", swap_wheel_and_installed, "toy_dec-1.0-py3-none-any.whl"),
    ("wheel_not_in_lock", lambda t: t.write_wheel(t.files, "toy_dec-1.1-py3-none-any.whl"), "toy_dec-1.1-py3-none-any.whl"),
    ("installed_file_changed", lambda t: t.install({"toy_dec/core.so": bytes(range(255)) + b"\0"}), "toy_dec/core.so"),
    ("installed_file_missing", lambda t: (t.site / "toy_dec/core.so").unlink(), "toy_dec/core.so"),
    ("installed_file_unknown", lambda t: t.install({"toy_dec/more.py": b""}), "toy_dec/more.py"),
    ("installed_file_unknown", lambda t: t.install({"start.pth": b"import os\n"}), "start.pth"),
    ("installed_file_unknown", lambda t: t.install({"toy_dec/more.pyc": b""}), "toy_dec/more.pyc"),
    ("installed_file_unknown", lambda t: t.install({"toy_dec-1.0.dist-info/more.txt": b""}), "toy_dec-1.0.dist-info/more.txt"),
]


@pytest.mark.parametrize("reason,plant,where", PLANTED, ids=[f"{p[0]}-{i}" for i, p in enumerate(PLANTED)])
def test_the_preflight_names_every_fault_of_an_environment(
        reason: str, plant: Callable[[Toy], object], where: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    toy = Toy(tmp_path)
    assert toy.run() == 0 and "PASS 3 files compared, 0 differences\n" in capsys.readouterr().out
    plant(toy)
    assert toy.run() == 1
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith(f"REFUSED {reason}: ") and where in last


def test_a_wheel_that_cannot_be_opened_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    toy = Toy(tmp_path)
    toy.wheel.write_bytes(b"no zip file")
    toy.lock.write_text(f"toy-dec==1.0 --hash=sha256:{hashlib.sha256(b'no zip file').hexdigest()}\n")
    assert toy.run() == 1 and capsys.readouterr().out.endswith("REFUSED wheel_unreadable: toy_dec-1.0-py3-none-any.whl\n")


PREFLIGHT_WEAK = [
    ("wheel hash", "if hashlib.sha256(content).hexdigest() != lock[key]:", "if False:", 6),
    ("installed bytes", "if got != want[1]:", "if False:", 8),
    ("unknown files", "    no_unknown_file(known, site)\n", "", 10),
    ("wheels outside the lock", "        if key not in lock:\n            raise Refused(\"wheel_not_in_lock\", wheel.name)\n",
     "        if key not in lock:\n            continue\n", 7),
    ("missing wheels", "    if missing:\n", "    if False:\n", 5),
]


@pytest.mark.parametrize("what,old,new,row", PREFLIGHT_WEAK, ids=[w[0] for w in PREFLIGHT_WEAK])
def test_a_weakened_preflight_misses_its_fault(what: str, old: str, new: str, row: int, tmp_path: Path) -> None:
    path = TOOLS / "preflight_imaging.py"
    weak = load(changed(path, old, new), path, "preflight_" + re.sub(r"\W", "_", what))
    toy = Toy(tmp_path)
    PLANTED[row][1](toy)
    assert toy.run() == 1 and toy.run(weak) == 0


def test_slides_that_differ_and_readers_that_disagree_are_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    toy = Toy(tmp_path)
    for tool, option, reason in (("gen_slides.py", "--check", "slide_hash_mismatch"), ("readers.py", "--self-check", "readers_disagree")):
        (toy.venv / "bin" / "python").write_text(
            f"#!/bin/sh\ncase \"$*\" in *{tool}*{option}) echo planted; exit 1;; esac\necho fine\n")
        assert toy.run() == 1 and capsys.readouterr().out.endswith(f"REFUSED {reason}: {tool}: planted\n")
    (toy.venv / "bin" / "python").write_text("#!/bin/sh\necho no decoder >&2\nexit 2\n")
    assert toy.run() == 2 and "NOT CARRIED OUT" in capsys.readouterr().out
    copy = sbt.outside("gen_slides_for_preflight")
    copy.write_text(sbt.stub(changed(TOOLS / "gen_slides.py", "4bd0731f", "4bd0731e"), TOOLS / "gen_slides.py"), encoding="utf-8")
    with pytest.raises(Refused, match="^slide_hash_mismatch$") as e:
        preflight_imaging.run_tool(Path(sys.executable), copy, "--check", "slide_hash_mismatch")
    assert "flat100_gray8" in e.value.where


def repository(repo: Path, names: Iterable[str]) -> None:
    """A new git repository that tracks these files."""
    shutil.rmtree(repo, ignore_errors=True)
    for name in names:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for command in (["init", "-q"], ["add", "-f", "."]):
        subprocess.run(["git", "-C", str(repo), *command], env=env, check=True, capture_output=True)


def test_every_slide_ending_is_refused_everywhere_and_every_image_in_the_folders_of_imaging() -> None:
    slides = "tif tiff svs ndpi scn mrxs bif vms vmu dcm czi qptiff jp2 raw".split()
    images = "png jpg jpeg jpe jxl j2k gif bmp webp avif heic ppm pgm pnm tga btf npy npz".split()
    folders = ("tools/imaging/", "python/corpus/imaging/", "python/corpus/imaging_budget/a/", "python/faults/imaging/",
               "python/faults/imaging_grid/", "tests/fixtures/imaging/", "tests/fixtures/imaging_base/")

    def named(path: str) -> bool:
        try:
            preflight_imaging.refuse_tracked_slides(["README.md", path])
        except Refused as e:
            assert (e.reason, e.where) == ("slide_file_tracked", path)
            return True
        return False
    for top in ("", "custodes/"):
        assert [e for e in slides if not (named(f"{top}docs/a.{e}") and named(f"{top}a.{e.upper()}"))] == []
        assert [(f, e) for f in folders for e in slides + images if not named(f"{top}{f}a.{e}")] == []
        assert [e for e in images if named(f"{top}docs/a.{e}") or named(f"{top}python/corpus/games/a.{e}")] == []


def test_the_preflight_itself_refuses_a_tracked_slide(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = TOOLS / "preflight_imaging.py"
    weak = load(changed(path, "        refuse_tracked_slides(tracked)\n", ""), path, "preflight_tracked")
    toy, repo = Toy(tmp_path), tmp_path / "repo"
    for mod in (preflight_imaging, weak):
        monkeypatch.setattr(mod, "ROOT", repo)
    repository(repo, ["README.md"])
    assert toy.run() == 0
    repository(repo, ["README.md", "docs/scan.ndpi"])
    capsys.readouterr()
    assert toy.run() == 1 and capsys.readouterr().out == "REFUSED slide_file_tracked: docs/scan.ndpi\n"
    assert toy.run(weak) == 0


def test_no_slide_is_tracked_and_a_tracked_one_is_named(tmp_path: Path) -> None:
    tracked = preflight_imaging.tracked_files(ROOT)
    assert "custodes/run_gates.py" in tracked or "run_gates.py" in tracked
    preflight_imaging.refuse_tracked_slides(tracked)
    repo = tmp_path / "repo"
    for bad in ("a/slide.SVS", "x.tiff", "custodes/python/corpus/imaging_budget/p.jpg", "tools/imaging/y.PNG",
                "tests/fixtures/imaging/z.raw"):
        repository(repo, ("docs/brand/logo.png", "python/corpus/games/a.json", "tools/imaging/gen_slides.py", bad))
        with pytest.raises(Refused, match="^slide_file_tracked$") as e:
            preflight_imaging.refuse_tracked_slides(preflight_imaging.tracked_files(repo / "tools"))
        assert e.value.where == bad
    with pytest.raises(preflight_imaging.NotCarriedOut):
        preflight_imaging.tracked_files(tmp_path / "nowhere")


def test_a_missing_environment_is_not_a_pass(tmp_path: Path) -> None:
    script = [sys.executable, str(TOOLS / "preflight_imaging.py")]
    r = subprocess.run([*script, "--venv", str(tmp_path / "none")], capture_output=True, text=True)
    assert r.returncode == 2 and "imaging environment not installed" in r.stdout and "PASS" not in r.stdout, r.stderr


@needs_decoders
def test_the_environment_of_this_machine_passes() -> None:
    r = subprocess.run([sys.executable, str(TOOLS / "preflight_imaging.py"), "--venv", str(VENV)], capture_output=True, text=True)
    assert r.returncode == 0 and re.search(r"^PASS [1-9][0-9]* files compared, 0 differences$", r.stdout, re.M), r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ the document

KINDS = ["pixel_equality", "stage_error", "pyramid_level", "tile_grid", "level_factor", "error_budget", "composed_bound", "design_rule",
         "budget_split"]


# the four sentences with which the owner approved the page on 23 December 2026
APPROVED = [
    "The identity of an image is the sha256 of its width, height, channels, bits and samples (`raw_sha256`), never the hash of a file.",
    "or no division meets the needs. It does not show that real stages can keep to their shares. |",
    "`agree` asks both for the same samples. Both readers share the rule that decides which files are accepted.",
    "A skipped test is not a passed one: a battery without the decoders does not count as a full pass.\n"]


def first_column(text: str) -> list[str]:
    cells: Iterable[re.Match[str] | None] = (re.match(r"\| `([a-z_]+)` \|", line) for line in text.splitlines())
    return [m[1] for m in cells if m]


def test_the_document_names_the_nine_kinds_and_every_reason() -> None:
    text = (ROOT / "docs" / "imaging" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    assert first_column(text) == KINDS
    assert text.startswith("# Imaging: requirements, checks and limits\n") and "DRAFT" not in text
    assert [text.count(x) for x in APPROVED] == [1] * 4
    used = {m for name in ("readers.py", "gen_slides.py") for m in re.findall(r"Refused\(\"([a-z0-9_]+)\"", (TOOLS / name).read_text())}
    assert {reason for _, _, reason in FAULTS.values()} <= used
    assert not {reason for reason in used if f"`{reason}`" not in text}
