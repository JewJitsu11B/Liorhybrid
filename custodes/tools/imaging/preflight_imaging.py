"""Preflight of the imaging tools: are the decoders on this machine the locked ones, and do they still read exactly?

  preflight_imaging.py [--venv DIR] [--wheels DIR] [--lock FILE]

In this order; the first fault ends the run with its name and the file it is about:
  1. git tracks no slide file, and no image file at all in the folders of the imaging tools (slide_file_tracked)
  2. every line of the lock names one version and one sha256 (lock_line_unpinned)
  3. the cached wheels are the locked ones: wheel_missing, wheel_changed, wheel_not_in_lock, wheel_unreadable
  4. every file that a locked wheel lists (its own RECORD) is installed with the same bytes, and nothing else is
     there: installed_file_missing, installed_file_changed, installed_file_unknown
  5. the imaging interpreter makes every slide with its reference hash (slide_hash_mismatch)
  6. both readers give back the known slides (readers_disagree)

The RECORD of the installation is never used: a changed file and a changed RECORD would agree. Not compared: bytecode
files, pip, the interpreter itself. The check needs no network and writes nothing. The imaging interpreter is started
with -I -B, so no variable of the caller reaches it.

Exit codes: 0 passed; 1 refused, with the reason and the file; 2 not carried out (imaging environment not installed).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import re
import subprocess
import sys
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))   # as in readers.py
from tools.imaging.gen_slides import Refused  # noqa: E402

SLIDE_ENDINGS = (".tif", ".tiff", ".svs", ".ndpi", ".scn", ".mrxs", ".bif", ".vms", ".vmu", ".dcm", ".czi", ".qptiff",
                 ".jp2", ".raw")
IMAGE_ENDINGS = (*SLIDE_ENDINGS, ".png", ".jpg", ".jpeg", ".jpe", ".jxl", ".j2k", ".gif", ".bmp", ".webp", ".avif",
                 ".heic", ".ppm", ".pgm", ".pnm", ".tga", ".btf", ".npy", ".npz")
IMAGING_FOLDER = re.compile(r"(^|/)(tools/imaging|python/(corpus|faults)/imaging[^/]*|tests/fixtures/imaging[^/]*)/")
LOCK_LINE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9.!+_]*) --hash=sha256:([0-9a-f]{64})")
RECORD_HASH = re.compile(r"(sha256|sha384|sha512)=([A-Za-z0-9_-]+)")
# installed files that no wheel lists: pip itself, compiled copies of sources, and pip's own notes about an install
NOT_COMPARED = re.compile(r"pip/.*|pip-[^/]+\.dist-info/.*|(.*/)?__pycache__/[^/]+\.pyc|[^/]+\.dist-info/(INSTALLER|REQUESTED)")

Lock = dict[tuple[str, str], str]   # (name, version) -> sha256 of the wheel


class NotCarriedOut(Exception):
    """The check could not be made at all, which is not the same as a fault found."""


def _name(text: str) -> str:
    return re.sub(r"[-_.]+", "-", text).lower()


def read_lock(text: str) -> Lock:
    """The lines of a lock file; every line but a comment pins one package to one wheel."""
    lock: Lock = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = LOCK_LINE.fullmatch(line.strip())
        if m is None or any(_name(m[1]) == name for name, _ in lock):
            raise Refused("lock_line_unpinned", f"line {number}: {line.strip()}")
        lock[_name(m[1]), m[2]] = m[3]
    if not lock:
        raise Refused("lock_line_unpinned", "the lock names no package")
    return lock


def locked_wheels(lock: Lock, folder: Path) -> dict[str, bytes]:
    """File name -> content of every wheel in the folder, each compared with its line of the lock."""
    out: dict[str, bytes] = {}
    missing = set(lock)
    for wheel in sorted(folder.glob("*.whl")):
        name, version = [*wheel.name.split("-"), ""][:2]
        key = (_name(name), version)
        if key not in lock:
            raise Refused("wheel_not_in_lock", wheel.name)
        content = wheel.read_bytes()
        if hashlib.sha256(content).hexdigest() != lock[key]:
            raise Refused("wheel_changed", wheel.name)
        out[wheel.name] = content
        missing.discard(key)
    if missing:
        raise Refused("wheel_missing", ", ".join(sorted("==".join(key) for key in missing)))
    return out


def wheel_files(wheel: str, content: bytes) -> dict[str, tuple[str, str] | None]:
    """File -> (hash name, hash) from the RECORD inside the wheel; None for the RECORD itself, which pip rewrites."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            [record] = [n for n in z.namelist() if re.fullmatch(r"[^/]+\.dist-info/RECORD", n)]
            rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"))))
    except (zipfile.BadZipFile, ValueError) as e:
        raise Refused("wheel_unreadable", wheel) from e
    out: dict[str, tuple[str, str] | None] = {}
    for row in rows:
        m = RECORD_HASH.fullmatch(row[1]) if len(row) == 3 else None
        if m is None and row[:1] != [record]:
            raise Refused("wheel_unreadable", f"{wheel}: RECORD line {','.join(row)}")
        out[row[0]] = (m[1], m[2]) if m else None
    return out


def compare_installed(files: dict[str, tuple[str, str] | None], site: Path) -> int:
    """Compares every file of one wheel with the installed one; how many were compared."""
    count = 0
    for name, want in files.items():
        if want is None:
            continue
        path = site / name
        if not path.is_file():
            raise Refused("installed_file_missing", name)
        got = base64.urlsafe_b64encode(hashlib.new(want[0], path.read_bytes()).digest()).rstrip(b"=").decode("ascii")
        if got != want[1]:
            raise Refused("installed_file_changed", name)
        count += 1
    return count


def no_unknown_file(known: Iterable[str], site: Path) -> None:
    listed = set(known)
    for path in sorted(site.rglob("*")):
        name = path.relative_to(site).as_posix()
        if name in listed or NOT_COMPARED.fullmatch(name) or (path.is_dir() and not path.is_symlink()):
            continue
        raise Refused("installed_file_unknown", name)


def check_installation(lock_file: Path, wheels: Path, site: Path) -> tuple[int, int]:
    """The chain lock, cached wheel, RECORD inside the wheel, installed file: how many files and wheels agree."""
    found = locked_wheels(read_lock(lock_file.read_text(encoding="utf-8")), wheels)
    known: set[str] = set()
    count = 0
    for wheel, content in found.items():
        files = wheel_files(wheel, content)
        known.update(files)
        count += compare_installed(files, site)
    no_unknown_file(known, site)
    return count, len(found)


def refuse_tracked_slides(paths: Iterable[str]) -> None:
    """No slide file anywhere in the repository, and no image file in the folders of the imaging tools: a slide is
    made anew from its name."""
    for path in paths:
        if path.lower().endswith(IMAGE_ENDINGS if IMAGING_FOLDER.search(path) else SLIDE_ENDINGS):
            raise Refused("slide_file_tracked", path)


def tracked_files(root: Path) -> list[str]:
    """Every file git tracks in the repository that holds `root`, from its top folder."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_PREFIX")}   # set in a hook
    try:
        done = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--full-name", "--", ":/"], env=env,
                              capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise NotCarriedOut("git cannot list the tracked files") from e
    return [os.fsdecode(p) for p in done.stdout.split(b"\0") if p]


def run_tool(python: Path, script: Path, option: str, reason: str) -> str:
    """Runs one of the imaging tools in the imaging environment; its last line, or refused with `reason`."""
    done = subprocess.run([str(python), "-I", "-B", str(script), option], capture_output=True, text=True)
    lines = [*done.stdout.splitlines(), *done.stderr.splitlines()] or ["no output"]
    if done.returncode == 2:
        raise NotCarriedOut(f"{script.name}: {lines[-1]}")
    if done.returncode:
        told = [x for x in lines if x.startswith((reason, "DIFFERENCE"))] or lines[-1:]
        raise Refused(reason, f"{script.name}: {told[0]}")
    return lines[-1]


def installed_site(venv: Path) -> Path:
    found = sorted((venv / "lib").glob("python3*/site-packages"))
    if len(found) != 1 or not (venv / "bin" / "python").exists():
        raise NotCarriedOut(f"imaging environment not installed ({venv})")
    return found[0]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Are the decoders the locked ones, and do they read exactly?")
    ap.add_argument("--venv", type=Path, default=Path.home() / ".venvs" / "imaging")
    ap.add_argument("--wheels", type=Path, default=Path.home() / ".cache" / "imaging-wheels")
    ap.add_argument("--lock", type=Path, default=HERE / "requirements-imaging.lock")
    args = ap.parse_args(argv)
    try:
        tracked = tracked_files(ROOT)
        refuse_tracked_slides(tracked)
        print(f"ok no slide file among {len(tracked)} tracked files")
        site = installed_site(args.venv)
        files, wheels = check_installation(args.lock, args.wheels, site)
        print(f"ok {files} installed files compared with {wheels} locked wheels")
        python: Path = args.venv / "bin" / "python"
        run_tool(python, HERE / "gen_slides.py", "--check", "slide_hash_mismatch")
        print("ok every slide has its reference hash")
        print("ok " + run_tool(python, HERE / "readers.py", "--self-check", "readers_disagree"))
    except Refused as e:
        print(f"REFUSED {e.reason}: {e.where}")
        return 1
    except NotCarriedOut as e:
        print(f"NOT CARRIED OUT: {e}")
        return 2
    print(f"PASS {files} files compared, 0 differences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
