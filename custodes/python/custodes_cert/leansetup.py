"""`custodiet setup lean`: the pinned Lean and the Custodes library for a pip install, online once (v0.1.8.2 item 4).

    custodiet setup lean [--source DIR|ARCHIVE|URL] [--no-build] [--dry-run]
    custodiet setup status             # exit 0 when the Lean set up here is ready, else 1 with what is missing
    python -m custodes_cert.leansetup manifest --lean DIR --out FILE    # maintainers: regenerate the manifest

Everything goes into one folder, CUSTODIET_LEAN_HOME (default ~/.cache/custodiet/lean):

    elan/                    ELAN_HOME: elan itself and the pinned toolchain
    root/lean/               the Custodes Lean project, every file checked against the manifest
    root/python/custodes_cert   a link to this installed package (the kernel runner's PYTHONPATH)
    root/custodiet-lean.toml the marker: written last, `state = "ready"` only after every step succeeded

Steps: (1) the Lean project's files, from the release archive of this version on GitHub (or --source), each
checked against data/lean_manifest.json (sha256 of every file; a missing or different file refuses the setup);
(2) elan, from its official installer at a fixed commit, checked against its sha256 before it runs, into elan/; (3) the toolchain named by lean-toolchain; (4) `lake exe cache
get` (the Mathlib build cache); (5) `lake build Custodes` (every emitted certificate imports Custodes, so the
kernel layer needs the whole library built); (6) the package link; (7) the marker. A rerun runs every step again;
elan, the cache and lake skip what is already in place. Afterwards a workspace's Lean steps find it (their [tool.lean] probe is `status`), `custodiet selftest
--kernel` uses it when no checkout is found, and `custodiet cert check` falls back to it.

The air-gapped bundle (`custodiet bundle`) is not part of this release. elan's installer is a shell script, so
step 2 runs on Linux and macOS; on Windows the setup stops there and says so (WSL works).

Standard library only, Python 3.10 syntax; it never imports tkinter."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

HOME_ENV = "CUSTODIET_LEAN_HOME"
MARKER = "custodiet-lean.toml"
MARKER_SCHEMA = "custodes.leansetup/1"
MANIFEST_SCHEMA = "custodes.leanmanifest/1"
MANIFEST = Path(__file__).resolve().parent / "data" / "lean_manifest.json"
REPO = "JewJitsu11B/custodiet-scientiam"
ARCHIVE_URL = "https://github.com/" + REPO + "/archive/refs/tags/v{version}.tar.gz"
# elan v4.5.0's installer at a fixed commit, checked against its sha256 before it runs: the same pair that
# custodes/.github/workflows/verify.yml uses. A change is a reviewed edit of both constants (and of verify.yml).
ELAN_INIT_COMMIT = "36ddaff586712bd1b667caf5ee2a55137eb5a89a"
ELAN_INIT_SHA256 = "a620ff1641616222c8d37c54845492004bb84d6877cdbc944dd65c1aa685bf53"
ELAN_INIT_URL = "https://raw.githubusercontent.com/leanprover/elan/" + ELAN_INIT_COMMIT + "/elan-init.sh"
SETUP_LINE = "custodiet setup lean"
# the project files besides the .lean sources that the manifest pins (the toolchain, the dependency lock, the lake file)
PROJECT_FILES = ("lean-toolchain", "lake-manifest.json", "lakefile.toml")
R_MANIFEST = "lean source differs from the manifest"


class SetupError(Exception):
    """A setup step failed; str() names the step and why."""


# --------------------------------------------------------------------------------------------- locations

def home() -> Path:
    env = os.environ.get(HOME_ENV)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "custodiet" / "lean"


def kernel_root(h: Path | None = None) -> Path:
    """The folder the kernel runner treats as its checkout: lean/ and the marker."""
    return (h if h is not None else home()) / "root"


def is_kernel_root(d: Path) -> bool:
    return (d / MARKER).is_file() and (d / "lean").is_dir()


def read_marker(root: Path) -> dict[str, str]:
    """The marker's `key = "value"` lines (it is written by this module only; no TOML parser needed on 3.10)."""
    out: dict[str, str] = {}
    try:
        text = (root / MARKER).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] == '"':
                v = json.loads(v)
            out[k.strip()] = v
    return out


def _write_marker(root: Path, fields: Mapping[str, str]) -> None:
    body = "".join(f"{k} = {json.dumps(v)}\n" for k, v in fields.items())
    tmp = root / (MARKER + ".tmp")
    tmp.write_text("# written by custodiet setup lean (custodes_cert/leansetup.py)\n" + body, encoding="utf-8")
    tmp.replace(root / MARKER)


def elan_bin(elan_home: Path) -> Path:
    return elan_home / "bin"


def lean_env(env: Mapping[str, str], root: Path) -> dict[str, str]:
    """`env` with ELAN_HOME and PATH pointing at the elan of a kernel root (elan's proxies `lake` and `lean` find
    their toolchains through ELAN_HOME). Any other root: `env` unchanged."""
    out = dict(env)
    m = read_marker(root) if is_kernel_root(root) else {}
    eh = m.get("elan_home")
    if eh:
        out["ELAN_HOME"] = eh
        b = str(elan_bin(Path(eh)))
        parts = [p for p in out.get("PATH", "").split(os.pathsep) if p and p != b]
        out["PATH"] = os.pathsep.join([b, *parts])
    return out


# ---------------------------------------------------------------------------------------------- manifest

def make_manifest(lean_dir: Path) -> dict[str, object]:
    """sha256 of every file of a Lean project the setup copies: the .lean sources (outside .lake) and PROJECT_FILES."""
    files: dict[str, str] = {}
    for p in sorted(lean_dir.rglob("*.lean")):
        rel = p.relative_to(lean_dir)
        if rel.parts[0].startswith("."):
            continue
        files["lean/" + rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in PROJECT_FILES:
        files["lean/" + name] = hashlib.sha256((lean_dir / name).read_bytes()).hexdigest()
    toolchain = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    return {"schema": MANIFEST_SCHEMA, "toolchain": toolchain, "files": dict(sorted(files.items()))}


def load_manifest(path: Path = MANIFEST) -> tuple[str, dict[str, str]]:
    """(toolchain, {path: sha256}) of the shipped manifest."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SetupError(f"the package's Lean manifest {path} cannot be read: {e}") from e
    d = cast("dict[str, object]", raw) if isinstance(raw, dict) else {}
    if d.get("schema") != MANIFEST_SCHEMA:
        raise SetupError(f"{path} is not a {MANIFEST_SCHEMA} manifest")
    toolchain, files = d.get("toolchain"), d.get("files")
    if not isinstance(toolchain, str) or not isinstance(files, dict) or not files:
        raise SetupError(f"{path} lacks the toolchain or the file list")
    return toolchain, {str(k): str(v) for k, v in cast("dict[object, object]", files).items()}


def pin() -> str:
    """The toolchain's version, as a workspace's [tool.lean] pin names it (v4.35.0)."""
    toolchain, _ = load_manifest()
    return toolchain.rsplit(":", 1)[-1]


def verify_source(src_root: Path, files: Mapping[str, str]) -> list[str]:
    """Every manifest file under `src_root` (the folder holding lean/), with its sha256; the problems, if any."""
    problems: list[str] = []
    for rel, want in files.items():
        p = src_root / rel
        if not p.is_file():
            problems.append(f"{R_MANIFEST}: {rel} is missing")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            problems.append(f"{R_MANIFEST}: {rel} has sha256 {got[:16]}..., the manifest {want[:16]}...")
    return problems


def _project_root(d: Path) -> Path | None:
    """The folder holding lean/lean-toolchain at or one or two levels below `d` (a clone, its custodes/, or an
    extracted release archive with its one top-level folder)."""
    for cand in (d, d / "custodes", *sorted(x for x in d.glob("*") if x.is_dir()),
                 *sorted(x / "custodes" for x in d.glob("*") if x.is_dir())):
        if (cand / "lean" / "lean-toolchain").is_file():
            return cand
    return None


def _extract(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    dest = into.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if not (dest / n).resolve().is_relative_to(dest):
                    raise SetupError(f"{archive.name}: member {n!r} would land outside the extraction folder")
            z.extractall(dest)
        return
    try:
        with tarfile.open(archive) as t:
            # links are never part of the manifest: only plain files and folders are extracted
            members = [m for m in t.getmembers() if m.isfile() or m.isdir()]
            for m in members:
                if not (dest / m.name).resolve().is_relative_to(dest):
                    raise SetupError(f"{archive.name}: member {m.name!r} would land outside the extraction folder")
            for m in members:
                if m.isdir():
                    (dest / m.name).mkdir(parents=True, exist_ok=True)
                    continue
                f = t.extractfile(m)
                if f is None:
                    continue
                out = dest / m.name
                out.parent.mkdir(parents=True, exist_ok=True)
                with f, out.open("wb") as w:
                    shutil.copyfileobj(f, w)
    except tarfile.TarError as e:
        raise SetupError(f"{archive}: not a tar or zip archive ({e})") from e


Download = Callable[[str, Path], None]


def download(url: str, dest: Path) -> None:
    try:
        with urllib.request.urlopen(url, timeout=120) as r, dest.open("wb") as f:   # noqa: S310 (https only)
            shutil.copyfileobj(r, f)
    except OSError as e:
        raise SetupError(f"download of {url} failed: {e}") from e


def check_elan_installer(script: Path) -> None:
    """Refuse (and delete) a downloaded elan installer whose sha256 is not ELAN_INIT_SHA256; it never runs."""
    got = hashlib.sha256(script.read_bytes()).hexdigest()
    if got != ELAN_INIT_SHA256:
        script.unlink(missing_ok=True)
        raise SetupError(f"step 2: the elan installer from {ELAN_INIT_URL} has sha256 {got}, expected "
                         f"{ELAN_INIT_SHA256}; refusing to run it")


def package_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("custodiet-scientiam")
    except Exception:   # running from a source checkout, not an installed distribution
        return None


def fetch_project(source: str | None, work: Path, get: Download = download) -> Path:
    """The folder holding lean/ for `source`: a directory (a clone), an archive file, a URL, or by default the
    release archive of this installed version."""
    if source is None:
        v = package_version()
        if v is None:
            raise SetupError("no installed version of custodiet-scientiam to fetch the Lean project for; pass --source "
                             "(a clone, a release archive or its URL)")
        source = ARCHIVE_URL.format(version=v)
    if source.startswith(("https://", "http://")):
        if not source.startswith("https://"):
            raise SetupError(f"{source}: only https URLs are fetched")
        arc = work / "source.archive"
        get(source, arc)
        _extract(arc, work / "src")
        found = _project_root(work / "src")
    else:
        p = Path(source).expanduser()
        if p.is_dir():
            found = _project_root(p)
        elif p.is_file():
            _extract(p, work / "src")
            found = _project_root(work / "src")
        else:
            raise SetupError(f"--source {source}: no such folder, archive or URL")
    if found is None:
        raise SetupError(f"{source} holds no Lean project (no lean/lean-toolchain found)")
    return found


# ----------------------------------------------------------------------------------------------- the setup

Run = Callable[[Sequence[str], Path, Mapping[str, str]], tuple[int, str]]


def run_cmd(argv: Sequence[str], cwd: Path, env: Mapping[str, str]) -> tuple[int, str]:
    """Run one setup command, streaming its output; (exit code, its last 20 lines)."""
    tail: list[str] = []
    try:
        p = subprocess.Popen(list(argv), cwd=cwd, env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace")
    except OSError as e:
        return 127, f"cannot run {argv[0]}: {e}"
    assert p.stdout is not None
    for line in p.stdout:
        print("    " + line.rstrip(), flush=True)
        tail = (tail + [line.rstrip()])[-20:]
    return p.wait(), "\n".join(tail)


@dataclass
class Plan:
    home: Path
    source: str | None
    build: bool = True
    dry_run: bool = False


def _env_for(elan_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["ELAN_HOME"] = str(elan_home)
    env["PATH"] = os.pathsep.join([str(elan_bin(elan_home)), env.get("PATH", "")])
    return env


def _link_package(root: Path) -> None:
    """root/python/custodes_cert -> this installed package, so `python3 -m custodes_cert.run` with
    PYTHONPATH=root/python (how the Rust kernel backend starts it) finds the package in any Python 3.10+."""
    pkg = Path(__file__).resolve().parent
    dest = root / "python" / "custodes_cert"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.is_file():
        dest.unlink()
    elif dest.is_dir():
        shutil.rmtree(dest)
    try:
        dest.symlink_to(pkg, target_is_directory=True)
    except OSError:   # no symlinks (Windows without the privilege): a copy, refreshed on every setup
        shutil.copytree(pkg, dest, ignore=shutil.ignore_patterns("__pycache__"))


def setup(plan: Plan, *, run: Run = run_cmd, get: Download = download, say: Callable[[str], None] = print) -> int:
    """Run the seven steps; 0 ready, 2 a step failed (its name and why printed). Raises nothing."""
    toolchain, files = load_manifest()
    h = plan.home
    root, elan_home = kernel_root(h), h / "elan"
    n = 7
    say(f"custodiet setup lean: Lean {toolchain} and the Custodes library into {h}")
    if plan.dry_run:
        for line in (f"[1/{n}] the Lean project from {plan.source or 'the release archive of this version'}, "
                     f"{len(files)} files checked against the manifest, into {root / 'lean'}",
                     f"[2/{n}] elan into {elan_home} (from {ELAN_INIT_URL}) unless already there",
                     f"[3/{n}] elan toolchain install {toolchain}",
                     f"[4/{n}] lake exe cache get (the Mathlib build cache)",
                     f"[5/{n}] lake build Custodes" + ("" if plan.build else " (skipped: --no-build)"),
                     f"[6/{n}] link {root / 'python' / 'custodes_cert'} to this package",
                     f"[7/{n}] write {root / MARKER}"):
            say(line)
        return 0
    try:
        root.mkdir(parents=True, exist_ok=True)
        if (root / MARKER).exists():
            (root / MARKER).unlink()   # not ready until every step below succeeds again
        say(f"[1/{n}] the Lean project ({len(files)} files, each checked against the manifest)")
        with tempfile.TemporaryDirectory(prefix="custodiet-lean-src-") as td:
            src = fetch_project(plan.source, Path(td), get)
            problems = verify_source(src, files)
            if problems:
                raise SetupError("step 1: " + "; ".join(problems[:5])
                                 + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""))
            for rel in files:
                d = root / rel
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / rel, d)
        lean_dir = root / "lean"
        env = _env_for(elan_home)
        elan = elan_bin(elan_home) / ("elan.exe" if os.name == "nt" else "elan")
        say(f"[2/{n}] elan in {elan_home}")
        if not elan.is_file():
            if os.name == "nt":
                raise SetupError("step 2: installing elan on Windows is not automated in this release; install elan "
                                 "(https://github.com/leanprover/elan), set CUSTODIET_LEAN_HOME so that elan/ under "
                                 "it is that ELAN_HOME, and rerun; or run custodiet in WSL")
            elan_home.mkdir(parents=True, exist_ok=True)
            script = h / "elan-init.sh"
            get(ELAN_INIT_URL, script)
            check_elan_installer(script)
            code, tail = run(["sh", str(script), "-y", "--no-modify-path", "--default-toolchain", "none"], h, env)
            if code != 0 or not elan.is_file():
                raise SetupError(f"step 2: the elan installer exited {code}: {tail[-400:]}")
        steps: list[tuple[int, str, list[str]]] = [
            (3, "toolchain", [str(elan), "toolchain", "install", toolchain]),
            (4, "Mathlib cache", ["lake", "exe", "cache", "get"])]
        if plan.build:
            steps.append((5, "lake build Custodes", ["lake", "build", "Custodes"]))
        for k, what, argv in steps:
            say(f"[{k}/{n}] {what}: {' '.join(argv)}")
            code, tail = run(argv, lean_dir, env)
            if code != 0:
                raise SetupError(f"step {k} ({what}) exited {code}: {tail[-600:]}")
        if not plan.build:
            say(f"[5/{n}] lake build Custodes: skipped (--no-build); the kernel layer stays unavailable until it runs")
        say(f"[6/{n}] the package link")
        _link_package(root)
        say(f"[7/{n}] the marker")
        _write_marker(root, {"schema": MARKER_SCHEMA, "version": package_version() or "source",
                             "toolchain": toolchain, "elan_home": str(elan_home),
                             "state": "ready" if plan.build else "not built"})
    except SetupError as e:
        say(f"custodiet setup lean: FAILED at {e}")
        return 2
    except OSError as e:
        say(f"custodiet setup lean: FAILED: {e}")
        return 2
    say(f"custodiet setup lean: ready. Lean steps of a workspace now run; `custodiet selftest --kernel` uses {root}")
    return 0


def status(h: Path | None = None) -> tuple[bool, str]:
    """(ready, what it found or exactly what is missing). The [tool.lean] probe of a workspace."""
    hh = h if h is not None else home()
    root = kernel_root(hh)
    if not (root / MARKER).is_file():
        return False, f"Lean is not set up in {hh} (no {MARKER}); run `{SETUP_LINE}`"
    m = read_marker(root)
    if m.get("schema") != MARKER_SCHEMA:
        return False, f"{root / MARKER} is not a {MARKER_SCHEMA} marker; rerun `{SETUP_LINE}`"
    if m.get("state") != "ready":
        return False, f"the Lean setup in {hh} is {m.get('state', 'incomplete')!r}; rerun `{SETUP_LINE}`"
    lake = elan_bin(Path(m.get("elan_home", ""))) / ("lake.exe" if os.name == "nt" else "lake")
    if not lake.is_file():
        return False, f"{lake} is missing; rerun `{SETUP_LINE}`"
    if not (root / "lean" / ".lake" / "build").is_dir():
        return False, f"the Custodes library in {root / 'lean'} is not built; rerun `{SETUP_LINE}`"
    return True, f"{m.get('toolchain', '?')} ready at {root}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet setup", description="Set up the pinned Lean and the Custodes "
                                 f"library for this install, into ${HOME_ENV} (default ~/.cache/custodiet/lean).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("lean", help="elan, the pinned toolchain, the Mathlib cache and the Custodes library")
    s.add_argument("--source", help="the Lean project: a clone, a release archive or its https URL (default: the "
                                    "release archive of this version on GitHub)")
    s.add_argument("--no-build", action="store_true", help="stop before `lake build Custodes`")
    s.add_argument("--dry-run", action="store_true", help="print the steps and change nothing")
    sub.add_parser("status", help="exit 0 when the Lean set up here is ready, else 1 with what is missing")
    m = sub.add_parser("manifest", help="maintainers: write the manifest of a Lean project")
    m.add_argument("--lean", required=True, help="the lean/ folder of a checkout")
    m.add_argument("--out", default=str(MANIFEST))
    a = ap.parse_args(argv)
    if a.cmd == "status":
        ok, why = status()
        print(why)
        return 0 if ok else 1
    if a.cmd == "manifest":
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(make_manifest(Path(a.lean)), indent=1) + "\n")
        print(f"wrote {out}")
        return 0
    return setup(Plan(home=home(), source=a.source, build=not a.no_build, dry_run=a.dry_run))


if __name__ == "__main__":
    sys.exit(main())
