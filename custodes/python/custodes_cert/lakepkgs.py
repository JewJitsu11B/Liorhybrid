"""One shared, read-only copy of a Lean project's dependencies per machine (owner, 2026-12-19: "I only need 1
lean build for the entire repo").

    python3 -m custodes_cert.lakepkgs key PROJECT            # the dependency key of a Lake project
    python3 -m custodes_cert.lakepkgs status PROJECT         # where its packages live; exit 0 when ready
    python3 -m custodes_cert.lakepkgs ensure PROJECT [--seed OTHER_PROJECT] [-- POPULATE_COMMAND...]

What is shared and what is not. A Lake project keeps its dependencies (Mathlib, Physlib, batteries, ...), each
with its own `.lake/build`, under `.lake/packages`, and its own modules under `.lake/build`. Only the first is
shared: `PROJECT/.lake/packages` becomes a symbolic link to `BASE/<key>`. The project's own `.lake/build` stays
in the worktree, so every worktree still builds its own modules and never writes into another's.

Mechanism: a link at Lake's default packagesDir, not a changed packagesDir. Lake 4.35 accepts an absolute
`packagesDir`, but (1) lakefile.toml is static, so it cannot hold a per-user home path or a computed key; (2)
Lake records packagesDir in lake-manifest.json and materializes dependencies from the manifest's value, so a
new value needs `lake update` (which updates every dependency) and then renames the old folder to the new one
(Lake/Load/Resolve.lean), and the committed manifest would carry one machine's home path; (3) a lakefile.lean
reading the environment is cached in .lake/lakefile.olean, keyed on the file and `-K` options, not on the
environment, so a changed variable would be ignored silently. The link leaves the lakefile and the manifest
byte-identical, so the G7 pins, the audit key (gates/common.py, by path relative to .lake/packages) and the G3
keys (by module name and content) do not change.

The key (first 16 hex digits of a sha256): the bytes of lake-manifest.json, lean-toolchain, `lake --version`,
the platform and machine, the lakefile settings that can change dependency output (every [[require]] table with
its options, and the package-level BUILD_SETTINGS), and, for each `path` requirement, the key of the Lake project
it points into (physcheck reads Mathlib from ../lean's packages, so its Physlib build is only valid with those).
A change to any of them is a new folder; an existing folder is never rewritten.

Where: $CUSTODES_LAKE_PACKAGES, default ~/.cache/custodes/lake-packages. Set to the empty string, nothing is
shared: Lake uses the in-tree .lake/packages (CI, pip installs without a home cache); `ensure` then removes a
link left there (the link only, never a folder).

Concurrency. A keyed folder is populated once, under an exclusive lock on BASE/<key>.lock, and marked ready
(BASE/<key>/.custodes-ready.json) only after the populating command succeeded and every package is at its
manifest revision. Then it is frozen: every folder and every file with a single link loses its write bits, so a
later `lake build`, `lake update` or `git checkout` that tries to write there fails instead of changing the
bytes another worktree is reading. Files that still share an inode with another checkout (a seed made with
hard links) keep their mode, because changing it would change that checkout too; their folders are frozen, so
no entry can be added, removed or renamed. Readers take no lock: they use a folder only once it is ready.

Population: `--seed OTHER_PROJECT` hard-links OTHER_PROJECT/.lake/packages (`cp -al`, no rebuild) after checking
that OTHER_PROJECT has the same key; otherwise POPULATE_COMMAND (default `lake build`) runs in PROJECT with the
link in place. A project whose .lake/packages is a real folder is left alone (`status` says how to migrate it).

Standard library only; Python 3.11 or newer (tomllib)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ENV = "CUSTODES_LAKE_PACKAGES"
READY = ".custodes-ready.json"
SCHEMA = "custodes.lakepkgs/1"
KEY_LEN = 16
# package-level lakefile settings that can change what a dependency's build produces or which revision it is at
BUILD_SETTINGS = ("leanOptions", "moreLeanArgs", "weakLeanArgs", "moreServerOptions", "moreGlobalServerArgs",
                  "moreLinkArgs", "weakLinkArgs", "buildType", "backend", "platformIndependent",
                  "precompileModules", "packagesDir", "buildArchive", "preferReleaseBuild")
DEFAULT_POPULATE = ("lake", "build")

Say = Callable[[str], None]


class LakePkgsError(Exception):
    """The shared packages could not be keyed, populated or linked; str() says why."""


def base_dir(env: Mapping[str, str] | None = None) -> Path | None:
    """The folder that holds the keyed package folders, or None when sharing is off ($CUSTODES_LAKE_PACKAGES="")."""
    e = os.environ if env is None else env
    v = e.get(ENV)
    if v is None:
        return Path.home() / ".cache" / "custodes" / "lake-packages"
    return Path(v).expanduser() if v.strip() else None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


if sys.version_info >= (3, 11):
    import tomllib

    def _toml(path: Path) -> dict[str, Any]:
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise LakePkgsError(f"{path}: {e}") from e
else:
    def _toml(path: Path) -> dict[str, Any]:
        raise LakePkgsError(f"reading {path} needs Python 3.11 or newer (tomllib); this is "
                            f"Python {sys.version.split()[0]}")


def _lakefile(proj: Path) -> dict[str, Any]:
    toml = proj / "lakefile.toml"
    if toml.is_file():
        return _toml(toml)
    lean = proj / "lakefile.lean"
    if lean.is_file():   # no parser for it: the whole file is build configuration
        return {"lakefile.lean": _sha(lean.read_bytes())}
    raise LakePkgsError(f"{proj} has no lakefile.toml or lakefile.lean")


def lake_version(proj: Path) -> str:
    """`lake --version` as the project's toolchain runs it (elan picks it from lean-toolchain); "absent" if none."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path.home() / ".elan" / "bin"), env.get("PATH", "")])
    try:
        r = subprocess.run(["lake", "--version"], cwd=proj, env=env, capture_output=True, text=True, timeout=600,
                           check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "absent"
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "absent"


def enclosing_project(p: Path) -> Path | None:
    """The Lake project a path requirement points into: below any `.lake` part, the nearest folder holding
    lake-manifest.json and lean-toolchain."""
    parts = p.parts
    if ".lake" in parts:
        p = Path(*parts[:parts.index(".lake")])
    for d in (p, *p.parents):
        if (d / "lake-manifest.json").is_file() and (d / "lean-toolchain").is_file():
            return d
    return None


def key_material(proj: Path, lake: Callable[[Path], str] = lake_version,
                 _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Everything the key covers, as a JSON-able mapping."""
    proj = Path(os.path.normpath(proj.absolute()))
    if proj in _seen:
        raise LakePkgsError(f"path requirements form a cycle through {proj}")
    for f in ("lake-manifest.json", "lean-toolchain"):
        if not (proj / f).is_file():
            raise LakePkgsError(f"{proj} has no {f}")
    cfg = _lakefile(proj)
    requires: list[dict[str, Any]] = list(cfg.get("require", []))
    path_deps: dict[str, str] = {}
    for req in requires:
        rel = req.get("path")
        if isinstance(rel, str):
            dep = enclosing_project(Path(os.path.normpath(proj / rel)))   # lexical: .lake/packages may be a link
            if dep is not None and dep != proj:
                path_deps[rel] = key(dep, lake, _seen | {proj})
    return {
        "schema": SCHEMA,
        "manifest": _sha((proj / "lake-manifest.json").read_bytes()),
        "toolchain": (proj / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "lake": lake(proj),
        "platform": f"{sys.platform}-{platform.machine()}",
        "settings": {k: cfg[k] for k in (*BUILD_SETTINGS, "lakefile.lean") if k in cfg},
        "require": requires,
        "path_deps": path_deps,
    }


def key(proj: Path, lake: Callable[[Path], str] = lake_version, _seen: frozenset[Path] = frozenset()) -> str:
    m = key_material(proj, lake, _seen)
    return _sha(json.dumps(m, sort_keys=True, separators=(",", ":"), default=str).encode())[:KEY_LEN]


def is_ready(shared: Path) -> bool:
    return (shared / READY).is_file()


def manifest_revs(proj: Path) -> dict[str, str]:
    """{package name: pinned git revision} of the packages Lake materializes into packagesDir."""
    pkgs: list[dict[str, Any]] = json.loads((proj / "lake-manifest.json").read_text(encoding="utf-8"))["packages"]
    return {str(p["name"]): str(p["rev"]) for p in pkgs if p.get("type") == "git"}


def check_revs(proj: Path, pkgs: Path) -> list[str]:
    """Problems with `pkgs` as the packages folder of `proj`: a package missing or at another revision."""
    out: list[str] = []
    for name, rev in sorted(manifest_revs(proj).items()):
        d = pkgs / name
        if not d.is_dir():
            out.append(f"{name}: missing")
            continue
        r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        head = r.stdout.strip()
        if head != rev:
            out.append(f"{name}: at {head or '?'}, manifest pins {rev}")
    return out


def _no_write(p: Path) -> None:
    os.chmod(p, stat.S_IMODE(p.lstat().st_mode) & ~0o222)


def freeze(shared: Path) -> tuple[int, int]:
    """Remove the write bits of every folder and of every single-link file below `shared` (not `shared` itself:
    the caller writes the ready marker there, then freezes it). Returns (files frozen, files left as they are
    because another checkout shares the inode)."""
    frozen = kept = 0
    for dirpath, dirnames, filenames in os.walk(shared, topdown=False, followlinks=False):
        d = Path(dirpath)
        for n in filenames:
            p = d / n
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                continue
            if st.st_nlink > 1:
                kept += 1
                continue
            _no_write(p)
            frozen += 1
        for n in dirnames:
            p = d / n
            if not p.is_symlink():
                _no_write(p)
    return frozen, kept


def _link(pk: Path, shared: Path) -> None:
    """Point pk at shared, atomically (a new link renamed over the old one)."""
    pk.parent.mkdir(parents=True, exist_ok=True)
    tmp = pk.with_name(f".packages.link.{os.getpid()}")
    if tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(shared, target_is_directory=True)
    os.replace(tmp, pk)


def _mark_ready(shared: Path, material: Mapping[str, Any], how: str, frozen: int, kept: int) -> None:
    rec = {"schema": SCHEMA, "key": shared.name, "material": material, "populated_by": how,
           "frozen_files": frozen, "files_sharing_an_inode": kept,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (shared / READY).write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


def ensure(proj: Path, *, env: Mapping[str, str] | None = None, seed: Path | None = None,
           populate: Sequence[str] = DEFAULT_POPULATE, lake: Callable[[Path], str] = lake_version,
           say: Say = print, link_only: bool = False) -> int:
    """Link proj/.lake/packages to its ready shared folder, populating that folder first if no one has
    (with `link_only`, a folder that is not ready is left alone and 3 returned: Lake then fetches in-tree).
    0 linked (or sharing off, or in-tree packages left alone); else the population's exit code.
    Raises LakePkgsError."""
    proj = Path(os.path.normpath(proj.absolute()))
    pk = proj / ".lake" / "packages"
    base = base_dir(env)
    if base is None:
        if pk.is_symlink():
            pk.unlink()
            say(f"{ENV} is empty: removed the link {pk}; Lake fetches into the project")
        else:
            say(f"{ENV} is empty: packages stay in {pk}")
        return 0
    if pk.exists() and not pk.is_symlink():
        say(f"{pk} is a folder of its own; left alone (to share: rm -rf '{pk}' && "
            f"python3 -m custodes_cert.lakepkgs ensure '{proj}')")
        return 0
    material = key_material(proj, lake)
    k = key(proj, lake)
    shared = base / k
    if not is_ready(shared) and link_only:
        say(f"{shared} is not ready; {pk} not linked")
        return 3
    if not is_ready(shared):
        import fcntl              # POSIX only; imported here so the module still imports elsewhere
        base.mkdir(parents=True, exist_ok=True)
        with open(base / f"{k}.lock", "a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                say(f"waiting for another process populating {shared}")
                fcntl.flock(lock, fcntl.LOCK_EX)
            if not is_ready(shared):
                rc = _populate(proj, pk, shared, material, seed, populate, lake, say)
                if rc != 0:
                    return rc
    if not (pk.is_symlink() and pk.readlink() == shared):
        _link(pk, shared)
    say(f"{pk} -> {shared} (ready)")
    return 0


def _populate(proj: Path, pk: Path, shared: Path, material: Mapping[str, Any], seed: Path | None,
              populate: Sequence[str], lake: Callable[[Path], str], say: Say) -> int:
    """Fill `shared` once, under the caller's lock; freeze it and mark it ready. 0 or the command's exit code."""
    if seed is not None:
        seed = Path(os.path.normpath(seed.absolute()))
        sk = key(seed, lake)
        if sk != shared.name:
            raise LakePkgsError(f"seed {seed} has key {sk}, not {shared.name}: its dependencies differ")
        src = (seed / ".lake" / "packages").resolve()
        if not src.is_dir():
            raise LakePkgsError(f"seed {seed} has no .lake/packages")
        bad = check_revs(proj, src)
        if bad:
            raise LakePkgsError(f"seed {src} is not at the manifest revisions: {'; '.join(bad)}")
        if shared.is_dir() and not any(shared.iterdir()):
            shared.rmdir()            # an empty, unready folder holds nothing to lose
        if shared.exists():
            raise LakePkgsError(f"{shared} exists but is not ready (an interrupted population); remove it first "
                                f"(chmod -R u+w '{shared}' && rm -rf '{shared}')")
        tmp = shared.with_name(f"{shared.name}.seed.{os.getpid()}")
        say(f"seeding {shared} from {src} by hard links (no rebuild)")
        r = subprocess.run(["cp", "-al", str(src), str(tmp)], capture_output=True, text=True, check=False)
        if r.returncode != 0:
            shutil.rmtree(tmp, ignore_errors=True)
            raise LakePkgsError(f"cp -al {src} {tmp} failed: {r.stderr.strip()}")
        os.rename(tmp, shared)
        how = f"seed: hard links from {src}"
    else:
        shared.mkdir(parents=True, exist_ok=True)
        _link(pk, shared)
        say(f"populating {shared}: {' '.join(populate)} in {proj}")
        r2 = subprocess.run(list(populate), cwd=proj, check=False)
        if r2.returncode != 0:
            say(f"population failed (exit {r2.returncode}); {shared} is not marked ready, a rerun continues it")
            return r2.returncode or 1
        how = f"command: {' '.join(populate)} in {proj}"
    bad = check_revs(proj, shared)
    if bad:
        raise LakePkgsError(f"{shared} is not at the manifest revisions after population: {'; '.join(bad)}")
    frozen, kept = freeze(shared)
    _mark_ready(shared, material, how, frozen, kept)     # last: a folder is ready only once it is frozen
    _no_write(shared / READY)
    _no_write(shared)
    say(f"{shared} ready and read-only: {frozen} files frozen, {kept} share an inode with another checkout "
        f"(their folders are frozen)")
    return 0


def status(proj: Path, *, env: Mapping[str, str] | None = None, lake: Callable[[Path], str] = lake_version,
           say: Say = print) -> int:
    proj = Path(os.path.normpath(proj.absolute()))
    pk = proj / ".lake" / "packages"
    base = base_dir(env)
    if base is None:
        say(f"sharing off ({ENV} is empty); packages in {pk}")
        return 0 if pk.is_dir() and not pk.is_symlink() else 1
    shared = base / key(proj, lake)
    linked = pk.is_symlink() and pk.readlink() == shared
    say(f"key {shared.name}; shared folder {shared} {'ready' if is_ready(shared) else 'not ready'}; "
        f"{pk} {'links to it' if linked else ('is a folder of its own' if pk.is_dir() and not pk.is_symlink() else 'does not link to it')}")
    return 0 if linked and is_ready(shared) else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m custodes_cert.lakepkgs",
                                 description="one shared, read-only Lake packages folder per dependency key")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("key", "status", "ensure"):
        p = sub.add_parser(name)
        p.add_argument("project", help="the Lake project folder (holds lakefile.toml and lake-manifest.json)")
        if name == "ensure":
            p.add_argument("--seed", help="a project with the same key whose .lake/packages is hard-linked in")
    args = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in args:          # everything after `--` is the populate command
        i = args.index("--")
        args, cmd = args[:i], args[i + 1:]
    a = ap.parse_args(args)
    proj = Path(a.project)
    try:
        if a.cmd == "key":
            print(key(proj))
            return 0
        if a.cmd == "status":
            return status(proj)
        return ensure(proj, seed=Path(a.seed) if a.seed else None, populate=tuple(cmd) or DEFAULT_POPULATE)
    except (LakePkgsError, OSError) as e:
        print(f"lakepkgs: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
