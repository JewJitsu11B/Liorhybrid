"""Tree hash of a checkout (v0.1.8 step 4 receipts; step 6 sandbox).

The tree hash is the sha256 of the canonical JSON list of [path, sha256 of the file's bytes] for every file git
would consider part of the tree: tracked files and untracked files that are not ignored
(`git ls-files -co --exclude-standard`), sorted by path, minus the paths under `exclude`. A file listed by git
but deleted from disk counts as [path, "absent"], so a deletion changes the hash. Paths are POSIX and relative to
`root`, which must be a git work tree (the top level or a folder inside one).

Standard library only."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path, PurePosixPath

from .schema import canonical

ABSENT = "absent"


class TreeHashError(RuntimeError):
    pass


def _files(root: Path) -> list[str]:
    try:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
                           capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise TreeHashError(f"git ls-files failed in {root}: {e}") from e
    if r.returncode != 0:
        raise TreeHashError(f"git ls-files failed in {root}: {r.stderr.decode(errors='replace').strip()}")
    return sorted({p for p in r.stdout.decode("utf-8", errors="surrogateescape").split("\0") if p})


def _excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    parts = PurePosixPath(rel).parts
    for x in exclude:
        xp = PurePosixPath(x.rstrip("/")).parts
        if parts[:len(xp)] == xp:
            return True
    return False


def entries(root: Path, exclude: tuple[str, ...] = ()) -> list[list[str]]:
    """[[path, sha256 or "absent"], ...] sorted by path; `exclude` holds path prefixes (folders or files)."""
    root = root.resolve()
    out: list[list[str]] = []
    for rel in _files(root):
        if _excluded(rel, exclude):
            continue
        p = root / rel
        if p.is_symlink():
            digest = "symlink:" + hashlib.sha256(str(p.readlink()).encode()).hexdigest()
        elif p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
        else:
            digest = ABSENT
        out.append([rel, digest])
    return out


def tree_hash(root: Path, exclude: tuple[str, ...] = ()) -> str:
    return hashlib.sha256(canonical(entries(root, exclude)).encode()).hexdigest()


def diff(before: list[list[str]], after: list[list[str]]) -> list[str]:
    """Paths added, removed or changed between two `entries` lists, sorted."""
    a, b = dict((p, d) for p, d in before), dict((p, d) for p, d in after)
    return sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p))
