"""Guard: the user-facing documents are current for a deployed version.

    python tools/release_docs_check.py --version 0.1.8.1 [--base HEAD]

Exit 0 when every check passes, 1 otherwise (each failure printed), 2 on a setup error. Checks:
- docs/status/docs_version.txt holds the version;
- README.md and ELI15.md mention the version;
- the current FM 3-21.LEAN and novelty review editions (highest revision / version present as Markdown) are
  listed in docs/manual/README.md, and their index row names the deployed version as their release. When the
  current edition's row already names the deployed version (its release edition exists), no new edition is
  required; when the row names an earlier version, a new edition is required;
- a current edition that is not yet registered as released mentions the version and carries no DRAFT stamp or
  "pending audits and checks" (a registered released edition is frozen and is not re-read for those);
- no file of a released edition (docs/manual/errata/released.toml: its source folder, outputs, errata manifest,
  pre-errata copy, moved files) differs from the base commit (default HEAD) in the working tree. Released
  editions are corrected only through the errata SOP (docs/ERRATA_SOP.md), never by the release docs update.
Used by .github/workflows/custodes-release-docs.yml after the automated update, and runnable by hand.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs" / "manual"
REGISTRY = Path("docs") / "manual" / "errata" / "released.toml"


class SetupError(Exception):
    """The registry or the git baseline cannot be read."""


if sys.version_info >= (3, 11):
    import tomllib

    def parse_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # pragma: no cover
    def parse_toml(text: str) -> dict[str, Any]:
        raise SetupError("tools/release_docs_check.py needs Python 3.11+ to read TOML")


def _latest(pattern: str, key: str) -> Path | None:
    found: list[tuple[tuple[int, ...], Path]] = []
    for p in MANUAL.glob(pattern):
        m = re.search(key, p.name)
        if m:
            found.append((tuple(int(x) for x in m.group(1).split(".")), p))
    return max(found)[1] if found else None


def names_version(text: str, version: str) -> bool:
    """True when `text` names `version` exactly: 0.1.8 does not match inside 0.1.8.1, nor 0.1.8.1 inside 0.1.8.10."""
    return re.search(r"(?<![\d.])v?" + re.escape(version) + r"(?!\.?\d)", text) is not None


def index_row(index: str, filename: str) -> str | None:
    """The table row of docs/manual/README.md that links `filename`, or None."""
    for line in index.splitlines():
        if line.lstrip().startswith("|") and f"({filename})" in line:
            return line
    return None


def row_release(row: str, version: str) -> bool:
    """The index row's Status cell names `version` exactly: "current release edition (v0.1.8, ...)" or
    "current edition, v0.1.8.1, ..." names the edition's release; a version elsewhere in the row does not."""
    cells = row.strip().strip("|").split("|")
    return len(cells) >= 3 and names_version(cells[2], version)


def load_registry(root: Path) -> list[dict[str, Any]]:
    p = root / REGISTRY
    if not p.is_file():
        return []
    eds: object = parse_toml(p.read_text(encoding="utf-8")).get("edition", [])
    if not isinstance(eds, list):
        raise SetupError(f"{REGISTRY}: [[edition]] is not a list")
    return [cast("dict[str, Any]", e) for e in cast("list[object]", eds) if isinstance(e, dict)]


def protected(ed: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(folder prefixes, file globs) of one released edition, relative to custodes/."""
    dirs = [str(ed[k]).rstrip("/") + "/" for k in ("src", "pre_errata") if ed.get(k)]
    paper = ed.get("paper")
    if paper and ed.get("errata"):
        dirs.append(f"docs/manual/errata/{paper}/")
    globs = [str(g) for g in ed.get("outputs", [])]
    if ed.get("errata"):
        globs.append(str(ed["errata"]))
    for pair in ed.get("moved", []) + ed.get("pre_errata_files", []):
        globs.append(str(pair[1]))
    return dirs, globs


def released_violations(changed: list[str], registry: list[dict[str, Any]]) -> list[str]:
    """Changed paths (relative to custodes/) that belong to a released edition."""
    out: list[str] = []
    for path in sorted(set(changed)):
        for ed in registry:
            dirs, globs = protected(ed)
            if any(path.startswith(d) for d in dirs) or any(fnmatch.fnmatchcase(path, g) for g in globs):
                out.append(f"{path} belongs to the released edition {ed.get('title', ed.get('paper'))}; released"
                           " editions are never edited, corrections go through the errata SOP (docs/ERRATA_SOP.md)")
                break
    return out


def changed_files(root: Path, base: str) -> list[str]:
    """Paths under `root` (relative to it) that differ from `base` in the working tree, untracked files included."""
    def git(*args: str) -> list[str]:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        if r.returncode != 0:
            raise SetupError(f"git {' '.join(args)}: {r.stderr.strip()}")
        return [ln for ln in r.stdout.splitlines() if ln]
    return git("diff", "--name-only", "--relative", base, "--", ".") + git(
        "ls-files", "--others", "--exclude-standard", "--", ".")


def problems(version: str, root: Path = ROOT, changed: list[str] | None = None, base: str = "HEAD") -> list[str]:
    out: list[str] = []
    vfile = root / "docs" / "status" / "docs_version.txt"
    if not vfile.is_file() or vfile.read_text(encoding="utf-8").strip() != version:
        out.append(f"{vfile.relative_to(root)} does not hold {version}")
    for rel in ("README.md", "ELI15.md"):
        p = root / rel
        if not p.is_file() or not names_version(p.read_text(encoding="utf-8"), version):
            out.append(f"{rel} does not mention {version}")
    registry = load_registry(root)
    released_names = {Path(str(g)).name for ed in registry for g in ed.get("outputs", [])}
    fm = _latest("FM_3-21_LEAN_rev*.md", r"rev(\d+)\.md$")
    nv = _latest("custodiet_novelty_review_v*.md", r"_v(\d+(?:\.\d+)*)\.md$")
    index = (MANUAL / "README.md").read_text(encoding="utf-8") if (MANUAL / "README.md").is_file() else ""
    editions: list[tuple[str, Path | None]] = [("FM 3-21.LEAN", fm), ("novelty review", nv)]
    for label, ed in editions:
        if ed is None:
            out.append(f"no {label} Markdown edition found")
            continue
        row = index_row(index, ed.name)
        if row is None:
            out.append(f"docs/manual/README.md does not list {ed.name}")
        elif not row_release(row, version):
            out.append(f"{ed.name} (current {label}) is not the release edition of {version} in docs/manual/README.md;"
                       f" a new {label} edition for {version} is required")
        if ed.name in released_names:
            continue  # released and frozen: the errata SOP governs its text
        text = ed.read_text(encoding="utf-8")
        if not names_version(text, version):
            out.append(f"{ed.name} (current {label}) does not mention {version}")
        if re.search(r"pending audits and checks|\bDRAFT\b", text):
            out.append(f"{ed.name} (current {label}) still carries a DRAFT stamp")
    if changed is None:
        changed = changed_files(root, base)
    out += released_violations(changed, registry)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--base", default="HEAD", help="commit the working tree is compared with (default HEAD)")
    a = ap.parse_args(argv)
    try:
        bad = problems(a.version, base=a.base)
    except SetupError as e:
        print(f"ERROR release docs: {e}")
        return 2
    for b in bad:
        print(f"FAIL  release docs: {b}")
    print(f"release docs {a.version}: {'current' if not bad else f'{len(bad)} problem(s)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
