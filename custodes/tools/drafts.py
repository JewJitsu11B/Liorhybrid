"""Draft documents: file every DRAFT-stamped PDF under docs/drafts/<group>/ and keep the record honest.

    python tools/drafts.py register <pdf> --group <g> [--source <tex>] [--version <v>] [--stem <s>] [--subdir <d>]
    python tools/drafts.py register-built <tex> [--pdf <pdf>] [--version <v>]
    python tools/drafts.py check

A draft is a document that carries the DRAFT stamp ("DRAFT, pending audits and checks", or for machine-reviewed
papers "DRAFT: machine review, pending author review"). Groups are declared once, in docs/drafts/groups.toml;
the record is docs/drafts/MANIFEST.toml. Git only: nothing here publishes anywhere else.

register      copies <pdf> to docs/drafts/<folder>/[<subdir>/]<stem>_<version or date>.pdf and records path, group,
              source, version, date and sha256. Registering a sha256 that is already recorded is a no-op. A new
              version of the same stem (same group and subdir) is added beside the old one, and the old entry is
              marked superseded. A filed draft is never overwritten: drafts are superseded, not edited. Without
              --version the version is the date (Arizona time); a second, different build on the same day gets
              <date>-2, <date>-3, and so on.
register-built
              the post-build step of the build recipes (tools/tex2md.py, docs/explainer/build.sh, and the
              repository's docs/paper_standard/run_battery.sh). When <tex> carries the DRAFT stamp, its built PDF
              (default: <tex> with .pdf) is registered in the group whose `sources` patterns match <tex>. An
              unstamped source is a no-op, so released editions pass through untouched.
check         (pre-commit and CI) fails when
              - a stamped source's built PDF sits outside docs/drafts/ and is not registered;
              - a registered draft's sha256 does not match the manifest;
              - a source listed as released in docs/manual/errata/released.toml carries the DRAFT stamp;
              - the manifest names a file that does not exist;
              - a stamped draft that loads the docstatus package (document housekeeping,
                docs/plans/DOC_HOUSEKEEPING.md) has an `unknown`, unevidenced or evidence-contradicted status in
                docs/manual/status.toml, or a lint error in its source folder (MST, em dash, emoji, second
                person, quote altered; style variants are warnings and never fail).

The stamp is read from the LaTeX source, not from the PDF (pdftotext cannot read draftwatermark text). A source
is stamped when, outside comments, it loads draftwatermark and sets a watermark text containing DRAFT
(\\SetWatermarkText{...} or the package option text=...), or draws an eso-pic overlay (\\AddToShipoutPicture...)
whose text contains DRAFT, the construction tools/errata.py uses for its ERRATA stamp. The word DRAFT in running
text is not a stamp. A stamped source's built PDF is <source>.pdf beside it, plus the `pdf` of any
tools/tex2md.toml recipe built from it.

Paths in the manifest and in groups.toml are relative to the project root (the directory holding docs/drafts/);
a source outside it is recorded with a leading ../.

Exit codes: 0 done or check passed, 1 refused or check failed (each failure printed), 2 setup error.
Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = Path("docs") / "drafts"
GROUPS = DRAFTS / "groups.toml"
MANIFEST = DRAFTS / "MANIFEST.toml"
RELEASED = Path("docs") / "manual" / "errata" / "released.toml"
TEX2MD = Path("tools") / "tex2md.toml"
ARIZONA = dt.timezone(dt.timedelta(hours=-7), "MST")
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SKIP_DIRS = {".git", ".lake", "node_modules", "__pycache__", "target", ".venv", ".mypy_cache"}


class SetupError(Exception):
    """A file the tool needs is missing or malformed."""


class Refused(Exception):
    """The request would break a rule of the drafts record."""


if sys.version_info >= (3, 11):
    import tomllib

    def parse_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # pragma: no cover
    def parse_toml(text: str) -> dict[str, Any]:
        raise SetupError("tools/drafts.py needs Python 3.11+ to read TOML")


# ---------------------------------------------------------------------------------------------------- the stamp

def strip_comments(tex: str) -> str:
    """Drop LaTeX comments (an unescaped % to the end of the line)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def braced(s: str, i: int) -> str:
    """The text of the balanced {...} group that opens at s[i] (empty when s[i] is not '{')."""
    if i >= len(s) or s[i] != "{":
        return ""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
    return s[i + 1:]


DRAFT_WORD = re.compile(r"\bDRAFT\b")
PKG = re.compile(r"\\usepackage\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}")
WM_TEXT = re.compile(r"\\SetWatermarkText\s*")
OVERLAY = re.compile(r"\\AddToShipoutPicture(?:FG|BG)?\*?\s*")


def is_stamped(tex: str) -> bool:
    """True when the LaTeX source carries the DRAFT stamp (see the module docstring)."""
    s = strip_comments(tex)
    for m in PKG.finditer(s):
        if "draftwatermark" not in [p.strip() for p in m.group(2).split(",")]:
            continue
        if m.group(1) and DRAFT_WORD.search(m.group(1)):
            return True
        for w in WM_TEXT.finditer(s):
            if DRAFT_WORD.search(braced(s, w.end())):
                return True
    for o in OVERLAY.finditer(s):
        if DRAFT_WORD.search(braced(s, o.end())):
            return True
    return False


def source_is_stamped(path: Path) -> bool:
    try:
        return is_stamped(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False


# ---------------------------------------------------------------------------------------------------- the files

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(root: Path, p: Path) -> str:
    """p relative to the project root, with forward slashes (../ when outside it)."""
    return Path(os.path.relpath(p.resolve(), root.resolve())).as_posix()


def project_files(root: Path) -> list[str]:
    """Tracked and untracked-but-not-ignored files under root (git), else every file under root."""
    try:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, check=False)
    except OSError:
        r = None
    if r is not None and r.returncode == 0:
        return sorted(n for n in r.stdout.decode("utf-8", "replace").split("\0") if n and (root / n).is_file())
    out: list[str] = []
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for n in names:
            out.append(Path(os.path.relpath(Path(d) / n, root)).as_posix())
    return sorted(out)


def load_groups(root: Path) -> list[dict[str, Any]]:
    path = root / GROUPS
    if not path.is_file():
        raise SetupError(f"{GROUPS} is missing")
    groups: list[dict[str, Any]] = parse_toml(path.read_text(encoding="utf-8")).get("group", [])
    seen: set[str] = set()
    for g in groups:
        for key in ("name", "folder", "description", "sources"):
            if key not in g:
                raise SetupError(f"{GROUPS}: a [[group]] has no `{key}`")
        if not SAFE.match(str(g["name"])) or not SAFE.match(str(g["folder"])):
            raise SetupError(f"{GROUPS}: group {g['name']!r}: name and folder must be plain names")
        if g["name"] in seen:
            raise SetupError(f"{GROUPS}: group {g['name']!r} is declared twice")
        seen.add(g["name"])
    if not groups:
        raise SetupError(f"{GROUPS} declares no [[group]]")
    return groups


def load_manifest(root: Path) -> list[dict[str, Any]]:
    path = root / MANIFEST
    if not path.is_file():
        return []
    drafts: list[dict[str, Any]] = parse_toml(path.read_text(encoding="utf-8")).get("draft", [])
    for d in drafts:
        for key in ("path", "group", "version", "date", "sha256"):
            if key not in d:
                raise SetupError(f"{MANIFEST}: a [[draft]] has no `{key}`")
    return drafts


FIELDS = ("path", "group", "stem", "source", "version", "date", "sha256", "superseded_by")
HEADER = """\
# Drafts record, written by tools/drafts.py register (never by hand). One [[draft]] per filed PDF under
# docs/drafts/: path, group, the source it was built from, version, date filed (Arizona time) and sha256.
# `superseded_by` names the newer version of the same document. tools/drafts.py check (pre-commit and CI) fails
# when a filed PDF does not match its sha256 or a listed file is missing.
"""


def write_manifest(root: Path, drafts: list[dict[str, Any]]) -> None:
    out = [HEADER]
    for d in drafts:
        out.append("\n[[draft]]\n")
        for key in FIELDS:
            if key in d and d[key] != "":
                out.append(f"{key} = {json.dumps(str(d[key]))}\n")
    (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text("".join(out), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------------- register

def today() -> str:
    return dt.datetime.now(ARIZONA).date().isoformat()


def register(root: Path, pdf: Path, group: str, source: str = "", version: str = "", stem: str = "",
             subdir: str = "", date: str = "") -> str:
    """File pdf under docs/drafts/<group folder>/ and record it. Returns a one-line report."""
    if not pdf.is_file():
        raise SetupError(f"{pdf}: no such PDF")
    groups = {g["name"]: g for g in load_groups(root)}
    if group not in groups:
        raise SetupError(f"group {group!r} is not declared in {GROUPS} (declared: {', '.join(sorted(groups))})")
    stem = stem or pdf.stem
    date = date or today()
    for what, val in (("stem", stem), ("version", version), ("subdir", subdir)):
        if val and not SAFE.match(val):
            raise SetupError(f"{what} {val!r}: letters, digits, '.', '_' and '-' only")
    digest = sha256(pdf)
    drafts = load_manifest(root)
    for d in drafts:
        if d["sha256"] == digest:
            return f"already registered: {d['path']} (sha256 {digest[:12]}); nothing to do"
    folder = DRAFTS / str(groups[group]["folder"])
    if subdir:
        folder = folder / subdir
    listed = {d["path"] for d in drafts}
    if version:
        dest = folder / f"{stem}_{version}.pdf"
        if dest.as_posix() in listed or (root / dest).exists():
            raise Refused(f"{dest.as_posix()} is already filed with other content; drafts are superseded, not "
                          "edited: register a new --version")
    else:
        version, n = date, 1
        dest = folder / f"{stem}_{version}.pdf"
        while dest.as_posix() in listed or (root / dest).exists():
            n += 1
            version = f"{date}-{n}"
            dest = folder / f"{stem}_{version}.pdf"
    (root / dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, root / dest)
    new = dest.as_posix()
    superseded: list[str] = []
    for d in drafts:
        same = (d["group"] == group and d.get("stem") == stem
                and Path(d["path"]).parent.as_posix() == folder.as_posix())
        if same and not d.get("superseded_by"):
            d["superseded_by"] = new
            superseded.append(d["path"])
    drafts.append({"path": new, "group": group, "stem": stem, "source": source, "version": version,
                   "date": date, "sha256": digest})
    write_manifest(root, drafts)
    tail = f"; supersedes {', '.join(superseded)}" if superseded else ""
    return f"registered {new} (group {group}, version {version}, sha256 {digest[:12]}){tail}"


def group_for(root: Path, source_rel: str) -> str | None:
    for g in load_groups(root):
        if any(fnmatch.fnmatch(source_rel, str(p)) for p in g["sources"]):
            return str(g["name"])
    return None


def register_built(root: Path, tex: Path, pdf: Path | None = None, version: str = "", date: str = "") -> str:
    """Post-build step: register the built PDF of a DRAFT-stamped source; a no-op for an unstamped one."""
    if not tex.is_file():
        raise SetupError(f"{tex}: no such source")
    src = rel(root, tex)
    if not source_is_stamped(tex):
        return f"{src}: no DRAFT stamp; nothing to file"
    built = pdf or tex.with_suffix(".pdf")
    if not built.is_file():
        raise SetupError(f"{src} is stamped but its PDF {built} was not built")
    group = group_for(root, src)
    if group is None:
        raise Refused(f"{src} carries the DRAFT stamp but matches no group's `sources` in {GROUPS}; add a "
                      "pattern (or a group) there")
    return register(root, built, group, source=src, version=version, stem=built.stem, date=date)


# ---------------------------------------------------------------------------------------------------- check

def released_sources(root: Path) -> list[str]:
    """Source folders of the released editions (docs/manual/errata/released.toml `src`)."""
    path = root / RELEASED
    if not path.is_file():
        return []
    eds: list[dict[str, Any]] = parse_toml(path.read_text(encoding="utf-8")).get("edition", [])
    return sorted({str(e["src"]).rstrip("/") for e in eds if "src" in e})


def recipe_pdfs(root: Path) -> dict[str, list[str]]:
    """tools/tex2md.toml: source main file -> the PDF its recipe writes."""
    path = root / TEX2MD
    out: dict[str, list[str]] = {}
    if not path.is_file():
        return out
    for p in parse_toml(path.read_text(encoding="utf-8")).get("paper", []):
        if "src" in p and "main" in p and "pdf" in p:
            out.setdefault(f"{str(p['src']).rstrip('/')}/{p['main']}", []).append(str(p["pdf"]))
    return out


def check(root: Path) -> list[str]:
    """Every rule the drafts record breaks, one line each (empty when all hold)."""
    fails: list[str] = []
    drafts = load_manifest(root)
    load_groups(root)
    known = {d["sha256"] for d in drafts}
    drafts_prefix = DRAFTS.as_posix() + "/"

    # the manifest names a file that does not exist; a registered draft's sha256 does not match
    for d in drafts:
        p = root / d["path"]
        if not p.is_file():
            fails.append(f"{d['path']}: listed in {MANIFEST.as_posix()} but does not exist")
        elif sha256(p) != d["sha256"]:
            fails.append(f"{d['path']}: sha256 does not match {MANIFEST.as_posix()} (a filed draft was edited; "
                         "register a new version instead)")

    files = project_files(root)
    present = set(files)
    recipes = recipe_pdfs(root)
    stamped = [f for f in files if f.endswith(".tex") and source_is_stamped(root / f)]

    # a stamped source's built PDF outside docs/drafts/ that is not registered
    for src in stamped:
        built = [src[:-4] + ".pdf"] + recipes.get(src, [])
        for b in built:
            if b.startswith(drafts_prefix) or b not in present:
                continue
            if sha256(root / b) not in known:
                fails.append(f"{b}: built from the DRAFT-stamped {src} and not registered "
                             f"(python tools/drafts.py register-built {src} --pdf {b})")

    # a released source carries the DRAFT stamp
    for folder in released_sources(root):
        for src in stamped:
            if src.startswith(folder + "/"):
                fails.append(f"{src}: source of a released edition ({RELEASED.as_posix()}) carries the DRAFT stamp")

    fails.extend(housekeeping_fails(root, [s for s in stamped if adopts_housekeeping(root / s)]))
    return fails


# ---------------------------------------------------------------------------------------------------- housekeeping

DOCSTATUS_PKG = re.compile(r"\\usepackage\s*(?:\[[^\]]*\])?\s*\{[^}]*\bdocstatus\b[^}]*\}")
TOOLS = Path(__file__).resolve().parent


def adopts_housekeeping(tex: Path) -> bool:
    """A stamped draft has adopted document housekeeping when its source loads the docstatus package."""
    try:
        return DOCSTATUS_PKG.search(strip_comments(tex.read_text(encoding="utf-8", errors="replace"))) is not None
    except OSError:
        return False


def housekeeping_fails(root: Path, adopted: list[str]) -> list[str]:
    """For every adopted draft (docs/plans/DOC_HOUSEKEEPING.md): the status registry must hold no `unknown`,
    unevidenced or evidence-contradicted status (tools/docs_status.py check), and its source folder must have no
    lint error (tools/docs_lint.py --errors-only: MST, em dash, emoji, second person, quote altered). Style
    variants are warnings and never fail here."""
    fails: list[str] = []
    if not adopted:
        return fails
    r = subprocess.run([sys.executable, str(TOOLS / "docs_status.py"), "--root", str(root), "check"],
                       capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        bad = [ln[5:] for ln in r.stdout.splitlines() if ln.startswith("FAIL ")] or [r.stdout.strip()[-300:]]
        for b in bad:
            fails.append(f"status registry: {b}")
    for folder in sorted({Path(s).parent.as_posix() for s in adopted}):
        argv = [sys.executable, str(TOOLS / "docs_lint.py"), str(root / folder), "--errors-only"]
        terms = root / "docs" / "manual" / "terms.toml"
        if terms.is_file():
            argv += ["--terms", str(terms)]
        r = subprocess.run(argv, capture_output=True, text=True, errors="replace", check=False)
        if r.returncode != 0:
            bad = [ln for ln in r.stdout.splitlines() if ": ERROR " in ln] or [r.stdout.strip()[-300:]]
            for b in bad:
                fails.append(f"lint: {b.replace(str(root) + '/', '')}")
    return fails


# ---------------------------------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="project root (default: the one holding this tool)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="file a draft PDF under docs/drafts/<group>/ and record it")
    r.add_argument("pdf", type=Path)
    r.add_argument("--group", required=True)
    r.add_argument("--source", default="", help="the LaTeX source it was built from")
    r.add_argument("--version", default="", help="version label (default: the date, Arizona time)")
    r.add_argument("--stem", default="", help="file name stem (default: the PDF's own)")
    r.add_argument("--subdir", default="", help="a subfolder of the group folder, e.g. one per paper")
    r.add_argument("--date", default="", help="date filed, YYYY-MM-DD (default: today, Arizona time)")
    b = sub.add_parser("register-built", help="post-build step: register the PDF of a DRAFT-stamped source")
    b.add_argument("tex", type=Path)
    b.add_argument("--pdf", type=Path, default=None, help="the built PDF (default: <tex> with .pdf)")
    b.add_argument("--version", default="")
    b.add_argument("--date", default="")
    sub.add_parser("check", help="pre-commit and CI check of the drafts record")
    a = ap.parse_args(argv)
    root: Path = a.root.resolve()
    try:
        if a.cmd == "register":
            src: str = a.source
            if src and Path(src).exists():
                src = rel(root, Path(a.source))
            print(register(root, a.pdf, a.group, source=src, version=a.version, stem=a.stem, subdir=a.subdir,
                           date=a.date))
        elif a.cmd == "register-built":
            print(register_built(root, a.tex, a.pdf, version=a.version, date=a.date))
        else:
            fails = check(root)
            for f in fails:
                print(f"FAIL {f}")
            n = len(load_manifest(root))
            if fails:
                print(f"drafts check: {len(fails)} failure(s)")
                return 1
            print(f"drafts check: OK ({n} filed draft(s))")
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    except Refused as e:
        print(f"refused: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
