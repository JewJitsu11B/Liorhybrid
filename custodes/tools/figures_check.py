"""Check the figures of every unreleased manual edition: source, generated content, and reviewed status words.

    python tools/figures_check.py

An edition is a [[paper]] of tools/tex2md.toml whose sources are under docs/manual/src. Its figures are the figure
environments of the main file and of the files it reads; the drawing files each one reads are found, not listed.
The edition's own figures.toml, beside the drawings, records per figure label:

    source      where the drawn values and states come from (required)
    paths       files of this repository that the source names (optional); each must exist
    cited       words of the caption that name the source; without them the figure is listed, because a reader
                of the document cannot see where it comes from
    generated   for each drawing file a script writes: file, check (the command that regenerates it and compares),
                copy_of (the file the script writes, when the edition holds a copy), sha256 and needs (when the
                script reads records outside the repository: the recorded hash is compared everywhere, and the
                command runs where every path of `needs` exists)
    reviewed    the date of the last review of the figure's status words
    status      the status words that review saw

Refused: a figure without a source; a generated drawing that differs from its source; a status word ("planned",
"in progress", "not merged", "open" and the others of STATUS) in the drawing or the caption without a review of this
edition, that is, one dated from `begun` on that saw this word; an entry for a figure that is not there; a drawing
that no figure uses. Released editions (docs/manual/errata/released.toml) are not judged and never changed.

A review date says that someone compared the words with the world on that day, not that they are still true.
Exit codes: 0 all accepted, 1 refused, 2 setup error (a file missing or malformed).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.drafts import SetupError, braced, parse_toml, released_sources, strip_comments  # noqa: E402

SOURCES = "docs/manual/src/"
RECORD = "figures.toml"
SCHEMA = "custodes.figures/1"
FIELDS = {"label", "source", "paths", "cited", "generated", "reviewed", "status"}
GENERATED_FIELDS = {"file", "check", "copy_of", "sha256", "needs"}
STATUS = ("in progress", "under way", "planned", "not merged", "unmerged", "not yet", "not in force", "pending",
          "open", "on a branch", "on branches", "unreleased", "not released", "nothing built")
FIGURE = re.compile(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", re.S)
INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
LABEL = re.compile(r"\\label\{(fig:[^}]+)\}")
DRAWING = re.compile(r"\\begin\{tikzpicture\}(?!\[remember picture,overlay\])|\\includegraphics\b")
TIMEOUT_S = 120


def toml_file(path: Path) -> dict[str, Any]:
    try:
        return parse_toml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise SetupError(f"{path}: {e}") from e


def tex_file(src: Path, name: str) -> Path:
    p = src / name
    return p if p.suffix else p.with_suffix(".tex")


def read_tex(path: Path) -> str:
    try:
        return strip_comments(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise SetupError(f"{path}: {e}") from e


def inputs(src: Path, text: str) -> list[Path]:
    """The files that `text` reads, and those they read, in order, each once."""
    out: list[Path] = []
    todo = [text]
    while todo:
        for name in INPUT.findall(todo.pop(0)):
            p = tex_file(src, name)
            if p not in out and p.is_file():
                out.append(p)
                todo.append(read_tex(p))
    return out


def words(tex: str) -> str:
    """The text a reader sees, near enough to look for words in: line breaks and ties are spaces, commands go."""
    s = re.sub(r"\\\\(?:\[[^\]]*\])?|~", " ", tex)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    return " ".join(re.sub(r"[{}$\\]", "", s).split())


def status_words(tex: str) -> list[str]:
    s = words(tex).lower()
    return [w for w in STATUS if re.search(rf"\b{w}\b", s)]


def iso_date(value: object, what: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError as e:
        raise SetupError(f"{what}: {value!r} is not a date (YYYY-MM-DD)") from e


def generated_problem(root: Path, src: Path, g: dict[str, Any]) -> tuple[str, str]:
    """(problem, note) of one generated drawing file; no problem is an empty string."""
    f = src / str(g.get("file", ""))
    if not f.is_file():
        return f"generated file {g.get('file')!r} does not exist", ""
    check, needs = str(g.get("check", "")), [str(n) for n in g.get("needs", [])]
    if not check:
        return f"{f.name}: no command that compares it with its source", ""
    if needs and not g.get("sha256"):
        return f"{f.name}: its source is outside the repository, and no sha256 is recorded", ""
    if g.get("sha256") and hashlib.sha256(f.read_bytes()).hexdigest() != g["sha256"]:
        return f"{f.name} differs from its source: not the recorded sha256", ""
    if g.get("copy_of"):
        original = root / str(g["copy_of"])
        if not original.is_file() or original.read_bytes() != f.read_bytes():
            return f"{f.name} differs from its source {g['copy_of']}", ""
    absent = [n for n in needs if not Path(n).expanduser().exists()]
    if absent:
        return "", f"{f.name}: compared with its recorded sha256 only; not on this machine: {', '.join(absent)}"
    r = subprocess.run([sys.executable, *shlex.split(check)], cwd=root, capture_output=True, text=True,
                       errors="replace", stdin=subprocess.DEVNULL, timeout=TIMEOUT_S, check=False)
    if r.returncode != 0:
        tail = " ".join((r.stdout + r.stderr).split())[-300:]
        return f"{f.name} differs from its source: {check} exits {r.returncode}: {tail}", ""
    return "", ""


def check_edition(root: Path, paper: dict[str, Any], today: dt.date) -> tuple[list[str], list[str]]:
    """(problems, notes) of one unreleased edition."""
    src, name = root / str(paper["src"]), str(paper["id"])
    main = read_tex(src / str(paper["main"]))
    texts = [main, *(read_tex(p) for p in inputs(src, main))]
    blocks = [m.group(2) for t in texts for m in FIGURE.finditer(t)]
    record = src / RECORD
    if not blocks and not record.is_file():
        return [], [f"{name}: no figures"]
    doc = toml_file(record)
    if doc.get("schema") != SCHEMA or doc.get("paper") != name:
        raise SetupError(f"{record}: schema must be {SCHEMA!r} and paper {name!r}")
    begun = iso_date(doc.get("begun"), f"{record}: begun")
    entries: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    notes: list[str] = []
    for e in doc.get("figure", []):
        label = str(e.get("label", ""))
        odd = sorted(set(e) - FIELDS) + sorted(k for g in e.get("generated", []) for k in set(g) - GENERATED_FIELDS)
        if not label or label in entries or odd:
            raise SetupError(f"{record}: entry {label!r}: missing or repeated label, or unknown fields {odd}")
        entries[label] = e
    seen: set[str] = set()
    used: set[Path] = set()
    for body in blocks:
        labels = LABEL.findall(body)
        files = inputs(src, body)
        used.update(files)
        if len(labels) != 1:
            problems.append(f"a figure with {len(labels)} fig: labels (needs one): {words(body)[:80]!r}")
            continue
        label = labels[0]
        seen.add(label)
        at = body.find("\\caption")
        caption = braced(body, body.find("{", at)) if at >= 0 else ""
        e = entries.get(label, {})
        if not str(e.get("source", "")).strip():
            problems.append(f"{label}: no source stated in {RECORD}")
            continue
        problems += [f"{label}: its source {p} does not exist" for p in e.get("paths", [])
                     if not (root / str(p)).is_file()]
        cited = str(e.get("cited", ""))
        if not cited:
            notes.append(f"{label}: the caption does not name the source ({e['source']})")
        elif " ".join(cited.split()) not in words(caption):
            problems.append(f"{label}: the caption does not say {cited!r}, which {RECORD} gives as its source")
        for g in e.get("generated", []):
            problem, note = generated_problem(root, src, g)
            problems += [f"{label}: {problem}"] if problem else []
            notes += [f"{label}: {note}"] if note else []
        found = status_words("\n".join([body, *(read_tex(f) for f in files)]))
        if not found:
            continue
        if not e.get("reviewed"):
            problems.append(f"{label}: says {', '.join(found)}; no review recorded")
            continue
        day = iso_date(e["reviewed"], f"{record}: {label}: reviewed")
        new = [w for w in found if w not in e.get("status", [])]
        if not begun <= day <= today:
            problems.append(f"{label}: says {', '.join(found)}; reviewed {day}, not between {begun}, when this "
                            f"edition began, and today")
        elif new:
            problems.append(f"{label}: says {', '.join(new)}, which the review of {day} did not see")
        else:
            notes.append(f"{label}: says {', '.join(found)}; last reviewed {day}")
    problems += [f"{lab}: listed in {RECORD}, but the edition has no such figure" for lab in entries if lab not in seen]
    problems += [f"{p.name}: a drawing that no figure uses" for p in sorted(src.glob("*.tex"))
                 if p not in used and DRAWING.search(FIGURE.sub("", read_tex(p)))]
    return [f"{name}: {p}" for p in problems], [f"{name}: {n}" for n in notes] + [f"{name}: {len(seen)} figures"]


def check(root: Path, today: dt.date) -> tuple[list[str], list[str]]:
    released = set(released_sources(root))
    problems: list[str] = []
    notes: list[str] = []
    for paper in toml_file(root / "tools" / "tex2md.toml").get("paper", []):
        if not str(paper["src"]).startswith(SOURCES):
            continue
        if paper["src"] in released:
            notes.append(f"{paper['id']}: released, not judged")
            continue
        p, n = check_edition(root, paper, today)
        problems += p
        notes += n
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="project root (default: the one holding this tool)")
    a = ap.parse_args(argv)
    try:
        problems, notes = check(a.root.resolve(), dt.datetime.now(dt.timezone.utc).date())
    except (SetupError, subprocess.TimeoutExpired) as e:
        print(f"figures check: ERROR {e}", file=sys.stderr)
        return 2
    print("\n".join([*notes, *(f"REFUSED {p}" for p in problems)]))
    print(f"figures check: {'REFUSED' if problems else 'OK'} ({len(problems)} refused)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
