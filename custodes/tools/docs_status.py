"""Document status registry (schema custodes.docstatus/1): the single source of truth for every status a document
prints, so that no status is ever typed by hand.

    python tools/docs_status.py refresh [--write]   read every evidence source and propose status changes
                                                    (--write applies them to the registry)
    python tools/docs_status.py check               (tools/drafts.py check) fail on an `unknown` status, a status
                                                    with no evidence record, or one the evidence now contradicts
    python tools/docs_status.py tex --out DIR       write DIR/status.tex (from the registry) and DIR/docstatus.sty
    python tools/docs_status.py show                one line per item

The registry is docs/manual/status.toml (--registry to use another). Each [[item]] has an id, a label, a status
from the vocabulary (done, in progress, planned, prepared, blocked) or `unknown`, the time it last changed
(`since`, MST), an [item.evidence] table that says where the status is read from, and an [item.record] table, the
evidence of the current status: the source read, the matched text and the time (MST). Evidence kinds:

  file    path (relative to the project root, or ~/...) and rules [{status, regex}]: the first rule whose regex
          matches the file decides; the matched text is the whole line of its last match (the latest line of a
          progress log).
  json    path and key (dotted, list indices allowed) and rules [{status, equals}] or [{status, regex}] applied to
          the value (a result file field is a json source).
  gh_pr   pr (a number) and optional repo; rules [{status, state}] against `gh pr view N --json state`
          (MERGED, OPEN, CLOSED).

The rule: a status only moves when evidence supports the new value. A source that is missing or unreadable,
or that matches no rule, makes the item `unknown`; the old status is never carried over and never guessed.
`check` fails on `unknown`, on a status without an evidence record (a status moved by hand), and on a status the
evidence contradicts; a source that cannot be read where `check` runs (a file outside the checkout, no `gh`)
is a warning there, never a pass of the contradiction test.

Exit codes: 0 done or check passed, 1 check failed or changes proposed (refresh without --write), 2 setup error.
Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path("docs") / "manual" / "status.toml"
STY = Path(__file__).resolve().parent / "tex" / "docstatus.sty"
SCHEMA = "custodes.docstatus/1"
VOCABULARY = ("done", "in progress", "planned", "prepared", "blocked")
UNKNOWN = "unknown"
MST = dt.timezone(dt.timedelta(hours=-7), "MST")
KINDS = ("file", "json", "gh_pr")
ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")

if sys.version_info >= (3, 11):
    import tomllib

    def parse_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # pragma: no cover
    def parse_toml(text: str) -> dict[str, Any]:
        raise SetupError("tools/docs_status.py needs Python 3.11+ to read TOML")


class SetupError(Exception):
    """The registry is missing or malformed."""


@dataclass(frozen=True)
class Evidence:
    """What one evidence source supports now: a status from the vocabulary, or `unknown`."""
    status: str
    source: str
    matched: str
    readable: bool


GhRunner = Callable[[list[str]], "tuple[int, str]"]


def gh_run(argv: list[str]) -> tuple[int, str]:
    """Run gh; (exit code, stdout). A missing gh or a timeout is exit 127."""
    if shutil.which("gh") is None:
        return 127, ""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""
    return r.returncode, r.stdout


def now_mst() -> str:
    return dt.datetime.now(MST).strftime("%Y-%m-%d %H:%M MST")


# ---------------------------------------------------------------------------------------------------- registry

def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SetupError(f"{path}: no status registry")
    try:
        reg = parse_toml(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SetupError(f"{path}: {e}") from e
    if reg.get("schema") != SCHEMA:
        raise SetupError(f"{path}: schema must be {SCHEMA!r}, found {reg.get('schema')!r}")
    items: list[dict[str, Any]] = reg.get("item", [])
    seen: set[str] = set()
    for it in items:
        for key in ("id", "label", "status", "evidence"):
            if key not in it:
                raise SetupError(f"{path}: an [[item]] has no `{key}`")
        iid = str(it["id"])
        if not ID_RE.match(iid):
            raise SetupError(f"{path}: item id {iid!r}: a letter, then letters, digits, '_', '.', '-'")
        if iid in seen:
            raise SetupError(f"{path}: item {iid!r} is declared twice")
        seen.add(iid)
        ev: dict[str, Any] = it["evidence"]
        if ev.get("kind") not in KINDS:
            raise SetupError(f"{path}: item {iid}: evidence kind must be one of {', '.join(KINDS)}")
        rules: list[dict[str, Any]] = ev.get("rules", [])
        if not rules:
            raise SetupError(f"{path}: item {iid}: evidence has no rules")
        for r in rules:
            if r.get("status") not in VOCABULARY:
                raise SetupError(f"{path}: item {iid}: rule status {r.get('status')!r} is not in the vocabulary")
    return reg


def q(v: object) -> str:
    """A TOML value: strings as JSON basic strings (valid TOML), numbers as is, lists and tables inline."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        items = cast("list[object]", v)
        return "[" + ", ".join(q(x) for x in items) + "]"
    if isinstance(v, dict):
        table = cast("dict[str, object]", v)
        return "{ " + ", ".join(f"{k} = {q(x)}" for k, x in table.items()) + " }"
    return json.dumps(str(v), ensure_ascii=False)


HEADER = """\
# Document status registry (schema custodes.docstatus/1), the single source of truth for every status the
# manual prints. Statuses are written by `python tools/docs_status.py refresh --write` from the evidence of each
# item, never by hand; the TeX macros \\Status{ID}, \\StatusDate{ID} and \\StatusLabel{ID} (tools/tex/docstatus.sty)
# print them. A hand edit of `status` without a matching [item.record] is refused by
# `tools/docs_status.py check` and so by `tools/drafts.py check`. See docs/plans/DOC_HOUSEKEEPING.md.
"""


def dump(reg: dict[str, Any]) -> str:
    out = [HEADER, f"\nschema = {q(SCHEMA)}\n"]
    for it in reg.get("item", []):
        out.append("\n[[item]]\n")
        for key in ("id", "label", "status", "since", "note"):
            if key in it:
                out.append(f"{key} = {q(it[key])}\n")
        ev: dict[str, Any] = it["evidence"]
        out.append("[item.evidence]\n")
        for key, val in ev.items():
            if key != "rules":
                out.append(f"{key} = {q(val)}\n")
        out.append("rules = [\n")
        for r in ev.get("rules", []):
            out.append(f"  {q(r)},\n")
        out.append("]\n")
        rec: dict[str, Any] | None = it.get("record")
        if rec:
            out.append("[item.record]\n")
            for key in ("status", "source", "matched", "time"):
                if key in rec:
                    out.append(f"{key} = {q(rec[key])}\n")
    return "".join(out)


# ---------------------------------------------------------------------------------------------------- evidence

def resolve(root: Path, p: str) -> Path:
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else root / path


def line_of(text: str, m: re.Match[str]) -> str:
    a = text.rfind("\n", 0, m.start()) + 1
    b = text.find("\n", m.end())
    line = text[a:b if b >= 0 else len(text)].strip()
    return line if len(line) <= 240 else line[:237] + "..."


def json_key(data: object, key: str) -> object:
    cur = data
    for part in key.split("."):
        if isinstance(cur, dict):
            d: dict[str, object] = cur  # pyright: ignore[reportUnknownVariableType]
            if part not in d:
                raise KeyError(key)
            cur = d[part]
        elif isinstance(cur, list) and part.lstrip("-").isdigit():
            lst: list[object] = cur  # pyright: ignore[reportUnknownVariableType]
            cur = lst[int(part)]
        else:
            raise KeyError(key)
    return cur


def derive(item: dict[str, Any], root: Path, gh: GhRunner = gh_run) -> Evidence:
    """The status the item's evidence supports now. Never reads the item's current status."""
    ev: dict[str, Any] = item["evidence"]
    kind = str(ev["kind"])
    rules: list[dict[str, Any]] = ev["rules"]
    if kind in ("file", "json"):
        src = str(ev.get("path", ""))
        try:
            text = resolve(root, src).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return Evidence(UNKNOWN, src, f"unreadable: {type(e).__name__}", False)
        if kind == "file":
            for r in rules:
                if "regex" not in r:
                    continue
                found = list(re.finditer(str(r["regex"]), text, re.M))
                if found:   # the last match: in a progress log, the latest line
                    return Evidence(str(r["status"]), src, line_of(text, found[-1]), True)
            return Evidence(UNKNOWN, src, "no rule matched", True)
        key = str(ev.get("key", ""))
        src_k = f"{src}#{key}"
        try:
            val = json_key(json.loads(text), key)
        except (ValueError, KeyError, IndexError) as e:
            return Evidence(UNKNOWN, src_k, f"unreadable: {type(e).__name__}", False)
        sval = val if isinstance(val, str) else json.dumps(val)
        for r in rules:
            if ("equals" in r and val == r["equals"]) or ("regex" in r and re.search(str(r["regex"]), sval)):
                return Evidence(str(r["status"]), src_k, f"{key} = {sval}", True)
        return Evidence(UNKNOWN, src_k, f"no rule matched ({key} = {sval})", True)
    # gh_pr
    pr = str(ev.get("pr", ""))
    argv = ["gh", "pr", "view", pr, "--json", "state,mergedAt"]
    if ev.get("repo"):
        argv += ["--repo", str(ev["repo"])]
    src = f"gh pr view {pr}" + (f" --repo {ev['repo']}" if ev.get("repo") else "")
    rc, out = gh(argv)
    if rc != 0:
        return Evidence(UNKNOWN, src, f"unreadable: gh exit {rc}", False)
    try:
        state = str(json.loads(out)["state"])
    except (ValueError, KeyError, TypeError):
        return Evidence(UNKNOWN, src, "unreadable: no state in gh output", False)
    for r in rules:
        if str(r.get("state", "")).upper() == state.upper():
            return Evidence(str(r["status"]), src, f"state {state}", True)
    return Evidence(UNKNOWN, src, f"no rule matched (state {state})", True)


# ---------------------------------------------------------------------------------------------------- refresh

@dataclass(frozen=True)
class Change:
    id: str
    old: str
    new: str
    evidence: Evidence


def refresh(reg: dict[str, Any], root: Path, write: bool, when: str = "",
            gh: GhRunner = gh_run) -> list[Change]:
    """Status changes the evidence supports. With write, applies them (status, since, record) to reg in place.
    An item's status becomes exactly what derive() returns: `unknown` when the source is missing, unreadable or
    matches no rule."""
    when = when or now_mst()
    changes: list[Change] = []
    for it in reg.get("item", []):
        e = derive(it, root, gh)
        old = str(it["status"])
        if e.status != old:
            changes.append(Change(str(it["id"]), old, e.status, e))
        if not write:
            continue
        rec: dict[str, Any] = it.get("record") or {}
        stale = (rec.get("status") != e.status or rec.get("source") != e.source or rec.get("matched") != e.matched)
        if e.status != old:
            it["status"] = e.status
            it["since"] = when
        if stale or e.status != old:
            it["record"] = {"status": e.status, "source": e.source, "matched": e.matched, "time": when}
    return changes


# ---------------------------------------------------------------------------------------------------- check

def check(reg: dict[str, Any], root: Path, gh: GhRunner = gh_run) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors: an `unknown` status; a status outside the vocabulary; a status with no
    evidence record or one whose record names another status (moved without evidence); a status the evidence
    now contradicts."""
    errors: list[str] = []
    warnings: list[str] = []
    for it in reg.get("item", []):
        iid, st = str(it["id"]), str(it["status"])
        rec: dict[str, Any] = it.get("record") or {}
        if st == UNKNOWN:
            errors.append(f"{iid}: status unknown ({rec.get('matched', 'no evidence')}); "
                          "the evidence supports no status")
            continue
        if st not in VOCABULARY:
            errors.append(f"{iid}: status {st!r} is not in the vocabulary ({', '.join(VOCABULARY)})")
            continue
        if rec.get("status") != st or not rec.get("matched") or not rec.get("time"):
            errors.append(f"{iid}: status {st!r} has no evidence record (moved without evidence; run "
                          "tools/docs_status.py refresh --write)")
            continue
        e = derive(it, root, gh)
        if not e.readable:
            warnings.append(f"{iid}: {e.source} cannot be read here ({e.matched}); status {st!r} not re-verified")
        elif e.status != st:
            errors.append(f"{iid}: status {st!r} is contradicted by the evidence: {e.source} now supports "
                          f"{e.status!r} ({e.matched})")
    return errors, warnings


# ---------------------------------------------------------------------------------------------------- TeX

TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(s: str) -> str:
    return "".join(TEX_ESC.get(c, c) for c in s)


def tex(reg: dict[str, Any], source: str) -> str:
    out = [f"% Generated by tools/docs_status.py tex from {source} ({SCHEMA}); never edit by hand.\n"]
    for it in reg.get("item", []):
        st = str(it["status"])
        shown = r"\textcolor{red}{unknown}" if st == UNKNOWN else tex_escape(st)
        date = str(it.get("since", ""))[:10]
        out.append(f"\\DocStatusItem{{{it['id']}}}{{{shown}}}{{{tex_escape(date)}}}{{{tex_escape(str(it['label']))}}}\n")
    return "".join(out)


def write_tex(reg: dict[str, Any], out_dir: Path, source: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    st = out_dir / "status.tex"
    st.write_text(tex(reg, source), encoding="utf-8", newline="\n")
    sty = out_dir / "docstatus.sty"
    shutil.copyfile(STY, sty)
    return [st, sty]


# ---------------------------------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="project root (default: the one holding this tool)")
    ap.add_argument("--registry", type=Path, default=None, help=f"default: <root>/{REGISTRY.as_posix()}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refresh", help="read the evidence and propose (or --write) status changes")
    r.add_argument("--write", action="store_true")
    sub.add_parser("check", help="fail on unknown, unevidenced or contradicted statuses")
    t = sub.add_parser("tex", help="write status.tex and docstatus.sty into a folder")
    t.add_argument("--out", type=Path, required=True)
    sub.add_parser("show")
    a = ap.parse_args(argv)
    root: Path = a.root.resolve()
    path: Path = a.registry if a.registry is not None else root / REGISTRY
    try:
        reg = load(path)
        if a.cmd == "refresh":
            changes = refresh(reg, root, a.write)
            for c in changes:
                print(f"{'CHANGED' if a.write else 'PROPOSE'} {c.id}: {c.old} -> {c.new} "
                      f"[{c.evidence.source}: {c.evidence.matched}]")
            if a.write:
                path.write_text(dump(reg), encoding="utf-8", newline="\n")
            n = len(reg.get("item", []))
            print(f"docs_status refresh: {len(changes)} change(s) {'written' if a.write else 'proposed'} "
                  f"over {n} item(s)")
            return 1 if changes and not a.write else 0
        if a.cmd == "check":
            errors, warnings = check(reg, root)
            for w in warnings:
                print(f"WARN {w}")
            for e in errors:
                print(f"FAIL {e}")
            print(f"docs_status check: {len(errors)} error(s), {len(warnings)} warning(s) over "
                  f"{len(reg.get('item', []))} item(s)")
            return 1 if errors else 0
        if a.cmd == "tex":
            for p in write_tex(reg, a.out, path.name):
                print(f"wrote {p}")
            return 0
        for it in reg.get("item", []):
            print(f"{it['id']:<12} {it['status']:<12} {str(it.get('since', '')):<22} {it['label']}")
        return 0
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
