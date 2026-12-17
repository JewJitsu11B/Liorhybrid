"""The attack catalogue as a battery step (v0.1.8 step 7, `docs/plans/V0.1.8_PLAN.md`, "Attack catalogue").

Each implemented entry is a folder `gates/fixtures/attacks/<id>/` holding
  case.toml  id, title, mechanism, reason (the catalogue's refusal string, verbatim), and [check]:
             script (a gate or check script, relative to the checkout), arg (its case argument), case (the
             existing planted case it reuses, relative to the entry folder, so fixtures are never duplicated),
             optional extra_args, optional deviation (see below);
  expect     the G0 format of `gates/g0_meta.py`: first line `fail`, then substrings that must all appear in
             the check's output; the catalogue's refusal string is one of them.

Every entry runs cold: the check is executed on its planted case each time, no verdict is reused. One line per
entry: REFUSED (exit 1 and every expected substring printed), NOT REFUSED (the check accepted), WRONG REASON
(refused, but an expected substring is missing), ERROR (the check crashed or timed out: no decision is not a
refusal), DEVIATES (refused, but the gate prints the string in `deviation` instead of the catalogue string; this
is listed for a decision and never counted as refused for the named reason). Catalogue ids without a folder are
PENDING, with the step they wait for, and are never counted as refused.

Run on the catalogue itself (the default `--entries`), the harness also requires every catalogue id to be
either implemented or listed as pending, entry folders to hold only case.toml and expect, and
`docs/ATTACKS.md` to equal what `--write-doc` generates.

Exit 0 only if every implemented entry is REFUSED and nothing else is wrong; 1 otherwise; 2 internal error.

Usage: python gates/attacks.py [--entries DIR] [--write-doc]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GATES, GateError, Table, main_wrapper, toml_loads  # noqa: E402

PLAN = CUSTODES / "docs" / "plans" / "V0.1.8_PLAN.md"
DOC = CUSTODES / "docs" / "ATTACKS.md"
ENTRIES = GATES / "fixtures" / "attacks"
FIXTURES = GATES / "fixtures"
CHECK_TIMEOUT_S = 3600
ENTRY_FILES = {"case.toml", "expect"}

# Catalogue ids not yet implemented, with the step of the v0.1.8 execution plan they wait for. An id gets a
# folder under gates/fixtures/attacks once its mechanism has landed; its line here is then removed.
PENDING: dict[str, str] = {
    "A01": "step 5 (5.1: export versus .olean cross-check)",
    "A02": "step 5 (5.1: export versus .olean cross-check)",
    "A05": "step 5 (5.2: another lean earlier on PATH)",
    "A09": "step 6 (6.1 and 6.2: sandbox and tree hash)",
    "A10": "step 6 (6.2: sandbox network namespace)",
    "A13": "step 4 (4.2 and 4.3: receipts with tree hash)",
    "A16": "step 4 (4.4: signed override-log head)",
    "A20": "step 4 (4.3: signed run report verified on read)",
    "A21": "step 6 (6.4: registry derived from the signed lock)",
    "A22": "step 5 (5.7: cache hits only from verified receipts)",
    "A23": "step 5 (5.5 and 5.7: full reuse key)",
    "A24": "step 5 (5.7: key taken after tampering)",
    "A25": "step 5 (5.7: code hashes in the key, keys/revoked)",
    "A26": "step 5 (5.7: hash the private copy the kernels read)",
    "A27": "step 5 (5.6: REUSED as its own verdict)",
    "A28": "step 4 (4.5: audit cache as signed receipts)",
    "A29": "step 4 (4.5: full 256-bit audit key)",
    "A30": "step 5 (5.7: release and G0 always cold)",
    "A31": "step 5 (5.4: test files in the mutmut key)",
}

_ROW = re.compile(r"^\|\s*(A\d\d)\s*\|(.*)\|\s*$")
_TICK = re.compile(r"`([^`]+)`")


@dataclass(frozen=True)
class CatalogueRow:
    id: str
    attack: str
    mechanism: str
    reason_cell: str     # the whole cell, e.g. "`cache miss` then `nanoda rejects`"
    reason: str          # its first quoted string: what an entry must expect


def read_catalogue(plan: Path = PLAN) -> dict[str, CatalogueRow]:
    """The table under "## Attack catalogue" in the plan, keyed by id."""
    text = plan.read_text(encoding="utf-8")
    start = text.find("## Attack catalogue")
    if start < 0:
        raise GateError(f"{plan.name}: no '## Attack catalogue' section")
    end = text.find("\n## ", start + 1)
    rows: dict[str, CatalogueRow] = {}
    for line in text[start:end if end >= 0 else len(text)].splitlines():
        m = _ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) != 3:
            raise GateError(f"{plan.name}: catalogue row {m.group(1)} has {len(cells) + 1} cells, expected 4")
        t = _TICK.search(cells[2])
        if not t:
            raise GateError(f"{plan.name}: catalogue row {m.group(1)} has no quoted refusal string")
        if m.group(1) in rows:
            raise GateError(f"{plan.name}: catalogue id {m.group(1)} listed twice")
        rows[m.group(1)] = CatalogueRow(m.group(1), cells[0], cells[1], cells[2], t.group(1))
    if not rows:
        raise GateError(f"{plan.name}: the attack catalogue table is empty")
    return rows


@dataclass
class Entry:
    id: str
    folder: Path
    reason: str
    script: Path
    arg: str
    case: Path
    extra_args: list[str]
    expect: list[str]
    deviation: str | None
    title: str
    mechanism: str
    problems: list[str] = field(default_factory=list[str])


def _str(t: Table, key: str, where: str) -> str:
    v = t.get(key)
    if not isinstance(v, str) or not v:
        raise GateError(f"{where}: `{key}` must be a non-empty string")
    return v


def load_entry(folder: Path, catalogue: dict[str, CatalogueRow]) -> Entry:
    where = f"{folder.name}/case.toml"
    if not (folder / "case.toml").is_file():
        raise GateError(f"{folder.name}: no case.toml")
    cfg = toml_loads((folder / "case.toml").read_text(encoding="utf-8"))
    chk = cfg.get("check")
    if not isinstance(chk, dict):
        raise GateError(f"{where}: no [check] table")
    check = cast(Table, chk)
    raw: object = check.get("extra_args", [])
    extra: list[str] = []
    if not isinstance(raw, list):
        raise GateError(f"{where}: check.extra_args must be a list of strings")
    for x in cast("list[object]", raw):
        if not isinstance(x, str):
            raise GateError(f"{where}: check.extra_args must be a list of strings")
        extra.append(x)
    dev = cfg.get("deviation")
    if dev is not None and (not isinstance(dev, str) or not dev):
        raise GateError(f"{where}: `deviation` must be a non-empty string when present")
    exp_file = folder / "expect"
    exp = exp_file.read_text(encoding="utf-8").splitlines() if exp_file.is_file() else []
    e = Entry(id=_str(cfg, "id", where), folder=folder, reason=_str(cfg, "reason", where),
              script=(CUSTODES / _str(check, "script", where)).resolve(), arg=_str(check, "arg", where),
              case=(folder / _str(check, "case", where)).resolve(), extra_args=extra,
              expect=[x for x in exp[1:] if x], deviation=dev, title=_str(cfg, "title", where),
              mechanism=_str(cfg, "mechanism", where))
    if e.id != folder.name:
        e.problems.append(f"case.toml id {e.id} does not match its folder {folder.name}")
    row = catalogue.get(e.id)
    if row is None:
        e.problems.append(f"{e.id} is not in the catalogue")
    elif e.reason != row.reason:
        e.problems.append(f"reason {e.reason!r} is not the catalogue string {row.reason!r}")
    if not exp or exp[0] != "fail":
        e.problems.append("expect must start with the line `fail`")
    if e.reason not in e.expect:
        e.problems.append(f"expect does not require the catalogue string {e.reason!r}")
    if not e.script.is_file() or not e.script.is_relative_to(CUSTODES):
        e.problems.append(f"check script {e.script} is not a file of the checkout")
    if not e.case.exists() or not e.case.is_relative_to(FIXTURES):
        e.problems.append(f"planted case {e.case} is not an existing path under gates/fixtures")
    return e


def run_entry(e: Entry) -> tuple[str, str]:
    """(status, detail) for one entry; the check is always executed, never taken from a cache."""
    if e.problems:
        return "BAD ENTRY", "; ".join(e.problems)
    cmd = [sys.executable, str(e.script), e.arg, str(e.case), *e.extra_args]
    try:
        r = subprocess.run(cmd, cwd=CUSTODES, capture_output=True, text=True, errors="replace",
                           timeout=CHECK_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return "ERROR", f"check timed out after {CHECK_TIMEOUT_S} s"
    out = r.stdout + r.stderr
    if r.returncode == 0:
        return "NOT REFUSED", "the check accepted the planted case"
    if r.returncode != 1:
        return "ERROR", f"check exited {r.returncode} (no decision is not a refusal); tail: {out.strip()[-300:]!r}"
    missing = [s for s in e.expect if s not in out]
    if not missing:
        return "REFUSED", e.reason
    if e.deviation is not None and missing == [e.reason] and e.deviation in out:
        return "DEVIATES", f"refused, but the gate prints {e.deviation!r}, not the catalogue string {e.reason!r}"
    return "WRONG REASON", "missing from the output: " + ", ".join(repr(s) for s in missing)


def entry_folders(entries: Path) -> list[Path]:
    if not entries.is_dir():
        raise GateError(f"entries directory {entries} does not exist")
    return sorted(p for p in entries.iterdir() if p.is_dir() and not p.name.startswith("_"))


def _cell(s: str) -> str:
    return s.replace("|", "\\|")


def render_doc(catalogue: dict[str, CatalogueRow], entries: list[Entry]) -> str:
    by_id = {e.id: e for e in entries}
    lines = [
        "# Attack catalogue",
        "",
        "Generated by `python gates/attacks.py --write-doc` from `docs/plans/V0.1.8_PLAN.md` (section \"Attack",
        "catalogue\") and the entries in `gates/fixtures/attacks/`. Do not edit by hand: the `attacks` battery step",
        "refuses a copy that differs from the generated text.",
        "",
        "Each implemented entry runs its check on an existing planted case, cold, and must be refused with the",
        "refusal string below in the output. PENDING entries wait for the named step and are never counted as",
        "refused.",
        "",
        f"Implemented: {len(by_id)} of {len(catalogue)}. Pending: {len(catalogue) - len(by_id)}.",
        "",
        "| id | attack | mechanism that refuses it | refusal string | state |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cid, row in catalogue.items():
        e = by_id.get(cid)
        if e is None:
            state = f"PENDING: {PENDING.get(cid, 'no step named')}"
        else:
            case = e.case.relative_to(FIXTURES).as_posix() if e.case.is_relative_to(FIXTURES) else str(e.case)
            state = f"`{e.script.relative_to(CUSTODES).as_posix()}` on `{case}`"
            if e.deviation is not None:
                state += f"; the gate prints `{e.deviation}` (decision pending)"
        lines.append(f"| {cid} | {_cell(row.attack)} | {_cell(row.mechanism)} | {_cell(row.reason_cell)} | "
                     f"{_cell(state)} |")
    return "\n".join(lines) + "\n"


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=str(ENTRIES))
    ap.add_argument("--write-doc", action="store_true", help="write docs/ATTACKS.md and stop")
    a = ap.parse_args()
    entries_dir = Path(a.entries).resolve()
    full = entries_dir == ENTRIES.resolve()     # the catalogue itself, not a G0 meta case
    catalogue = read_catalogue()
    entries = [load_entry(f, catalogue) for f in entry_folders(entries_dir)]
    if a.write_doc:
        if not full:
            raise GateError("--write-doc documents the catalogue itself; do not combine it with --entries")
        DOC.write_text(render_doc(catalogue, entries), encoding="utf-8", newline="\n")
        print(f"wrote {DOC.relative_to(CUSTODES)}: {len(entries)} implemented, {len(catalogue) - len(entries)} pending")
        return 0
    findings: list[str] = []
    ids = [e.id for e in entries]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        findings.append(f"{dup} has more than one entry")
    if full:
        for cid in catalogue:
            if cid not in ids and cid not in PENDING:
                findings.append(f"{cid} is neither implemented nor listed as pending with its step")
        for e in entries:
            stray = sorted(p.name for p in e.folder.iterdir() if p.name not in ENTRY_FILES)
            if stray:
                findings.append(f"{e.id}: entry folder holds {stray}; an entry reuses an existing planted case")
        if not DOC.is_file() or DOC.read_text(encoding="utf-8") != render_doc(catalogue, entries):
            findings.append("docs/ATTACKS.md is stale: run python gates/attacks.py --write-doc")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_entry, entries))
    done = {e.id: res for e, res in zip(entries, results)}
    refused = 0
    for cid in sorted(set(catalogue) | set(done)):
        if cid in done:
            status, detail = done[cid]
            refused += status == "REFUSED"
            print(f"{status:<12} {cid}: {detail}")
        elif full:
            print(f"{'PENDING':<12} {cid}: waits for {PENDING.get(cid, 'no step named')}")
    for e in entries:
        if e.id in PENDING:
            print(f"NOTE         {e.id}: implemented, so its PENDING line in gates/attacks.py is stale")
    for f in findings:
        print(f"FAIL         {f}")
    n = len(entries)
    print(f"attacks: {refused} of {n} refused for their named reason")
    if full:
        print(f"catalogue: {n} of {len(catalogue)} implemented, {len(catalogue) - n} pending")
    return 0 if refused == n and not findings else 1


if __name__ == "__main__":
    main_wrapper("ATTACKS", gate)
