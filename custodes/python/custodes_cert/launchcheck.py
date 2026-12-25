"""Release launch checklist, enforced at the point of effect (Phase 0 item 3, owner, 19 December 2026).

A guard that matches command text misses an indirect launch: a script under any name that runs the runner with
--release. So the runner itself refuses a release run unless a mission-specific METT-TC checklist is named, is
valid, and was made for the commit being run. Non-release runs never read a checklist.

The checklist is named by `--checklist PATH` or by $CUSTODES_RELEASE_CHECKLIST. The SOPs it is checked against are
$CUSTODES_SOPS, else sops.json beside the checklist. The format and the rules are those of the operator's
checklist_check.py (the launch SOP tooling), reproduced here so the runner needs nothing outside the package:

    SOP: SOP-REL, SOP-COLD          every SOP the operation falls under
    COMMIT: <sha prefix>            the commit the operation runs on (at least 7 hex digits)
    CREATED: 2026-12-19T10:20:00Z   UTC; older than the SOPs' max_age_hours is stale
    ## Mission ... ## Civil         the METT-TC sections the SOPs name, each with text
    - [REL-KEYS] GO: evidence ...   one line per obligation id of every declared SOP
    - [X-1] OWNER: "quote" date     an owner decision, quoted
    - [X-2] HOLD: ...               HOLD or NO-GO refuses, and so does the word anywhere else, see below

Each field, each section and each item id stands once: of two lines that disagree the last one used to win, so a HOLD
followed by a GO held nothing. A line that is meant as an item and cannot be read as one (a small letter, a missing
colon) refuses too.

Outside the decision lines nothing may read as a hold. The words hold, held, holding, on hold and no-go refuse in any
letter case and in any place: a heading, a table, a sentence, a file name, the evidence of a GO line. The check does
not judge what a sentence means ("the hold was lifted"): it names the line, and the author says it in other words. Up
to v0.1.9 it knew the shapes of a hold instead, and each review found further ones. An invisible character and an HTML
comment refuse as well, because a person who reads the checklist does not see what the check reads.

The SOPs that apply are those whose trigger matches RELEASE_COMMAND, the canonical text of a release launch; a
SOPs file under which no SOP applies to a release refuses (fail closed). Standard library and schema.py only."""
from __future__ import annotations

import calendar
import os
import re
import subprocess
import time
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from . import schema

R_CHECKLIST = "preflight: release checklist refused"
CHECKLIST_ENV = "CUSTODES_RELEASE_CHECKLIST"
SOPS_ENV = "CUSTODES_SOPS"
RELEASE_COMMAND = "python -m custodes_cert.runner --ci --release"
ITEM = re.compile(r"^\s*-\s*\[([A-Z0-9][A-Z0-9-]*)\]\s*(GO|OWNER|HOLD|NO-GO)\s*:\s*(.*)$")
FIELDS = ("SOP", "COMMIT", "CREATED")
# a line meant as an item: a status word after a bracket at its start, or a bullet with an id in brackets that is no link
ITEM_LIKE = (re.compile(r"^\s*(?:(?:[-*+]|\d+[.)])\s*)?\W{0,3}\[[^\]\n]+\]\W*(?:GO|OWNER|HOLD|NO[- _]?GO)\b", re.I),
             re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*\[[A-Z0-9][A-Z0-9-]+\](?!\()"))
# the words of a hold, in any letter case and wherever they stand. Only a letter beside them makes another word
# (threshold, holder, going); a digit, an underscore, a slash or a hyphen does not
_LETTER = r"[^\W\d_]"
HELD = re.compile(rf"(?<!{_LETTER})(?:(?:on)?hold|held|holding|no[\W_]{{0,3}}go)(?!{_LETTER})", re.I)
# the line of the operator's template that explains the four words
LEGEND = 'Status: GO (evidence), OWNER ("owner\'s words", date), HOLD or NO-GO (both refuse the launch).'


def load_sops(path: Path) -> dict[str, Any]:
    raw: object = schema.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} has no SOPs")
    d = cast("dict[str, Any]", raw)
    if not d.get("sops") or not d.get("mett_tc"):
        raise ValueError(f"{path} has no SOPs")
    return d


def applicable(sops: Mapping[str, Any], command: str) -> list[str]:
    return [str(s["id"]) for s in sops["sops"] if re.search(str(s["trigger"]), command)]


def _plain(text: str) -> str:
    """The letters without accents, and wide or styled letters as the plain ones they look like."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def unclear(text: str) -> list[str]:
    """What in the text reads as a hold outside a decision line, or cannot be seen by a person who reads it."""
    errs: list[str] = []
    odd = {c for c in text if c not in "\n\t" and (unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp"))}
    errs += [f"invisible character U+{ord(c):04X} in the checklist: remove it" for c in sorted(odd)]
    if "<!--" in text:
        errs.append("HTML comment in the checklist: a reader does not see it, remove it")
    plain = _plain(text)
    lines: dict[str, None] = {}
    for m in HELD.finditer(plain):
        end = plain.find("\n", m.end())
        line = plain[plain.rfind("\n", 0, m.end()) + 1:end if end >= 0 else len(plain)].strip()
        item = ITEM.match(line)
        if line != LEGEND and not (item and item.group(2) in ("HOLD", "NO-GO")):   # such an item is reported by its id
            lines[line[:200]] = None
    return errs + [f"reads as a hold (lift it, or say it in other words): {x}" for x in lines]


def check(text: str, sops: Mapping[str, Any], need: list[str], commit: str | None,
          now: float | None = None) -> list[str]:
    """Why the checklist `text` does not hold (empty: it holds). Same rules as checklist_check.check."""
    errs: list[str] = []
    fields: list[tuple[str, str]] = re.findall(r"^(SOP|COMMIT|CREATED):\s*(.+?)\s*$", text, re.M)
    head = dict(fields)
    for name in FIELDS:
        n = sum(k == name for k, _ in fields)
        if n > 1:
            errs.append(f"{name} appears {n} times: a checklist says it once")
    named = {x.strip() for x in head.get("SOP", "").split(",") if x.strip()}
    for sid in need:
        if sid not in named:
            errs.append(f"checklist does not declare {sid}, which this operation falls under")
    known = {str(s["id"]): s for s in sops["sops"]}
    for sid in sorted(named - set(known)):
        errs.append(f"unknown SOP {sid}")
    created = head.get("CREATED", "")
    try:
        t = calendar.timegm(time.strptime(created, "%Y-%m-%dT%H:%M:%SZ"))
        age = ((now if now is not None else time.time()) - t) / 3600
        if age > float(sops["max_age_hours"]):
            errs.append(f"checklist is {age:.1f} h old (limit {sops['max_age_hours']} h): redo it")
        if age < -0.1:
            errs.append("checklist CREATED is in the future: clock or zone error")
    except ValueError:
        errs.append("CREATED missing or not UTC ISO 8601 with Z")
    if commit is not None:
        c = head.get("COMMIT", "")
        if not c or len(c) < 7 or not (commit.startswith(c) or c.startswith(commit)):
            errs.append(f"checklist COMMIT {c or '(none)'} is not the commit being run ({commit})")
    for sec in sops["mett_tc"]:
        m = re.search(rf"^##\s*{sec}\b[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.M | re.S)
        body = re.sub(r"^\s*-\s*\[.*$", "", m.group(1), flags=re.M).strip() if m else ""
        if len(body) < 20:
            errs.append(f"METT-TC section '{sec}' missing or empty")
        n = len(re.findall(rf"^##\s*{sec}\b", text, re.M))
        if n > 1:
            errs.append(f"METT-TC section '{sec}' appears {n} times: only one of them would be read")
    errs += unclear(text)
    items: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        m = ITEM.match(line)
        if m:
            items.append((m.group(1), m.group(2), m.group(3).strip()))
        elif any(p.match(line) for p in ITEM_LIKE):
            errs.append(f"unreadable item line (- [ID] GO|OWNER|HOLD|NO-GO: text): {line.strip()[:120]}")
    ids = [iid for iid, _, _ in items]
    for iid in dict.fromkeys(ids):
        if ids.count(iid) > 1:
            errs.append(f"[{iid}] appears {ids.count(iid)} times: one line decides an item")
    for iid, st, ev in items:
        if st in ("HOLD", "NO-GO"):
            errs.append(f"[{iid}] is {st}: {ev[:120]}")
        elif st == "GO" and len(ev) < 15:
            errs.append(f"[{iid}] GO without evidence")
        elif st == "OWNER" and not re.search(r"\"[^\"]{4,}\"", ev):
            errs.append(f"[{iid}] OWNER without the owner's words in quotes")
    for sid in sorted(named & set(known)):
        for ob in known[sid]["obligations"]:
            if ob not in ids:
                errs.append(f"[{ob}] required by {sid} is missing: {known[sid]['obligations'][ob]}")
    return errs


def head_commit(root: Path) -> str:
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise ValueError(f"no git commit at {root}: {(r.stderr or r.stdout).strip()[-200:]}")
    return r.stdout.strip()


def release_problems(root: Path, checklist: Path | None, env: Mapping[str, str] | None = None,
                     now: float | None = None) -> list[str]:
    """Why a release run at `root` may not start (empty: it may). Fails closed on anything unreadable."""
    env = os.environ if env is None else env
    path = checklist if checklist is not None else (Path(env[CHECKLIST_ENV]) if env.get(CHECKLIST_ENV) else None)
    if path is None:
        return [f"no checklist: a release run needs a METT-TC checklist (--checklist PATH or ${CHECKLIST_ENV})"]
    sops_path = Path(env[SOPS_ENV]) if env.get(SOPS_ENV) else path.with_name("sops.json")
    try:
        sops = load_sops(sops_path)
        need = applicable(sops, RELEASE_COMMAND)
        if not need:
            return [f"{sops_path} defines no SOP that applies to a release launch"]
        return check(path.read_text(encoding="utf-8"), sops, need, head_commit(root), now)
    except Exception as e:   # noqa: BLE001  (fail closed: a checklist that cannot be checked refuses)
        return [f"checklist not checkable ({type(e).__name__}: {e})"]
