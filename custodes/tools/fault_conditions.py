#!/usr/bin/env python3
"""Reader for python/faults/conditions.toml: the conditions each spec checks, declared by name, and the tag of
every planted fault naming the conditions it breaks (format: v0.1.9 step 0, s0_conditions_format.md).

    python tools/fault_conditions.py [--root DIR]

Prints the uncovered conditions (a condition no fault breaks alone, implied conditions excepted) and the
consistency errors (a tag naming an unknown spec or condition, a spec declared twice, a malformed entry), then
`conditions=<n> implied=<i> tags=<t> uncovered=<u> errors=<e>`; exit 0 iff uncovered = errors = 0.

Library use: `load(root) -> (specs, tags)` where specs maps spec_id to its [[spec]] table; `uncovered(root)`
-> [(spec_id, condition)]; `errors(root)` -> [message]. Whether every planted fault HAS a tag is a question
for the audit, which enumerates the fault sources (tools/audit/feature_audit.py, section 9).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("fault_conditions.py needs Python 3.11+ (tomllib)")

REL = Path("python") / "faults" / "conditions.toml"
NAME = re.compile(r"[a-z0-9_.]+")


def raw(root: Path) -> dict[str, Any]:
    return toml_loads((root / REL).read_text(encoding="utf-8"))


def load(root: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    doc = raw(root)
    specs: dict[str, dict[str, Any]] = {}
    for s in doc.get("spec", []):
        specs.setdefault(str(s.get("spec_id", "")), s)
    return specs, list(doc.get("tag", []))


def alone(t: dict[str, Any]) -> bool:
    return len(t.get("breaks", [])) == 1 and "out_of_scope" not in t and t.get("alone", True) is not False


def errors(root: Path) -> list[str]:
    doc = raw(root)
    out: list[str] = []
    seen: set[str] = set()
    specs: dict[str, set[str]] = {}
    for s in doc.get("spec", []):
        sid = str(s.get("spec_id", ""))
        if sid in seen:
            out.append(f"spec {sid} declared twice")
        seen.add(sid)
        names: set[str] = set()
        conds = s.get("condition", [])
        if not any(c.get("kind") == "math" for c in conds):
            out.append(f"spec {sid}: no condition of kind math")
        for c in conds:
            n, k = str(c.get("name", "")), c.get("kind")
            if not NAME.fullmatch(n):
                out.append(f"spec {sid}: bad condition name {n!r}")
            if n in names:
                out.append(f"spec {sid}: condition {n} declared twice")
            names.add(n)
            if k not in ("math", "form") or (k == "form") != n.startswith("form."):
                out.append(f"spec {sid}: condition {n}: kind {k!r} does not match its name")
            if not str(c.get("statement", "")).strip():
                out.append(f"spec {sid}: condition {n}: no statement")
        for c in conds:
            for m in c.get("implied_by", []):
                if m not in names:
                    out.append(f"spec {sid}: condition {c.get('name')}: implied_by names unknown {m!r}")
        specs[sid] = names
    keys: set[tuple[str, str]] = set()
    for t in doc.get("tag", []):
        key = (str(t.get("source", "")), str(t.get("fault", "")))
        if key in keys:
            out.append(f"tag {key[0]}:{key[1]} given twice")
        keys.add(key)
        sid = str(t.get("spec_id", ""))
        if "out_of_scope" in t:   # a planted case that is not a registry certificate (scope refusals, other tools)
            if sid or t.get("breaks") or not str(t["out_of_scope"]).strip():
                out.append(f"tag {key[0]}:{key[1]}: out_of_scope needs an empty spec_id, no breaks and a reason")
            continue
        if sid not in specs:
            out.append(f"tag {key[0]}:{key[1]}: spec {sid!r} has no [[spec]] entry")
            continue
        br = t.get("breaks", [])
        if not br:
            out.append(f"tag {key[0]}:{key[1]}: breaks is empty")
        for n in br:
            if n not in specs[sid]:
                out.append(f"tag {key[0]}:{key[1]}: {sid} declares no condition {n!r}")
    return out


def uncovered(root: Path) -> list[tuple[str, str]]:
    specs, tags = load(root)
    hit = {(str(t.get("spec_id")), t["breaks"][0]) for t in tags if "out_of_scope" not in t and alone(t)}
    return [(sid, str(c["name"])) for sid, s in specs.items() for c in s.get("condition", [])
            if not c.get("implied_by") and (sid, str(c["name"])) not in hit]


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else Path(__file__).resolve().parent.parent
    specs, tags = load(root)
    unc, err = uncovered(root), errors(root)
    for sid, c in unc:
        print(f"uncovered: {sid}: {c}")
    for e in err:
        print(f"error: {e}")
    n = sum(len(s.get("condition", [])) for s in specs.values())
    imp = sum(1 for s in specs.values() for c in s.get("condition", []) if c.get("implied_by"))
    print(f"conditions={n} implied={imp} tags={len(tags)} uncovered={len(unc)} errors={len(err)}")
    return 0 if not unc and not err else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
