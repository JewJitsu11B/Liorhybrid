#!/usr/bin/env python3
"""Record a mutmut step result as tools/audit/mutation_scores.json, the mutation scores the feature audit reads.

Usage: mutation_snapshot.py --result FILE --label TEXT [--root ROOT] [--out FILE]

FILE is the tool step result tools/mutmut_step.py writes (`mutmut.result.json` of a battery report). Only a
result that ran to completion is accepted: `result.per_module` classifying every in-scope mutant, and the step's
planted fault caught (a run whose planted fault went uncaught, for example one whose mutants were "not checked"
en masse, is refused: its kill counts measure nothing). Per module it keeps the mutant, killed, equivalent and survived counts, the survivor ids of that
module, the checkout file and its sha256 as measured (scope_actual), so the audit can say when a source changed
since. LABEL names the measurement (for example "v0.1.8.2 battery, mutmut 3.10.0"); it must not hold a path.
Output is deterministic (sorted keys, no dates).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[2]
OUT_REL = "tools/audit/mutation_scores.json"
SCHEMA = "custodes.mutation_scores/1"


def module_file(mod: str) -> str:
    """custodes_cert.games -> python/custodes_cert/games.py; gates.g8_scope -> gates/g8_scope.py."""
    head, _, rest = mod.partition(".")
    base = "python/custodes_cert" if head == "custodes_cert" else head
    return f"{base}/{rest.replace('.', '/')}.py"


def as_dict(v: object) -> dict[str, object]:
    return {str(k): x for k, x in cast("dict[object, object]", v).items()} if isinstance(v, dict) else {}


def as_list(v: object) -> list[object]:
    return list(cast("list[object]", v)) if isinstance(v, list) else []


def num(v: object) -> int:
    return int(v) if isinstance(v, (int, str)) else 0


def snapshot(result: dict[str, object], label: str) -> dict[str, object]:
    r = as_dict(result.get("result"))
    per = {k: as_dict(v) for k, v in as_dict(r.get("per_module")).items()}
    if not per:
        raise ValueError("the result has no result.per_module (not a completed mutmut step result)")
    cov = as_dict(result.get("coverage"))
    survivors = [str(x) for x in as_list(r.get("survivors"))]
    total = sum(num(v.get("mutants")) for v in per.values())
    accounted = sum(num(v.get("killed")) + num(v.get("equivalent")) + num(v.get("survived")) for v in per.values())
    if total == 0 or accounted != total or num(cov.get("in_scope", total)) != total:
        raise ValueError(f"the result does not account for every mutant ({accounted} of {total} classified, "
                         f"in_scope {cov.get('in_scope')}): not a completed measurement")
    faults = [as_dict(x) for x in as_list(result.get("faults"))]
    if not faults or not all(x.get("caught") is True for x in faults):
        raise ValueError("the mutmut step's planted fault was not caught: the run does not measure kills")
    files = as_dict(as_dict(result.get("scope_actual")).get("files"))
    mods: dict[str, object] = {}
    for m, v in sorted(per.items()):
        f = module_file(m)
        mods[m] = {"mutants": num(v.get("mutants")), "killed": num(v.get("killed")),
                   "equivalent": num(v.get("equivalent")), "survived": num(v.get("survived")),
                   "survivors": sorted(s for s in survivors if s.startswith(m + ".")),
                   "file": f, "sha256": str(files.get(f, ""))}
    return {"schema": SCHEMA, "source": label, "tool": str(result.get("tool", "")),
            "version": str(result.get("version", "")), "modules": mods}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--result", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    label, res = str(a.label), str(a.result)
    if "/" in label or "\\" in label:
        print("mutation_snapshot: --label must not hold a path", file=sys.stderr)
        return 2
    try:
        snap = snapshot(as_dict(json.loads(Path(res).read_text(encoding="utf-8"))), label)
    except (OSError, ValueError) as ex:
        print(f"mutation_snapshot: refused: {ex}", file=sys.stderr)
        return 1
    out = Path(str(a.out)) if a.out else Path(str(a.root)) / OUT_REL
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(snap, indent=1, sort_keys=True) + "\n")
    print(f"mutation_snapshot: wrote {out} ({len(as_dict(snap['modules']))} modules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
