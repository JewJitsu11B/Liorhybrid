"""Reader of python/faults/conditions.toml for the feature audit: the conditions each spec declares and the tag of
each planted fault (format: v0.1.9 step 0, s0_conditions_format.md, owner of the file: step 0b).

The audit reads the file only through `load`, so a change of format touches this module alone. A missing file
reads as no declarations and no tags (every registry spec is then a gap of the audit). Format errors are returned
as one-line problems, never raised: the audit lists them as gaps.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

if sys.version_info >= (3, 11):
    import tomllib

    def _load(path: Path) -> dict[str, Any]:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
else:  # pyproject's floor is 3.10, where tomllib does not exist
    def _load(path: Path) -> dict[str, Any]:
        raise RuntimeError(f"conditions_adapter needs Python 3.11+ (tomllib) to read {path}")

NAME_RE = re.compile(r"[a-z0-9_.]+")


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str            # "math" or "form"
    statement: str
    implied_by: tuple[str, ...] = ()   # a consequence of these conditions of the same spec: exempt from the alone rule


@dataclass(frozen=True)
class Tag:
    source: str
    fault: str
    spec_id: str
    breaks: tuple[str, ...]
    alone: bool          # explicit `alone`, else exactly one condition broken
    out_of_scope: str = ""   # why the fault breaks no spec condition (an envelope corruption, another tool's fixture)


def _list(v: object) -> list[object]:
    return list(cast("Iterable[object]", v)) if isinstance(v, list) else []


def _dict(v: object) -> dict[str, object]:
    return {str(k): x for k, x in cast("dict[object, object]", v).items()} if isinstance(v, dict) else {}


def load(path: Path) -> tuple[dict[str, list[Condition]], list[Tag], list[str]]:
    """(spec id -> declared conditions, tags, format problems)."""
    if not path.is_file():
        return {}, [], []
    try:
        data = _load(path)
    except (OSError, ValueError) as ex:
        return {}, [], [f"`{path.name}` does not parse: {ex}"]
    decl: dict[str, list[Condition]] = {}
    problems: list[str] = []
    for s in map(_dict, _list(data.get("spec"))):
        sid = str(s.get("spec_id", ""))
        if sid in decl:
            problems.append(f"`[[spec]]` `{sid}` is declared twice")
            continue
        conds: list[Condition] = []
        for c in map(_dict, _list(s.get("condition"))):
            name, kind = str(c.get("name", "")), str(c.get("kind", ""))
            if not NAME_RE.fullmatch(name) or kind not in ("math", "form") or \
                    (kind == "form") != name.startswith("form.") or any(x.name == name for x in conds):
                problems.append(f"`[[spec]]` `{sid}`: condition `{name}` (kind `{kind}`) is malformed or repeated")
                continue
            conds.append(Condition(name, kind, str(c.get("statement", "")),
                                   tuple(str(x) for x in _list(c.get("implied_by")))))
        names = {x.name for x in conds}
        for cond in conds:
            bad = [x for x in cond.implied_by if x not in names or x == cond.name]
            if bad:
                problems.append(f"`[[spec]]` `{sid}`: condition `{cond.name}` is implied by undeclared or itself: "
                                + ", ".join(f"`{x}`" for x in bad))
        if not any(c.kind == "math" for c in conds):
            problems.append(f"`[[spec]]` `{sid}` declares no condition of kind `math`")
        decl[sid] = conds
    tags: list[Tag] = []
    for t in map(_dict, _list(data.get("tag"))):
        breaks = tuple(str(b) for b in _list(t.get("breaks")))
        alone_v = t.get("alone")
        oos = str(t.get("out_of_scope", "")).strip()
        tag = Tag(str(t.get("source", "")), str(t.get("fault", "")), str(t.get("spec_id", "")), breaks,
                  bool(alone_v) if isinstance(alone_v, bool) else len(breaks) == 1, oos)
        if oos and breaks:
            problems.append(f"`{tag.source}` `{tag.fault}`: an out-of-scope tag that also breaks conditions")
            continue
        if not breaks and not oos:
            problems.append(f"`{tag.source}` `{tag.fault}`: the tag breaks no condition and gives no `out_of_scope`")
            continue
        tags.append(tag)
    return decl, tags, problems
