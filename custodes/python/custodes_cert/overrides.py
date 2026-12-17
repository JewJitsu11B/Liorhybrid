"""Manual overrides of G8 violations, their hash-chained log, and the user hook
(docs/plans/TOOLS_AND_RUNNER_PLAN.md section 2b, "Manual overrides" and "Override log and hook").

overrides.toml, one [[override]] per violation:

    [[override]]
    step = "z3_certs"           # registry step id
    rule = "scope_extra"        # which G8 check; must be overridable (see OVERRIDABLE)
    item = "python/gen_x.py"    # the exact file, family or mutant; never a wildcard
    reason = "generated file"   # optional; blank records "no reason given"
    by = "sam"
    date = 2026-12-15
    expires = 2027-01-31        # required, at most 90 days after `date`
    bound_to = "<sha256>"       # sha256 of the item when the override was written

The log, .custodiet/overrides.log.jsonl, is append-only: one canonical JSON object per line with
`event` (created / applied / expired / removed), the override fields, `run_id`, the hook outcome,
`prev` (the previous line's sha256, or 64 zeros) and `sha256` (over the line without that key).
An edited line no longer matches its own sha256; a deleted line breaks the next line's `prev`.

Hooks, from custodiet.toml:

    [hooks]
    on_override = ["{python} tools/notify_override.py"]   # each gets the event as JSON on stdin
    hook_required = false                                 # true: a failing hook fails the run
    hook_timeout_s = 30

This module never decides whether a run passes; gate G8 does, from the files it reads."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict, TypeGuard

from .schema import canonical, is_list, is_obj

# JSON/TOML objects (json.loads and tomllib return Any: the stdlib boundary); every reader checks them.
JsonObj = dict[str, Any]

# tomllib is new in Python 3.11; the package supports 3.10, where importing it failed and took this
# whole module (and G8) down with it. On 3.10 a TOML file is now refused with a clear message instead.
if sys.version_info >= (3, 11):
    import tomllib
    TOMLError: type[ValueError] = tomllib.TOMLDecodeError

    def _toml_loads(text: str) -> JsonObj:
        return tomllib.loads(text)
else:
    class TOMLError(ValueError):
        pass

    def _toml_loads(text: str) -> JsonObj:
        raise TOMLError("reading TOML needs Python 3.11 or newer (tomllib)")

def toml_loads(text: str) -> JsonObj:
    """Public TOML reader for the package's other modules (receipt.py): tomllib on 3.11+, a TOMLError before."""
    return _toml_loads(text)


NO_REASON = "no reason given"
MAX_DAYS = 90
GENESIS = "0" * 64
LOG_REL = Path(".custodiet") / "overrides.log.jsonl"
EVENTS = ("created", "applied", "expired", "removed")

# G8 checks an override may cover, and the ones it may not (overriding those would turn the gate off).
OVERRIDABLE = frozenset({"scope_missing", "scope_extra", "out_of_scope", "version_pin", "coverage"})
NON_OVERRIDABLE = frozenset({"sha256", "stale_hash", "interpreter", "registry", "schema", "log", "hook"})

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_WILD = re.compile(r"[*?\[\]{}]")
REQUIRED = ("step", "rule", "item", "by", "date", "expires", "bound_to")


class OverrideError(ValueError):
    pass


@dataclass(frozen=True)
class Override:
    step: str
    rule: str
    item: str
    reason: str
    by: str
    date: _dt.date
    expires: _dt.date
    bound_to: str

    def key(self) -> tuple[str, str, str]:
        return (self.step, self.rule, self.item)

    def as_dict(self) -> JsonObj:
        d = asdict(self)
        d["date"], d["expires"] = self.date.isoformat(), self.expires.isoformat()
        return d


def _date(v: object, name: str) -> _dt.date:
    if isinstance(v, _dt.datetime):
        return v.date()
    if isinstance(v, _dt.date):
        return v
    if isinstance(v, str):
        try:
            return _dt.date.fromisoformat(v)
        except ValueError:
            pass
    raise OverrideError(f"{name} {v!r} is not a date (YYYY-MM-DD)")


def parse_entry(entry: object) -> Override:
    """One overrides.toml entry, validated on its own (not against any violation). Raises OverrideError."""
    if not is_obj(entry):
        raise OverrideError("entry is not a table")
    d = entry
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise OverrideError(f"missing {', '.join(missing)}")
    extra = sorted(set(d) - set(REQUIRED) - {"reason"})
    if extra:
        raise OverrideError(f"unknown fields {extra}")
    for k in ("step", "rule", "item", "by", "bound_to"):
        if not isinstance(d[k], str) or not d[k].strip():
            raise OverrideError(f"{k} must be a non-empty string")
    for k in ("step", "rule", "item"):
        if _WILD.search(d[k]):
            raise OverrideError(f"{k} {d[k]!r} is a wildcard; an override names one exact item")
    if d["item"].endswith("/") or d["item"] in (".", ".."):
        raise OverrideError(f"item {d['item']!r} is a directory; an override names one exact item")
    if d["rule"] in NON_OVERRIDABLE:
        raise OverrideError(f"rule {d['rule']} cannot be overridden")
    if d["rule"] not in OVERRIDABLE:
        raise OverrideError(f"unknown rule {d['rule']!r}")
    if not _HEX64.match(d["bound_to"]):
        raise OverrideError("bound_to must be a lowercase sha256 hex digest")
    reason = d.get("reason", "")
    if not isinstance(reason, str):
        raise OverrideError("reason must be a string")
    date, expires = _date(d["date"], "date"), _date(d["expires"], "expires")
    if expires < date:
        raise OverrideError(f"expires {expires} is before date {date}")
    if (expires - date).days > MAX_DAYS:
        raise OverrideError(f"expires {expires} is {(expires - date).days} days after {date}; at most {MAX_DAYS}")
    return Override(d["step"], d["rule"], d["item"], reason.strip() or NO_REASON, d["by"], date, expires,
                    d["bound_to"])


def load(path: str | Path) -> tuple[list[Override], list[str]]:
    """(valid entries, refusals). A missing file means no overrides. Duplicate keys are refused."""
    path = Path(path)
    if not path.exists():
        return [], []
    try:
        cfg = _toml_loads(path.read_text(encoding="utf-8"))
    except (OSError, TOMLError) as e:
        return [], [f"{path.name} is not valid TOML: {e}"]
    raw: object = cfg.get("override", [])
    if not is_list(raw):
        return [], [f"{path.name}: `override` must be an array of tables"]
    good: list[Override] = []
    bad: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for i, d in enumerate(raw, 1):
        try:
            o = parse_entry(d)
        except OverrideError as e:
            bad.append(f"{path.name} entry {i} refused: {e}")
            continue
        if o.key() in seen:
            bad.append(f"{path.name} entry {i} refused: duplicate override for {o.step} {o.rule} {o.item}")
            continue
        seen.add(o.key())
        good.append(o)
    return good, bad


def status(o: Override, *, at: _dt.date, current: str) -> str | None:
    """None if the override covers its item at date `at` given the item's current sha256, else why not."""
    if o.date > at:
        return f"dated {o.date}, after the run ({at})"
    if at > o.expires:
        return f"expired on {o.expires}"
    if current != o.bound_to:
        return f"bound_to {o.bound_to[:12]} does not match the item's current sha256 {current[:12]} (item changed)"
    return None


def item_digest(root: Path, item: str, *, value: str | None = None) -> str:
    """sha256 an override binds to: the file's bytes, or, for a non-file item (a family, a version),
    the given value string."""
    if value is not None:
        return hashlib.sha256(value.encode()).hexdigest()
    p = (root / item)
    if not p.is_file():
        raise OverrideError(f"{item} is not a file under {root}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ log

def log_path(root: str | Path) -> Path:
    return Path(root) / LOG_REL


def line_digest(line: JsonObj) -> str:
    return hashlib.sha256(canonical({k: v for k, v in line.items() if k != "sha256"}).encode()).hexdigest()


def read_log(root: str | Path) -> tuple[list[JsonObj], list[str]]:
    """(parsed lines, problems). Lines that are not JSON objects are problems and are skipped."""
    p = log_path(root)
    if not p.exists():
        return [], []
    lines: list[JsonObj] = []
    problems: list[str] = []
    for n, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            problems.append(f"log line {n} is blank")
            continue
        try:
            d: object = json.loads(raw)
        except ValueError:
            problems.append(f"log line {n} is not JSON")
            continue
        if not is_obj(d):
            problems.append(f"log line {n} is not an object")
            continue
        d["_n"] = n
        lines.append(d)
    return lines, problems


def verify_chain(lines: list[JsonObj]) -> list[str]:
    """Problems with the hash chain (empty = intact)."""
    out: list[str] = []
    prev: object = GENESIS
    for d in lines:
        n = d.get("_n", "?")
        body = {k: v for k, v in d.items() if k != "_n"}
        if body.get("event") not in EVENTS:
            out.append(f"log line {n}: unknown event {body.get('event')!r}")
        if body.get("sha256") != line_digest(body):
            out.append(f"log line {n} does not match its own sha256 (line edited)")
        if body.get("prev") != prev:
            out.append(f"log line {n}: prev does not match the line before it (a line was deleted, inserted or reordered)")
        prev = body.get("sha256", "")
    return out


def log_head(root: str | Path) -> str | None:
    lines, _ = read_log(root)
    head: str | None = lines[-1].get("sha256") if lines else None
    return head


class Hooks(TypedDict):
    on_override: list[str]
    hook_required: bool
    hook_timeout_s: int | float


class HookOutcome(TypedDict):
    command: str
    ok: bool
    detail: str


def load_hooks(root: str | Path) -> Hooks:
    """[hooks] from custodiet.toml: on_override (list of command strings), hook_required, hook_timeout_s."""
    p = Path(root) / "custodiet.toml"
    cfg: JsonObj = _toml_loads(p.read_text(encoding="utf-8")).get("hooks", {}) if p.exists() else {}
    cmds: object = cfg.get("on_override", [])
    if not _str_list(cmds):
        raise OverrideError("[hooks] on_override must be a list of command strings")
    req: object = cfg.get("hook_required", False)
    if not isinstance(req, bool):
        raise OverrideError("[hooks] hook_required must be true or false")
    t: object = cfg.get("hook_timeout_s", 30)
    if not isinstance(t, (int, float)) or isinstance(t, bool) or t <= 0:
        raise OverrideError("[hooks] hook_timeout_s must be a positive number")
    return {"on_override": cmds, "hook_required": req, "hook_timeout_s": t}


def _str_list(v: object) -> TypeGuard[list[str]]:
    return is_list(v) and all(isinstance(c, str) for c in v)


def _argv(cmd: str) -> list[str]:
    argv = shlex.split(cmd)
    if not argv:
        raise OverrideError("empty hook command")
    argv = [sys.executable if a == "{python}" else a for a in argv]
    if argv[0] in ("python", "python3"):
        argv[0] = sys.executable
    return argv


def run_hooks(root: str | Path, event: JsonObj, hooks: Hooks | None = None) -> list[HookOutcome]:
    """Run every on_override command with the event as JSON on stdin, in `root`. One outcome per command."""
    hooks = hooks if hooks is not None else load_hooks(root)
    payload = canonical(event)
    out: list[HookOutcome] = []
    for cmd in hooks["on_override"]:
        try:
            r = subprocess.run(_argv(cmd), input=payload, capture_output=True, text=True, cwd=root,
                               timeout=hooks["hook_timeout_s"])
            ok, detail = r.returncode == 0, f"exit {r.returncode}"
            if not ok:
                detail += f": {(r.stderr or r.stdout).strip()[-200:]}"
        except subprocess.TimeoutExpired:
            ok, detail = False, f"timeout after {hooks['hook_timeout_s']}s"
        except (OSError, OverrideError) as e:
            ok, detail = False, f"could not run: {e}"
        out.append({"command": cmd, "ok": ok, "detail": detail})
    return out


def append_event(root: str | Path, event: str, o: Override, *, run_id: str | None = None,
                 time: str | None = None, hooks: bool = True) -> JsonObj:
    """Append one event line (running the hooks first, recording their outcome). Returns the line.
    The caller fails the run when `hook_required` is true and any hook failed (see `hook_failed`)."""
    if event not in EVENTS:
        raise OverrideError(f"unknown event {event!r}")
    root = Path(root)
    ev: JsonObj = {"time": time or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
          "event": event, "step": o.step, "rule": o.rule, "item": o.item, "reason": o.reason or NO_REASON,
          "by": o.by, "expires": o.expires.isoformat(), "bound_to": o.bound_to, "run_id": run_id}
    cfg = load_hooks(root)
    outcomes = run_hooks(root, ev, cfg) if hooks else []
    lines, _ = read_log(root)
    line: JsonObj = dict(ev, hook=outcomes, hook_required=cfg["hook_required"],
                prev=lines[-1].get("sha256", GENESIS) if lines else GENESIS)
    line["sha256"] = line_digest(line)
    p = log_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(canonical(line) + "\n")
    return line


def hook_failed(line: JsonObj) -> bool:
    hooks: list[JsonObj] = line.get("hook", [])
    return any(not h.get("ok", False) for h in hooks)


def toml_entry(o: Override) -> str:
    """The overrides.toml text for one entry (what the GUI's Override dialog writes)."""
    reason = "" if o.reason == NO_REASON else o.reason
    return ("[[override]]\n"
            f"step = {json.dumps(o.step)}\nrule = {json.dumps(o.rule)}\nitem = {json.dumps(o.item)}\n"
            f"reason = {json.dumps(reason)}\nby = {json.dumps(o.by)}\n"
            f"date = {o.date.isoformat()}\nexpires = {o.expires.isoformat()}\n"
            f"bound_to = {json.dumps(o.bound_to)}\n")


def create(root: str | Path, o: Override, *, time: str | None = None) -> JsonObj:
    """Write the entry to overrides.toml and log `created`. Returns the log line."""
    root = Path(root)
    p = root / "overrides.toml"
    existing, _ = load(p)
    if any(e.key() == o.key() for e in existing):
        raise OverrideError(f"an override for {o.step} {o.rule} {o.item} already exists")
    with open(p, "a", encoding="utf-8") as f:
        f.write(("\n" if p.exists() and p.stat().st_size else "") + toml_entry(o))
    return append_event(root, "created", o, time=time)
