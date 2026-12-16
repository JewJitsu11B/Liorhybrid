"""Tool run certificates, schema custodes.toolcert/1 (docs/plans/TOOLS_AND_RUNNER_PLAN.md section 2b).

Every tool step writes a result JSON (format frozen in docs/plans/ALL_GREEN_PLAN.md); the runner turns it,
together with the step's entry in steps.toml, into one of these certificates:

    {"schema": "custodes.toolcert/1", "step", "tool", "version", "pin", "interpreter", "gil_off",
     "command", "config", "scope_declared", "scope_actual", "coverage", "result", "faults",
     "waivers", "run_id", "time", "log_head", "sha256"}

`scope_declared` is copied from the registry, `scope_actual` from the tool's own output, never from the
declaration. The sha256 covers every other key, in the same canonical JSON as custodes.cert/1
(schema.canonical). This module only builds, writes and reads certificates; gate G8 judges them."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, TypeGuard

from .schema import canonical, is_list, is_obj

# A tool certificate, step table, tool result or waiver as JSON/TOML objects. They come from json.loads and
# tomllib (both return Any: the stdlib boundary); structure_problems and G8 check their shape.
JsonObj = dict[str, Any]

TOOLCERT_SCHEMA = "custodes.toolcert/1"

RESULT_KEYS = ("tool", "version", "command", "scope_actual", "coverage", "result")
CERT_KEYS = ("schema", "step", "tool", "version", "pin", "interpreter", "gil_off", "command", "config",
             "scope_declared", "scope_actual", "coverage", "result", "faults", "waivers", "run_id",
             "time", "log_head", "sha256")
WAIVER_KEYS = ("step", "rule", "item", "reason", "expires", "bound_to")


class ToolcertError(ValueError):
    pass


def digest(cert: JsonObj) -> str:
    """sha256 over the canonical JSON of every key except sha256 itself."""
    return hashlib.sha256(canonical({k: v for k, v in cert.items() if k != "sha256"}).encode()).hexdigest()


def _scope_actual(sa: object) -> JsonObj:
    if not is_obj(sa):
        raise ToolcertError("scope_actual must be an object")
    sad = sa
    files: object = sad.get("files", {})
    if not _str_map(files):
        raise ToolcertError("scope_actual.files must map path -> sha256")
    out: JsonObj = {"files": dict(files),
                    "families": list(sad.get("families", [])),
                    "items": list(sad.get("items", []))}
    for k, v in sad.items():
        if k not in out:
            out[k] = v
    return out


def _str_map(v: object) -> TypeGuard[dict[str, str]]:
    return is_obj(v) and all(isinstance(k, str) and isinstance(x, str) for k, x in v.items())


def _waiver(w: object) -> dict[str, str]:
    if not is_obj(w):
        raise ToolcertError(f"waiver is not an object: {w!r}")
    wd = w
    missing = [k for k in WAIVER_KEYS if k not in wd and k != "reason"]
    if missing:
        raise ToolcertError(f"waiver lacks {missing}")
    out = {k: str(wd[k]) for k in WAIVER_KEYS if k in wd}
    if not out.get("reason"):
        out["reason"] = "no reason given"
    return out


def build(step: object, result: object, *, interpreter: str, gil_off: bool, waivers: list[Any],
          pin: str | None = None, run_id: str | None = None, time: str | None = None,
          config: dict[str, str] | None = None, log_head: str | None = None) -> JsonObj:
    """A custodes.toolcert/1 certificate for one tool run.

    step      the [[step]] table from steps.toml (id, scope, ...); `pin` defaults to step["pin"]
    result    the tool step result JSON
    interpreter, gil_off   what actually ran the tool ("venv" = 3.14t; "sage", "cadabra", ...)
    waivers   the override entries applied in this run (see custodes_cert.overrides); any JSON values,
              each checked by _waiver
    config    the tool's config files, path -> sha256
    log_head  sha256 of the last override-log line when the certificate was written"""
    if not is_obj(step) or "id" not in step:
        raise ToolcertError("step must be a steps.toml [[step]] table with an id")
    if not is_obj(result):
        raise ToolcertError("result must be an object")
    missing = [k for k in RESULT_KEYS if k not in result]
    if missing:
        raise ToolcertError(f"tool step result lacks {missing}")
    pin = pin if pin is not None else step.get("pin")
    if pin is None:
        raise ToolcertError(f"no pin for tool {result['tool']!r}: pass pin= from [tool.{result['tool']}]")
    command: object = result["command"]
    if not is_list(command) or not all(isinstance(a, str) for a in command):
        raise ToolcertError("command must be an argv list of strings")
    cert: JsonObj = {
        "schema": TOOLCERT_SCHEMA,
        "step": str(step["id"]),
        "tool": str(result["tool"]),
        "version": str(result["version"]),
        "pin": str(pin),
        "interpreter": str(interpreter),
        "gil_off": bool(gil_off),
        "command": list(command),
        "config": dict(config or {}),
        "scope_declared": dict(step.get("scope", {})),
        "scope_actual": _scope_actual(result["scope_actual"]),
        "coverage": dict(result["coverage"]),
        "result": dict(result["result"]),
        "faults": list(result.get("faults", [])),
        "waivers": [_waiver(w) for w in waivers],
        "run_id": run_id or uuid.uuid4().hex,
        "time": time or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "log_head": log_head,
    }
    cert["sha256"] = digest(cert)
    return cert


def structure_problems(cert: object) -> list[str]:
    """Structural problems (empty list = well formed). Does not judge scope; that is G8's job."""
    if not is_obj(cert):
        return ["certificate is not a JSON object"]
    c = cert
    out: list[str] = []
    if c.get("schema") != TOOLCERT_SCHEMA:
        out.append(f"schema is {c.get('schema')!r}, expected {TOOLCERT_SCHEMA!r}")
    for k in CERT_KEYS:
        if k not in c:
            out.append(f"missing key {k!r}")
    extra = sorted(set(c) - set(CERT_KEYS))
    if extra:
        out.append(f"unknown keys {extra}")
    if out:
        return out
    sa: object = c["scope_actual"]
    if not is_obj(sa) or not isinstance(sa.get("files"), dict):
        out.append("scope_actual.files must be an object")
    if not isinstance(c["scope_declared"], dict):
        out.append("scope_declared must be an object")
    if not isinstance(c["gil_off"], bool):
        out.append("gil_off must be a boolean")
    if not isinstance(c["waivers"], list):
        out.append("waivers must be a list")
    if not isinstance(c["coverage"], dict):
        out.append("coverage must be an object")
    try:
        _dt.datetime.fromisoformat(c["time"])
    except (TypeError, ValueError):
        out.append(f"time {c['time']!r} is not an ISO-8601 timestamp")
    return out


def sha_ok(cert: JsonObj) -> bool:
    return cert.get("sha256") == digest(cert)


def write(path: str | Path, cert: JsonObj) -> None:
    Path(path).write_text(canonical(cert) + "\n", encoding="utf-8")


def load(path: str | Path) -> Any:
    """The parsed JSON, unchecked (json.loads returns Any): it may not even be an object.
    Check it with structure_problems before reading keys."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ToolcertError(f"cannot read tool certificate {path}: {e}") from e
