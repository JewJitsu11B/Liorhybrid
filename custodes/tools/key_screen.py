#!/usr/bin/env python3
"""Key-compatibility screen: golden reuse keys for a fixed set of inputs (pre-commit hook and CI).

    python tools/key_screen.py check [--base REV]                 # exit 1 on any finding
    python tools/key_screen.py update (--compat RULE | --key-break REASON)
    python tools/key_screen.py show

What it detects, and what it does not. The screen computes the G3 unit key, the path B keys and the self-test key
for a fixed set of synthetic inputs (a fake Lean host and a fake self-test checkout built in a temporary folder,
with the real key code and the real keyed gate files) and compares them with tests/golden_reuse_keys.json. A
difference means key GENERATION changed for those inputs: a keyed line of gates/g3_replay.py, gates/common.py,
gates/replay/*, declcert.py or declledger.py, a key function, or the self-test's input list. It does not prove
that the keys cover every dependency, and it says nothing about inputs outside the fixture: that is the job of
tests/test_key_soundness.py (differential tests and the transitive dependency audit).

Rule. A change that alters any golden key must, in the same change, update the golden file AND record why, as one
appended entry: `--compat RULE` (an old-to-new rule custodes_cert/keycompat.py understands, so records under the
old keys stay usable) or `--key-break REASON` (old records will be recomputed, automatically). `check --base REV`
compares with the golden file at REV (the pre-commit hook uses HEAD; CI uses the merge base with origin/main): a
key change without a new entry, an edited or dropped earlier entry, or an unknown rule is a finding.

This file, tests/test_key_screen.py and the golden file are outside every reuse key."""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_REL = Path("tests") / "golden_reuse_keys.json"
SCHEMA = "custodes.key-golden/1"
KINDS = ("baseline", "compat", "key_break")
PYTHON = (3, 14)          # the project's interpreter: the screen runs under it
TOOLCHAIN = "leanprover/lean4:v4.35.0"
NOTE = ("Golden keys detect a change in key generation for these fixture inputs only; they do not establish "
        "dependency coverage (tests/test_key_soundness.py does the differential and transitive-dependency checks).")

Json = dict[str, object]


def _w(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def fake_olean(imports: Sequence[str], note: str = "") -> bytes:
    """A .olean file with these imports and nothing else, laid out as Lean 4.35 writes one (tests/test_key_closure.py
    checks the reader on a file Lean wrote). `note` makes its content differ."""
    base = 1 << 41
    out = bytearray(b"olean\x02\x01".ljust(80, b"\0") + base.to_bytes(8, "little") + bytes(8))

    def put(tag: int, other: int, words: Sequence[int], tail: bytes = b"") -> int:
        at = len(out)
        out.extend(b"".join(w.to_bytes(8, "little") for w in ((tag << 56) | (other << 48), *words)) + tail)
        out.extend(bytes(-len(out) % 8))
        return base + at

    mods: list[int] = []
    for m in imports:
        name = 1
        for part in m.split("."):
            raw = part.encode() + b"\0"
            name = put(1, 2, (name, put(249, 0, (len(raw), len(raw), len(part)), raw), 0))
        mods.append(put(0, 1, (name,), bytes(3)))
    arr, none = put(246, 0, (len(mods), len(mods), *mods)), put(246, 0, (0, 0))
    out[88:96] = put(0, 5, (arr, none, none, none, none), bytes(1)).to_bytes(8, "little")
    return bytes(out) + note.encode()


def write_oleans(host: Path, built: Mapping[str, Sequence[str]]) -> dict[str, Path]:
    """A .olean file for each module of `built` (module -> its imports); module -> the file, as g3_replay._OLEANS."""
    out: dict[str, Path] = {}
    for m, imports in built.items():
        out[m] = host / ".lake" / "build" / "lib" / "lean" / (m.replace(".", "/") + ".olean")
        out[m].parent.mkdir(parents=True, exist_ok=True)
        out[m].write_bytes(fake_olean(imports, m))
    return out


BUILT = {"Lib": ["Lib.A"], "Lib.A": ["Dep"], "Dep": [], "Top": ["NoSrc", "Lib"], "NoSrc": [], "Other": []}


def _fake_host(d: Path) -> tuple[Path, dict[str, list[tuple[str, str]]], dict[str, Path]]:
    host = d / "host"
    _w(host / "lean-toolchain", TOOLCHAIN + "\n")
    srcs_text = {"Lib": "import Lib.A\n", "Lib/A": "/- header -/\nimport Dep\n", "Dep": "-- leaf\n",
                 "Top": "import NoSrc\nimport Lib\n"}
    srcs: dict[str, Path] = {}
    for m, s in srcs_text.items():
        _w(host / f"{m}.lean", s)
        srcs[m.replace("/", ".")] = host / f"{m}.lean"
    files = {m: [(".olean", hashlib.sha256(f"olean {m}".encode()).hexdigest())]
             for m in BUILT}
    return host, files, srcs


def _fake_selftest_root(d: Path) -> Path:
    r = d / "st"
    _w(r / "tools" / "selftest_advanced.py", "# fixture: the self-test\n")
    _w(r / "tools" / "selftest_sample.py", "# fixture: its sampler\n")
    _w(r / "tools" / "requirements-lock.txt", "sympy==1.14.0 --hash=sha256:" + "0" * 64 + "\n")
    _w(r / "docs" / "explainer" / "claims.toml", "count = []\ntotal = []\nmutant = []\n")
    _w(r / "docs" / "explainer" / "paper.tex", "fixture paper\n")
    _w(r / "python" / "check_x.py", "print(1)\n")
    _w(r / "python" / "custodes_cert" / "under_test.py", "X = 1\n")
    _w(r / "targets" / "t.toml", 'name = "t"\nroot = ".."\n[lean]\nmode = "project"\nproject = "proj"\n')
    _w(r / "proj" / "lean-toolchain", TOOLCHAIN + "\n")
    _w(r / "proj" / "lake-manifest.json", '{"packages": []}\n')
    _w(r / "cadabra" / "run.sh", "echo fixture\n")
    _w(r / "tools" / "fixtures" / "g2_fail_partial" / "a.lean", "partial def f : Nat := f\n")
    _w(r / "gates" / "g1_tokens.py", '    "sorry": r"\\bsorry\\b",\n')
    (r / "gates" / "fixtures" / "g1" / "fail_sorry").mkdir(parents=True, exist_ok=True)
    return r


FIXED_ENV: Json = {"python": {"version": "3.14.0 fixture", "gil_disabled": True},
                   "cadabra": {"cadabra2": "exit 0: 2.4.5.4", "on_path": True, "python3.12": "exit 0: 3.12"},
                   "lean_binaries": {"t:lean": "1" * 64, "t:lake": "2" * 64},
                   "python_packages": {"sympy": "3" * 64}}


def _modules() -> tuple[ModuleType, ModuleType]:
    for p in (str(ROOT), str(ROOT / "python")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from gates import g3_replay as g3
    from tools import selftest_sample as ss
    return g3, ss


def compute(g3: ModuleType | None = None, ss: ModuleType | None = None) -> dict[str, str]:
    """The golden-key fixture's keys, by name."""
    mg, ms = _modules()
    g3, ss = g3 or mg, ss or ms
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="keyscreen-") as td:
        host, files, srcs = _fake_host(Path(td))
        cache = cast(dict[str, object], g3._MODULES)
        oleans = cast(dict[str, object], g3._OLEANS)
        cache[str(host)], oleans[str(host)] = (files, srcs), write_oleans(host, BUILT)
        try:
            cert = "import Lib\ntheorem t : True := trivial\n"
            cases: dict[str, tuple[list[str], dict[str, str]]] = {
                "library": (["Lib", "Lib.A"], {}),
                "cert": ([g3.content_module("G3Cert", cert)], {g3.content_module("G3Cert", cert): cert}),
                "fallback": (["Top"], {}),
            }
            for name, (mods, sources) in cases.items():
                out[f"g3.unit.{name}"] = cast(str, g3.unit_key(name, host, mods, sources))
                for m, k in cast(dict[str, str], g3.pathb_keys(host, mods, sources)).items():
                    out[f"g3.pathb.{name}.{m}"] = k
        finally:
            cache.pop(str(host), None)
            oleans.pop(str(host), None)
        r = _fake_selftest_root(Path(td))
        inputs = cast(Sequence[tuple[str, str]], ss.key_inputs(r, env=FIXED_ENV))
        out["selftest.key"] = cast(str, ss.key_of(inputs))
        out["selftest.input_names"] = hashlib.sha256(
            json.dumps(sorted(n for n, _ in inputs)).encode()).hexdigest()
    return out


def keys_sha(keys: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(sorted(keys.items())), separators=(",", ":")).encode()).hexdigest()


def screen(computed: Mapping[str, str], golden: Mapping[str, object] | None,
           base: Mapping[str, object] | None) -> list[str]:
    """Every finding (empty: the screen passes)."""
    from custodes_cert import keycompat
    if golden is None:
        return [f"{GOLDEN_REL} missing: run `python tools/key_screen.py update --key-break 'baseline'`"]
    p: list[str] = []
    keys = cast(Mapping[str, str], golden.get("keys") or {})
    changes = cast(list[Json], golden.get("changes") or [])
    diff = sorted(n for n in set(keys) | set(computed) if keys.get(n) != computed.get(n))
    if diff:
        p.append("reuse keys differ from the golden file for: " + ", ".join(diff) + ". Key generation changed. "
                 "Record it in the same change: `python tools/key_screen.py update --compat RULE` (old records stay "
                 "usable through custodes_cert/keycompat.py) or `--key-break REASON` (old records are recomputed)")
    if not changes:
        p.append("golden file has no change history")
        return p
    prev = ""
    for i, c in enumerate(changes):
        kind = c.get("kind")
        if kind not in KINDS:
            p.append(f"change {i}: unknown kind {kind!r}")
        if kind == "compat" and c.get("rule") not in keycompat.RULES:
            p.append(f"change {i}: compat rule {c.get('rule')!r} is not one keycompat.RULES understands")
        if kind == "key_break" and len(str(c.get("reason") or "").strip()) < 10:
            p.append(f"change {i}: key_break without a reason")
        if c.get("previous", "") != prev:
            p.append(f"change {i}: previous does not chain to the entry before it")
        prev = str(c.get("keys_sha", ""))
    if prev != keys_sha(keys):
        p.append("the last change entry does not record the golden keys (keys edited without an entry)")
    if base is not None:
        bkeys = cast(Mapping[str, str], base.get("keys") or {})
        bchanges = cast(list[Json], base.get("changes") or [])
        if changes[:len(bchanges)] != bchanges:
            p.append("an earlier change entry was edited or dropped (the history is append-only)")
        if dict(bkeys) != dict(keys) and len(changes) <= len(bchanges):
            p.append("golden keys changed against the base without a new compat or key_break entry")
    return p


def load(p: Path) -> Json | None:
    try:
        d: object = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(Json, d) if isinstance(d, dict) else None


def load_at(rev: str) -> Json | None:
    """The golden file as committed at `rev` (None if absent there or git fails)."""
    try:
        prefix = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-prefix"], capture_output=True,
                                text=True, check=True, timeout=60).stdout.strip()
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{prefix}{GOLDEN_REL.as_posix()}"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    try:
        d: object = json.loads(r.stdout)
    except ValueError:
        return None
    return cast(Json, d) if isinstance(d, dict) else None


def project_python() -> str | None:
    """The project's interpreter ($CUSTODES_VENV, else ~/.venvs/custodes), if it exists."""
    venv = Path(os.environ.get("CUSTODES_VENV") or Path.home() / ".venvs" / "custodes")
    py = venv / "bin" / "python"
    return str(py) if py.is_file() else None


def main(argv: list[str] | None = None) -> int:
    if sys.version_info[:2] != PYTHON:
        # the code input no longer depends on the interpreter (g3_replay._canon), but the gate code is only run
        # under the project's mandatory one (tools/setup_env.sh), so the screen runs there
        py = project_python()
        if py is None:
            print(f"KEY SCREEN SKIPPED: needs Python {PYTHON[0]}.{PYTHON[1]} (the project venv, tools/setup_env.sh); "
                  "CI runs it in tests/test_key_screen.py")
            return 0
        os.execv(py, [py, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
    ap = argparse.ArgumentParser(prog="python tools/key_screen.py", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check")
    ck.add_argument("--base", default="", help="compare the history with the golden file at this revision")
    up = sub.add_parser("update")
    how = up.add_mutually_exclusive_group(required=True)
    how.add_argument("--compat", default="", help="a keycompat.RULES name")
    how.add_argument("--key-break", default="", help="why old records cannot be reused (they are recomputed)")
    sub.add_parser("show")
    a = ap.parse_args(argv)
    gp = ROOT / GOLDEN_REL
    computed = compute()
    if a.cmd == "show":
        print(json.dumps(computed, indent=1))
        return 0
    golden = load(gp)
    if a.cmd == "check":
        base = load_at(a.base) if a.base else None
        problems = screen(computed, golden, base)
        for x in problems:
            print(f"KEY SCREEN: {x}")
        print("KEY SCREEN " + ("FAIL" if problems else "PASS") + f" ({len(computed)} fixture keys; {NOTE})")
        return 1 if problems else 0
    from custodes_cert import keycompat
    if a.compat and a.compat not in keycompat.RULES:
        print(f"unknown compat rule {a.compat!r}; known: {', '.join(sorted(keycompat.RULES))}")
        return 2
    old = golden or {"schema": SCHEMA, "keys": {}, "changes": []}
    changes = list(cast(list[Json], old.get("changes") or []))
    okeys = cast(Mapping[str, str], old.get("keys") or {})
    entry: Json = {"kind": "baseline" if not changes else ("compat" if a.compat else "key_break"),
                   "previous": str(changes[-1]["keys_sha"]) if changes else "", "keys_sha": keys_sha(computed),
                   "changed": sorted(n for n in set(okeys) | set(computed) if okeys.get(n) != computed.get(n)),
                   "date": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    entry["rule" if a.compat else "reason"] = a.compat or a.key_break
    doc: Json = {"schema": SCHEMA, "note": NOTE, "keys": dict(sorted(computed.items())), "changes": changes + [entry]}
    gp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"golden keys written: {gp} ({entry['kind']}, {len(cast(list[str], entry['changed']))} key(s) changed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
