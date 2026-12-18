#!/usr/bin/env python3
"""Heartbeat limits of emitted certificates (decision 4; v0.1.8.1 step hb): planted cases and sabotage checks.

    python tools/hb_faults.py [--lean] [--sabotage]

Without flags (seconds, no Lean):
  emit       custodes_cert.emit writes no maxHeartbeats option by default, exactly `set_option maxHeartbeats N` for
             a declared N, and refuses 0, a value above the ceiling and a non-integer, each for its named reason.
  sidecar    custodes_cert.heartbeats.declared reads `max_heartbeats` from the sidecar beside a certificate and
             refuses a bad declaration (named reason), never replacing it by the default.
  run        custodes_cert.run names a check that runs out of heartbeats `heartbeats-exceeded` (ERROR, never
             ACCEPT or REJECT; the Lean call is replaced by a recorded log), and refuses a bad declaration before
             calling Lean; `python -m custodes_cert.run` refuses a certificate whose sidecar is bad.
  G2         the emitted-certificate heartbeat rule of gates/g2_axioms.py refuses each planted case for exactly its
             named reasons (an emitter that writes an undeclared raise, the old blanket `maxHeartbeats 0`, a wrong
             value, a declaration it ignores; a sidecar above the ceiling, 0, malformed; a certificate that does
             not emit) and passes the shipped corpora.
--lean      runs Lean (about 3 GB and a few seconds per run; use tools/timed.sh with a budget): a certificate whose
            sidecar declares a limit it exceeds is refused `heartbeats-exceeded` in the default (asynchronous)
            elaboration mode by `python -m custodes_cert.run` and by G3's compile path (gates/g3_replay.py
            compile_module); the same certificate with no declaration, and with a declared 300000, is ACCEPTed.
--sabotage  copies each check to a *_sabotage_tmp file with one condition weakened; the copy must let the planted
            case aimed at that condition through; the copy is then deleted. Covered: the G2 emitted rule (undeclared,
            emitted ceiling, declared ceiling, declaration written, mismatch), run.py's heartbeats-exceeded naming,
            the ceiling in heartbeats.check_value, and the old emitter header (G2 must refuse every certificate).

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "python"
PKG = PY / "custodes_cert"
G2 = ROOT / "gates" / "g2_axioms.py"
sys.path.insert(0, str(PY))
sys.path.insert(0, str(ROOT))
from custodes_cert import emit, heartbeats, run as crun  # noqa: E402

SAMPLE = PY / "examples" / "det.json"
npass = nfail = 0


def ok(name: str, cond: bool, detail: str = "") -> None:
    global npass, nfail
    if cond:
        npass += 1
        print(f"ok   {name}")
    else:
        nfail += 1
        print(f"FAIL {name}{': ' + detail if detail else ''}")


def load_module(path: Path, name: str, package: str | None = None) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    if package is not None:
        mod.__package__ = package
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def rule_of(e: BaseException) -> str:
    return str(e).split(":", 1)[0]


def raises(fn: Callable[[], object]) -> str | None:
    try:
        fn()
    except heartbeats.HeartbeatError as e:
        return rule_of(e)
    except ValueError as e:
        return f"ValueError {e}"
    return None


def sample() -> dict[str, Any]:
    c: dict[str, Any] = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return c


# ------------------------------------------------------------------ emit and sidecar

EMIT_REFUSALS: list[tuple[str, object, str]] = [
    ("zero", 0, heartbeats.R_ABOVE),
    ("above the ceiling", 10 ** 9, heartbeats.R_ABOVE),
    ("negative", -5, heartbeats.R_BAD_SIDECAR),
    ("bool", True, heartbeats.R_BAD_SIDECAR),
    ("string", "300000", heartbeats.R_BAD_SIDECAR),
]


def emit_layer(emit_fn: Callable[..., tuple[str, str]] = emit.emit) -> dict[str, str | None]:
    c = sample()
    src, _ = emit_fn(c)
    ok("emit: no maxHeartbeats option without a declaration", "maxHeartbeats" not in src)
    src2, _ = emit_fn(c, None, "auto", 300000)
    ok("emit: a declared 300000 is written once, exactly", src2.count("maxHeartbeats") == 1
       and "\nset_option maxHeartbeats 300000\n" in src2)
    ok("emit: the declared source differs from the default only by that line",
       src2.replace("set_option maxHeartbeats 300000\n", "") == src)
    top = heartbeats.ceiling()
    ok("emit: the ceiling itself is allowed", f"maxHeartbeats {top}\n" in emit_fn(c, None, "auto", top)[0])
    got: dict[str, str | None] = {}
    for name, v, rule in EMIT_REFUSALS:
        # a non-int is passed to check_value, the gate emit applies: under the test suite's beartype claw a str
        # never reaches emit's body (the annotation refuses it first), and that is not the refusal under test
        def call(v: object = v) -> object:
            return emit_fn(c, None, "auto", v) if isinstance(v, int) else heartbeats.check_value(v)
        got[name] = raises(call)
        ok(f"emit: {name} ({v!r}) refused: {rule}", got[name] == rule, str(got[name]))
    return got


SIDECARS: list[tuple[str, str | None, int | None, str | None]] = [
    # (name, sidecar text or None, the declared value, or the rule that refuses it)
    ("no sidecar", None, None, None),
    ("sidecar without the key", 'expected = "ACCEPT"\n', None, None),
    ("declared within the ceiling", 'expected = "ACCEPT"\nmax_heartbeats = 300000\n', 300000, None),
    ("declared 0", "max_heartbeats = 0\n", None, heartbeats.R_ABOVE),
    ("declared above the ceiling", "max_heartbeats = 500000\n", None, heartbeats.R_ABOVE),
    ("declared as a string", 'max_heartbeats = "300000"\n', None, heartbeats.R_BAD_SIDECAR),
    ("declared in a table, not at top level", "[x]\nmax_heartbeats = 300000\n", None, heartbeats.R_BAD_SIDECAR),
    ("sidecar does not parse", "max_heartbeats = \n", None, heartbeats.R_BAD_SIDECAR),
]


def sidecar_layer() -> None:
    with tempfile.TemporaryDirectory(prefix="hb-side-") as td:
        for i, (name, text, value, rule) in enumerate(SIDECARS):
            cert = Path(td) / f"c{i}.json"
            cert.write_text("{}")
            if text is not None:
                (Path(td) / f"c{i}.meta.toml").write_text(text)
            try:
                got: object = heartbeats.declared(cert)
                why = None
            except heartbeats.HeartbeatError as e:
                got, why = None, rule_of(e)
            ok(f"sidecar: {name}: {rule or value}", got == value and why == rule, f"got {got!r}, {why}")


# ------------------------------------------------------------------ run.py

TIMEOUT_LOG = "/x/C.lean:40:2: error: (kernel) deterministic timeout\n"
ELAB_TIMEOUT_LOG = ("/x/C.lean:12:0: error: (deterministic) timeout at `whnf`, maximum number of heartbeats (1000) "
                    "has been reached\n")
REJECT_LOG = "/x/C.lean:40:2: error: Tactic `decide` proved that the proposition\n  ...\nis false\n"


class _Done:
    def __init__(self, rc: int, out: str) -> None:
        self.returncode, self.stdout, self.stderr = rc, out, ""


def run_with_log(mod: ModuleType, log: str, declared: int | None) -> dict[str, Any]:
    real = mod.subprocess.run
    calls: list[object] = []

    def fake(*a: object, **k: object) -> _Done:
        calls.append(a)
        return _Done(1, log)
    mod.subprocess.run = fake
    try:
        v: dict[str, Any] = mod.run_cert(sample(), timeout=60, max_heartbeats=declared)
    finally:
        mod.subprocess.run = real
    v["_lean_calls"] = len(calls)
    return v


def run_layer(mod: ModuleType = crun) -> dict[str, str]:
    got: dict[str, str] = {}
    for name, log, declared in (("kernel timeout, declared", TIMEOUT_LOG, 5000),
                                ("elaborator timeout, default", ELAB_TIMEOUT_LOG, None)):
        v = run_with_log(mod, log, declared)
        got[name] = str(v.get("reason", ""))
        ok(f"run: {name}: ERROR heartbeats-exceeded", v["verdict"] == "ERROR"
           and got[name].startswith(heartbeats.R_EXCEEDED + ":"), f"{v['verdict']} {got[name][:120]}")
    v = run_with_log(mod, REJECT_LOG, None)
    ok("run: a refuted certificate stays REJECT", v["verdict"] == "REJECT", v["verdict"])
    for name, declared, rule in (("declared 0", 0, heartbeats.R_ABOVE), ("declared above", 10 ** 7, heartbeats.R_ABOVE)):
        v = run_with_log(mod, TIMEOUT_LOG, declared)
        ok(f"run: {name}: ERROR {rule} before Lean runs", v["verdict"] == "ERROR" and v["_lean_calls"] == 0
           and str(v.get("reason", "")).startswith(rule + ":"), str(v.get("reason")))
    with tempfile.TemporaryDirectory(prefix="hb-main-") as td:
        cert = Path(td) / "c.json"
        shutil.copy(SAMPLE, cert)
        (Path(td) / "c.meta.toml").write_text("max_heartbeats = 0\n")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(PY)}
        r = subprocess.run([sys.executable, "-m", "custodes_cert.run", str(cert)], capture_output=True, text=True,
                           env=env, cwd=ROOT, timeout=120)
        out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
        ok("run CLI: a sidecar declaring 0 is refused (exit 2, heartbeats-above-ceiling), Lean never runs",
           r.returncode == 2 and str(out.get("reason", "")).startswith(heartbeats.R_ABOVE + ":"),
           f"rc={r.returncode} {r.stdout[:200]} {r.stderr[-200:]}")
    return got


# ------------------------------------------------------------------ G2, emitted certificates

def _blanket_zero(c: object, b: int | None, e: str, d: int | None) -> tuple[str, str]:
    src, res = emit.emit(c, b, e, d)   # the pre-hb header: maxHeartbeats 0 for every certificate
    return src.replace("set_option maxRecDepth 1000000\n", "set_option maxRecDepth 1000000\nset_option maxHeartbeats 0\n"), res


def _ignores(c: object, b: int | None, e: str, d: int | None) -> tuple[str, str]:
    return emit.emit(c, b, e, None)


def _plus_one(c: object, b: int | None, e: str, d: int | None) -> tuple[str, str]:
    return emit.emit(c, b, e, None if d is None else d + 1)


def _always_raise(c: object, b: int | None, e: str, d: int | None) -> tuple[str, str]:
    return emit.emit(c, b, e, 300000)


Emitter = Callable[[object, int | None, str, int | None], tuple[str, str]]
EM_CASES: list[tuple[str, str | None, Emitter, list[str]]] = [
    # (name, the certificate's sidecar or None, the emitter, the sorted rule names that must refuse it)
    ("default, no sidecar", None, emit.emit, []),
    ("sidecar without the key", 'expected = "ACCEPT"\n', emit.emit, []),
    ("declared within the ceiling", "max_heartbeats = 300000\n", emit.emit, []),
    ("declared above the ceiling", "max_heartbeats = 800000\n", emit.emit, ["heartbeats-above-ceiling"]),
    ("declared 0", "max_heartbeats = 0\n", emit.emit, ["heartbeats-above-ceiling"]),
    ("declared as a string", 'max_heartbeats = "300000"\n', emit.emit, ["heartbeats-bad-sidecar"]),
    ("sidecar does not parse", "max_heartbeats = \n", emit.emit, ["heartbeats-bad-sidecar"]),
    ("old emitter, blanket maxHeartbeats 0", None, _blanket_zero,
     ["heartbeats-above-ceiling", "heartbeats-undeclared"]),
    ("old emitter under a declaration", "max_heartbeats = 300000\n", _blanket_zero,
     ["heartbeats-above-ceiling", "heartbeats-mismatch"]),
    ("emitter writes an undeclared raise", None, _always_raise, ["heartbeats-undeclared"]),
    ("emitter ignores the declaration", "max_heartbeats = 300000\n", _ignores, ["heartbeats-mismatch"]),
    ("emitter writes another value", "max_heartbeats = 300000\n", _plus_one,
     ["heartbeats-mismatch", "heartbeats-mismatch"]),
    ("certificate does not emit", "BROKEN", emit.emit, ["heartbeats-unemittable"]),
]


def g2_run(mod: ModuleType) -> dict[str, list[str]]:
    ceiling = mod.load_heartbeat_policy()
    out: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="hb-g2-") as td:
        for i, (name, side, fn, _) in enumerate(EM_CASES):
            cert = Path(td) / f"c{i}.json"
            if side == "BROKEN":
                c = sample()
                c["sha256"] = "0" * 64
                cert.write_text(json.dumps(c))
            else:
                shutil.copy(SAMPLE, cert)
                if side is not None:
                    (Path(td) / f"c{i}.meta.toml").write_text(side)
            fails, _ = mod.emitted_heartbeat_findings([cert], Path(td), ceiling, fn, crun.auto_band)
            out[name] = sorted(f.split(":", 1)[0] for f in fails)
    return out


def g2_layer() -> None:
    import gates.g2_axioms as g2
    got = g2_run(g2)
    for name, _s, _f, want in EM_CASES:
        ok(f"G2 emitted: {name}: {want or 'passes'}", got[name] == want, str(got[name]))
    certs = g2.emitted_certs(ROOT, g2.load_cert_globs())
    fails, notes = g2.emitted_heartbeat_findings(certs, ROOT, g2.load_heartbeat_policy(), emit.emit, crun.auto_band)
    ok(f"G2 emitted: the shipped corpora pass ({len(certs)} certificates, {len(notes)} declared raises)",
       len(certs) >= 133 and not fails, "; ".join(fails[:3]))


# ------------------------------------------------------------------ sabotage

def sabotage_copy(src_path: Path, label: str, old: str, new: str, tmp: Path, caught: Callable[[Path], bool]) -> None:
    src = src_path.read_text(encoding="utf-8")
    ok(f"sabotage [{label}]: the target text is present exactly once", src.count(old) == 1)
    try:
        tmp.write_text(src.replace(old, new), encoding="utf-8", newline="\n")
        ok(f"sabotage [{label}]: caught", caught(tmp))
    finally:
        tmp.unlink(missing_ok=True)
        sys.modules.pop(f"custodes_cert.{tmp.stem}", None)
    ok(f"sabotage [{label}]: temporary copy deleted", not tmp.exists())


G2_SABOTAGE: list[tuple[str, str, str, str]] = [
    ("emitted undeclared raise not refused", '                bad.append(f"heartbeats-undeclared:',
     '                (lambda *_a: None)(f"heartbeats-undeclared:', "emitter writes an undeclared raise"),
    ("emitted ceiling not compared", "            if v.isdigit() and (int(v) == 0 or int(v) > ceiling):\n",
     "            if False:\n", "old emitter, blanket maxHeartbeats 0"),
    ("declared ceiling not compared", "                if d == 0 or d > ceiling:\n", "                if False:\n",
     "declared 0"),
    ("declared value need not be written", "        if declared is not None and str(declared) not in used:\n",
     "        if False:\n", "emitter ignores the declaration"),
    ("emitted value need not match", "            elif not v.isdigit() or int(v) != declared:\n",
     "            elif False:\n", "emitter writes another value"),
]


def sabotage() -> None:
    want = {n: w for n, _s, _f, w in EM_CASES}
    for label, old, new, case in G2_SABOTAGE:
        def caught(tmp: Path, case: str = case) -> bool:
            got = g2_run(load_module(tmp, "g2_axioms_sabotage_tmp"))
            return got[case] != want[case]
        sabotage_copy(G2, label, old, new, G2.with_name("g2_axioms_sabotage_tmp.py"), caught)

    def run_caught(tmp: Path) -> bool:
        mod = load_module(tmp, "custodes_cert.run_sabotage_tmp", "custodes_cert")
        v = run_with_log(mod, TIMEOUT_LOG, 5000)
        return not str(v.get("reason", "")).startswith(heartbeats.R_EXCEEDED + ":")
    sabotage_copy(PKG / "run.py", "run.py does not name heartbeats-exceeded", "        if heartbeats.exceeded(log):",
                  "        if False:", PKG / "run_sabotage_tmp.py", run_caught)

    def ceiling_caught(tmp: Path) -> bool:
        mod = load_module(tmp, "custodes_cert.heartbeats_sabotage_tmp", "custodes_cert")
        return raises(lambda: mod.check_value(10 ** 9)) != heartbeats.R_ABOVE
    sabotage_copy(PKG / "heartbeats.py", "heartbeats.check_value ceiling not compared", "    if n > top:\n",
                  "    if False:\n", PKG / "heartbeats_sabotage_tmp.py", ceiling_caught)

    def old_emitter_caught(tmp: Path) -> bool:
        import gates.g2_axioms as g2
        mod = load_module(tmp, "custodes_cert.emit_sabotage_tmp", "custodes_cert")
        certs = g2.emitted_certs(ROOT, g2.load_cert_globs())
        fails, _ = g2.emitted_heartbeat_findings(certs, ROOT, g2.load_heartbeat_policy(), mod.emit, crun.auto_band)
        undeclared = {f.split(": ")[1] for f in fails if f.startswith("heartbeats-undeclared:")}
        return len(undeclared) == len(certs)
    sabotage_copy(PKG / "emit.py", "emit.py restores the blanket maxHeartbeats 0 (G2 refuses every certificate)",
                  "set_option maxRecDepth 1000000\n{limit}", "set_option maxRecDepth 1000000\nset_option maxHeartbeats 0\n{limit}",
                  PKG / "emit_sabotage_tmp.py", old_emitter_caught)


# ------------------------------------------------------------------ Lean

def lean_layer() -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(PY)}
    with tempfile.TemporaryDirectory(prefix="hb-lean-") as td:
        cert = Path(td) / "c.json"
        shutil.copy(SAMPLE, cert)
        for name, side, want, rule in (("declared 1, exceeded", "max_heartbeats = 1\n", "ERROR", heartbeats.R_EXCEEDED),
                                       ("no declaration (Lean default)", None, "ACCEPT", None),
                                       ("declared 300000", "max_heartbeats = 300000\n", "ACCEPT", None)):
            sc = Path(td) / "c.meta.toml"
            sc.unlink(missing_ok=True)
            if side is not None:
                sc.write_text(side)
            r = subprocess.run([sys.executable, "-m", "custodes_cert.run", str(cert)], capture_output=True, text=True,
                               env=env, cwd=ROOT, timeout=1800)
            v = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
            reason = str(v.get("reason", ""))
            good = v.get("verdict") == want and (rule is None or reason.startswith(rule + ":"))
            if v.get("lean_file") and side is not None and want == "ACCEPT":
                good = good and "set_option maxHeartbeats 300000\n" in (ROOT / str(v["lean_file"])).read_text()
            ok(f"lean, custodes_cert.run (default async elaboration): {name}: {want} {rule or ''}".rstrip(), good,
               f"{v.get('verdict')} {reason[:200]} {r.stderr[-300:]}")
        from gates.common import GateError
        from gates.g3_replay import compile_module
        src, _ = emit.emit(sample(), crun.auto_band(sample()), "auto", 1)
        ud = Path(td) / "g3"
        ud.mkdir()
        try:
            compile_module(ROOT / "lean", src, "HbG3Cert", ud)
            msg = ""
        except GateError as e:
            msg = str(e)
        ok("lean, G3 compile path (gates/g3_replay.py compile_module, default async): declared 1 refused, "
           "deterministic timeout", heartbeats.exceeded(msg), msg[-300:] or "compiled")


def main(argv: list[str]) -> int:
    emit_layer()
    sidecar_layer()
    run_layer()
    g2_layer()
    if "--sabotage" in argv:
        sabotage()
    if "--lean" in argv:
        lean_layer()
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
