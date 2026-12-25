#!/usr/bin/env python3
"""Advanced self-test: an A/B test of docs/explainer/gluing_obstructions.tex against this checkout.

    custodiet selftest --advanced            # from a clone, after `bash tools/setup_env.sh`
    python tools/selftest_advanced.py [--jobs N] [--out DIR] [--skip-gates] [--skip-kernel] [--g3-cold]
                                      [--full | --sample]

Full or sampled (tools/selftest_sample.py): a full run when no full run is recorded under the current input
key (a sha256 over everything the verdict can depend on), or with --full; otherwise a sampled run, a real run
of a stratified sample of the claims and planted faults that reports `sampled k of n claims, j of m faults`
with its own verdict. --sample forces a sampled run without consulting the record (measurement and tests).
Every run is appended to the trend log, and the report carries its trend section.

G3 on the real targets is taken from the pass ledger (python/custodes_cert/passledger.py) when the battery's
G3 recorded a signed PASS for exactly the same tree, binaries, toolchain and gate code; otherwise it runs. The
output says which for each target, before the run and as G3 reported it. --g3-cold always runs G3.

A side: every count, total, version and gate claim of the paper is recomputed and compared with the
number the paper states (read from the .tex, never stored). B side: planted faults, each in an overlay
copy, must be caught for their stated reason: Lean data the re-checks read, the re-checks' own code,
Lean modules the kernel must refuse, the paper itself, and the gates (under G0). The checkout is
hashed before and after and must be unchanged.

Exit: 0 all held; 1 a claim failed, a fault was missed or the checkout changed; 2 setup error;
3 everything that ran passed but something was skipped. The manifest is docs/explainer/claims.toml;
the plan is docs/plans/SELFTEST_ADVANCED_PLAN.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections.abc import Callable
from typing import Any, TypedDict

if sys.version_info >= (3, 11):
    from tomllib import loads as toml_loads
else:
    # The checkers run at python_version 3.10 (the shipped package's floor), where tomllib does not
    # exist; this tool runs only on the 3.14t venv (main checks that first).
    def toml_loads(s: str, /) -> dict[str, Any]:
        raise RuntimeError(f"tools/selftest_advanced.py needs Python 3.11+ (tomllib) for {len(s)} bytes of TOML")

# Parsed TOML and JSON (claims.toml, results files): the stdlib gives dict[str, Any] for these.
Table = dict[str, Any]


# One run of a re-check script (functional form: "pass" is a keyword).
ScriptResult = TypedDict("ScriptResult", {"rc": int, "pass": int | None, "fail": int | None, "secs": float,
                                          "tail": str})


class _ClaimBase(TypedDict):
    kind: str
    id: str
    stated: int | str | None
    got: int | str | None
    ok: bool | None          # None: not checkable
    why: str


class Claim(_ClaimBase, total=False):
    """One claim of the paper: the value it states against the value recomputed (A side)."""
    scripts: list[str]
    parts: list[str]


class _MutantBase(TypedDict):
    id: str
    layer: str
    caught: bool
    why: str
    secs: float


class Mutant(_MutantBase, total=False):
    """One planted fault and whether it was caught for its stated reason (B side)."""
    note: str | None


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # the checkout root, for tools.selftest_sample
from tools import selftest_sample as ss  # noqa: E402

SUMMARY = re.compile(r"PASS=(\d+)\s+FAIL=(\d+)")
HEAVY_DIRS = {".lake", ".work", "target", ".venv", "__pycache__", ".hypothesis", ".git", ".py312"}
SNAPSHOT_SKIP = HEAVY_DIRS | {".pytest_cache"}


def num(s: str) -> int:
    return int(s.replace(",", "").replace("{", "").replace("}", ""))


GATE_TARGETS: tuple[tuple[str, str], ...] = (
    ("custodes", "the paper's certificate library"),
    ("physcheck", "the Physlib cross-check"),
    ("liorhybrid", "the host repository's separate Lean project (mentioned in the paper)"),
)
# Targets in one lane run in order; lanes run side by side. custodes and physcheck share a lane because the
# custodes run also checks the PhysCheck tags it delegates to physcheck/; liorhybrid is a third Lake project
# (canonicalization/lean), so it runs alongside. Each gate run uses 12 Lean threads: 24 in all.
GATE_LANES: tuple[tuple[str, ...], ...] = (("custodes", "physcheck"), ("liorhybrid",))

GateRun = tuple[int, str, float]


def gates_on_targets(run: Callable[[str], GateRun],
                     lanes: tuple[tuple[str, ...], ...] = GATE_LANES) -> dict[str, GateRun]:
    """Run each lane's targets in order, the lanes concurrently; results keyed by target name."""
    def lane(targets: tuple[str, ...]) -> list[tuple[str, GateRun]]:
        return [(t, run(t)) for t in targets]
    with ThreadPoolExecutor(len(lanes)) as ex:
        done = list(ex.map(lane, lanes))
    return {t: r for results in done for t, r in results}


def g3_replay_ledger_env() -> str:
    """The variable that tells G3 to take its verdict from the pass ledger when it may (gates/g3_replay.py)."""
    from gates import g3_replay
    return g3_replay.LEDGER_ENV


def g3_ledger_plan(root: Path, tgt: str, cold: bool) -> str:
    """Whether G3 on `tgt` will be taken from the pass ledger or run, and why (step 18, speed item 2). G3 makes
    the same lookup itself before it runs; this line only states it in the self-test's own output."""
    if cold:
        return "runs (--g3-cold)"
    sys.path.insert(0, str(root))
    try:
        from gates import g3_replay
        from gates.common import CUSTODES, load_target
        sys.path.insert(0, str(root / "python"))
        from custodes_cert import passledger
        t = load_target(root / "targets" / f"{tgt}.toml")
        if "G3" not in t.cfg.get("gates", ["G3"]):
            return "not declared by the target"
        why = g3_replay.ledger_applies(t.path, False, False)
        if why:
            return f"runs (pass ledger not used: {why})"
        ans = passledger.lookup(CUSTODES, g3_replay.ledger_step(t), g3_replay.ledger_inputs(t))
    except Exception as e:  # noqa: BLE001 - the plan is informational; G3 decides for itself
        return f"runs (pass ledger lookup failed: {type(e).__name__}: {e})"
    if ans.reusable:
        return f"taken from the pass ledger, not run ({ans.reason})"
    return f"runs ({ans.reason})"


def sh(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None,
       timeout: float = 3600) -> tuple[int, str, float]:
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        # run() hands back the partial output as bytes even in text mode on POSIX (str on Windows): decode
        # it, never print b'...'. `output` is the same attribute as `stdout`, typed str | bytes | None.
        partial = e.output or b""
        partial_text = partial.decode(errors="replace") if isinstance(partial, bytes) else partial
        out, rc = f"TIMEOUT after {timeout}s\n{partial_text}", 124
    return rc, out, time.monotonic() - t0


def env_with(**kw: object) -> dict[str, str]:
    e = dict(os.environ)
    venv = Path(sys.executable).parent
    e["PATH"] = f"{venv}:{Path.home()}/.elan/bin:{e.get('PATH', '')}"  # gates and scripts use this Python
    e.update({k: str(v) for k, v in kw.items()})
    return e


# For a gate that is started on a planted fault, as G0 does: it reuses no answer and signs none. An overlay has the signer list
# of the checkout, so without this the key of the machine would sign what a gate computed about the fault (v0.1.9.1). The gates
# on the real targets keep the store: those are the answers it is for.
NOTHING_SIGNED = {"CUSTODES_COLD": "1", "CUSTODES_RECEIPT_WRITE": "0"}


# ------------------------------------------------------------------ checkout snapshot

def snapshot(root: Path) -> dict[str, str]:
    h: dict[str, str] = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SNAPSHOT_SKIP and not d.startswith("custodiet-selftest")]
        for f in fns:
            p = Path(dp) / f
            # *_sabotage_tmp: transient copies that other battery steps (pytest_scripts) write and delete while
            # this step runs beside them; never a source file of the checkout
            if f.startswith("custodiet-selftest") or "_sabotage_tmp" in f or p.is_symlink():
                continue
            try:
                h[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                pass
    return h


# ------------------------------------------------------------------ overlays

def overlay(root: Path, full: bool) -> Path:
    """A copy of the checkout with the heavy build directories symlinked, so edits never reach originals.
    full=False copies only what the re-check scripts read (python/, lean/Custodes, physcheck/*.lean)."""
    d = Path(tempfile.mkdtemp(prefix="custodiet-adv-"))
    # *_sabotage_tmp*: as in snapshot(); one may be deleted between the listing and the copy
    ign = shutil.ignore_patterns(*HEAVY_DIRS, "custodiet-selftest*", "*_sabotage_tmp*")
    if full:
        shutil.copytree(root, d / "c", ignore=ign, symlinks=True)
        o = d / "c"
        for sub in ("lean/.lake", "physcheck/.lake", "cadabra/.py312"):
            if (root / sub).exists():
                (o / sub).parent.mkdir(parents=True, exist_ok=True)
                (o / sub).symlink_to(root / sub)
    else:
        o = d / "c"
        shutil.copytree(root / "python", o / "python", ignore=ign)
        shutil.copytree(root / "lean" / "Custodes", o / "lean" / "Custodes", ignore=ign)
        (o / "physcheck").mkdir(parents=True)
        for f in (root / "physcheck").glob("*.lean"):
            shutil.copy2(f, o / "physcheck" / f.name)
    return o


def apply_edit(path: Path, find: str, replace: str, first: bool) -> None:
    s = path.read_text(encoding="utf-8")
    n = s.count(find)
    if n == 0 or (n > 1 and not first):
        raise ValueError(f"{path.name}: the fault site occurs {n} times (needs {'>= 1' if first else 'exactly 1'})")
    path.write_text(s.replace(find, replace, 1), encoding="utf-8")


# ------------------------------------------------------------------ A side

# The stem of a transient sabotage copy, as tools/sabotage_tmp.py names it: <base>_<tag>_sabotage_tmp, the suffix last.
# Kept here, not imported: this file is in the self-test's input key (selftest_sample.INPUT_FILES), that one is not.
# tests/test_partition_sabotage_copies.py holds the two together.
SABOTAGE_COPY = re.compile(r".+_[^_]+_sabotage_tmp")


def scripts_of(root: Path) -> list[str]:
    """The re-check scripts of the checkout, without the sabotage copies that a fault tool running beside this one
    writes into python/ for a moment. Any other check_*.py is listed, so partition_check refuses an unlisted one."""
    return sorted(p.stem for p in (root / "python").glob("check_*.py") if not SABOTAGE_COPY.fullmatch(p.stem))


def run_script(root: Path, name: str, troot: Path | None = None, timeout: float = 1800) -> ScriptResult:
    if name == "cadabra":
        rc, out, dt = sh(["bash", str(root / "cadabra" / "run.sh")], cwd=root, env=env_with(PIP_NO_INDEX=1), timeout=timeout)
    else:
        e = env_with(CUSTODES_TARGET_ROOT=troot) if troot else env_with()
        rc, out, dt = sh([sys.executable, str((troot or root) / "python" / f"{name}.py")], cwd=troot or root, env=e, timeout=timeout)
    m = SUMMARY.findall(out)
    p, f = (int(m[-1][0]), int(m[-1][1])) if m else (None, None)
    return {"rc": rc, "pass": p, "fail": f, "secs": round(dt, 2), "tail": out[-1500:]}


def paper_value(tex: str, pattern: str, occurrence: int = 1) -> tuple[int | None, str | None]:
    ms = list(re.finditer(pattern, tex))
    if len(ms) < occurrence:
        return None, f"pattern not found in the paper (occurrence {occurrence}): {pattern}"
    return num(ms[occurrence - 1].group(1)), None


def compare_claims(tex: str, man: Table, results: dict[str, ScriptResult]) -> list[Claim]:
    """Every count and total: the number the paper states against the number recomputed."""
    out: list[Claim] = []
    counts: dict[str, int | None] = {}
    for c in man["count"]:
        stated, err = paper_value(tex, c["pattern"], c.get("occurrence", 1))
        rs = [results.get(s) for s in c["scripts"]]
        bad = [s for s, r in zip(c["scripts"], rs) if not r or r["pass"] is None or r["fail"] != 0 or r["rc"] != 0]
        got = None if bad else sum(r["pass"] for r in rs if r is not None and r["pass"] is not None)
        counts[c["id"]] = got
        ok = err is None and not bad and stated == got
        why = err or (f"script(s) {bad} did not finish with FAIL=0" if bad else
                      ("" if ok else f"paper says {stated:,}, re-check gives {got:,}"))
        out.append({"kind": "count", "id": c["id"], "stated": stated, "got": got, "ok": ok, "why": why,
                    "scripts": c["scripts"]})
    for t in man["total"]:
        stated, err = paper_value(tex, t["pattern"], t.get("occurrence", 1))
        parts = [counts.get(p) for p in t["parts"]]
        got = None if None in parts else sum(p for p in parts if p is not None)
        ok = err is None and got is not None and stated == got
        why = err or ("a component is missing" if got is None else
                      ("" if ok else f"paper says {stated:,}, components {t['parts']} sum to {got:,}"))
        out.append({"kind": "total", "id": t["id"], "stated": stated, "got": got, "ok": ok, "why": why,
                    "parts": t["parts"]})
    return out


def partition_check(root: Path, man: Table) -> list[str]:
    used: list[str] = [s for c in man["count"] for s in c["scripts"] if s != "cadabra"]
    skip: list[str] = list(man.get("not_in_total", {}))
    problems: list[str] = []
    for s in scripts_of(root):
        k = used.count(s) + skip.count(s)
        if k != 1:
            problems.append(f"{s}.py is assigned {k} times (must be exactly once: to one count, or to not_in_total)")
    for s in set(used + skip) - set(scripts_of(root)):
        problems.append(f"{s} is in the manifest but python/{s}.py does not exist")
    return problems


def version_claims(root: Path, tex: str) -> list[Claim]:
    rows: list[Claim] = []

    def row(what: str, stated: str | None, actual: str | None, note: str = "") -> None:
        ok = stated is not None and actual is not None and str(actual).startswith(str(stated))
        rows.append({"kind": "version", "id": what, "stated": stated, "got": actual, "ok": ok,
                     "why": "" if ok else (note or f"paper says {stated}, found {actual}")})

    def stated(p: str) -> str | None:
        m = re.search(p, tex)
        return m.group(1) if m else None

    def tc(p: str) -> str | None:
        return (root / p).read_text().strip().split(":")[-1] if (root / p).exists() else None
    row("Lean (cited projects)", stated(r"Lean~4\}? v([\d.]+) \(kernel\)"), (tc("lean/lean-toolchain") or "")[1:])
    projects: list[Path] = []
    for tf in sorted((root / "targets").glob("*.toml")):
        tt = toml_loads(tf.read_text())
        lean_cfg: Table = tt.get("lean") or {}
        proj: str | None = lean_cfg.get("project")
        if proj:
            d = (tf.parent / tt.get("root", ".") / proj).resolve()
            if (d / "lean-toolchain").exists() and d not in projects:
                projects.append(d)
    vers = {(d / "lean-toolchain").read_text().strip().split(":")[-1] for d in projects}
    shown = [str(d.relative_to(root.parent)) if d.is_relative_to(root.parent) else str(d) for d in projects]
    rows.append({"kind": "version", "id": "three Lean 4 projects at one version", "stated": "3 at v4.35.0",
                 "got": f"{len(shown)} at {sorted(vers)}", "ok": len(shown) == 3 and vers == {"v4.35.0"},
                 "why": "" if len(shown) == 3 and vers == {"v4.35.0"} else f"found {shown} at {sorted(vers)}"})

    def man(f: str, n: str) -> str | None:
        packages: list[Table] = json.load(open(root / f))["packages"]
        return next((p.get("rev", "") for p in packages if p["name"] == n), None)
    row("Mathlib", stated(r"Mathlib\} ([0-9a-f]{7})"), man("lean/lake-manifest.json", "mathlib"))
    row("Physlib", stated(r"Physlib \(PhysLean\)\} ([0-9a-f]{7})"), man("physcheck/lake-manifest.json", "Physlib"))
    deps: list[str] = [p["name"] for p in json.load(open(root / "lean/lake-manifest.json"))["packages"]]
    rows.append({"kind": "version", "id": "certificate library does not depend on Physlib", "stated": "no Physlib",
                 "got": ", ".join(deps), "ok": "Physlib" not in deps, "why": "" if "Physlib" not in deps else "lean/ depends on Physlib"})
    from importlib.metadata import version as pv
    for name, pat in (("sympy", r"SymPy\} ([\d.]+)"), ("python-flint", r"python-flint\} ([\d.]+)"),
                      ("hypothesis", r"Hypothesis\} ([\d.]+)")):
        try:
            row(name, stated(pat), pv(name))
        except Exception as e:  # noqa: BLE001
            row(name, stated(pat), None, f"not installed: {e}")
    rc, out, _ = sh(["bash", "-lc", "cd lean && $(elan which leanexport) --version"], cwd=root, env=env_with())
    m = re.search(r'"exporter":\{"name":"lean4export","version":"([\d.]+)"', out)
    row("lean4export", stated(r"lean4export\} ([\d.]+)"), m.group(1) if m else None)
    rc, out, _ = sh(["dpkg-query", "-W", "-f=${Version}", "cadabra2"])
    row("Cadabra2", stated(r"Cadabra2\} ([\d.]+)"), out.strip() if rc == 0 else None)
    # nanoda_bin has no --version: G3 pins it by sha256 in gates/replay/binaries.toml, so the claim is the pin
    rc, out, _ = sh(["bash", "-lc", "cd lean && elan which nanoda_bin"], cwd=root, env=env_with())
    nanoda_bin = Path(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else None
    tc_file = root / "lean" / "lean-toolchain"
    toolchain = tc_file.read_text().strip() if tc_file.exists() else ""
    rows.append(binary_pin_claim("nanoda", stated(r"nanoda\} ([\d.]+)"), paper_entry(tex, "nanoda"), nanoda_bin,
                                 "nanoda_bin", root / PIN_FILE, toolchain))
    c = stated(r"commit \\code\{([0-9a-f]{12})\} for rev")
    rc, out, _ = sh(["git", "cat-file", "-t", c or "none"], cwd=root)
    rows.append({"kind": "version", "id": "rev. 8 commit exists", "stated": c, "got": out.strip(),
                 "ok": rc == 0 and out.strip() == "commit", "why": "" if rc == 0 else f"git does not know {c}"})
    return rows


PIN_FILE = Path("gates") / "replay" / "binaries.toml"     # G3's binary pins, per Lean toolchain
UNPINNED_NOTE = "not gate-enforced"                       # the paper's wording for a tool no gate pins
G3_FORMAT_CHECK = 'if not ver.startswith("3."):'          # G3's only check on lean4export (scan_export)


def paper_entry(tex: str, tool: str) -> str:
    """The paper's line for `tool` in its list of open tools (`\\href{...}{tool} version (...)`), or ''."""
    m = re.search(r"\\href\{[^}]*\}\{" + re.escape(tool) + r"\}[^\n]*", tex)
    return m.group(0) if m else ""


def binary_pin_claim(tool: str, stated: str | None, entry: str, binary: Path | None, pin_key: str,
                     pin_file: Path, toolchain: str) -> Claim:
    """A tool G3 pins by binary hash: held iff the installed binary's sha256 equals the pin for the toolchain and
    the paper does not call the tool unpinned."""
    cid = f"{tool} pinned by binary hash (G3)"
    pins: Table = toml_loads(pin_file.read_text()) if pin_file.is_file() else {}
    tc_pins: Table = pins.get(toolchain) or {}
    want: str | None = tc_pins.get(pin_key)
    st = f"{stated} (pinned by binary hash)" if stated else None
    if want is None:
        return {"kind": "version", "id": cid, "stated": st, "got": f"no {pin_key} pin for {toolchain!r}", "ok": False,
                "why": f"{pin_file.name} has no {pin_key} pin for the toolchain {toolchain!r}"}
    if binary is None or not binary.is_file():
        return {"kind": "version", "id": cid, "stated": st, "got": "binary not found", "ok": False,
                "why": f"{pin_key} is not installed for {toolchain!r}"}
    got = hashlib.sha256(binary.read_bytes()).hexdigest()
    if got != want:
        return {"kind": "version", "id": cid, "stated": st, "got": f"sha256 {got[:12]}", "ok": False,
                "why": f"installed {pin_key} has sha256 {got}, the pin is {want}"}
    if UNPINNED_NOTE in entry:
        return {"kind": "version", "id": cid, "stated": st, "got": f"sha256 {got[:12]} = pin", "ok": False,
                "why": f"G3 pins {tool} by binary hash, but the paper calls it {UNPINNED_NOTE}"}
    return {"kind": "version", "id": cid, "stated": st, "got": f"sha256 {got[:12]} = pin", "ok": True, "why": ""}


def lean4export_claim(entry: str, pins: Table, g3_src: str) -> Claim:
    """lean4export as the paper presents it against what G3 enforces. G3 runs no leanexport binary: its driver
    (gates/replay/ExportModules.lean) imports the toolchain's LeanExport library under the pinned `lean`, and
    scan_export checks only that the export format version starts with 3. So the paper must mark lean4export
    as not gate-enforced, unless a pin for it is in the pin file (then that pin is what holds). Since v0.1.8.1
    step 8 the pin file lists `leanexport` and the preflight enforces it."""
    pinned = [k for k in ("leanexport", "lean4export") if any(k in t for t in pins.values() if isinstance(t, dict))]
    enforced = ("pinned in " + PIN_FILE.name) if pinned else (
        "export format 3.x only" if G3_FORMAT_CHECK in g3_src else "nothing found in gates/g3_replay.py")
    noted = UNPINNED_NOTE in entry
    ok = bool(pinned) or noted
    return {"kind": "gate", "id": "lean4export as the paper presents it", "stated":
            "not gate-enforced (noted)" if noted else "presented as pinned", "got": f"G3 enforces: {enforced}",
            "ok": ok, "why": "" if ok else f"the paper lists lean4export without the '{UNPINNED_NOTE}' note, "
                                           "but G3 checks only that the export format starts with 3."}


def gate_findings(root: Path = ROOT, tex: str = "") -> list[Claim]:
    """Statements about what a gate enforces that a gate test can show: things not yet enforced."""
    g3 = "G3" in (root / "gates" / "gates.toml").read_text()
    pin_file = root / PIN_FILE
    pins: Table = toml_loads(pin_file.read_text()) if pin_file.is_file() else {}
    return [{"kind": "gate", "id": "G0 supervises G3", "stated": "G0 tests the gates on planted faults",
             "got": "G3 listed" if g3 else "G3 not in gates/gates.toml (its fixtures exist but G0 never runs them)",
             "ok": g3, "why": "" if g3 else "gates/gates.toml has no [[gate]] entry for G3"},
            lean4export_claim(paper_entry(tex, "lean4export"), pins,
                              (root / "gates" / "g3_replay.py").read_text(encoding="utf-8"))]


# ------------------------------------------------------------------ B side

def b_script(root: Path, m: Table, baseline: dict[str, ScriptResult]) -> Mutant:
    o = overlay(root, full=False)
    try:
        apply_edit(o / m["file"], m["find"], m["replace"], m.get("first", False))
        r = run_script(root, m["run"], troot=o)
    except ValueError as e:
        return {"id": m["id"], "layer": m["layer"], "caught": False, "why": f"manifest error: {e}", "secs": 0}
    finally:
        shutil.rmtree(o.parent, ignore_errors=True)
    prev = baseline.get(m["run"])
    base = prev["pass"] if prev else None
    drift = r["fail"] == 0 and r["pass"] is not None and base is not None and r["pass"] != base
    caught = (r["fail"] is not None and r["fail"] >= 1 and r["rc"] != 0) or drift
    # `expect` (optional): the stated reason, a FAIL line the script must print (searched in the output tail)
    expect: str | None = m.get("expect")
    fail_lines = [l for l in r["tail"].splitlines() if l.startswith("FAIL")]
    if caught and expect is not None and not any(expect in l for l in fail_lines):
        return {"id": m["id"], "layer": m["layer"], "caught": False, "secs": r["secs"], "note": m.get("note"),
                "why": f"{m['run']} reported FAIL={r['fail']}, but not for the stated reason ({expect!r} not among "
                       f"its FAIL lines: {fail_lines[:3]})"}
    if drift:
        why = (f"{m['run']} reported no FAIL, but its count moved from {base:,} to {r['pass']:,}; the paper's stated "
               "count no longer matches, so the count comparison (and G6's count pin) flags it")
    elif caught:
        why = f"{m['run']} reported FAIL={r['fail']}" + (f", including {expect!r}" if expect else "")
    elif r["pass"] is None:
        why = f"{m['run']} crashed without a summary (exit {r['rc']}): a crash is not a catch"
    else:
        why = f"{m['run']} still passed (PASS={r['pass']} FAIL={r['fail']})"
    return {"id": m["id"], "layer": m["layer"], "caught": caught, "why": why, "secs": r["secs"], "note": m.get("note")}


KERNEL_WRONG_REASON = re.compile(r"unexpected token|unknown identifier|unknown constant|unknown namespace|"
                                 r"already been declared|object file .* does not exist|unknown module")


def lean_file(root: Path, text: str, name: str) -> tuple[int, str, float]:
    d = Path(tempfile.mkdtemp(prefix="custodiet-adv-k-"))
    f = d / f"{name}.lean"
    f.write_text(text, encoding="utf-8")
    try:
        return sh(["lake", "env", "lean", str(f)], cwd=root / "lean", env=env_with(LEAN_NUM_THREADS=4), timeout=3600)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def b_kernel(root: Path, m: Table) -> Mutant:
    src = (root / m["file"]).read_text(encoding="utf-8")
    n = src.count(m["find"])
    if n == 0 or (n > 1 and not m.get("first")):
        return {"id": m["id"], "layer": "kernel", "caught": False, "why": f"fault site occurs {n} times", "secs": 0}
    crc, cout, cdt = lean_file(root, src, "Control")               # the unmutated copy must compile
    if crc != 0:
        return {"id": m["id"], "layer": "kernel", "caught": False, "secs": round(cdt, 1),
                "why": "control failed: the unmutated module does not compile standalone, so a refusal would mean "
                       "nothing. " + cout.strip().splitlines()[0][:200] if cout.strip() else "no output"}
    rc, out, dt = lean_file(root, src.replace(m["find"], m["replace"], 1), "Mutant")
    errs = [l for l in out.splitlines() if "error" in l]
    wrong = KERNEL_WRONG_REASON.search(out)
    caught = rc != 0 and bool(errs) and not wrong
    why = ("the kernel refused it: " + errs[0].split("error:")[-1].strip()[:160]) if caught else (
        f"refused for the wrong reason ({wrong.group(0)})" if wrong else "the mutated module compiled: the kernel accepted it")
    return {"id": m["id"], "layer": "kernel", "caught": caught, "why": why, "secs": round(cdt + dt, 1)}


def b_paper(root: Path, m: Table, tex: str, man: Table, results: dict[str, ScriptResult]) -> Mutant:
    t2 = tex.replace(m["find"], m["replace"], 1) if tex.count(m["find"]) >= 1 else None
    if t2 is None:
        return {"id": m["id"], "layer": "paper", "caught": False, "why": "fault site not in the paper", "secs": 0}
    flagged = [f"{r['kind']}:{r['id']}" for r in compare_claims(t2, man, results) if not r["ok"]]
    caught = m["expect"] in flagged
    return {"id": m["id"], "layer": "paper", "caught": caught, "secs": 0,
            "why": f"the comparison flagged {m['expect']}" if caught else f"not flagged (flagged: {flagged})"}


def b_paper_g4(root: Path, m: Table) -> Mutant:
    o = overlay(root, full=True)
    try:
        apply_edit(o / m["file"], m["find"], m["replace"], m.get("first", False))
        rc, out, dt = sh([sys.executable, str(o / "gates" / "g4_registry.py"), "--target", str(o / "targets" / "custodes.toml")],
                         cwd=o, env=env_with(**NOTHING_SIGNED), timeout=3600)
    finally:
        shutil.rmtree(o.parent, ignore_errors=True)
    caught = rc != 0 and m["expect"] in out
    return {"id": m["id"], "layer": "paper", "caught": caught, "secs": round(dt, 1),
            "why": f"G4 rejected it ('{m['expect']}')" if caught else f"G4 exit {rc}; '{m['expect']}' not in its output: {out[-300:]}"}


def gate_block(gates_toml: str, gid: str) -> str:
    for b in gates_toml.split("[[gate]]")[1:]:
        if re.search(rf'id\s*=\s*"{gid}"', b):
            return "[[gate]]" + b.split("\n# ")[0]
    raise KeyError(gid)


def gate_sabotages(root: Path) -> list[dict[str, str]]:
    g1 = (root / "gates" / "g1_tokens.py").read_text()
    out: list[dict[str, str]] = []
    for tok, rx in re.findall(r'^\s*"(\w+)": (r"[^"]+"),$', g1, re.M):
        if (root / "gates" / "fixtures" / "g1" / f"fail_{tok}").is_dir():
            out.append({"id": f"gate_G1_drop_{tok}", "gate": "G1", "file": "gates/g1_tokens.py",
                        "find": f'    "{tok}": {rx},\n', "replace": "", "expect": f"fail_{tok}"})
    flags = '("unsafe", "partial", "implemented_by", "extern")'
    for fl in ("unsafe", "implemented_by", "extern"):
        out.append({"id": f"gate_G2_drop_{fl}", "gate": "G2", "file": "gates/g2_axioms.py", "find": flags,
                    "replace": flags.replace(f'"{fl}", ', "").replace(f', "{fl}"', ""), "expect": f"fail_{fl}"})
    out.append({"id": "gate_G2_ignore_axioms", "gate": "G2", "file": "gates/g2_axioms.py",
                "find": 'bad = set(d["axioms"]) - ALLOWED_AXIOMS', "replace": "bad = set()", "expect": "fail_custom_axiom"})
    for gid, script in (("G1", "g1_tokens.py"), ("G2", "g2_axioms.py"), ("G4", "g4_registry.py"), ("G5", "g5_certs.py"),
                        ("G6", "g6_python.py"), ("G7", "g7_pins.py")):
        out.append({"id": f"gate_{gid}_accept_all", "gate": gid, "file": f"gates/{script}", "whole":
                    f'print("GATE {gid} PASS findings=0 notes=0")\nraise SystemExit(0)\n', "expect": "fail_"})
        out.append({"id": f"gate_{gid}_reject_all", "gate": gid, "file": f"gates/{script}", "whole":
                    f'print("FAIL  {gid}: sabotaged\\nGATE {gid} REJECT findings=1 notes=0")\nraise SystemExit(1)\n',
                    "expect": "pass_"})
    return out


def b_gate(root: Path, s: dict[str, str]) -> Mutant:
    o = overlay(root, full=True)
    try:
        f = o / s["file"]
        if "whole" in s:
            f.write_text(s["whole"])
        else:
            apply_edit(f, s["find"], s["replace"], False)
        one = o / "gates" / f"one_{s['gate']}.toml"
        one.write_text(gate_block((o / "gates" / "gates.toml").read_text(), s["gate"]) + "\n")
        rc, out, dt = sh([sys.executable, str(o / "gates" / "g0_meta.py"), "--gates", str(one)], cwd=o / "gates",
                         env=env_with(**NOTHING_SIGNED), timeout=5400)
    finally:
        shutil.rmtree(o.parent, ignore_errors=True)
    caught = rc != 0 and s["expect"] in out
    return {"id": s["id"], "layer": "gate", "caught": caught, "secs": round(dt, 1),
            "why": (f"G0 failed, naming {s['expect']}" if caught else
                    f"G0 exit {rc}; it did not name {s['expect']}: {out.strip()[-240:]}")}


def b_case_partial(root: Path) -> Mutant:
    """The paper's gate table says G2 rejects `partial`. G0 has no fixture for it; this case is that fixture."""
    case = root / "tools" / "fixtures" / "g2_fail_partial"
    rc, out, dt = sh([sys.executable, str(root / "gates" / "g2_axioms.py"), "--target", str(case / "target.toml")],
                     cwd=root / "gates", env=env_with(**NOTHING_SIGNED), timeout=1800)
    exp = (case / "expect").read_text().splitlines()[1]
    caught = rc != 0 and exp in out
    return {"id": "gate_G2_rejects_partial", "layer": "gate", "caught": caught, "secs": round(dt, 1),
            "why": "G2 rejected a partial def" if caught else
                   "G2 accepted `partial def spin`: gates/audit_body.lean only flags partial on defnInfo, and a "
                   "partial def is stored as an opaque constant"}


# ------------------------------------------------------------------ items: what a full run runs, what a sample picks

PARTIAL_ID = "gate_G2_rejects_partial"
# The ids version_claims and gate_findings produce, so the sampler knows every claim before anything runs; a full
# run checks them against what was produced ("item universe drift" otherwise).
VERSION_CLAIM_IDS: tuple[str, ...] = (
    "Lean (cited projects)", "three Lean 4 projects at one version", "Mathlib", "Physlib",
    "certificate library does not depend on Physlib", "sympy", "python-flint", "hypothesis", "lean4export",
    "Cadabra2", "nanoda pinned by binary hash (G3)", "rev. 8 commit exists")
GATE_FINDING_IDS: tuple[str, ...] = ("G0 supervises G3", "lean4export as the paper presents it")


def claim_id(c: Claim) -> str:
    return f"{c['kind']}:{c['id']}"


def target_claim_id(tgt: str, desc: str) -> str:
    return f"gate:gates pass on {tgt} ({desc})"


def fault_layer(m: Table) -> str:
    return "paper" if m["layer"] == "paper_g4" else str(m["layer"])


def item_universe(root: Path, man: Table) -> dict[str, list[str]]:
    """Every claim and planted fault a full run runs, by sampling stratum (tools/selftest_sample.py STRATA)."""
    u: dict[str, list[str]] = {s: [] for s in ss.STRATA}
    u["claims"] = ([f"count:{c['id']}" for c in man["count"]] + [f"total:{t['id']}" for t in man["total"]]
                   + [f"version:{v}" for v in VERSION_CLAIM_IDS] + [f"gate:{g}" for g in GATE_FINDING_IDS])
    u[ss.TARGETS] = [target_claim_id(t, d) for t, d in GATE_TARGETS]
    for m in man["mutant"]:
        u[fault_layer(m)].append(str(m["id"]))
    u["gate"] += [s["id"] for s in gate_sabotages(root)] + [PARTIAL_ID]
    return u


def scripts_needed(man: Table, claim_ids: set[str], fault_ids: set[str]) -> set[str]:
    """The re-check scripts a sample needs: those of its count claims, of the counts its totals add up, the
    baseline of its script and code faults, and those of the claim each of its paper faults must flag. A sampled
    item's outcome is then exactly what a full run would give it."""
    counts = {str(c["id"]): c for c in man["count"]}
    totals = {str(t["id"]): t for t in man["total"]}
    need_counts: set[str] = set()
    scripts: set[str] = set()

    def claim(cid: str) -> None:
        kind, _, i = cid.partition(":")
        if kind == "count":
            need_counts.add(i)
        elif kind == "total" and i in totals:
            need_counts.update(str(p) for p in totals[i]["parts"])
    for cid in claim_ids:
        claim(cid)
    for m in man["mutant"]:
        if m["id"] not in fault_ids:
            continue
        if m["layer"] in ("script", "code"):
            scripts.add(str(m["run"]))
        elif m["layer"] == "paper":
            claim(str(m["expect"]))
    for c in need_counts:
        if c in counts:
            scripts.update(str(s) for s in counts[c]["scripts"])
    return scripts


def outcome_of_claim(c: Claim) -> str:
    return "held" if c["ok"] else ("not checkable" if c["ok"] is None else "failed")


def trend_items(claims: list[Claim], muts: list[Mutant], claim_secs: dict[str, float]) -> list[ss.Item]:
    return ([ss.Item(claim_id(c), "claims", outcome_of_claim(c), claim_secs.get(claim_id(c), 0.0)) for c in claims]
            + [ss.Item(m["id"], m["layer"], "caught" if m["caught"] else "missed", float(m["secs"])) for m in muts])


# ------------------------------------------------------------------ report

def report(res: Table, outdir: Path) -> Path:
    L: list[str] = []
    claims: list[Claim] = res["claims"]
    muts: list[Mutant] = res["mutants"]
    failed = [c for c in claims if c["ok"] is False]
    missed = [m for m in muts if not m["caught"]]
    L.append(f"# Advanced self-test: {res['paper']}\n")
    L.append(f"**{res['verdict']}** ({res['secs']:.0f} s, {res['jobs']} jobs)\n")
    if res.get("mode"):
        L.append(f"Mode: {res['mode']} ({res.get('mode_reason', '')}); input key `{res.get('key', '')}`.\n")
    L.append(res["bottom_line"] + "\n")
    flagged: list[str] = res.get("trend_flags") or []
    if flagged:
        L.append("**Trend: changed against the last run** (details in the Trend section):\n\n"
                 + "\n".join(f"- {f}" for f in flagged) + "\n")
    if failed or missed or res["problems"]:
        L.append("## Where and why\n\n| where | item | why |\n|---|---|---|")
        for c in failed:
            L.append(f"| A: {c['kind']} | {c['id']} | {c['why']} |")
        for m in missed:
            L.append(f"| B: {m['layer']} | {m['id']} | {m['why']} |")
        for p in res["problems"]:
            L.append(f"| setup | | {p} |")
        L.append("")
    L.append("## A: the paper's claims, recomputed\n\n| kind | claim | paper | recomputed | result |\n|---|---|---|---|---|")

    def f(v: int | str | None) -> str:
        return f"{v:,}" if isinstance(v, int) else (v if v is not None else "-")
    for c in claims:
        st = "held" if c["ok"] else ("not checkable" if c["ok"] is None else "FAILED")
        L.append(f"| {c['kind']} | {c['id']} | {f(c['stated'])} | {f(c['got'])} | {st}{': ' + c['why'] if c['why'] and c['ok'] is not True else ''} |")
    L.append(f"\nLean tags in the paper: {res['tags']} (checked by G4 on the real targets).\n")
    L.append("## Gates on the real targets\n")
    L.append("```\n" + res["gates_summary"] + "\n```\n")
    L.append("## B: planted faults\n\n| layer | fault | caught | why | s |\n|---|---|---|---|---|")
    for m in muts:
        L.append(f"| {m['layer']} | {m['id']} | {'yes' if m['caught'] else 'NO'} | {m['why']} | {m['secs']} |")
    L.append("\n## Re-check scripts (A side, run once)\n\n| script | PASS | FAIL | exit | s |\n|---|---|---|---|---|")
    for k, r in sorted(res["scripts"].items()):
        L.append(f"| {k} | {r['pass']} | {r['fail']} | {r['rc']} | {r['secs']} |")
    notes = [f"- {c['id']}: {c['why']}" for c in claims if c["ok"] is None] + \
            [f"- {m['id']}: {m.get('note')}" for m in muts if m.get("note")]
    if notes:
        L.append("\n## Findings (no verdict, for the author)\n\n" + "\n".join(notes))
    L.append("\n## Not tested, by design\n")
    L.append("Statement fidelity (whether a cited Lean statement means what the prose says) is the paper's own "
             "trusted row; background results (Leray, Hurwitz, Adams, classification of surfaces, Tsirelson) are cited, "
             "not certified. Timing and memory figures in the paper describe another machine and are not judged.\n")
    if res["skipped"]:
        L.append("## Skipped\n\n" + "\n".join(f"- {s}" for s in res["skipped"]) + "\n")
    L.append(f"## Checkout unchanged\n\n{res['snapshot']}\n")
    if res.get("trend"):
        L.append(str(res["trend"]))
    p = outdir / "custodiet-selftest-advanced-report.md"
    p.write_text("\n".join(L))
    (outdir / "custodiet-selftest-advanced-results.json").write_text(json.dumps(res, indent=1, default=str))
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=Path.cwd())
    ap.add_argument("--skip-gates", action="store_true", help="skip the gate run on the real targets and the gate B side")
    ap.add_argument("--skip-kernel", action="store_true", help="skip the Lean kernel mutants")
    ap.add_argument("--only", help="comma-separated mutant layers to run (script,code,kernel,paper,gate)")
    ap.add_argument("--g3-cold", action="store_true",
                    help="run G3 on every target even when the pass ledger holds a PASS for the same inputs")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--full", action="store_true",
                     help="run every claim and fault, whatever the full-run record says")
    how.add_argument("--sample", action="store_true",
                     help="run a sample even when no full run is recorded under the current key (measurement and "
                          "tests; logged as forced)")
    a = ap.parse_args(argv)
    root: Path = a.root.resolve()
    t0 = time.monotonic()
    outdir: Path = a.out
    jobs: int = a.jobs
    outdir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    skipped: list[str] = []

    # preflight
    # a plain bool, so the checkers (python_version 3.10) do not fold the test and skip the rest of main
    new_enough = sys.version_info[:2] >= (3, 14)
    if not (new_enough and sysconfig.get_config_var("Py_GIL_DISABLED")):
        print("setup error: run with the 3.14t venv (bash tools/setup_env.sh; source ~/.venvs/custodes/bin/activate)")
        return 2
    for need in ("lean/.lake/build", "physcheck/.lake/build", "docs/explainer/claims.toml"):
        if not (root / need).exists():
            print(f"setup error: {need} missing; run bash tools/setup_env.sh")
            return 2
    if shutil.which("cadabra2") is None:
        skipped.append("Cadabra2 not installed: the 11 Cadabra checks")
    man = toml_loads((root / "docs/explainer/claims.toml").read_text())
    tex = (root / man["paper"]).read_text(encoding="utf-8")
    sys.path.insert(0, str(root))   # the checkout root, for gates.g4_registry
    from gates.g4_registry import TAG  # the gate's own tag parser
    body = "\n".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))
    tags = len({m.group(1) for m in TAG.finditer(body)})
    before = snapshot(root)
    print(f"advanced self-test: {man['paper']}, {tags} Lean tags, jobs={jobs}", flush=True)

    # full or sampled (tools/selftest_sample.py): the input key, the full-run record, the rotation
    universe = item_universe(root, man)
    n_claims = len(universe["claims"]) + len(universe[ss.TARGETS])
    n_faults = sum(len(universe[s]) for s in ss.STRATA if ss.STRATUM_LAYER[s] != "claims")
    inputs: list[ss.Input] = []
    log: list[dict[str, object]] = []
    trend_file: Path | None = None
    try:
        inputs = ss.key_inputs(root)
        trend_file = ss.trend_path(root)
        log = ss.read_trend(trend_file)
        mode = ss.choose_mode(root, inputs, log, full=a.full, sample=a.sample)
    except (OSError, ValueError) as e:   # LedgerError is a ValueError: no key, so nothing to compare: run in full
        mode = ss.Mode("full", f"input key not computed ({type(e).__name__}: {e}); full run, nothing recorded", "",
                       0, False)
    pick: set[str] | None = None
    if mode.mode == "sampled":
        picked = ss.sample(universe, ss.sample_seed(mode.key), mode.counter)
        pick = {i for items in picked.values() for i in items}
    print(f"  mode: {mode.mode} ({mode.reason}); input key {mode.key[:16] or '-'}", flush=True)
    if pick is not None:
        k_claims = sum(1 for s in ss.STRATA if ss.STRATUM_LAYER[s] == "claims" for i in universe[s] if i in pick)
        print(f"  sampled {k_claims} of {n_claims} claims, {len(pick) - k_claims} of {n_faults} faults (rotation run "
              f"{mode.counter + 1} under this key; every item within {ss.runs_to_cover(universe)} sampled runs)",
              flush=True)

    def chosen(item: str) -> bool:
        return pick is None or item in pick

    # A: scripts (a sample runs only those its items need)
    names = scripts_of(root) + (["cadabra"] if shutil.which("cadabra2") else [])
    if pick is not None:
        needed = scripts_needed(man, pick, pick)
        names = [n for n in names if n in needed]

    def run_one(n: str) -> ScriptResult:
        return run_script(root, n)
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        results = dict(zip(names, ex.map(run_one, names)))
    print(f"  re-check scripts: {sum(r['fail'] == 0 and r['rc'] == 0 for r in results.values())}/{len(results)} clean", flush=True)
    claim_secs: dict[str, float] = {}
    claims = [c for c in compare_claims(tex, man, results) if chosen(claim_id(c))]
    for c in claims:
        claim_secs[claim_id(c)] = sum(results[s]["secs"] for s in c.get("scripts", []) if s in results)
    def versions() -> list[Claim]:
        return version_claims(root, tex)

    def findings() -> list[Claim]:
        return gate_findings(root, tex)
    groups: tuple[tuple[str, tuple[str, ...], Callable[[], list[Claim]]], ...] = (
        ("version", VERSION_CLAIM_IDS, versions), ("gate", GATE_FINDING_IDS, findings))
    for prefix, ids, produce in groups:
        if pick is not None and not any(f"{prefix}:{i}" in pick for i in ids):
            continue
        t1 = time.monotonic()
        group = produce()
        got = {c["id"] for c in group}
        if got != set(ids):
            problems.append(f"item universe drift: {prefix} claims produced {sorted(got ^ set(ids))} differently from "
                            f"the ids the sampler knows (VERSION_CLAIM_IDS / GATE_FINDING_IDS)")
        for c in group:
            claim_secs[claim_id(c)] = (time.monotonic() - t1) / max(1, len(group))
        claims += [c for c in group if chosen(claim_id(c))]
    problems += partition_check(root, man)

    # A: gates on the real targets, in two lanes side by side (see GATE_LANES)
    gates_summary = "skipped"
    if a.skip_gates:
        skipped.append("gate run on the real targets (--skip-gates)")
    else:
        summaries: list[str] = []

        # step 18: G3's verdict comes from the pass ledger when its entry is a PASS for exactly this tree, these
        # binaries and this code; otherwise G3 runs. G3 decides that itself (CUSTODES_G3_LEDGER=reuse); the plan
        # printed here says which, before the run.
        # a sample runs at most one target (its own stratum, in rotation): G3 on a real target is the expensive part
        targets = [(tgt, desc) for tgt, desc in GATE_TARGETS if chosen(target_claim_id(tgt, desc))]
        names_run = {tgt for tgt, _ in targets}
        lanes = tuple(lane for lane in (tuple(t for t in ln if t in names_run) for ln in GATE_LANES) if lane)
        g3_plan = {tgt: g3_ledger_plan(root, tgt, a.g3_cold) for tgt, _ in targets}
        for tgt, _ in targets:
            print(f"  G3 on {tgt}: {g3_plan[tgt]}", flush=True)
        # F3 (v0.1.8.2): G0, G2, G4, G6 on custodes from the battery's verified receipt for this tree (run_gates.py
        # says which, as REUSED rows); --g3-cold runs every gate
        g3_env = {} if a.g3_cold else {g3_replay_ledger_env(): "reuse", "CUSTODES_RECEIPT_REUSE": "1"}

        def run_target(tgt: str) -> GateRun:
            r = sh([sys.executable, str(root / "run_gates.py"), str(root / "targets" / f"{tgt}.toml")],
                   cwd=root, env=env_with(LEAN_NUM_THREADS=12, **g3_env), timeout=4 * 3600)
            print(f"  gates on {tgt}: exit {r[0]} in {r[2]:.0f} s", flush=True)
            return r
        gate_runs = gates_on_targets(run_target, lanes) if lanes else {}
        for tgt, desc in targets:
            rc, out, dt = gate_runs[tgt]
            claim_secs[target_claim_id(tgt, desc)] = dt
            g3_said = [l.split("pass ledger: ", 1)[1] for l in out.splitlines()
                       if l.startswith("NOTE  G3: pass ledger: ")]
            summaries.append(f"[{tgt}] G3: planned: {g3_plan[tgt]}"
                             + (f"; G3 said: {' | '.join(g3_said)}" if g3_said else ""))
            rows = [l.strip() for l in out.splitlines()
                    if re.match(r"\s*(PASS|REJECT|ERROR|SKIP|REUSED|WAIVED)\s+G\d", l)]
            bad = [l for l in rows if not l.startswith(("PASS", "SKIP", "REUSED"))]
            # step 5.8: G3 units whose battery verdict holds a signed reuse receipt for the same bytes are
            # taken from it (REUSED rows, stated as reused); anything else runs in full
            reused = [l for l in rows if l.startswith("REUSED")]
            fails = [l for l in out.splitlines() if l.startswith(("FAIL ", "ERROR "))][:6]
            summaries.append(f"[{tgt}] exit {rc}, {dt:.0f} s"
                             + (f", {len(reused)} row(s) REUSED from signed receipts (not PASS)" if reused else "")
                             + "\n" + "\n".join(rows))
            claims.append({"kind": "gate", "id": f"gates pass on {tgt} ({desc})", "stated": "pass",
                           "got": f"exit {rc}", "ok": rc == 0,
                           "why": "" if rc == 0 else "; ".join(" ".join(b.split()[:4]) for b in bad) + ". First reasons: "
                                  + " | ".join(f[:160] for f in fails)})
        gates_summary = "\n\n".join(summaries)

    # B side
    want = set(a.only.split(",")) if a.only else None
    mutants: list[Table] = man["mutant"]

    def sel(layer: str) -> bool:
        return want is None or layer in want

    def script_one(m: Table) -> Mutant:
        return b_script(root, m, results)

    def kernel_one(m: Table) -> Mutant:
        return b_kernel(root, m)

    def paper_g4_one(m: Table) -> Mutant:
        return b_paper_g4(root, m)

    def gate_one(s: dict[str, str]) -> Mutant:
        return b_gate(root, s)

    muts: list[Mutant] = []
    light = [m for m in mutants if m["layer"] in ("script", "code") and sel(m["layer"]) and chosen(m["id"])]
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        muts += list(ex.map(script_one, light))
    muts += [b_paper(root, m, tex, man, results) for m in man["mutant"]
             if m["layer"] == "paper" and sel("paper") and chosen(m["id"])]
    print(f"  data/code/paper faults: {sum(m['caught'] for m in muts)}/{len(muts)} caught", flush=True)
    if a.skip_kernel or not sel("kernel"):
        skipped.append("Lean kernel faults") if a.skip_kernel else None
    else:
        kern = [m for m in man["mutant"] if m["layer"] == "kernel" and chosen(m["id"])]
        with ThreadPoolExecutor(3) as ex:                    # memory: about 3 GB each
            muts += list(ex.map(kernel_one, [m for m in kern if not m.get("heavy")]))
        for m in kern:                                       # heavy ones alone (HP2: about 9 GB)
            if m.get("heavy"):
                muts.append(b_kernel(root, m))
        print(f"  kernel faults: {sum(m['caught'] for m in muts if m['layer'] == 'kernel')}/{len(kern)} refused", flush=True)
    if a.skip_gates or not sel("gate"):
        if a.skip_gates:
            skipped.append("gate faults under G0")
    else:
        pg = [m for m in man["mutant"] if m["layer"] == "paper_g4" and chosen(m["id"])]
        sab = [s for s in gate_sabotages(root) if chosen(s["id"])]
        with ThreadPoolExecutor(4) as ex:
            muts += list(ex.map(paper_g4_one, pg))
            muts += list(ex.map(gate_one, sab))
        if chosen(PARTIAL_ID):
            muts.append(b_case_partial(root))
        print(f"  gate faults: {sum(m['caught'] for m in muts if m['layer'] in ('gate',))} caught", flush=True)

    after = snapshot(root)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    snap = "Yes: every source file hashed the same before and after." if not changed else \
        f"NO: {len(changed)} files changed: {changed[:10]}"
    if changed:
        problems.append(f"the checkout changed during the test: {changed[:10]}")

    failed = [c for c in claims if c["ok"] is False]
    missed = [m for m in muts if not m["caught"]]
    # a sampled run is a real run of its items with its own verdict (never REUSED, never SKIP: the release
    # policy counts the step as run); its verdict names the sample
    sampled = (f"sampled {len(claims)} of {n_claims} claims, {len(muts)} of {n_faults} faults"
               if pick is not None else "")
    word = "ADVANCED SELFTEST SAMPLED" if pick is not None else "ADVANCED SELFTEST"
    if failed or missed or problems:
        verdict, code = f"{word} FAIL", 1
        bl = (f"{len(failed)} claim(s) did not hold and {len(missed)} planted fault(s) were not caught for the right "
              f"reason, out of {len(claims)} claims and {len(muts)} faults. Each is listed under Where and why.")
    elif skipped:
        verdict, code = f"{word} PASS WITH SKIPS", 3
        bl = f"Everything that ran held ({len(claims)} claims, {len(muts)} faults caught), but parts were skipped."
    else:
        verdict, code = f"{word} PASS", 0
        held = sum(c["ok"] is True for c in claims)
        unchecked = f" ({len(claims) - held} more could not be checked; see the notes)" if held < len(claims) else ""
        bl = (f"Every checkable claim {'in the sample' if pick is not None else 'of the paper'} held ({held} of "
              f"{len(claims)}){unchecked}, and every planted fault ({len(muts)}) was caught for its stated reason. "
              "The checkout was not changed.")
    if sampled:
        bl = (f"{sampled[0].upper()}{sampled[1:]} (rotation run {mode.counter + 1} under this key; every item runs "
              f"within {ss.runs_to_cover(universe)} sampled runs). " + bl)
    secs = time.monotonic() - t0

    # the full-run record (a full run that ran every item) and the trend log; neither ever changes the verdict
    complete = (pick is None and not skipped and not a.only and not a.skip_gates and not a.skip_kernel
                and code in (0, 1) and bool(mode.key))
    if complete:
        try:
            recp, why = ss.record_full_run(root, inputs, "PASS" if code == 0 else "FAIL",
                                           {"claims": len(claims), "faults": len(muts), "verdict_line": verdict})
            print(f"  full-run record: {recp.name if recp else why}", flush=True)
        except (OSError, ValueError) as e:
            print(f"  full-run record: not recorded ({type(e).__name__}: {e})", flush=True)
    elif pick is None:
        print("  full-run record: not recorded (not every item ran, or the key was not computed)", flush=True)
    trend = ""
    flags: list[str] = []
    if trend_file is not None and mode.key:
        items = trend_items(claims, muts, claim_secs)
        try:
            ss.append_trend(trend_file, {**ss.run_record(mode.key, mode, items, secs, verdict, code,
                                                         {"line": sampled} if sampled else None),
                                         "partial": not complete and pick is None})
            log = ss.read_trend(trend_file)
            layer_of = {i: ss.STRATUM_LAYER[s] for s in ss.STRATA for i in universe[s]}
            trend = ss.trend_section(log, mode.key, layer_of)
            fl = ss.flips(log)
            flags = [f"{'DEFECT SIGNAL' if f.defect else 'changed'}: {f.id} ({f.layer}) {f.before} -> {f.now}"
                     + ("" if f.same_key else " (key changed)") for f in fl]
            print(f"  trend: logged to {trend_file}; {len(fl)} item(s) changed against their last run, "
                  f"{sum(f.defect for f in fl)} defect signal(s)", flush=True)
            for f in flags:
                print(f"  trend: {f}", flush=True)
        except (OSError, ValueError) as e:
            print(f"  trend: not logged ({type(e).__name__}: {e})", flush=True)
    res: Table = {"paper": man["paper"], "verdict": verdict, "bottom_line": bl, "secs": secs, "jobs": a.jobs,
           "tags": tags, "claims": claims, "mutants": muts, "scripts": results, "gates_summary": gates_summary,
           "problems": problems, "skipped": skipped, "snapshot": snap, "mode": mode.mode, "mode_reason": mode.reason,
           "key": mode.key, "sampled": sampled or None, "trend": trend, "trend_flags": flags}
    p = report(res, a.out)
    print(f"{verdict}: {bl}\nreport: {p}")
    return code


if __name__ == "__main__":
    sys.exit(main())
