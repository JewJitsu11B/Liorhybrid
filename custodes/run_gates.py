#!/usr/bin/env python3
"""Run custodes: first G0 (the gates are tested against planted violations), then every gate on
each target and on every target it delegates to, then G8 on every tool run certificate in the report
directory (after verifying that directory's signed run receipt, when signing is enabled for the checkout).
Exit 0 only if every declared gate PASSes; gates a target does not declare are reported as
SKIP, and G8 is a SKIP row (never PASS) when the report directory holds no certificate. A target that
declares no gate, or a gate id that does not exist, is a REJECT row; a run in which no gate other than G0
passed is refused. A G8 run that passed only with waivers is a WAIVED row, never PASS, and the run exits 4
(passed only with waivers), never 0.

Usage: python3 custodes/run_gates.py [--report-dir DIR] [--no-waivers] [targets...]
  --no-waivers  passed to G8: a waived violation fails
  --report-dir  a `custodiet run` report directory (default custodiet-report/ in the checkout); G8 runs on
                each DIR/toolcerts/*.toolcert.json

CUSTODES_RECEIPT_REUSE=1 (set by the advanced self-test, v0.1.8.2 optimization F3): G0, and G2, G4, G6 on the
custodes target, are taken from the checkout's latest battery receipt (.custodiet/receipt.json) when it verifies
(signature, structure, tree hash equal to this checkout's now, override log) and records a PASS for that step on
the target targets/custodes.toml; such a row is REUSED, never PASS, and its line names the receipt's run and tree.
Anything else (no receipt, a receipt that does not verify, another tree or target, a step that did not PASS) runs
the gate as before. The same trade as G3's pass-ledger reuse: the verdict is the battery's, not run again.
A cold run (CUSTODES_COLD=1: G0, or a `--release --cold` run, A30 as amended 19 December 2026) reuses nothing; a
warm release (the default) takes the same rule as any run."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, Any]:  # Any: TOML tables are heterogeneous by nature
        return tomllib.loads(path.read_text())
else:
    def load_toml(path: Path) -> dict[str, Any]:
        raise SystemExit(f"run_gates.py needs Python 3.11+ (tomllib) to read {path.name}")

HERE = Path(__file__).resolve().parent
RECEIPT_REUSE_ENV = "CUSTODES_RECEIPT_REUSE"
RECEIPT_GATES = {"G0": "g0", "G2": "g2", "G4": "g4", "G6": "g6"}   # gate -> the battery step that runs it
RECEIPT_TARGET = "targets/custodes.toml"


def receipt_verdicts(root: Path = HERE) -> tuple[dict[str, str], str]:
    """{gate: the REUSED line} for each gate of RECEIPT_GATES that a verified receipt for exactly this tree and the
    custodes target records as PASS, and a line saying which receipt was used or why none was."""
    import os
    if os.environ.get(RECEIPT_REUSE_ENV) != "1":
        return {}, "receipt reuse not asked for"
    if os.environ.get("CUSTODES_COLD") == "1":      # G0 or a --release --cold run: nothing is reused (A30)
        return {}, "receipt reuse refused in cold run (CUSTODES_COLD=1), every gate runs"
    rp = root / ".custodiet" / "receipt.json"
    if not rp.is_file():
        return {}, "receipt reuse: no .custodiet/receipt.json, every gate runs"
    sys.path.insert(0, str(root / "python"))
    from custodes_cert import receipt, runner
    probs = runner.accept_receipt(rp.parent, root, report=False)   # a release receipt also needs the pinned release key
    if probs:
        return {}, f"receipt reuse refused, every gate runs: {probs[0]}"
    loaded: object = receipt.load(rp)
    rec: dict[str, Any] = cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else {}
    if rec.get("target") != RECEIPT_TARGET:
        return {}, f"receipt reuse refused, every gate runs: the receipt's target is {rec.get('target')!r}, not {RECEIPT_TARGET}"
    steps: list[object] = list(rec.get("steps") or [])
    rows = [cast("dict[str, object]", s) for s in steps if isinstance(s, dict)]
    status: dict[str, set[str]] = {}   # every verdict a step has: one that is listed twice is no PASS unless both are
    for s in rows:
        status.setdefault(str(s.get("step")), set()).add(str(s.get("status")))
    src = f"signed receipt of run {rec.get('run_id')} for tree {str(rec.get('tree_hash'))[:12]} (verified)"
    out = {g: f"REUSED {g}: PASS in the {src}, not run here" for g, sid in RECEIPT_GATES.items()
           if status.get(sid) == {"PASS"}}
    return out, f"receipt reuse: {', '.join(sorted(out)) or 'no gate'} from the {src}"


def reused_row(label: str, line: str) -> tuple[str, int, float, str]:
    print(line)
    return label, 0, 0.0, "REUSED"
RENUMBER_NOTE = "Gates renumbered in rev. 11: G8 is now G0; G9 is now G8."
GATES = [("G1", "g1_tokens.py"), ("G2", "g2_axioms.py"), ("G3", "g3_replay.py"), ("G4", "g4_registry.py"),
         ("G5", "g5_certs.py"), ("G6", "g6_python.py"), ("G7", "g7_pins.py")]


def run(label: str, cmd: list[str]) -> tuple[str, int, float, str]:
    # the rows and the exit code of this script are its own: the decision table (custodes_cert/stepdecide.py) covers the
    # steps of `custodiet run`, for which each gate is one program with an exit code
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out, end="" if out.endswith("\n") else "\n")
    verdict = {0: "PASS", 1: "REJECT"}.get(r.returncode, "ERROR")
    if verdict == "PASS" and "\nWAIVERS G8:" in "\n" + r.stdout:
        verdict = "WAIVED"   # g8_scope.py exits 0 with waivers; the status must not be lost
    if verdict == "PASS" and "\nREUSED G" in "\n" + r.stdout:
        verdict = "REUSED"   # a verdict from a signed reuse receipt, not run here: REUSED is not PASS
    return label, r.returncode, time.time() - t0, verdict


def with_delegates(ts: list[str]) -> list[str]:
    """Add every target that a target delegates cited tags to (transitively), so that a delegated tag
    is never left unchecked by a run."""
    out = [str(Path(t).resolve()) for t in ts]
    i = 0
    while i < len(out):
        cfg = load_toml(Path(out[i]))
        for d in cfg.get("papers", {}).get("delegate", []):
            p = str((Path(out[i]).parent / d["target"]).resolve())
            if p not in out:
                out.append(p)
        i += 1
    return out


def receipt_rows(report_dir: Path) -> list[tuple[str, int, float, str]]:
    """The run receipt of a runner report directory, verified before any of its verdicts is shown (v0.1.8
    step 4). No row when signing is not enabled for the checkout; a signed checkout whose report directory has
    no receipt, or a receipt that does not hold, is a REJECT row. A release receipt must also be signed by the
    release key pinned outside the checkout (runner.accept_receipt: A4 and the release pin)."""
    sys.path.insert(0, str(HERE / "python"))
    from custodes_cert import runner, sign
    if not sign.enabled(HERE) or not report_dir.is_dir():
        return []
    rp = report_dir / "receipt.json"
    t = time.time()
    if not rp.is_file():
        probs = [f"signature missing: no receipt.json in {report_dir.name}"]
    else:
        probs = runner.accept_receipt(report_dir, HERE)
    for p in probs:
        print(f"FAIL  receipt: {p}")
    return [(f"receipt of {report_dir.name}", 1 if probs else 0, time.time() - t, "REJECT" if probs else "PASS")]


def g8_rows(report_dir: Path, no_waivers: bool = False) -> list[tuple[str, int, float, str]]:
    """G8 on each tool run certificate of a runner report directory; one SKIP row when there is none."""
    certs = sorted((report_dir / "toolcerts").glob("*.toolcert.json"))
    if not certs:
        return [(f"G8 (no toolcerts in {report_dir.name})", 0, 0.0, "SKIP")]
    return [run(f"G8 on {c.name.removesuffix('.toolcert.json')}",
                [sys.executable, str(HERE / "gates" / "g8_scope.py"), "--cert", str(c), "--root", str(HERE),
                 *(["--no-waivers"] if no_waivers else [])])
            for c in certs]


def main() -> int:
    args = sys.argv[1:]
    report_dir = HERE / "custodiet-report"
    if "--report-dir" in args:
        i = args.index("--report-dir")
        if i + 1 >= len(args):
            print("--report-dir needs a directory")
            return 2
        report_dir = Path(args[i + 1]).resolve()
        del args[i:i + 2]
    no_waivers = "--no-waivers" in args
    args = [x for x in args if x != "--no-waivers"]
    targets = with_delegates(args or [str(HERE / "targets" / "liorhybrid.toml"),
                                              str(HERE / "targets" / "custodes.toml")])
    print(RENUMBER_NOTE)
    reuse, reuse_note = receipt_verdicts()
    print(reuse_note)
    rows = [reused_row("G0 (gates on gates)", reuse["G0"]) if "G0" in reuse else
            run("G0 (gates on gates)", [sys.executable, str(HERE / "gates" / "g0_meta.py")])]
    for t in targets:
        # a target declares the gates that apply to it; the rest are SKIP, which is not PASS
        declared = load_toml(Path(t)).get("gates", [g for g, _ in GATES])
        unknown = [g for g in declared if g not in {gid for gid, _ in GATES}]
        if unknown or not declared:
            why = f"unknown gate id(s) {unknown}" if unknown else "declares no gates"
            print(f"GATE CONFIG REJECT {Path(t).stem}: {why}")
            rows.append((f"config of {Path(t).stem}", 1, 0.0, "REJECT"))
        for gid, script in GATES:
            if gid not in declared:
                rows.append((f"{gid} on {Path(t).stem}", 0, 0.0, "SKIP"))
                continue
            if gid in reuse and Path(t).resolve() == (HERE / RECEIPT_TARGET).resolve():
                rows.append(reused_row(f"{gid} on {Path(t).stem}", reuse[gid]))
                continue
            rows.append(run(f"{gid} on {Path(t).stem}", [sys.executable, str(HERE / "gates" / script), "--target", t]))
    rows += receipt_rows(report_dir)
    rows += g8_rows(report_dir, no_waivers)
    print("\n=== custodes summary ===")
    for label, _code, secs, verdict in rows:
        print(f"{verdict:7} {label:28} {secs:7.1f}s")
    ok = all(code == 0 for _, code, _, _ in rows)
    checked = any(v in ("PASS", "WAIVED", "REUSED") for *_, v in rows[1:])
    if ok and not checked:
        print("CUSTODES REJECT: no gate other than G0 ran; nothing was checked")
        return 1
    skipped = sum(v == "SKIP" for *_, v in rows)
    waived = sum(v == "WAIVED" for *_, v in rows)
    reused = sum(v == "REUSED" for *_, v in rows)
    g8_note = "; G8 NOT RUN: no tool run certificates (SKIP, not PASS)" if rows[-1][3] == "SKIP" else ""
    if not ok:
        print("CUSTODES REJECT")
    elif waived:
        print(f"PASSED WITH WAIVERS: {waived} G8 row(s) passed only because violations were waived "
              f"(not a pass; --no-waivers refuses them); {skipped} skipped{g8_note}")
    elif reused:
        print(f"PASSED WITH REUSED VERDICTS: {reused} row(s) taken from signed reuse receipts, not run here "
              f"(REUSED is not PASS); {skipped} skipped{g8_note}")
    else:
        print(f"ALL DECLARED GATES PASS ({skipped} skipped: not declared by their target, or no certificates)"
              f"{g8_note}")
    if not ok:
        return 1
    return 4 if waived else 0


if __name__ == "__main__":
    sys.exit(main())
