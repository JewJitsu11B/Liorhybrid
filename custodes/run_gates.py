#!/usr/bin/env python3
"""Run custodes: first G0 (the gates are tested against planted violations), then every gate on
each target and on every target it delegates to, then G8 on every tool run certificate in the report
directory. Exit 0 only if every declared gate PASSes; gates a target does not declare are reported as
SKIP, and G8 is a SKIP row (never PASS) when the report directory holds no certificate.

Usage: python3 custodes/run_gates.py [--report-dir DIR] [targets...]
  --report-dir  a `custodiet run` report directory (default custodiet-report/ in the checkout); G8 runs on
                each DIR/toolcerts/*.toolcert.json"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, Any]:  # Any: TOML tables are heterogeneous by nature
        return tomllib.loads(path.read_text())
else:
    def load_toml(path: Path) -> dict[str, Any]:
        raise SystemExit(f"run_gates.py needs Python 3.11+ (tomllib) to read {path.name}")

HERE = Path(__file__).resolve().parent
RENUMBER_NOTE = "Gates renumbered in rev. 11: G8 is now G0; G9 is now G8."
GATES = [("G1", "g1_tokens.py"), ("G2", "g2_axioms.py"), ("G3", "g3_replay.py"), ("G4", "g4_registry.py"),
         ("G5", "g5_certs.py"), ("G6", "g6_python.py"), ("G7", "g7_pins.py")]


def run(label: str, cmd: list[str]) -> tuple[str, int, float, str]:
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out, end="" if out.endswith("\n") else "\n")
    verdict = {0: "PASS", 1: "REJECT"}.get(r.returncode, "ERROR")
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


def g8_rows(report_dir: Path) -> list[tuple[str, int, float, str]]:
    """G8 on each tool run certificate of a runner report directory; one SKIP row when there is none."""
    certs = sorted((report_dir / "toolcerts").glob("*.toolcert.json"))
    if not certs:
        return [(f"G8 (no toolcerts in {report_dir.name})", 0, 0.0, "SKIP")]
    return [run(f"G8 on {c.name.removesuffix('.toolcert.json')}",
                [sys.executable, str(HERE / "gates" / "g8_scope.py"), "--cert", str(c), "--root", str(HERE)])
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
    targets = with_delegates(args or [str(HERE / "targets" / "liorhybrid.toml"),
                                              str(HERE / "targets" / "custodes.toml")])
    print(RENUMBER_NOTE)
    rows = [run("G0 (gates on gates)", [sys.executable, str(HERE / "gates" / "g0_meta.py")])]
    for t in targets:
        # a target declares the gates that apply to it; the rest are SKIP, which is not PASS
        declared = load_toml(Path(t)).get("gates", [g for g, _ in GATES])
        for gid, script in GATES:
            if gid not in declared:
                rows.append((f"{gid} on {Path(t).stem}", 0, 0.0, "SKIP"))
                continue
            rows.append(run(f"{gid} on {Path(t).stem}", [sys.executable, str(HERE / "gates" / script), "--target", t]))
    rows += g8_rows(report_dir)
    print("\n=== custodes summary ===")
    for label, _code, secs, verdict in rows:
        print(f"{verdict:7} {label:28} {secs:7.1f}s")
    ok = all(code == 0 for _, code, _, _ in rows)
    skipped = sum(v == "SKIP" for *_, v in rows)
    g8_note = "; G8 NOT RUN: no tool run certificates (SKIP, not PASS)" if rows[-1][3] == "SKIP" else ""
    print(f"ALL DECLARED GATES PASS ({skipped} skipped: not declared by their target, or no certificates)"
          f"{g8_note}" if ok else "CUSTODES REJECT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
