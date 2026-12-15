#!/usr/bin/env python3
"""Run custodes: first G8 (the gates are tested against planted violations), then every gate on
each target and on every target it delegates to. Exit 0 only if every declared gate PASSes; gates a
target does not declare are reported as SKIP. Usage: python3 custodes/run_gates.py [targets...]"""
from __future__ import annotations

import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
        cfg = tomllib.loads(Path(out[i]).read_text())
        for d in cfg.get("papers", {}).get("delegate", []):
            p = str((Path(out[i]).parent / d["target"]).resolve())
            if p not in out:
                out.append(p)
        i += 1
    return out


def main() -> int:
    targets = with_delegates(sys.argv[1:] or [str(HERE / "targets" / "liorhybrid.toml"),
                                              str(HERE / "targets" / "custodes.toml")])
    rows = [run("G8 (gates on gates)", [sys.executable, str(HERE / "gates" / "g8_meta.py")])]
    for t in targets:
        # a target declares the gates that apply to it; the rest are SKIP, which is not PASS
        declared = tomllib.loads(Path(t).read_text()).get("gates", [g for g, _ in GATES])
        for gid, script in GATES:
            if gid not in declared:
                rows.append((f"{gid} on {Path(t).stem}", 0, 0.0, "SKIP"))
                continue
            rows.append(run(f"{gid} on {Path(t).stem}", [sys.executable, str(HERE / "gates" / script), "--target", t]))
    print("\n=== custodes summary ===")
    for label, code, secs, verdict in rows:
        print(f"{verdict:7} {label:28} {secs:7.1f}s")
    ok = all(code == 0 for _, code, _, _ in rows)
    skipped = sum(v == "SKIP" for *_, v in rows)
    print(f"ALL DECLARED GATES PASS ({skipped} skipped: not declared by their target)" if ok else "CUSTODES REJECT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
