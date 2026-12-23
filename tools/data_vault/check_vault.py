#!/usr/bin/env python3
"""Checks for vault.py in an isolated temporary root. Prints PASS/FAIL counts."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vault  # noqa: E402

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    results.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name)


with tempfile.TemporaryDirectory() as td:
    root = Path(td) / "repo"
    (root / "data" / "vault").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "tracked.json").write_text('{"a": 1}\n')
    subprocess.run(["git", "-C", str(root), "add", "tracked.json"], check=True)
    (root / "data" / "vault" / "config.toml").write_text(
        '[[rules]]\ntier = "A"\npatterns = ["*/synth/*"]\n[[rules]]\ntier = "C"\npatterns = ["*/open/*"]\n')
    vault.ROOT, vault.VAULT = root, root / "data" / "vault"
    vault.MANIFEST, vault.CONFIG = vault.VAULT / "MANIFEST.jsonl", vault.VAULT / "config.toml"

    ext = Path(td) / "ext"
    for d in ("synth", "open", "scrape"):
        (ext / d).mkdir(parents=True)
    (ext / "synth" / "s.jsonl").write_text('{"x": 1, "y": 2}\n{"x": 3}\n')
    (ext / "open" / "o.csv").write_text("a,b\n1,2\n")
    marker = "PLANTED-POST-TEXT-do-not-store"  # a dummy string: it must never turn up in the repository
    (ext / "scrape" / "raw.jsonl").write_text(json.dumps({"id": "t1", "text": marker}) + "\n")
    (ext / "unknown.jsonl").write_text('{"k": 0}\n')

    rA = vault.register(ext / "synth" / "s.jsonl")
    rB = vault.register(ext / "scrape" / "raw.jsonl")
    rC = vault.register(ext / "open" / "o.csv")
    rU = vault.register(ext / "unknown.jsonl")
    rT = vault.register(root / "tracked.json")
    check("tier A by rule", rA["tier"] == "A" and rA["stored"].startswith("repo:"))
    check("tier A blob byte-identical", vault.sha256(root / rA["stored"][5:]) == rA["sha256"])
    check("tier A rows and fields", rA.get("rows") == 2 and rA.get("fields") == ["x", "y"])
    check("unmatched path fails closed to B", rU["tier"] == "B" and rU["stored"] == "PENDING")
    check("tier C is manifest only", rC["tier"] == "C" and not any((root / "data" / "vault").rglob("*.csv")))
    check("git-tracked file recorded as tracked", rT["tier"] == "tracked")
    blob = b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)
    check("tier-B content never written into repo", marker.encode() not in blob)
    check("manifest holds no content", marker not in vault.MANIFEST.read_text())
    check("status lists 2 pending", sum(str(r["stored"]).startswith("PENDING") for r in vault.known().values()) == 2)
    check("verify OK", vault.verify() == 0)
    (root / rA["stored"][5:]).write_text("tampered")
    check("verify detects tampering", vault.verify() == 1)

    n0 = len(vault.MANIFEST.read_text().splitlines())
    paper = ext / "paper"
    paper.mkdir()
    for name in ("pyrightconfig.json", "BATTERY_REPORT.txt", "notes.txt"):
        (paper / name).write_text("{}\n")
    (paper / "res.jsonl").write_text('{"r": 1}\n')
    (ext / "out.json").write_text('{"o": 1}\n')
    heredoc = f"python3 - <<'EOF'\npython3 check_x.py {ext}/synth/s.jsonl\nEOF"
    for cmd, expect in ((f"ls {ext}/synth", 0), (f"python3 check_x.py {ext}/synth/s.jsonl", 1),
                        (f"cd {ext} && python3 -I pipeline_run.py direct scrape/raw.jsonl", 1),
                        (f"pytest {ext}/synth", 1),
                        (f"grep -n latexmk {ext}/run_battery.sh {ext}/synth/s.jsonl", 0),
                        (f"sed -n 1,5p {ext}/check_x.py; cat {ext}/synth/s.jsonl", 0),
                        (f"cat {ext}/synth/s.jsonl | python3 check_x.py", 1),
                        (f"PYTHONHASHSEED=0 timeout 100 python3 -I pipeline.py direct {ext}/synth/s.jsonl > {ext}/out.json", 2),
                        (f"python3 -m pytest {ext}/synth", 1), (f"python3 -m mypy {ext}/synth", 0),
                        (f"python3 other.py --gold={ext}/synth/s.jsonl", 0),
                        (f"python3 check_x.py --gold={ext}/synth/s.jsonl", 1),
                        (f"bash docs/run_battery.sh {paper} --full", 1),
                        (f'echo "python3 check_x.py {ext}/synth/s.jsonl"', 0), (heredoc, 0)):
        before = len(vault.MANIFEST.read_text().splitlines())
        sys.stdin = io.StringIO(json.dumps({"tool_input": {"command": cmd}, "cwd": str(ext)}))
        out = io.StringIO()
        sys.stdout, real = out, sys.stdout
        rc = vault.hook()
        sys.stdout = real
        added = len(vault.MANIFEST.read_text().splitlines()) - before
        check(f"hook rc 0 and records {expect} for: {cmd.replace(str(ext), 'EXT')[:58]!r}", rc == 0 and added == expect)
        if "raw.jsonl" in cmd:
            check("hook warns when B is pending", "PENDING" in out.getvalue())
        if cmd.startswith("ls"):
            check("hook silent on non-runner commands", out.getvalue() == "")
    sys.stdin = io.StringIO("not json")
    try:
        vault.hook(); bad = False
    except json.JSONDecodeError:
        bad = True
    check("malformed hook input raises (shell wrapper swallows, exit 0)", bad)
    check("push refuses without config", vault.push() == 1)
    check("manifest is append-only", len(vault.MANIFEST.read_text().splitlines()) >= n0)

fails = sum(not ok for _, ok in results)
print(f"{len(results) - fails} PASS, {fails} FAIL")
sys.exit(1 if fails else 0)
