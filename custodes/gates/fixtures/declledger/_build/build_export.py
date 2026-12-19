#!/usr/bin/env python3
"""Write gates/fixtures/declledger/_export/x.ndjson: the lean4export of a three-line Lean file (one definition,
one theorem about it), exported by G3's own path (gates/g3_replay.py with the ledger on, in a temporary
Alexandria store, signed by a throwaway key), so the axioms cases of gates/declledger_check.py exercise the real
export format. Needs the pinned Lean toolchain.

    PYTHONPATH=python python gates/fixtures/declledger/_build/build_export.py"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CUSTODES = HERE.parents[2]
LEAN = "def twice (n : Nat) : Nat := n + n\n\ntheorem twice_zero : twice 0 = 0 := rfl\n"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="declledger-export-") as tds:
        td = Path(tds)
        key = td / "k" / "fx"
        key.parent.mkdir()
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "fx", "-f", str(key)], check=True,
                       capture_output=True, stdin=subprocess.DEVNULL)
        root = td / "root"
        (root / "keys").mkdir(parents=True)
        pub = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
        (root / "keys" / "allowed_signers").write_text(f'fx@fixture namespaces="custodes.declcert/1" {pub}\n',
                                                        encoding="utf-8")
        case = td / "case"
        case.mkdir()
        (case / "X.lean").write_text(LEAN, encoding="utf-8")
        (case / "target.toml").write_text(
            'name = "fx"\nroot = "."\n[lean]\nmode = "file"\nfiles = ["X.lean"]\n'
            '[replay]\nfiles = ["X.lean"]\nledger = true\n', encoding="utf-8")   # one run: no head to verify yet
        env = {**os.environ, "CUSTODES_ALEXANDRIA": str(td / "alex"), "CUSTODES_SIGNING_KEY": str(key),
               "CUSTODES_DECLLEDGER": "on", "CUSTODES_DECLLEDGER_PIN": str(td / "pin" / "p.pin"),
               "PYTHONPATH": str(CUSTODES / "python")}
        r = subprocess.run([sys.executable, str(CUSTODES / "gates" / "g3_replay.py"), "--target",
                            str(case / "target.toml")], env=env, capture_output=True, text=True, check=False)
        print(r.stdout[-2000:], r.stderr[-2000:])
        found = sorted((td / "alex" / "ledger" / "exports").glob("*/x.ndjson"))
        if r.returncode != 0 or len(found) != 1:
            print("export not produced", file=sys.stderr)
            return 1
        out = HERE / "_export" / "x.ndjson"
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(found[0], out)
        print(f"{out}: {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
