"""Build the run-receipt cases (gates/receipt_check.py; v0.1.8 step 4, attacks A13 and A20).

Run with the 3.14t venv:  ~/.venvs/custodes/bin/python gates/fixtures/receipt/_build/build_fixtures.py

Each case is a self-contained checkout root: a small tree, keys/allowed_signers, and rep/ with report.json,
receipt.json and their signatures, produced through the real APIs (custodes_cert.receipt, custodes_cert.sign).
Keys are throwaways made in a temporary folder for this build and deleted with it; only public keys and
signatures are kept, so rebuilding changes them. Directories starting with "_" are helpers, not cases."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE.parent
CUSTODES = FIX.parents[2]
sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import receipt, sign, treehash  # noqa: E402

T0, T1 = "2026-12-16T10:00:00+00:00", "2026-12-16T10:05:00+00:00"
TREE = {"src/proof.lean": "theorem t : 1 + 1 = 2 := rfl\n", "README.md": "fixture checkout\n"}
EXCLUDE = ("rep", ".custodiet", "expect")


def keygen(d: str, name: str) -> Path:
    k = Path(d) / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True,
                   stdin=subprocess.DEVNULL)
    return k


def pub(k: Path) -> str:
    return " ".join(k.with_name(k.name + ".pub").read_text().split()[:2])


def main() -> None:
    for p in FIX.iterdir():
        if p.is_dir() and not p.name.startswith("_"):
            shutil.rmtree(p)
    with tempfile.TemporaryDirectory() as d:
        battery, foreign = keygen(d, "battery"), keygen(d, "foreign")
        allowed = (f'battery@fixture namespaces="custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1" '
                   f'{pub(battery)}\n')

        def case(name: str, expect: list[str], *, statuses: dict[str, str] | None = None, key: Path = battery,
                 after=None) -> None:
            root = FIX / name
            for rel, text in TREE.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text)
            (root / "keys").mkdir()
            (root / "keys" / "allowed_signers").write_text(allowed)
            (root / "expect").write_text("\n".join(expect) + "\n")
            rd = root / "rep"
            rd.mkdir()
            st = statuses or {"g0": "PASS", "g3": "PASS", "g8": "PASS"}
            code = 1 if "FAIL" in st.values() else 0
            report = {"schema": "custodes.runreport/1", "run_id": f"run-{name}", "exit_code": code,
                      "steps": [{"step": s, "status": v, "exit_code": 1 if v == "FAIL" else 0} for s, v in st.items()]}
            jp = rd / "report.json"
            jp.write_text(json.dumps(report, indent=1) + "\n")
            sign.sign(jp, battery, "runreport")
            h = treehash.tree_hash(root, EXCLUDE)
            rec = receipt.build(root=root, run_id=f"run-{name}", started=T0, finished=T1, release=False,
                                exit_code=code, tree_hash_start=h, exclude=EXCLUDE, report_json=jp,
                                steps=report["steps"], policy=None, signer="battery@fixture")
            rp = rd / "receipt.json"
            rp.write_bytes(receipt.canonical(rec).encode())
            sign.sign(rp, key, "receipt")
            if after is not None:
                after(root)

        def other_tree(root: Path) -> None:                     # A13: the receipt replayed on another tree
            p = root / "src" / "proof.lean"
            p.write_text(p.read_text().replace("1 + 1 = 2 := rfl", "1 + 1 = 2 := by decide"))

        def fail_to_pass(root: Path) -> None:                   # A20: a FAIL edited to PASS after signing
            jp = root / "rep" / "report.json"
            jp.write_text(jp.read_text().replace('"FAIL"', '"PASS"').replace('"exit_code": 1', '"exit_code": 0'))

        def report_resigned(root: Path) -> None:                # A20, the signer's key used again on an edited report
            fail_to_pass(root)
            sign.sign(root / "rep" / "report.json", battery, "runreport")

        case("pass_receipt", ["pass", "signed by battery@fixture holds for tree", "report.json signed and bound"])
        case("fail_receipt_other_tree", ["fail", "receipt tree hash mismatch"], after=other_tree)
        case("fail_report_edited", ["fail", "signature invalid: runreport"],
             statuses={"g0": "PASS", "g3": "FAIL", "g8": "PASS"}, after=fail_to_pass)
        case("fail_report_swapped", ["fail", "receipt does not match report.json"],
             statuses={"g0": "PASS", "g3": "FAIL", "g8": "PASS"}, after=report_resigned)
        case("fail_receipt_foreign_key", ["fail", "signature invalid: receipt"], key=foreign)
        case("fail_receipt_unsigned", ["fail", "signature missing: receipt.json.sig"],
             after=lambda r: (r / "rep" / "receipt.json.sig").unlink())
    print("built", sorted(p.name for p in FIX.iterdir() if p.is_dir() and not p.name.startswith("_")))


if __name__ == "__main__":
    main()
