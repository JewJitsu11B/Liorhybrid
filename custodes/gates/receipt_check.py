"""Run receipts, as a gate G0 can test (v0.1.8 step 4, mechanism 3): verify one signed receipt
(custodes.receipt/1) and the report.json beside it for the checkout they claim to speak for.

Usage: python3 gates/receipt_check.py --receipt CASE/rep/receipt.json [--root DIR]

The checkout is --root, else the folder above the receipt's report folder (a G0 case is a self-contained root
with keys/allowed_signers). Checks, in order (custodes_cert.receipt.problems): the receipt's signature
(namespace custodes.receipt/1, a principal allowed it); its structure; that the checkout's tree hash today is the
one the receipt names (a receipt replayed on another tree, A13); that its override-log head is still in the log
(A16); that report.json is signed (custodes.runreport/1, so a verdict edited after signing fails, A20) and is the
report the receipt was issued for. Exit 0 the receipt holds, 1 it does not."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, main_wrapper  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import receipt, sign  # noqa: E402


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--root")
    a = ap.parse_args()
    rp = Path(a.receipt).resolve()
    root = Path(a.root).resolve() if a.root else rp.parent.parent
    rep = Report("RECEIPT")
    if not sign.enabled(root):
        raise GateError(f"no {sign.ALLOWED_REL.as_posix()} in {root}: nothing to verify a receipt against")
    jp = rp.parent / "report.json"
    probs = receipt.problems(rp, root, report_json=jp if jp.is_file() else None)
    for p in probs:
        rep.fail(p)
    if not probs:
        rec = receipt.load(rp)
        rep.note(f"receipt of run {rec['run_id']} signed by {rec['signer']} holds for tree "
                 f"{str(rec['tree_hash'])[:12]}; report.json signed and bound")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("RECEIPT", gate)
