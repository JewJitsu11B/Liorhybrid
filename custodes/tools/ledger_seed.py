#!/usr/bin/env python3
"""Seed the shared declaration ledger from signed declaration bundles (python/custodes_cert/declseed.py).

    PYTHONPATH=python python tools/ledger_seed.py [--from DIR ...] [--dry-run]

--from defaults to $CUSTODES_ALEXANDRIA/decls (else ~/.cache/custodes/alexandria/decls). Toolchain, kernel pins,
policy fingerprint and permitted axioms are today's, as G3 computes them for custodes' own Lean project. Signs
with the configured signing key (sign.signing_key). Nothing is re-checked."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from gates import g3_replay as g3  # noqa: E402
from gates.common import ALLOWED_AXIOMS, CUSTODES  # noqa: E402
from custodes_cert import declledger, declseed, sign  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true", help="check every bundle, import nothing")
    a = ap.parse_args(argv)
    alex = declledger.alexandria_dir()
    dirs = [Path(s) for s in a.src] or [alex / "decls"]
    host = CUSTODES / "lean"
    tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
    pins = g3._pins(tc)  # pyright: ignore[reportPrivateUsage]
    policy = g3.policy_of(host)
    bundles = declseed.bundles_in(dirs)
    t0 = time.monotonic()
    if a.dry_run:
        ok = 0
        for p in bundles:
            got = declseed.check(p, CUSTODES, tc, pins, policy)
            if isinstance(got, str):
                print(f"REFUSED {p.name}: {got}")
            else:
                ok += 1
        print(f"{ok} of {len(bundles)} bundle(s) importable; {time.monotonic() - t0:.1f} s")
        return 0
    res = declseed.seed(bundles, alex, CUSTODES, CUSTODES, sign.signing_key(CUSTODES), tc, pins, policy,
                        frozenset(ALLOWED_AXIOMS))
    for p, why in res.refused:
        print(f"REFUSED {p.name}: {why}")
    print(f"seeded {res.new_keys} new node key(s) from {len(res.imported)} of {len(bundles)} bundle(s) "
          f"({res.rows} declaration rows); axiom check: {res.axiom_ok} node(s) within "
          f"{sorted(ALLOWED_AXIOMS)}, {res.axiom_refused} refused (left for on-demand checking); "
          f"{len(res.refused)} bundle(s) refused; {time.monotonic() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
