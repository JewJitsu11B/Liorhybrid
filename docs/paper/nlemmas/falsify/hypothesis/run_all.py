"""Run every Hypothesis property of the falsification suite; print PASS/FAIL per property and `PASS n / FAIL m`.

Usage: python3 docs/paper/nlemmas/falsify/hypothesis/run_all.py
   or: python3 docs/paper/nlemmas/tools/bt_run.py docs/paper/nlemmas/falsify/hypothesis/run_all.py
Settings for every property: derandomize=True, database=None, deadline=None, fixed max_examples (printed).
Exit status 0 iff no property fails.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nl_core  # noqa: E402
import props_appc  # noqa: E402
import props_oy  # noqa: E402
import props_sec2  # noqa: E402


def main() -> None:
    props: list[nl_core.Prop] = props_sec2.PROPS + props_oy.PROPS + props_appc.PROPS
    passed = failed = 0
    t_all = time.perf_counter()
    for p in props:
        t0 = time.perf_counter()
        try:
            p.run()
            ok = True
            msg = ""
        except Exception:  # a falsifying example or an error: report it in full
            ok = False
            msg = traceback.format_exc()
        dt = time.perf_counter() - t0
        tag = "PASS" if ok else "FAIL"
        print(f"{tag}  {p.name:32s} max_examples={p.max_examples:<5d} {dt:6.1f}s  [{p.location}]")
        if ok:
            passed += 1
        else:
            failed += 1
            print(msg)
    print("\nCoverage of non-vacuous cases (counts over all generated examples):")
    for key, cnt in sorted(nl_core.COVERAGE.items()):
        print(f"  {cnt:7d}  {key}")
    print("\nMinimal examples found by hypothesis.find:")
    for key, val in props_oy.FOUND.items():
        print(f"  {key}: {val}")
    print(f"\nTotal time {time.perf_counter() - t_all:.1f}s")
    print(f"PASS {passed} / FAIL {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
