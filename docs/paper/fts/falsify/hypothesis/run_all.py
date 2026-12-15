"""Run every Hypothesis property of the FTS falsification suite; print PASS/FAIL per property and `PASS n / FAIL m`.

Usage: python3 docs/paper/fts/falsify/hypothesis/run_all.py
   or: python3 docs/paper/fts/tools/bt_run.py docs/paper/fts/falsify/hypothesis/run_all.py
Settings for every property: derandomize=True, database=None, deadline=None, fixed max_examples (printed).
The number of properties is pinned (EXPECTED); a coverage key that is never hit is a FAIL (vacuity guard).
Exit status 0 iff no property fails.
"""
from __future__ import annotations

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fts_core  # noqa: E402
import props_category  # noqa: E402
import props_controls  # noqa: E402
import props_matrix  # noqa: E402

EXPECTED: int = 44
EXPECTED_CONTROLS: int = 6
# non-vacuous cases that must be exercised (counterexamples to printed claims and the nontrivial branches)
REQUIRED_COVERAGE: tuple[str, ...] = (
    "holonomy_functor: path of two or more edges",
    "closure_fibre_iff: same fibre", "closure_fibre_iff: other fibre", "closure_fibre_rank_one",
    "euclid_ball_needs_observer: boost moves trace", "effect_pairing: unitary G", "effect_pairing: non-unitary G",
    "effects_positive_dual_cone: E >= 0", "effects_positive_dual_cone: E not >= 0, witness found",
    "spinor_kernel: kernel element", "born_stabilizer_iff: unitary", "born_stabilizer_iff: boost-like",
    "purity_observer: literal tr rhohat^2 differs from 1/(2 gamma_u^2) (u != 1)", "purity_channels: real channels",
    "purity_channels: non-monotone example", "concurrence: boost moves C", "mobius: point to infinity",
    "kronecker: det not multiplicative", "partial_trace: non-unitary breaks causality",
    "wedge_gram: W4 null-plane counterexample", "wedge_gram: null plane", "flux_equal_carriers: Phi = pi changes C",
    "transpose_vs_dagger: counterexamples (i), (ii), (iv)", "uniqueness_alpha: solution",
    "galois_readouts: non-unitary inner automorphism moves C", "born_slice_naturality: stabilizer",
    "born_slice_naturality: boost breaks naturality at fixed u", "holonomy_functor: nonempty loop",
    "thin_factorization: loops trivial but not thin", "thin_factorization: distinct parallel paths agree (flat)",
    "det_adj_mink: conformal factor != 1", "clifford_iso_count: a third *-isomorphism (non-scalar unitary U)",
)


def main() -> None:
    props: list[fts_core.Prop] = props_matrix.PROPS + props_category.PROPS
    passed = failed = 0
    for p in props:
        try:
            p.run()
            ok, msg = True, ""
        except Exception:  # a falsifying example or an error: report it in full
            ok, msg = False, traceback.format_exc()
        print(f"{'PASS' if ok else 'FAIL'}  {p.name:30s} max_examples={p.max_examples:<4d} [{p.location}]")
        if ok:
            passed += 1
        else:
            failed += 1
            print(msg)
    for ctl in props_controls.CONTROLS:
        try:
            ctl.run()
            rejected = False
        except AssertionError:  # Hypothesis found a falsifying example of the perturbed claim, as it must
            rejected = True
        print(f"{'PASS' if rejected else 'FAIL'}  {ctl.name:30s} negative control {'rejected' if rejected else 'NOT rejected'} [{ctl.location}]")
        if rejected:
            passed += 1
        else:
            failed += 1
    if len(props) != EXPECTED:
        failed += 1
        print(f"FAIL  property count: expected {EXPECTED}, found {len(props)}")
    if len(props_controls.CONTROLS) != EXPECTED_CONTROLS:
        failed += 1
        print(f"FAIL  control count: expected {EXPECTED_CONTROLS}, found {len(props_controls.CONTROLS)}")
    if passed + failed != EXPECTED + EXPECTED_CONTROLS:
        failed += 1
        print(f"FAIL  tally: {passed} passed + {failed - 1} failed != {EXPECTED + EXPECTED_CONTROLS} properties and controls")
    print("\nCoverage of non-vacuous cases (counts over all generated examples):")
    for key, cnt in sorted(fts_core.COVERAGE.items()):
        print(f"  {cnt:7d}  {key}")
    for key in REQUIRED_COVERAGE:
        if fts_core.COVERAGE[key] == 0:
            failed += 1
            print(f"FAIL  coverage: case never exercised: {key}")
    print(f"PASS {passed} / FAIL {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
