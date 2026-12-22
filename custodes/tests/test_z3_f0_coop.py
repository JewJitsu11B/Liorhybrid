"""v0.1.9 step 0 (0b item 3): the Z3 decision procedures for the seven F0 specs (family f0), the two coalition
specs (family lp, as they sit on F1) and the planted faults of Q.marg_lower, in tools/independent/z3_certs.py.

Each procedure decides every claim in its corpus, refutes or refuses its planted faults (the Z3 manifest's own
and every python/faults/*/faults.toml entry for its spec), and has its own sabotage: a copy named
z3_certs_<case>_sabotage_tmp.py in tmp_path (deleted in a finally block) that must let a named
fault through. No Lean here."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

Z3 = ROOT / "tools" / "independent" / "z3_certs.py"
FIX = ROOT / "tools" / "independent" / "fixtures" / "z3"
COOP_FAULTS = ROOT / "python" / "faults" / "coop"
F0 = ("Q.inverse", "Q.det", "Q.nullity", "Q.singular", "QI.unitary", "QI.spin", "Fin.monoid")
COOP = ("Q.coop_core_member", "Q.coop_core_empty")
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # this run's sabotage copies (unique, D6)


def _run(script: Path, *certs: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *[a for c in certs for a in ("--cert", str(c))]],
                          capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def _corpus() -> list[Path]:
    dirs = [ROOT / "python" / "examples", ROOT / "python" / "custodes_cert" / "selftest_certs",
            ROOT / "python" / "corpus" / "coop"]
    return [p for d in dirs for p in sorted(d.glob("*.json"))
            if json.loads(p.read_text()).get("spec_id") in F0 + COOP]


def test_every_new_spec_has_a_corpus_and_z3_confirms_all_of_it() -> None:
    corpus = _corpus()
    specs = {json.loads(p.read_text())["spec_id"] for p in corpus}
    assert specs == set(F0 + COOP), sorted(set(F0 + COOP) - specs)
    r = _run(Z3, *corpus)
    assert r.returncode == 0, r.stdout[-1500:]
    assert r.stdout.count("CONFIRMED") == len(corpus) == 25,r.stdout[-1500:]


# (fixture file, the reason Z3 gives) for every Z3-manifest fault of this step
FAULTS = [
    ("inv_entry_off.json", "sat: A B != 1"),
    ("inv_singular_a.json", "sat: A B != 1"),
    ("det_off_by_one.json", "sat: det A != 5"),
    ("det_pivot_sign.json", "sat: det A != -96"),
    ("nullity_k_r_shifted.json", "dim ker = 2 is false"),
    ("nullity_r_high.json", "dim range = 3 is false"),
    ("singular_x_zero.json", "sat: x = 0"),
    ("singular_identity.json", "sat: A x != 0"),
    ("unitary_entry_doubled.json", "sat: |A z|^2 != |z|^2"),
    ("spin_i_times_m.json", "false conjunct(s): det M = 1"),
    ("spin_lambda_off.json", "M herm(x) M^H = herm(L x) for all x; L^T eta L = eta; det L = 1"),
    ("monoid_not_assoc.json", "sat: (a b) c != a (b c)"),
    ("monoid_wrong_identity.json", "sat: 1 is not a two-sided identity"),
    ("marg_lower_too_high.json", "one below it exists (sat)"),
    ("marg_lower_too_low.json", "a member attains it (unsat)"),
]


@pytest.mark.parametrize("name,reason", FAULTS)
def test_z3_refutes_each_planted_fault_for_its_reason(name: str, reason: str) -> None:
    r = _run(Z3, FIX / name)
    assert r.returncode == 1, r.stdout
    line = next(ln for ln in r.stdout.splitlines() if name in ln)
    assert line.startswith("REFUTED") and reason in line, line


def test_every_new_fault_is_in_the_manifest() -> None:
    man = (FIX / "faults.toml").read_text()
    for name, _ in FAULTS:
        assert f'file = "{name}"' in man, name


COOP_CATCH = {"coop_alloc_blocked": "REFUTED", "coop_alloc_over": "REFUTED", "coop_member_of_empty_core": "REFUTED",
              "coop_tie_no_gap": "REFUTED", "coop_mask_out_of_range": "REFUSED", "coop_mask_repeated": "REFUSED",
              "coop_mask_zero": "REFUSED", "coop_n_too_large": "REFUSED", "coop_v_short": "REFUSED",
              "coop_v_empty_nonzero": "REFUSED"}
COOP_WITNESS_ONLY = ("coop_cover_twice", "coop_negative_weight", "coop_tie_true_claim")


def test_coalition_faults_caught_and_witness_only_faults_confirmed() -> None:
    names = sorted(COOP_CATCH) + list(COOP_WITNESS_ONLY)
    r = _run(Z3, *[COOP_FAULTS / f"{n}.json" for n in names])
    for n in names:
        line = next(ln for ln in r.stdout.splitlines() if f"/{n}.json" in ln)
        want = COOP_CATCH.get(n, "CONFIRMED")
        assert line.startswith(want), line


def test_full_sweep_runs_the_new_families_and_external_faults() -> None:
    r = _run(Z3)
    assert r.returncode == 0, r.stdout[-1500:]
    fams = next(ln for ln in r.stdout.splitlines() if ln.startswith("families="))
    assert "f0," in fams and "lp," in fams, fams
    ext = [ln for ln in r.stdout.splitlines() if " ext:" in ln]
    assert len(ext) >= 13 and all(ln.startswith("CAUGHT") for ln in ext), "\n".join(ext)
    assert r.stdout.rstrip().endswith("FAIL=0"), r.stdout[-300:]


def test_a_stale_witness_only_entry_stops_the_run(tmp_path: Path) -> None:
    """The witness-only list cannot silently outlive the fault it names: a sabotaged manifest naming a fault
    that does not exist must stop the sweep (exit 2), so the list cannot hide anything."""
    man = FIX / "faults.toml"
    src = Z3.read_text()
    sab = tmp_path / f"z3_certs_stale_wo_{SBT}_sabotage_tmp.py"
    sab_man = tmp_path / f"faults_stale_wo_{SBT}_sabotage_tmp.toml"
    old = 'man_path = FIX / "faults.toml"'
    assert src.count(old) == 1
    try:
        sab_man.write_text(man.read_text().replace('fault = "coop_cover_twice"', 'fault = "coop_no_such_fault"'))
        sab.write_text(sbt.stub(src.replace(old, f"man_path = Path({str(sab_man)!r})"), Z3))
        r = _run(sab)
    finally:
        sab.unlink(missing_ok=True)
        sab_man.unlink(missing_ok=True)
    assert not sab.exists() and not sab_man.exists()
    assert r.returncode == 2 and "coop_no_such_fault" in r.stdout, r.stdout[-600:]


# (case, [(old, new), ...], the fault the weakened procedure lets through)
SABOTAGE = [
    ("inverse", [("s = _solver(ctx, z3.Or(ab, ba, other))", "s = _solver(ctx, z3.And(ab, ba, other))")],
     FIX / "inv_singular_a.json"),
    ("det", [("zne(det_term(A, ctx), rv(d, ctx))", "zne(det_term(A, ctx) * det_term(A, ctx), rv(d * d, ctx))"),
             ("if holds != (exact == d):", "if holds != (abs(exact) == abs(d)):")],
     FIX / "det_pivot_sign.json"),
    ("nullity", [('rng = _dim_at_least(A, r, True, ctx, "r") and not', "rng = not"),
                 ("or rng != (r == rank)", "or rng != (r >= rank)")],
     FIX / "nullity_r_high.json"),
    ("singular", [("s = _solver(ctx, z3.Or(x_zero, not_kernel, det_nz))", "s = _solver(ctx, z3.Or(not_kernel, det_nz))")],
     FIX / "singular_x_zero.json"),
    ("unitary", [('s = _solver(ctx, zne(lhs, rhs), "QF_NRA")',
                  's = _solver(ctx, z3.And(zne(lhs, rhs), zeq(u[0], 0), zeq(v[0], 0)), "QF_NRA")'),
                 ("    if holds != exact:\n        raise Internal(f\"nlsat says unitary",
                  "    if False:\n        raise Internal(f\"nlsat says unitary")],
     FIX / "unitary_entry_doubled.json"),
    ("spin", [('parts = {"det M = 1": det_m,', 'parts = {"det M = 1": True,')], FIX / "spin_i_times_m.json"),
    ("monoid", [("z3.And(dom, z3.Or(assoc, ident))", "z3.And(dom, z3.Or(ident, ident))")],
     FIX / "monoid_not_assoc.json"),
    ("coop_member", [("s = _solver(ctx, z3.Or(ineff, vs > xs))", "s = _solver(ctx, z3.Or(ineff, ineff))")],
     COOP_FAULTS / "coop_alloc_blocked.json"),
    # the strict gap weakened to a tie, and the verdict taken from the certificate search alone
    ("coop_empty", [("for m in masks if v[m] != 0], ctx) > rv(v[full], ctx))",
                     "for m in masks if v[m] != 0], ctx) >= rv(v[full], ctx))"),
                    ("    if empty != farkas:\n", "    empty = farkas\n    if empty != farkas:\n"),
                    ("gap <= v[full]", "gap < v[full]")],
     COOP_FAULTS / "coop_tie_no_gap.json"),
    ("marg_lower", [("return attained and not beyond, ", "return attained and (not upper or not beyond), ")],
     FIX / "marg_lower_too_high.json"),
]


@pytest.mark.parametrize("case,edits,fault", SABOTAGE, ids=[c for c, _e, _f in SABOTAGE])
def test_each_procedure_sabotage_lets_its_fault_through(tmp_path: Path, case: str, edits: list[tuple[str, str]],
                                                        fault: Path) -> None:
    honest = _run(Z3, fault)
    assert "CONFIRMED" not in honest.stdout, honest.stdout
    src = Z3.read_text()
    for old, _new in edits:
        assert src.count(old) == 1, (case, old)
        src = src.replace(old, _new)
    sab = tmp_path / f"z3_certs_{case}_{SBT}_sabotage_tmp.py"      # a stub: its ROOT is still the checkout
    try:
        sab.write_text(sbt.stub(src, Z3))
        r = _run(sab, fault)
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()
    assert r.stdout.startswith("CONFIRMED"), f"sabotage {case} did not let {fault.name} through: {r.stdout}"
