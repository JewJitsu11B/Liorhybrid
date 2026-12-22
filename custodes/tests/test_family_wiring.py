"""Step 18 wiring of the v0.1.8.1 families (coalitions, moderation, collective decision, minimal infeasibility,
marginal problems): the self-test pool, the Z3 decider for Q.lp_iis, the G5/G6/FAMCHECK/FAMSCOPE fixtures and
the G8 scope declarations. No Lean here: the gates' Lean cases run under G0.

Every check that can be weakened has a sabotage below: a copy named *_sabotage_tmp in tmp_path
(deleted in a finally block), which must then miss its planted fault."""
from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
from custodes_cert import selftest, specs  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

NEW_PREFIXES = ("Q.coop_", "Q.mod_", "Q.vote_", "Q.lp_iis", "Q.marg_")
Z3 = ROOT / "tools" / "independent" / "z3_certs.py"


def new_specs() -> list[str]:
    return sorted(s for s in specs.SPECS if s.startswith(NEW_PREFIXES))


def bundled() -> dict[str, dict[str, object]]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(selftest.CERTS.glob("*.json"))}


# ---------------------------------------------------------------- self-test pool

def test_every_new_kind_has_a_bundled_certificate_and_a_relabel() -> None:
    b = bundled()
    assert len(b) == selftest.N_BUNDLED == 47   # 45, plus the two Boolean certificates (s18c)
    by_spec = {str(c["spec_id"]): name for name, c in b.items()}
    assert len(new_specs()) == 17
    for s in new_specs():
        assert s in by_spec, f"{s} has no bundled certificate"
        labels = [lbl for _f, lbl, _c in selftest.variants(b[by_spec[s]])]
        assert any(lbl.startswith("spec_id relabelled to ") for lbl in labels), f"{s} has no relabel corruption"


def test_still_true_entries_name_real_corruptions() -> None:
    """A STILL_TRUE entry whose certificate or label no longer exists would silently stop counting."""
    b = bundled()
    for cert, prefix, _why in selftest.STILL_TRUE:
        assert cert in b, f"STILL_TRUE names {cert}, not bundled"
        labels = [lbl for _f, lbl, _c in selftest.variants(b[cert])]
        assert any(lbl.startswith(prefix) for lbl in labels), (cert, prefix)


def test_word_leaves_are_not_bumped_and_verdicts_are_flipped() -> None:
    b = bundled()
    labels = [lbl for _f, lbl, _c in selftest.variants(b["marg_verdict"])]
    assert "verdict abstain changed to accept" in labels and "verdict abstain changed to reject" in labels
    assert not any(lbl.startswith("verdict ") and "+1" in lbl for lbl in labels)
    rules = [lbl for _f, lbl, _c in selftest.variants(b["vote_manipulable"]) if lbl.startswith("rule")]
    assert rules == [], rules   # "borda" is a word, never bumped


def test_left_to_kernel_reclassification_is_semantic() -> None:
    b = bundled()
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(b["vote_condorcet_winner"])}
    assert fams["ballots: ragged (one row shortened)"] == "semantic"
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(b["lp_iis"])}
    assert fams["rows: vector emptied"] == "shape"   # not left to the kernel: the decoder refuses it


# ---------------------------------------------------------------- Z3: Q.lp_iis

def _z3(script: Path, *certs: Path) -> str:
    r = subprocess.run([sys.executable, str(script), *[a for c in certs for a in ("--cert", str(c))]],
                       capture_output=True, text=True, timeout=300)
    return r.stdout + r.stderr


def test_z3_decides_the_iis_corpus_and_refutes_the_claim_faults() -> None:
    corpus = sorted((ROOT / "python" / "corpus" / "iis").glob("*.json"))
    out = _z3(Z3, *corpus)
    assert out.count("CONFIRMED") == len(corpus) == 8, out
    faults = ROOT / "python" / "faults" / "iis"
    out = _z3(Z3, faults / "iis_not_minimal.json", faults / "iis_feasible_claim.json")
    assert "not minimal" in out and "not infeasible" in out and "CONFIRMED" not in out, out
    # witness-only faults state a true claim: Z3 never reads the witness, so it confirms them
    out = _z3(Z3, faults / "iis_farkas_tie_zero.json", faults / "iis_point_violates_kept.json")
    assert out.count("CONFIRMED") == 2, out


@pytest.mark.parametrize("old,new,fault,missed", [
    ("    for r in rows:\n        if not _iis_feasible(", "    for r in []:\n        if not _iis_feasible(",
     "iis_not_minimal.json", "minimality loop dropped"),
    ("    if _iis_feasible(A, b, rows, ctx, \"x\"):", "    if False:", "iis_feasible_claim.json",
     "infeasibility query dropped"),
])
def test_z3_iis_sabotage_is_caught(tmp_path: Path, old: str, new: str, fault: str, missed: str) -> None:
    src = Z3.read_text()
    assert src.count(old) == 1, missed
    sab = tmp_path / f"z3_certs_iis_{fault[4:-5]}_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, new), Z3))
        out = _z3(sab, ROOT / "python" / "faults" / "iis" / fault)
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()
    assert "CONFIRMED" in out, f"sabotage ({missed}) not caught: {out}"


# ---------------------------------------------------------------- fixtures and G8 declarations

def test_family_fixtures_are_current() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "gates" / "fixtures" / "families_build.py"), "--check"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout


def _famscope(script: Path, case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--case", str(case / "case.toml")], capture_output=True,
                          text=True, timeout=120)


def test_famscope_cases() -> None:
    fx = ROOT / "gates" / "fixtures" / "famscope"
    cases = sorted(p for p in fx.iterdir() if p.is_dir())
    # 6, the four F3b cases (s18c), the unknown scope exclusion, the Rust re-check case, the two image-not-dynamics cases
    assert len(cases) == 14
    for c in cases:
        exp = (c / "expect").read_text().splitlines()
        r = _famscope(ROOT / "gates" / "famscope_check.py", c)
        assert r.returncode == (1 if exp[0] == "fail" else 0), (c.name, r.stdout)
        for line in exp[1:]:
            assert line in r.stdout, (c.name, line, r.stdout)


def test_famscope_sabotage_is_caught(tmp_path: Path) -> None:
    src = (ROOT / "gates" / "famscope_check.py").read_text()
    old = "        for s in sorted({r for r in registry if prefix and r.startswith(prefix)} - listed):\n"
    assert src.count(old) == 1
    sab = tmp_path / f"famscope_check_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, "        for s in sorted(set[str]()):\n"),
                                ROOT / "gates" / "famscope_check.py"))
        r = _famscope(sab, ROOT / "gates" / "fixtures" / "famscope" / "fail_kind_without_scope_text")
        assert r.returncode == 0, f"sabotage (undeclared check dropped) not caught: {r.stdout}"
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()


def test_famcheck_source_swaps_the_checker_and_drops_the_result() -> None:
    from gates.famcheck_check import case_source
    cert = json.loads((ROOT / "python" / "corpus" / "iis" / "one_row_boundary.json").read_text())
    src = case_source(cert, "Custodes.IIS.checkIIS", "FamSab.sabNoPoints", "-- planted defs\n")
    assert "theorem cert : FamSab.sabNoPoints A b rows y pts = true := by decide +kernel" in src
    assert "theorem result" not in src and "Custodes.IIS.checkIIS" not in src
    assert src.index("-- planted defs") < src.index("theorem cert") and src.rstrip().endswith(
        "end CustodesRun.C6f5043dd02a7b526")
