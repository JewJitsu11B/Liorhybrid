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
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
from custodes_cert import selftest, specs  # noqa: E402
from gates import famscope_check as fsc  # noqa: E402
from gates.common import Report, Table, toml_loads  # noqa: E402
from gates.g8_scope import Z3_FAMILIES  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

NEW_PREFIXES = ("Q.coop_", "Q.mod_", "Q.vote_", "Q.lp_iis", "Q.marg_", "Q.img_",
                "Q.game_ess", "Q.game_not_ess", "Q.game_potential", "Q.game_no_potential")     # the last four by name
Z3 = ROOT / "tools" / "independent" / "z3_certs.py"


def new_specs() -> list[str]:
    return sorted(s for s in specs.SPECS if s.startswith(NEW_PREFIXES))


def bundled() -> dict[str, dict[str, object]]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(selftest.CERTS.glob("*.json"))}


# ---------------------------------------------------------------- self-test pool

def test_every_new_kind_has_a_bundled_certificate_and_a_relabel() -> None:
    b = bundled()
    assert len(b) == selftest.N_BUNDLED == 53   # 45, plus the two Boolean certificates (s18c), four of step 4c and two of imaging
    by_spec = {str(c["spec_id"]): name for name, c in b.items()}
    assert len(new_specs()) == 23
    for s in new_specs():
        assert s in by_spec, f"{s} has no bundled certificate"
        labels = [lbl for _f, lbl, _c in selftest.variants(b[by_spec[s]])]
        assert any(lbl.startswith("spec_id relabelled to ") for lbl in labels), f"{s} has no relabel corruption"


@pytest.mark.parametrize("name,other", [("img_stack", "Q.img_grid"), ("img_grid", "Q.img_stack")])
def test_the_imaging_kinds_are_relabelled_to_each_other(name: str, other: str) -> None:
    """The other real kind, not a name that no route knows: that one is refused without reading the data."""
    labels = [lbl for _f, lbl, _c in selftest.variants(bundled()[name]) if lbl.startswith("spec_id relabelled")]
    assert labels == [f"spec_id relabelled to {other}"]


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
    labels = [lbl for _f, lbl, _c in selftest.variants(b["img_stack"])]
    assert [x for x in labels if x.startswith("verdict ")] == ["verdict pass changed to fail", "verdict pass changed to abstain"]
    assert not any(x.startswith(("kind ", "e_source ", "scope ")) for x in labels), labels


def test_left_to_kernel_reclassification_is_semantic() -> None:
    b = bundled()
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(b["vote_condorcet_winner"])}
    assert fams["ballots: ragged (one row shortened)"] == "semantic"
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(b["lp_iis"])}
    assert fams["rows: vector emptied"] == "shape"   # not left to the kernel: the decoder refuses it
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(b["img_stack"])}      # fewer weights are another chain, a stage fewer is no form
    assert {lbl: fam for lbl, fam in fams.items() if lbl.startswith("kernel: ") and fam in ("shape", "semantic")} == {
        "kernel: drop last row": "shape", "kernel: drop last column": "semantic", "kernel: extra row": "shape",
        "kernel: ragged (one row shortened)": "semantic", "kernel: empty": "shape"}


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
    # 6, the four F3b cases (s18c), the unknown scope exclusion, the Rust re-check case, the kind in no family,
    # the two image-not-dynamics cases; v0.1.9 step 13a: four for structure-not-meaning and three for the reason in place of a rule
    assert len(cases) == 22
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


@pytest.mark.parametrize("old,new,missed", [
    ("    for s in sorted(registry - covered):\n", "    for s in sorted(set[str]()):\n", "uncovered check dropped"),
    ("    prefixes = tuple(p for p in (str(f.get(\"prefix\", \"\")) for f in fams) if p)",
     "    prefixes = tuple(p for p in (str(f.get(\"prefix\", \"\")) for f in fams))", "an empty prefix covers every kind"),
])
def test_famscope_uncovered_sabotage_is_caught(tmp_path: Path, old: str, new: str, missed: str) -> None:
    real = ROOT / "gates" / "famscope_check.py"
    src = real.read_text()
    assert src.count(old) == 1, missed
    sab = tmp_path / f"famscope_check_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, new), real))
        r = _famscope(sab, ROOT / "gates" / "fixtures" / "famscope" / "fail_registered_kind_in_no_family")
        assert r.returncode == 0, f"sabotage ({missed}) not caught: {r.stdout}"
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()


def _families() -> list[Table]:
    """The shipped declarations, read again for each test, which may change them in memory."""
    fams: list[Table] = toml_loads(fsc.SHIPPED.read_text(encoding="utf-8"))["family"]
    return fams


def _scope_findings(fams: list[Table], registry: set[str]) -> list[str]:
    """What the declaration rules of FAMSCOPE say about these families and this registry."""
    # the Z3 family of a kind that exists only in a test: the one its family declares, so that only coverage is judged
    z3_of = {str(s): str(f["z3"]) for f in _families() for s in f["specs"]}
    rep = Report("FAMSCOPE")
    fsc.check({"family": fams}, registry, z3_of, set(Z3_FAMILIES), rep)
    all_have_one = f"scope texts: all {len(registry)} registered kinds have one"
    assert (all_have_one in rep.notes) == (registry <= {str(s) for f in fams for s in f["specs"]})
    return rep.findings


def test_every_registered_kind_has_its_scope_text_once() -> None:
    assert len(specs.SPECS) == 52
    assert Counter(s for f in _families() for s in f["specs"]) == Counter(list(specs.SPECS))
    assert _scope_findings(_families(), set(specs.SPECS)) == []


@pytest.mark.parametrize("kind", sorted(specs.SPECS))
def test_a_kind_without_its_scope_text_is_refused(kind: str) -> None:
    """Taken out of the list that names it, each of the 52 kinds is refused, and only that kind."""
    fams = _families()
    (home,) = [f for f in fams if kind in f["specs"]]
    home["specs"].remove(kind)
    if "prefix" in home:
        want = [f"undeclared: {kind} is registered under {home['prefix']} but family {home['id']} gives it no scope text"]
    else:
        want = [f"uncovered: {kind} is registered but no family covers it, so it has no scope text"]
        if not home["specs"]:   # it was the only kind of this family
            want.insert(0, f"undeclared: family {home['id']} names no prefix and lists no kind, so it covers none")
    assert _scope_findings(fams, set(specs.SPECS)) == want


def test_a_misspelled_kind_is_refused_twice() -> None:
    """The name nobody registered, and the kind that lost its text through it."""
    fams = _families()
    (home,) = [f for f in fams if "Q.inverse" in f["specs"]]
    home["specs"][home["specs"].index("Q.inverse")] = "Q.invers"
    assert _scope_findings(fams, set(specs.SPECS)) == [
        "unregistered: Q.invers is declared in family rational_matrices but no spec of that id is registered",
        "uncovered: Q.inverse is registered but no family covers it, so it has no scope text"]


@pytest.mark.parametrize("home,other", [("dominance", "pure_equilibria"), ("dominance", "dominance"),
                                        ("interval_games", "mixed_equilibria")])
def test_a_kind_listed_twice_is_refused(home: str, other: str) -> None:
    """In two families decided by the same Z3 family, where no other rule notices it, or twice in one list."""
    fams = _families()
    ids = [str(f["id"]) for f in fams]
    kind = fams[ids.index(home)]["specs"][0]
    fams[ids.index(other)]["specs"].append(kind)
    first, second = sorted((home, other), key=ids.index)
    assert _scope_findings(fams, set(specs.SPECS)) == [
        f"listed_twice: {kind} is listed in {first} and {second}; one scope text has to speak for a kind"]


@pytest.mark.parametrize("limits", ["one matrix, never a rule", "", [], [" "], None, {"one matrix": 1}])
def test_limits_that_are_not_a_list_of_texts_are_refused(limits: object) -> None:
    fams = _families()
    fams[0]["limits"] = limits
    assert _scope_findings(fams, set(specs.SPECS)) == [f"no_limits: family {fams[0]['id']} states no claim or no limit"]


@pytest.mark.parametrize("kind,want", [
    ("Q.trace", "uncovered: Q.trace is registered but no family covers it, so it has no scope text"),
    ("Q.lp_dual", "uncovered: Q.lp_dual is registered but no family covers it, so it has no scope text"),
    ("Q.game_rationalizable",
     "uncovered: Q.game_rationalizable is registered but no family covers it, so it has no scope text"),
    ("Q.game_interval_mixed",
     "undeclared: Q.game_interval_mixed is registered under Q.game_interval_ but family interval_games gives it no "
     "scope text"),
])
def test_a_new_kind_cannot_ship_without_a_scope_text(kind: str, want: str) -> None:
    assert _scope_findings(_families(), set(specs.SPECS) | {kind}) == [want]


def test_famcheck_source_swaps_the_checker_and_drops_the_result() -> None:
    from gates.famcheck_check import case_source
    cert = json.loads((ROOT / "python" / "corpus" / "iis" / "one_row_boundary.json").read_text())
    src = case_source(cert, "Custodes.IIS.checkIIS", "FamSab.sabNoPoints", "-- planted defs\n")
    assert "theorem cert : FamSab.sabNoPoints A b rows y pts = true := by decide +kernel" in src
    assert "theorem result" not in src and "Custodes.IIS.checkIIS" not in src
    assert src.index("-- planted defs") < src.index("theorem cert") and src.rstrip().endswith(
        "end CustodesRun.C6f5043dd02a7b526")
