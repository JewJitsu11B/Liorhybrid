"""Step 18 wiring of family F3b (Boolean certificates, field B) and of api.py (s18c): the self-test pool entries,
api.validate on word and object values, the family tags and re-checks of api.recheck, the FAMSCOPE rules for F3b
(the arrow-base-scope rule over the documents, the untrusted producer tools) and the FAMCHECK source edits. No
Lean here: the gates' Lean cases run under G0.

Every check that can be weakened has a sabotage below: a copy named *_sabotage_tmp in tmp_path (deleted
in a finally block), which must then miss its planted fault."""
from __future__ import annotations

import os
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
from custodes_cert import api, schema, selftest  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

PY = ROOT / "python"
FS = ROOT / "gates" / "fixtures" / "famscope"


def bundled(stem: str) -> dict[str, Any]:
    c: dict[str, Any] = json.loads((selftest.CERTS / f"{stem}.json").read_text())
    return c


def corpus(rel: str) -> dict[str, Any]:
    c: dict[str, Any] = json.loads((PY / "corpus" / rel).read_text())
    return c


def reseal(c: dict[str, Any]) -> dict[str, Any]:
    return schema.make(c["spec_id"], c["field"], c["data"])


# ---------------------------------------------------------------- self-test pool

def test_boolean_kinds_are_bundled_with_relabel_and_field_change() -> None:
    for stem, spec in (("sat_unsat", "B.sat_unsat"), ("arrow_base", "B.arrow_base")):
        c = bundled(stem)
        assert c["spec_id"] == spec and c["field"] == "B"
        labels = [lbl for _f, lbl, _c in selftest.variants(c)]
        assert any(lbl.startswith("spec_id relabelled to B.") for lbl in labels), stem
        assert "field changed" in labels, stem   # B maps to Q, refused by the decoder


def test_boolean_shape_changes_left_to_the_kernel_are_semantic() -> None:
    fams = {lbl: fam for fam, lbl, _c in selftest.variants(bundled("sat_unsat"))}
    for lbl in ("cnf: drop last row", "cnf: drop last column", "cnf: extra row", "cnf: ragged (one row shortened)",
                "lrat: drop last row"):
        assert fams[lbl] == "semantic", lbl
    # the decoder still refuses these by form: they stay shape and validate must refuse them
    for lbl in ("lrat: drop last column", "lrat: extra row", "lrat: empty", "cnf: empty"):
        assert fams[lbl] == "shape", lbl
        cc = next(c for _f, la, c in selftest.variants(bundled("sat_unsat")) if la == lbl)
        assert api.validate(cc)["verdict"] == "REJECT", lbl


def test_boolean_still_true_entries_are_redecided_by_check_sat(tmp_path: Path) -> None:
    """Each STILL_TRUE entry of sat_unsat matches a corruption, and check_sat.py re-decides that copy TRUE."""
    entries = [pre for c, pre, _why in selftest.STILL_TRUE if c == "sat_unsat"]
    assert len(entries) == 5
    paths: list[Path] = []
    for _f, lbl, cc in selftest.variants(bundled("sat_unsat")):
        if selftest.still_true("sat_unsat", lbl):
            paths.append(tmp_path / f"v{len(paths)}.json")
            paths[-1].write_text(json.dumps(cc))
    assert len(paths) == 5
    r = subprocess.run([sys.executable, str(PY / "check_sat.py"), *map(str, paths)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "PASS=5 FAIL=0" in r.stdout, r.stdout


# ---------------------------------------------------------------- api.validate: words and objects

def test_validate_accepts_word_and_object_values() -> None:
    for stem in ("marg_verdict", "mod_conditional", "mod_contrast", "vote_manipulable", "vote_not_manipulable",
                 "arrow_base", "sat_unsat"):
        r = api.validate(bundled(stem))
        assert r["verdict"] == "PASS", (stem, r["errors"])


def test_validate_accepts_inf_where_moderation_allows_it() -> None:
    c = bundled("mod_conditional")
    c["data"]["U"] = "inf"
    c["data"]["stratum"]["d"][0][4] = "inf"
    assert api.locate(reseal(c)) == []


@pytest.mark.parametrize("stem,where,value,path", [
    ("marg_verdict", ("verdict",), "maybe", "$.data.verdict"),
    ("marg_verdict", ("verdict",), "1", "$.data.verdict"),
    ("marg_verdict", ("U",), "inf", "$.data.U"),
    ("vote_manipulable", ("rule",), "bord", "$.data.rule"),
    ("vote_manipulable", ("rule",), 1, "$.data.rule"),
    ("mod_conditional", ("verdict",), "Accept", "$.data.verdict"),
    ("mod_conditional", ("stratum", "vals", 0), "2/4", "$.data.stratum.vals[0]"),
    ("mod_conditional", ("stratum", "vals", 0), "inf", "$.data.stratum.vals[0]"),
    ("mod_conditional", ("stratum", "pts", 0), "0", "$.data.stratum.pts[0]"),
    ("mod_conditional", ("stratum",), "1", "$.data.stratum"),
    ("mod_contrast", ("strata", 1), ["1"], "$.data.strata[1][0]"),
    ("mod_contrast", ("strata", 0, "d", 1, 0), 0.5, "$.data.strata[0].d[1][0]"),
    ("vote_borda", ("winners",), {"a": 1}, "$.data.winners"),
    ("arrow_base", ("iia_mode",), "chain", "$.data.iia_mode"),
    ("sat_unsat", ("cnf", 0, 0), "1", "$.data.cnf[0][0]"),
])
def test_validate_refuses_a_planted_malformed_value(stem: str, where: tuple[str | int, ...], value: object,
                                                     path: str) -> None:
    c = copy.deepcopy(bundled(stem))
    node: Any = c["data"]
    for k in where[:-1]:
        node = node[k]
    node[where[-1]] = value
    c = reseal(c)
    errs = api.locate(c)
    assert path in [e["path"] for e in errs], (stem, path, errs)
    assert api.validate(c)["verdict"] == "REJECT"


def test_locate_word_check_sabotage_is_caught(tmp_path: Path) -> None:
    """A copy of api.py that takes any string as a word: the planted verdict 'maybe' is no longer pinned."""
    src = Path(api.__file__).read_text()
    old = "                elif isinstance(leaf, str) and leaf in allowed_words:\n"
    assert src.count(old) == 1
    sab = tmp_path / f"api_{SBT}_sabotage_tmp.py"
    name = f"custodes_cert.api_{SBT}_sabotage_tmp"
    try:
        sab.write_text(sbt.stub(src.replace(old, "                elif isinstance(leaf, str) and shape in words:\n"),
                                Path(api.__file__)))
        spec = importlib.util.spec_from_file_location(name, sab)
        assert spec is not None and spec.loader is not None
        m = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        c = bundled("marg_verdict")
        c["data"]["verdict"] = "maybe"
        assert "$.data.verdict" not in [e["path"] for e in m.locate(reseal(c))], "sabotage not caught"
    finally:
        sab.unlink(missing_ok=True)
        sys.modules.pop(name, None)
    assert not sab.exists()


# ---------------------------------------------------------------- api: family tags and re-checks

def test_family_tags_and_recheck_scripts() -> None:
    tags = {"Q.coop_core_member": "F1-coop", "Q.marg_upper": "F1-marg", "Q.mod_contrast": "F4",
            "B.sat_unsat": "F3b", "B.arrow_base": "F3b", "Q.lp_iis": "F1", "Q.vote_borda": "F3", "Q.det": "F0",
            "Q.game_ess": "F2-evo", "Q.game_not_ess": "F2-evo", "Q.game_potential": "F2-evo", "Q.game_no_potential": "F2-evo",
            "Q.game_pure_nash": "F2", "Q.game_potential_weighted": "F2",
            "Q.img_grid": "IMG"}
    for s, t in tags.items():
        assert api.family(s) == t, s
        assert t in api.FAMILIES
    assert api.PY_RECHECKS["F1-coop"] == "check_core.py" and api.PY_RECHECKS["F1-marg"] == "check_marginal.py"
    assert api.PY_RECHECKS["F4"] == "check_moderation.py" and api.PY_RECHECKS["F3b"] == "check_sat.py"
    assert api.PY_RECHECKS["F2-evo"] == "check_evolution.py"
    assert api.PY_RECHECKS["IMG"] == "check_imaging_specs.py"
    assert api.PY_RECHECK_ARGS["F1-marg"] == ("--certs",)
    for script in api.PY_RECHECKS.values():
        assert (PY / script).is_file(), script


@pytest.fixture
def python_recheck_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The family's own script, not the Rust re-check (which covers none of these specs)."""
    monkeypatch.setattr(api, "custodiet_exe", lambda: None)


@pytest.mark.parametrize("rel,script", [
    ("coop/glove_one_left_two_right.json", "check_core.py"),
    ("marginal/sixty_forty_upper.json", "check_marginal.py"),
    ("moderation/dose_cond_accept.json", "check_moderation.py"),
    ("sat/poc_3var.json", "check_sat.py"),
    ("sat/arrow_2x3.json", "check_sat.py"),
])
def test_recheck_runs_the_family_script(python_recheck_only: None, rel: str, script: str) -> None:
    r = api.recheck(corpus(rel))
    assert r["verdict"] == "PASS" and r["trust"] == "recheck", (rel, r["errors"], r["provenance"])
    assert script in r["data"]["rechecker"]


@pytest.mark.parametrize("path", [
    PY / "faults" / "sat" / "sat_hint_short.json",
    PY / "faults" / "sat" / "sat_no_empty.json",
    ROOT / "tools" / "independent" / "fixtures" / "z3" / "marg_verdict_tie_claimed_accept.json",
    ROOT / "tools" / "independent" / "fixtures" / "z3" / "mod_contrast_tie_claimed_accept.json",
    PY / "faults" / "coop" / "coop_tie_true_claim.json",
])
def test_recheck_refuses_a_planted_fault(python_recheck_only: None, path: Path) -> None:
    r = api.recheck(json.loads(path.read_text()))
    assert r["verdict"] == "REJECT", (path.name, r["data"], r["errors"])


# ---------------------------------------------------------------- FAMSCOPE: F3b rules

def _famscope(script: Path, case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--case", str(case / "case.toml")], capture_output=True,
                          text=True, timeout=120)


def test_g8_allows_the_sat_family() -> None:
    from gates.g8_scope import Z3_FAMILIES
    assert "sat" in Z3_FAMILIES


@pytest.mark.parametrize("case,old,new", [
    # the scope rule ignored: a document citing B.arrow_base as Arrow's theorem gets through
    ("fail_arrow_cited_as_theorem", "        for v in specs_sat.scope_violations(",
     "        for v in [] and specs_sat.scope_violations("),
    # the pin not compared
    ("fail_tool_pin_mismatch", '            if k in pin and str(t.get(k, "")) != pin[k]:',
     "            if False:"),
    # the trusted-path files not read
    ("fail_tool_on_trusted_path", '    texts = {p: p.read_text(encoding="utf-8", errors="replace").lower() for p in trusted}',
     "    texts: dict[Path, str] = {}"),
    # the pinned tools never compared with the declared ones
    ("fail_tool_undeclared", "    for name in sorted(set(pins) - set(declared)):", "    for name in sorted(set[str]()):"),
])
def test_famscope_f3b_sabotage_is_caught(tmp_path: Path, case: str, old: str, new: str) -> None:
    real = ROOT / "gates" / "famscope_check.py"
    assert _famscope(real, FS / case).returncode == 1, case
    src = real.read_text()
    assert src.count(old) == 1, old
    sab = tmp_path / f"famscope_check_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, new), real))
        r = _famscope(sab, FS / case)
        assert r.returncode == 0, f"sabotage not caught by {case}: {r.stdout}"
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()


def test_shipped_declarations_scan_the_published_documents() -> None:
    r = _famscope(ROOT / "gates" / "famscope_check.py", FS / "pass_shipped_declarations")
    assert r.returncode == 0, r.stdout
    assert "boolean_sat: 2 kinds declared, 3 limits, Z3 sat" in r.stdout
    assert "untrusted tools: cadical, drat-trim declared with their pins" in r.stdout


# ---------------------------------------------------------------- FAMCHECK: patch and scope closers

def test_famcheck_source_keeps_the_section_closer_and_applies_the_patch() -> None:
    from gates.famcheck_check import case_source
    from gates.common import GateError
    cert = json.loads((ROOT / "gates" / "fixtures" / "famcheck" / "fail_sat_checker_hint_later" / "certs" /
                       "sat_hint_later_circular.json").read_text())
    patch = [["(2, [], [1])", "(2, [], [3]), (3, [], [2])"]]
    src = case_source(cert, "Custodes.Social.Rup.check", "FamSab.sabLaterHint", "", patch)
    assert "def proof : List Custodes.Social.Rup.Step := [(2, [], [3]), (3, [], [2])]" in src
    assert "theorem cert : FamSab.sabLaterHint (Custodes.Social.Rup.ofDimacs f) proof = true := by decide +kernel" in src
    assert "theorem result" not in src
    assert "\nend\n\nend CustodesRun." in src           # the noncomputable section is closed before the namespace
    with pytest.raises(GateError, match="exactly once"):
        case_source(cert, "Custodes.Social.Rup.check", "FamSab.sabLaterHint", "", [["(9, [], [1])", "x"]])
    arrow = corpus("sat/arrow_2x3.json")
    src = case_source(arrow, "Custodes.Social.Rup.check (Custodes.Social.Arrow.arrowCNF",
                      "Custodes.Social.Rup.check (FamSab.cnfOneCycle", "", None)
    assert "theorem cert : Custodes.Social.Rup.check (FamSab.cnfOneCycle 2 3) proof = true" in src
