"""Exposure effects and published claims (v0.1.9 step 4): the corpus python/corpus/exposure with its generator, and the
independent re-check python/check_exposure.py with its planted false entries. There is no Lean module of its own; each
certificate emits a theorem from lean/Custodes/Inference/Moderation.lean. The lean_kernel test at the end asks the kernel."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import schema  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
SCRIPT, GENERATOR = ROOT / "python" / "check_exposure.py", ROOT / "python" / "gen_exposure_corpus.py"
MODERATION, Z3 = ROOT / "python" / "check_moderation.py", ROOT / "tools" / "independent" / "z3_certs.py"
CORPUS = ROOT / "python" / "corpus" / "exposure"
MATHLIB = ROOT / "lean" / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_exposure_under_test")
GEN = load(GENERATOR, "gen_exposure_corpus_under_test")
ENTRIES = CHK.corpus()


def write(cert: dict[str, Any], path: Path) -> Path:
    """An altered certificate gets the hash of its present content, so that a refusal is about the claim."""
    path.write_text(json.dumps(schema.make(cert["spec_id"], cert["field"], cert["data"])), encoding="utf-8")
    return path


def run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the corpus

# Written by hand from the work order of the step.
STEPS = [["0", "1", "2", "3", "4"], ["1", "0", "1", "2", "3"], ["2", "1", "0", "1", "2"], ["3", "2", "1", "0", "1"], ["4", "3", "2", "1", "0"]]
FAR, NEAR = [["0", "inf"], ["inf", "0"]], [["0", "1/4"], ["1/4", "0"]]
EXPOSED: dict[str, object] = {"d": STEPS, "pts": [0, 4], "vals": ["3", "5"]}
CONTROL: dict[str, object] = {"d": STEPS, "pts": [1, 3], "vals": ["1", "1"]}
FREE = ("0", "inf")
# certificate: its groups, the asked point, tau, the lower and the upper end for each group, the answer
STATED: dict[str, tuple[list[dict[str, object]], int, str, list[tuple[str, str]], str]] = {
    "exposed_accept": ([EXPOSED], 2, "2", [("3", "5")], "accept"),
    "exposed_abstain": ([EXPOSED], 2, "4", [("3", "5")], "abstain"),
    "exposed_reject": ([EXPOSED], 2, "6", [("3", "5")], "reject"),
    "contrast_accept": ([EXPOSED, CONTROL], 2, "1/2", [("3", "5"), ("0", "2")], "accept"),
    "contrast_tie": ([EXPOSED, CONTROL], 2, "1", [("3", "5"), ("0", "2")], "abstain"),
    "contrast_abstain": ([EXPOSED, CONTROL], 2, "2", [("3", "5"), ("0", "2")], "abstain"),
    "contrast_reject": ([EXPOSED, CONTROL], 2, "6", [("3", "5"), ("0", "2")], "reject"),
    "claim_two_groups_abstain": ([{"d": FAR, "pts": [0], "vals": ["1"]}, {"d": FAR, "pts": [0], "vals": ["0"]}], 1, "0", [FREE, FREE], "abstain"),
    "claim_one_group_abstain": ([{"d": FAR, "pts": [0], "vals": ["1"]}], 1, "0", [FREE], "abstain"),
    "claim_with_rule_accept": ([{"d": NEAR, "pts": [0], "vals": ["1"]}, {"d": NEAR, "pts": [0], "vals": ["0"]}], 1, "0",
                               [("3/4", "5/4"), ("0", "1/4")], "accept"),
}
CLAIMS = {"claim_two_groups_abstain", "claim_one_group_abstain"}
SCOPE = "This is about the stated numbers and the stated rule only: it does not say that the technique works or that it does not work. "
CLAIM_SCOPE = "The claim gives a result for its own setting and no rule for others; an abstain is not evidence against it. "
# of the ten sidecars, one after the other in the order of their names. If only this differs, a sentence of a sidecar changed:
# read the diff of the sidecars before the new hash is written here
SIDECARS = "b0a6bdf89386b78d38e96d420e38e950126155574050c1fe343eec4ddd0670db"


def test_the_corpus_holds_the_stated_certificates_and_nothing_else() -> None:
    assert set(ENTRIES) == set(STATED) and len(list(CORPUS.iterdir())) == 10 + 10
    for name, (groups, at, tau, bands, verdict) in STATED.items():
        side, cert = ENTRIES[name]
        one = len(groups) == 1
        ends = dict(zip(("L", "U") if one else ("L1", "U1", "L2", "U2"), [e for b in bands for e in b], strict=True))
        held = {"stratum": groups[0]} if one else {"strata": groups}
        assert cert["spec_id"] == side["spec_id"] == ("Q.mod_conditional" if one else "Q.mod_contrast"), name
        assert cert["data"] == {"n": len(STEPS) if at == 2 else 2, "x": at, "tau": tau, **held, **ends, "verdict": verdict}, name
        assert side["expected_verdict"] == verdict and side["expected"] == "ACCEPT", name
    assert {(e[0]["spec_id"], e[0]["expected_verdict"]) for e in ENTRIES.values()} == set(
        product(("Q.mod_conditional", "Q.mod_contrast"), ("accept", "abstain", "reject")))
    assert hashlib.sha256(b"".join(p.read_bytes() for p in sorted(CORPUS.glob("*.meta.toml")))).hexdigest() == SIDECARS


def test_every_sidecar_has_its_keys_and_its_scope_sentence() -> None:
    every = {"spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict", "points", "rule",
             "rule_limit", "first", "asked_at", "tau"}
    for name, (side, cert) in ENTRIES.items():
        assert set(side) == every | ({"second"} if cert["spec_id"] == "Q.mod_contrast" else set()) | ({"unit", "context"} if name in CLAIMS else set()), name
        assert side["scope"].startswith(SCOPE) and len(side["scope"]) > len(SCOPE), name
        assert side["scope"].removeprefix(SCOPE).startswith(CLAIM_SCOPE) == (name in CLAIMS), name
        assert side["citation_status"] == ("unvalidated" if name in CLAIMS else "constructed"), name
        assert side["source"].startswith("constructed"), name


def test_a_claim_entry_states_no_rule_and_no_number_of_its_own() -> None:
    for name in CLAIMS:
        side, cert = ENTRIES[name]
        groups = cert["data"].get("strata") or [cert["data"]["stratum"]]
        assert (side["rule"], side["rule_limit"], side["unit"]) == ("none stated", "none", "the reported effect"), name
        assert {d for g in groups for u, row in enumerate(g["d"]) for v, d in enumerate(row) if u != v} == {"inf"}, name
        assert {v for g in groups for v in g["vals"]} <= {"0", "1"} and cert["data"]["tau"] == "0" and cert["data"]["verdict"] == "abstain", name
    assert "constructed" in ENTRIES["claim_with_rule_accept"][0]["claim"] and "no publication states it" in ENTRIES["claim_with_rule_accept"][0]["scope"]


# ------------------------------------------------------------------------------------------- the generator

def test_the_generator_finds_its_files_on_disk() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"10 fixtures checked in {CORPUS}\n", r.stdout + r.stderr


STALE = [("observed value", "exposed_accept.json", '"5"', '"6"'), ("upper end", "contrast_tie.json", '"U1": "5"', '"U1": "4"'),
         ("threshold", "exposed_abstain.meta.toml", 'tau = "4"', 'tau = "3"'), ("rule", "claim_with_rule_accept.meta.toml", 'rule_limit = "1/4"', 'rule_limit = "1/5"'),
         ("band in a claim", "contrast_reject.meta.toml", "0 to 2", "0 to 3"), ("pages", "claim_one_group_abstain.meta.toml", "238-248", "238-249")]


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The generator reads a copy of the corpus."""
    monkeypatch.setattr(GEN, "OUT", Path(shutil.copytree(CORPUS, tmp_path / "corpus")))
    return tmp_path / "corpus"


@pytest.mark.parametrize("file,old,new", [s[1:] for s in STALE], ids=[s[0] for s in STALE])
def test_an_altered_number_is_stale(copied: Path, capsys: pytest.CaptureFixture[str], file: str, old: str, new: str) -> None:
    text = (copied / file).read_text(encoding="utf-8")
    assert old in text and GEN.main(["--check"]) == 0
    (copied / file).write_text(text.replace(old, new, 1), encoding="utf-8")
    capsys.readouterr()
    assert GEN.main(["--check"]) == 1 and capsys.readouterr().out.startswith(f"STALE {file}\n10 fixtures checked")


def test_a_missing_and_an_extra_file_are_stale(copied: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (copied / "contrast_tie.json").rename(copied / "tie.json")
    assert GEN.main(["--check"]) == 1
    assert capsys.readouterr().out.startswith("STALE contrast_tie.json\nSTALE tie.json\n10 ")


def test_the_generator_writes_the_files_of_the_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Into a folder that is not there yet, and again over files that differ."""
    out = tmp_path / "new" / "corpus"
    monkeypatch.setattr(GEN, "OUT", out)
    shipped = {p.name: p.read_bytes() for p in CORPUS.iterdir()}
    for _ in range(2):
        assert GEN.main([]) == 0 and capsys.readouterr().out == f"10 fixtures written in {out}\n"
        assert {p.name: p.read_bytes() for p in out.iterdir()} == shipped
        (out / "contrast_tie.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("name,change", [("contrast_tie", {"verdict": "accept"}), ("exposed_abstain", {"bands": [("3", "4")]}),
                                         ("claim_two_groups_abstain", {"bands": [("0", "inf"), ("0", "0")]})])
def test_a_value_that_is_not_the_stated_one_stops_the_generator(monkeypatch: pytest.MonkeyPatch, name: str, change: dict[str, object]) -> None:
    monkeypatch.setattr(GEN, "FIXTURES", [fx._replace(**change) if fx.name == name else fx for fx in GEN.FIXTURES])
    with pytest.raises(SystemExit, match=f"{name}: found .* record this as a"):
        GEN.render()


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    # ten pairs of files, each answer in both kinds, ten entries, equality at both ends, four settings of a claim, seven false entries
    for _ in range(2):
        r = run(SCRIPT)
        assert r.returncode == 0 and r.stdout == f"PASS={1 + 1 + 10 + 1 + 4 + 7} FAIL=0\n", r.stdout + r.stderr


def copy_of_the_corpus_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copy = Path(shutil.copytree(CORPUS, tmp_path / "corpus"))
    for name, value in (("CORPUS", copy), ("npass", 0), ("nfail", 0)):
        monkeypatch.setattr(CHK, name, value)
    return copy


# files taken out of a copy of the corpus: every other line of the script passes, so that it is the count that ends with 1
@pytest.mark.parametrize("gone,count,alone", [((".json", ".meta.toml"), 9, []), ((".meta.toml",), 9, ["contrast_abstain"]), ((".json",), 9, ["contrast_abstain"])],
                         ids=["an entry", "a sidecar", "a certificate"])
def test_a_corpus_with_a_file_missing_fails_with_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                         gone: tuple[str, ...], count: int, alone: list[str]) -> None:
    copy = copy_of_the_corpus_in_use(tmp_path, monkeypatch)
    for ending in gone:
        (copy / f"contrast_abstain{ending}").unlink()
    with pytest.raises(SystemExit) as end:
        CHK.main()
    assert end.value.code == 1
    assert capsys.readouterr().out == f"FAIL ten certificates, each with its sidecar: {count}, alone {alone}\nPASS=22 FAIL=1\n"


# files of a true entry put in once more under another name: here too it is the count alone that ends with 1
@pytest.mark.parametrize("more,count,alone", [((".json", ".meta.toml"), 11, []), ((".meta.toml",), 10, ["more"]), ((".json",), 10, ["more"])],
                         ids=["an entry", "a sidecar", "a certificate"])
def test_a_corpus_with_a_file_too_many_fails_with_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                          more: tuple[str, ...], count: int, alone: list[str]) -> None:
    copy = copy_of_the_corpus_in_use(tmp_path, monkeypatch)
    for ending in more:
        shutil.copy(copy / f"contrast_abstain{ending}", copy / f"more{ending}")
    with pytest.raises(SystemExit) as end:
        CHK.main()
    assert end.value.code == 1
    assert capsys.readouterr().out == f"FAIL ten certificates, each with its sidecar: {count}, alone {alone}\nPASS={13 + count} FAIL=1\n"


def test_every_planted_entry_is_refused_for_its_named_reason(tmp_path: Path) -> None:
    assert [p[:3] for p in CHK.PLANTED] == [
        ("interval_too_narrow", "upper_end_4_leaves_out_the_judgment_5", "bound_mismatch"),
        ("straddle_called_accept", "3_and_5_both_fit_at_threshold_4", "verdict_mismatch"),
        ("tie_called_accept", "2_plus_1_is_3", "verdict_mismatch"),
        ("claim_without_rule_accepted", "effect_carried_to_another_setting", "verdict_mismatch"),
        ("observations_against_rule", "3_and_9_over_four_exposures", "inconsistent"),
        ("groups_exchanged", "control_over_exposed", "data_mismatch"),
        ("rule_added_silently", "limit_of_a_quarter_that_the_claim_does_not_state", "rule_not_stated")]
    assert not {p[0] for p in CHK.PLANTED} & set(ENTRIES)
    for name, _how, want, (stem, changes) in CHK.PLANTED:
        side, cert = CHK.altered(ENTRIES[stem], changes)
        assert str(CHK.recheck(side, cert)).startswith(want + ":"), name
        write(cert, tmp_path / f"{name}.json")
    # the last two are true certificates of another question: the groups exchanged, and the data of the entry with a rule
    planted = {name: CHK.altered(ENTRIES[stem], ch)[1]["data"] for name, _, _, (stem, ch) in CHK.PLANTED}
    assert planted["groups_exchanged"]["strata"] == ENTRIES["contrast_accept"][1]["data"]["strata"][::-1]
    assert planted["rule_added_silently"] == ENTRIES["claim_with_rule_accept"][1]["data"]
    # why this script is needed: the re-check of the certificates alone accepts the last two, which are true
    r = run(MODERATION, *sorted(tmp_path.glob("*.json")))
    assert r.returncode == 1 and re.findall(r"^FAIL: moderation certificate (\w+)\.json: (\w+)", r.stdout, re.M) == [
        ("claim_without_rule_accepted", "verdict_mismatch"), ("interval_too_narrow", "bound_mismatch"), ("observations_against_rule", "inconsistent"),
        ("straddle_called_accept", "verdict_mismatch"), ("tie_called_accept", "verdict_mismatch")], r.stdout + r.stderr


def test_the_shared_routes_accept_the_ten_and_z3_refuses_the_false_answers(tmp_path: Path) -> None:
    ten = sorted(CORPUS.glob("*.json"))
    r = run(MODERATION, *ten)
    assert r.returncode == 0 and r.stdout == "PASS=17 FAIL=0\n", r.stdout + r.stderr
    r = run(Z3, *(x for f in ten for x in ("--cert", f)))
    assert r.returncode == 0 and "PASS=10 FAIL=0" in r.stdout, r.stdout + r.stderr
    # Z3 decides the answer anew and does not read the reported ends, so it is asked about false answers only
    bad = [write(CHK.altered(ENTRIES[stem], ch)[1], tmp_path / f"{name}.json") for name, _, why, (stem, ch) in CHK.PLANTED if why == "verdict_mismatch"]
    r = run(Z3, *(x for f in bad for x in ("--cert", f)))
    assert len(bad) == 3 and r.returncode == 1 and "PASS=0 FAIL=3" in r.stdout, r.stdout + r.stderr


QUARTERS = {"strata.0.d": NEAR, "strata.1.d": NEAR, "L1": "3/4", "U1": "5/4", "L2": "0", "U2": "1/4"}
FALSE: list[tuple[str, str, dict[str, object], str]] = [
    ("lower end", "exposed_abstain", {"L": "2"}, "bound_mismatch: L is 2, listed 3"),
    ("an end where there is none", "claim_one_group_abstain", {"U": "1"}, "bound_mismatch: U is 1, listed inf"),
    ("no end where there is one", "contrast_accept", {"U2": "inf"}, "bound_mismatch: U2"),
    ("straddle called accept in both files", "exposed_abstain", {"verdict": "accept", "sidecar.expected_verdict": "accept"}, "verdict_mismatch: accept in the cert"),
    ("another verdict in the sidecar", "exposed_abstain", {"sidecar.expected_verdict": "accept"}, "verdict_mismatch: accept in the sidecar"),
    ("refusal expected", "exposed_abstain", {"sidecar.expected": "REJECT"}, "verdict_mismatch"),
    ("rule in both files, words left", "claim_two_groups_abstain", {**QUARTERS, "verdict": "accept", "sidecar.rule_limit": "1/4", "sidecar.expected_verdict": "accept"},
     "rule_not_stated"),
    ("rule in one direction", "claim_two_groups_abstain", {"strata.1.d.0.1": "3"}, "rule_not_stated"),
    ("rule for the second group only", "claim_two_groups_abstain", {"strata.1.d": NEAR, "U2": "1/4"}, "rule_not_stated"),
    ("words without a limit", "claim_with_rule_accept", {"sidecar.rule_limit": "none"}, "rule_mismatch"),
    ("another limit in words", "claim_with_rule_accept", {"sidecar.rule": "changes by at most 1/2 between the settings"}, "rule_mismatch"),
    ("at least in place of at most", "exposed_accept", {"sidecar.rule": "the judgment changes by at least 1 point per further exposure"}, "rule_mismatch"),
    ("ten in words, one in the limit", "exposed_accept", {"sidecar.rule": "the judgment changes by at most 10 points per further exposure"}, "rule_mismatch"),
    ("at most said of something else", "exposed_accept", {"sidecar.rule": "the judgment changes by at least 1 point per further exposure, at most for a week"}, "rule_mismatch"),
    ("at most said of another number", "exposed_accept", {"sidecar.rule": "the judgment changes by at least 1 point per further exposure, for at most 1 week"}, "rule_mismatch"),
    ("a second number in the rule", "exposed_accept", {"sidecar.rule": "the judgment changes by at most 1 point per further exposure and by 3 after the fourth"}, "rule_mismatch"),
    ("per step in the limit only", "exposed_accept", {"sidecar.rule": "changes by at most 1 point between any two"}, "rule_mismatch"),
    ("not per step", "exposed_accept", {"sidecar.rule_limit": "1"}, "rule_mismatch"),
    ("at least, in a rule not per step", "claim_with_rule_accept", {"sidecar.rule": "the value of each group changes by at least 1/4 between the two settings"}, "rule_mismatch"),
    ("more than in place of at most", "exposed_accept", {"sidecar.rule": "the judgment changes by more than 1 point per further exposure"}, "rule_mismatch"),
    ("per inside another word", "exposed_accept", {"sidecar.rule": "the judgment changes by at most 1 point between any two persons"}, "rule_mismatch"),
    ("further said of something else", "exposed_accept", {"sidecar.rule": "the judgment changes by at most 1 point between further exposures"}, "rule_mismatch"),
    ("at most said before a word", "exposed_accept", {"sidecar.rule": "the judgment changes by a factor per further exposure of at most ten, seen 1 time"}, "rule_mismatch"),
    ("limits not those of the rule", "exposed_accept", {"stratum.d.0.4": "3"}, "data_mismatch: groups"),
    ("another observation", "exposed_accept", {"stratum.vals.0": "2"}, "data_mismatch: groups"),
    ("observed elsewhere", "exposed_accept", {"stratum.pts.0": 1}, "data_mismatch: groups"),
    ("a number as a truth value", "contrast_accept", {"strata.1.pts.0": True}, "data_mismatch: groups"),
    ("an entry of a group too many", "exposed_accept", {"stratum.note": "x"}, "data_mismatch: groups"),
    ("another question", "exposed_accept", {"x": 1}, "data_mismatch: x"),
    ("another threshold", "exposed_accept", {"tau": "1"}, "data_mismatch: tau"),
    ("a point more", "exposed_accept", {"n": 6}, "data_mismatch: n"),
    ("points not in order", "claim_with_rule_accept", {"sidecar.points": ["1: another setting", "0: the setting that was reported"]}, "data_mismatch: points"),
    ("the second point not numbered", "claim_with_rule_accept", {"sidecar.points": ["0: the setting that was reported", "another setting"]}, "data_mismatch: points"),
    ("a point that is none", "exposed_accept", {"x": 5, "sidecar.asked_at": "5"}, "data_mismatch: no point"),
    ("a point before the first", "exposed_accept", {"x": -1, "sidecar.asked_at": "-1"}, "data_mismatch: no point"),
    ("second group against the rule", "contrast_accept", {"strata.1.vals": ["1", "4"], "sidecar.second": ["1: 1", "3: 4"]}, "inconsistent: no judgment fits the observations of group 2"),
    ("a number for a claim", "claim_one_group_abstain", {"stratum.vals": ["2"], "sidecar.first": ["0: 2"]}, "number_added"),
    ("a threshold for a claim", "claim_one_group_abstain", {"tau": "1/2", "sidecar.tau": "1/2"}, "number_added"),
    ("band in the claim", "contrast_accept", {"sidecar.claim": "It lies in 3 to 5."}, "claim_mismatch: the claim does not end"),
    ("a number before the sentence", "exposed_accept", {"sidecar.claim": "In 9 of 10 cases. " + ENTRIES["exposed_accept"][0]["claim"]}, "claim_mismatch: a number"),
    ("a number in the assumptions", "exposed_accept", {"sidecar.assumptions": "at most 7 people"}, "claim_mismatch: a number"),
    ("a rule that no publication states", "claim_with_rule_accept", {"sidecar.source": "a published claim"}, "source_mismatch"),
    ("a constructed entry called published", "claim_with_rule_accept", {"sidecar.citation_status": "unvalidated"}, "source_mismatch"),
    ("scope without its first sentence", "exposed_abstain", {"sidecar.scope": "The technique does not work."}, "scope_mismatch"),
    ("claim without the second sentence", "claim_one_group_abstain", {"sidecar.scope": SCOPE + "The claim is refuted."}, "scope_mismatch"),
    ("another kind", "exposed_accept", {"sidecar.spec_id": "Q.mod_contrast"}, "kind_mismatch"),
    ("a kind that is not read", "exposed_accept", {"sidecar.spec_id": "Q.lp_optimal"}, "kind_mismatch"),
    ("a key too many", "exposed_accept", {"L1": "3"}, "keys_mismatch: ['L1'] in the certificate"),
    ("a key of the sidecar too many", "exposed_accept", {"sidecar.second": ["1: 1"]}, "keys_mismatch: ['second'] in the sidecar"),
    ("a claim's keys without a claim", "exposed_accept", {"sidecar.context": []}, "keys_mismatch"),
    ("a point observed twice", "exposed_accept", {"sidecar.first": ["0: 3", "0: 5"]}, "malformed: ValueError"),
    ("nothing observed", "exposed_accept", {"sidecar.first": []}, "malformed: ValueError"),
    ("a value below zero", "exposed_accept", {"sidecar.first": ["0: -1/2", "4: 5"]}, "malformed: ValueError"),
    ("observed at no point", "exposed_accept", {"sidecar.first": ["0: 3", "5: 5"]}, "malformed: ValueError"),
    ("a value not in lowest terms", "exposed_accept", {"sidecar.tau": "4/2"}, "malformed: ValueError"),
    ("a limit that is no number", "claim_with_rule_accept", {"sidecar.rule_limit": "1/0", "sidecar.rule": "at most 1/0"}, "malformed: ZeroDivisionError"),
]


@pytest.mark.parametrize("stem,changes,why", [f[1:] for f in FALSE], ids=[f[0] for f in FALSE])
def test_a_false_entry_is_refused(stem: str, changes: dict[str, object], why: str) -> None:
    assert str(CHK.recheck(*CHK.altered(ENTRIES[stem], changes))).startswith(why)


@pytest.mark.parametrize("change,why", [({"schema": "custodes.cert/2"}, "kind_mismatch"), ({"field": "Z"}, "kind_mismatch"),
                                        ({"spec_id": "Q.mod_contrast"}, "kind_mismatch"), ({"note": "true for everybody"}, "keys_mismatch")])
def test_a_certificate_with_another_head_is_refused(change: dict[str, object], why: str) -> None:
    side, cert = ENTRIES["exposed_accept"]
    assert str(CHK.recheck(side, {**cert, **change})).startswith(why + ": ")


def test_the_table_of_a_rule_is_the_one_its_words_state() -> None:
    def table(text: str) -> list[list[str]]:
        return [[CHK.written(d) for d in row] for row in CHK.rule_of(text, 3)]
    assert table("none") == [["0", "inf", "inf"], ["inf", "0", "inf"], ["inf", "inf", "0"]]
    assert table("1/4") == [["0", "1/4", "1/4"], ["1/4", "0", "1/4"], ["1/4", "1/4", "0"]]
    assert table("1/4 per step") == [["0", "1/4", "1/2"], ["1/4", "0", "1/4"], ["1/2", "1/4", "0"]]


@pytest.mark.parametrize("groups,at", [([{0: 1}], 0), ([{0: 1, 1: 1}], 1)], ids=["in the reported setting", "reported in both settings"])
def test_a_claim_is_accepted_where_it_was_made(monkeypatch: pytest.MonkeyPatch, groups: list[dict[int, int]], at: int) -> None:
    """The same check that abstains on another setting takes the report at its word in its own."""
    fx = next(f for f in GEN.FIXTURES if f.name == "claim_one_group_abstain")._replace(groups=groups, at=at, bands=[("1", "1")], verdict="accept")
    monkeypatch.setattr(GEN, "FIXTURES", [fx])
    files = GEN.render()
    assert CHK.recheck(CHK.read_toml(files[f"{fx.name}.meta.toml"]), json.loads(files[f"{fx.name}.json"])) is None


# (certificate, threshold, the answer there): written by hand; the groups and the rule stay
THRESHOLDS = [("exposed_accept", t, v) for t, v in (("0", "accept"), ("5/2", "accept"), ("3", "abstain"), ("5", "abstain"), ("11/2", "reject"))] + \
             [("contrast_accept", t, v) for t, v in (("0", "accept"), ("3/4", "accept"), ("4", "abstain"), ("5", "abstain"), ("21/4", "reject"))] + \
             [("claim_with_rule_accept", t, v) for t, v in (("1/3", "accept"), ("1/2", "abstain"), ("5/4", "abstain"), ("3/2", "reject"))]


@pytest.mark.parametrize("name,tau,verdict", THRESHOLDS)
def test_other_true_entries_are_accepted_and_only_with_the_true_answer(monkeypatch: pytest.MonkeyPatch, name: str, tau: str, verdict: str) -> None:
    fx = next(f for f in GEN.FIXTURES if f.name == name)._replace(tau=Fraction(tau), verdict=verdict)
    monkeypatch.setattr(GEN, "FIXTURES", [fx])
    files = GEN.render()
    entry = CHK.read_toml(files[f"{name}.meta.toml"]), json.loads(files[f"{name}.json"])
    assert CHK.recheck(*entry) is None
    for other in {"accept", "abstain", "reject"} - {verdict}:
        assert str(CHK.recheck(*CHK.altered(entry, {"verdict": other, "sidecar.expected_verdict": other}))).startswith("verdict_mismatch: ")


def test_the_listed_bands_are_those_of_the_formula() -> None:
    """Every table of the three forms on three points with every set of observations from 0 to 3, against the formula written here."""
    seen_open = seen_none = 0
    for limit in ("none", "0", "1", "1/2 per step", "1 per step", "3/2"):
        rule = CHK.rule_of(limit, 3)
        for points in (p for k in (1, 2, 3) for p in combinations(range(3), k)):
            for given in product(range(4), repeat=len(points)):
                seen = {p: Fraction(v) for p, v in zip(points, given, strict=True)}
                fits = all(rule[q][p] is None or seen[p] <= seen[q] + rule[q][p] for p in seen for q in seen)
                for at in range(3):
                    lows = [max(v - rule[p][at], Fraction(0)) for p, v in seen.items() if rule[p][at] is not None]
                    ups = [v + rule[p][at] for p, v in seen.items() if rule[p][at] is not None]
                    want = (max(lows, default=Fraction(0)), min(ups, default=None)) if fits else None
                    assert CHK.band(rule, seen, at) == want, (limit, seen, at)
                    seen_open, seen_none = seen_open + (want is not None and want[1] is None), seen_none + (want is None)
    assert seen_open > 50 and seen_none > 50


SCRIPT_SABOTAGE = [
    ("accept at equality", "second[1] + tau < first[0]:\n", "second[1] + tau <= first[0]:\n", "FAIL contrast_tie: verdict_mismatch: abstain in the certificate, decided accept"),
    ("reject at equality", "first[1] < second[0] + tau:\n", "first[1] <= second[0] + tau:\n", "FAIL equality abstains at both ends"),
    ("least and greatest exchanged", "    return Fraction(min(low), unit), None if max(high) > max(low) else Fraction(max(low), unit)\n",
     "    return Fraction(max(low), unit), None if max(high) > max(low) else Fraction(min(low), unit)\n", "FAIL exposed_abstain: bound_mismatch: L is 3, listed 5"),
    ("one direction of the rule left out", "for v in range(n) for u in range(n) if (d :=", "for v in range(n) for u in range(v) if (d :=", "FAIL exposed_accept: bound_mismatch"),
    ("the cap taken as an upper end", "None if max(high) > max(low) else Fraction(max(low), unit)", "Fraction(max(low), unit)", "FAIL claim_one_group_abstain: bound_mismatch: U is inf"),
    ("quarters not listed", "    unit = math.lcm(*(x.denominator for x in (*given, *seen.values())))\n", "    unit = 1\n", "FAIL claim_with_rule_accept: bound_mismatch"),
    ("observations left open", "[[seen[p]] if p in seen else range(cap + 1) for p", "[range(cap + 1) for p", "FAIL exposed_accept: bound_mismatch"),
    ("steps not counted", "else limit * abs(u - v)", "else limit", "FAIL exposed_accept: data_mismatch: groups"),
    ("reported ends not compared", "need(same(data[name], written(value)),", "need(True,", "FAIL planted interval_too_narrow/"),
    ("answer not compared", '    need(data["verdict"] == verdict,', "    need(True,", "FAIL planted straddle_called_accept/"),
    ("data not compared", "        need(same(got, value),", "        need(True,", "FAIL planted groups_exchanged/control_over_exposed: expected data_mismatch, got bound_mismatch"),
    ("rule of a claim not looked at", '    need(not silent or (side["rule_limit"] == "none" and not far),', "    need(True,",
     "FAIL planted rule_added_silently/limit_of_a_quarter_that_the_claim_does_not_state: expected rule_not_stated, got data_mismatch"),
]


@pytest.mark.parametrize("old,new,seen", [s[1:] for s in SCRIPT_SABOTAGE], ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1
    sab = tmp_path / f"check_exposure_{SBT}_sabotage_tmp.py"
    sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
    r = run(sab)
    assert r.returncode == 1 and seen in r.stdout, r.stdout[-800:] + r.stderr[-800:]


def carried_over(tmp_path: Path) -> Path:
    """The published claim accepted in another setting although it states no rule."""
    return write(CHK.altered(ENTRIES["claim_two_groups_abstain"], {"verdict": "accept"})[1], tmp_path / "carried_over.json")


def test_the_refused_copy_is_a_well_formed_certificate(tmp_path: Path) -> None:
    """The kernel test below needs this: a copy that the schema refuses never reaches Lean."""
    cert, shipped = json.loads(carried_over(tmp_path).read_text(encoding="utf-8")), ENTRIES["claim_two_groups_abstain"][1]
    schema.validate(cert)
    assert {k for k in shipped["data"] if shipped["data"][k] != cert["data"][k]} == {"verdict"} and set(cert) == set(shipped)


@pytest.mark.lean_kernel
@pytest.mark.skipif(not (MATHLIB / "Data" / "Fin" / "VecNotation.olean").is_file(), reason="Mathlib is not linked and built under lean/.lake/packages")
def test_the_kernel_abstains_on_a_claim_without_a_rule_and_refuses_the_accept(tmp_path: Path) -> None:
    r = run("-m", "custodes_cert.run", CORPUS / "claim_two_groups_abstain.json")
    assert r.returncode == 0 and "ACCEPT" in r.stdout, r.stdout + r.stderr
    r = run("-m", "custodes_cert.run", carried_over(tmp_path))
    assert r.returncode == 1 and "REJECT" in r.stdout, r.stdout + r.stderr
