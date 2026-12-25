"""An absent, repeated or unreadable input never counts as a pass (v0.1.9.1, survey of the release path).

Each test plants plain data of the kind that got through: a receipt whose report is gone, a REUSED step without its
certificate, a checklist whose second line contradicts the first, a smoke receipt nobody looked at, a negative disk
need, a status word nobody knows. Signatures here are made with throwaway keys (tests/test_runner.py signing)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import launchcheck, preflight, receipt, runner, smoke, stepdecide, toolcert, treehash  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests.decisions import exit_code  # noqa: E402
from tests.release_checklist_helper import checklist  # noqa: E402
from tests.test_release_checklist import bypass_earlier_release_checks, registry, repo  # noqa: E402
from tests.test_runner import checkout, signing, step  # noqa: E402


# ------------------------------------------------------------------------------ a receipt without its report (gap 7)

def signed_run(tmp: Path, mp: pytest.MonkeyPatch) -> Path:
    root = checkout(tmp, step("a", "pass"))
    signing(tmp, root, mp)
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 0
    return root


def test_a_receipt_without_its_report_is_refused_everywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    root = signed_run(tmp_path, monkeypatch)
    rep = root / "rep"
    assert runner.accept_receipt(rep, root) == []
    (rep / "report.json").unlink()
    probs = runner.accept_receipt(rep, root)
    assert len(probs) == 1 and "report.json" in probs[0], probs
    assert receipt.main(["--root", str(root), "verify", str(rep)]) == 1
    assert runner.main(["--root", str(root), "--accept-receipt", str(rep)]) == 1
    capsys.readouterr()
    r = subprocess.run([sys.executable, str(REPO / "gates" / "receipt_check.py"), "--receipt", str(rep / "receipt.json"),
                        "--root", str(root)], capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "signed and bound" not in r.stdout, r.stdout


def test_a_receipt_beside_a_changed_report_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = signed_run(tmp_path, monkeypatch)
    rep = root / "rep"
    assert runner.accept_receipt(rep, root) == []
    with open(rep / "report.json", "a", encoding="utf-8") as f:
        f.write("\n")
    assert any("report" in x for x in runner.accept_receipt(rep, root))


def test_the_kept_copy_of_a_receipt_has_no_report_and_says_so_by_name(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """.custodiet/receipt.json is kept without its report. A caller that reads only the signed receipt asks for that
    by name; the default asks for the report."""
    root = signed_run(tmp_path, monkeypatch)
    assert runner.accept_receipt(root / ".custodiet", root, report=False) == []
    assert runner.accept_receipt(root / ".custodiet", root) != []


# ----------------------------------------------------------------------- REUSED is lowered as PASS is (gap 8)

REUSED = "print('REUSED G3: from a receipt')"


def one(tmp: Path, code: str) -> tuple[int, dict[str, Any]]:
    """A run of one tool step: its exit code and its row in report.json."""
    root = checkout(tmp, step("t", code).replace('"-c"', '"-c"', 1))
    text = (root / "steps.toml").read_text(encoding="utf-8")
    cmd = json.dumps(["{python}", "-c", code])
    assert cmd in text
    (root / "steps.toml").write_text(text.replace(cmd, json.dumps(["{python}", "-c", code, "{result}"])), encoding="utf-8")
    rc = runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")])
    doc = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    return rc, cast("dict[str, Any]", doc["steps"][0])


@pytest.mark.parametrize("says", ["pass", REUSED])
def test_a_step_without_its_result_fails(tmp_path: Path, says: str) -> None:
    rc, row = one(tmp_path, says)
    assert (rc, row["status"]) == (1, "FAIL") and "no result JSON" in row["summary"], row


@pytest.mark.parametrize("says", ["pass", REUSED])
def test_a_step_with_a_refused_certificate_fails(tmp_path: Path, says: str) -> None:
    rc, row = one(tmp_path, f"import sys; open(sys.argv[1], 'w').write('[]'); {says}")
    assert (rc, row["status"]) == (1, "FAIL") and "not an object" in row["summary"], row


@pytest.mark.parametrize("says", ["pass", REUSED])
def test_a_waiver_is_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str) -> None:
    def waived(*a: object, **k: object) -> runner._Certified:  # pyright: ignore[reportPrivateUsage]
        said: list[dict[str, str]] = [dict.fromkeys(("step", "rule", "item", "reason", "by", "expires"), "x")]
        facts = stepdecide.Cert("read", "written", stepdecide.G8Run(stopped=False, zero=True, waived=True))
        return runner._Certified(facts, waivers=said)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(runner, "_certify", waived)
    rc, row = one(tmp_path, f"import sys; open(sys.argv[1], 'w').write('[]'); {says}")
    assert (rc, row["status"]) == (4, "WAIVED"), row


# ------------------------------------------------------------- a checklist that says two things (gap 9)

def refused(tmp: Path, commit: str, change: tuple[str, str] | None = None, extra: str = "") -> list[str]:
    p = checklist(tmp / "chk", commit, extra=extra)
    if change is not None:
        text = p.read_text(encoding="utf-8")
        assert text.count(change[0]) == 1, change
        p.write_text(text.replace(*change), encoding="utf-8")
    return launchcheck.release_problems(tmp / "co", p, env={})


GO_LATER = "- [REL-KEYS] GO: said again further down, and this time all is well.\n"


@pytest.mark.parametrize("change,extra,said", [
    (("- [REL-KEYS] GO: release key", "- [REL-KEYS] HOLD: release key"), GO_LATER, "[REL-KEYS] is HOLD"),
    (None, GO_LATER, "[REL-KEYS] appears 2 times"),
    (("CREATED: ", "CREATED: 2020-01-01T00:00:00Z\nCREATED: "), "", "CREATED appears 2 times"),
    (None, "COMMIT: 0123456789\n", "COMMIT appears 2 times"),
    (None, "SOP: SOP-REL, SOP-MERGE\n", "SOP appears 2 times"),
    (("## Enemy", "## Mission\nNo mission has been agreed on so far.\n\n## Enemy"), "", "'Mission' appears 2 times"),
])
def test_a_repeated_line_is_refused(tmp_path: Path, change: tuple[str, str] | None, extra: str, said: str) -> None:
    _, commit = repo(tmp_path)
    assert refused(tmp_path, commit) == []
    probs = refused(tmp_path, commit, change, extra)
    assert any(said in x for x in probs), probs


@pytest.mark.parametrize("line", [
    "- [X-1] hold: disk short", "* [X-1] HOLD: disk short", "- [X-1] HOLD disk short", "- [x-1] HOLD: disk short",
    "[X-1] NO-GO: disk short", "- [X-1] NO GO: disk short", "1. [X-1] HOLD: disk short", "- **[X-1]** HOLD: disk short",
    "- [X-1] PENDING: disk short", "- [X 1] NO-GO: disk short"])
def test_an_item_line_that_cannot_be_read_is_refused(tmp_path: Path, line: str) -> None:
    """Such a line was skipped, so a HOLD written with a small letter did not hold anything."""
    _, commit = repo(tmp_path)
    probs = refused(tmp_path, commit, extra=line + "\n")
    assert any("disk short" in x for x in probs), probs


@pytest.mark.parametrize("line", [
    "- X-1 HOLD: disk short", "- [ ] [X-1] HOLD: disk short", "> - [X-1] HOLD: disk short", "- HOLD [X-1]: disk short",
    "- [X-1](a.md) HOLD: disk short", "| X-1 | HOLD | disk short |", "Release: NO-GO, disk short",
    "- X-1 hold: disk short", "- hold [X-1]: disk short", "- [X-1](a.md) no-go: disk short", "| X-1 | hold | disk short |",
    "disk short, so release: no-go", "The disk short, we are on HOLD.", "**HOLD** disk short", "- X-1 NO GO: disk short",
    "- X-1 NO\u2011GO: disk short", "## HOLD (disk short)", "HOLD - disk short",
    # the shapes the list of patterns still let through (v0.1.9.1, third round)
    "Hold: disk short", "**Hold**: disk short", "No-go: disk short", "Status: hold, disk short", "hOlD, disk short",
    "Release: no-go because of the disk short of room", "HOLD/WAIT, disk short", "ON-HOLD, disk short",
    "HOLD_RELEASE, disk short", "OnHold: disk short", "NOGO, disk short", "No\ngo: disk short", "HOLD2 disk short",
    "- [X-1] GO: evidence is here but HOLD until disk short is over", "- [X-1] GO: NO-GO by the owner, disk short",
    "- [X-1] GO: evidence is here, on hold while disk short", '- [X-1] OWNER: "we hold it, disk short" 2026-12-24',
    "The launch is held, disk short", "Holding: disk short", "\uff28\uff2f\uff2c\uff24: disk short", "HO\u0301LD: disk short",
    "see wave7/HOLD.txt, disk short", "The hold is over, disk short no longer", "This does not hold with disk short"])
def test_a_hold_in_any_shape_refuses(tmp_path: Path, line: str) -> None:
    """HOLD or NO-GO anywhere refuses, in any letter case and in the evidence of a GO line too. A sentence that uses
    the word otherwise is refused with it: the check does not judge what was meant, the author says it in other words."""
    _, commit = repo(tmp_path)
    probs = refused(tmp_path, commit, extra=line + "\n")
    assert any("disk short" in x for x in probs), probs


@pytest.mark.parametrize("line", [
    "The household threshold is 4 GB.", "THRESHOLD and HOUSEHOLD are words.", "The holder of the lock is named; it holds.",
    "- [X-1] GO: the stop was lifted at 17:13 UTC, see wave7/progress.txt", "We uphold the rule and withhold nothing.",
    "Say no: going on is not asked for.", "There is nothing to go on.", "It is GO.",
    'Status: GO (evidence), OWNER ("owner\'s words", date), HOLD or NO-GO (both refuse the launch).'])
def test_a_word_that_is_no_hold_is_let_through(tmp_path: Path, line: str) -> None:
    _, commit = repo(tmp_path)
    assert refused(tmp_path, commit, extra=line + "\n") == []


@pytest.mark.parametrize("line", ["- [the report](report.md) is beside this file", "- a plain remark", "- [ ] a box",
                                  "The keys [see REL-KEYS] go nowhere.", "- [X-1] GO: evidence that is long enough"])
def test_an_ordinary_line_is_no_item(tmp_path: Path, line: str) -> None:
    _, commit = repo(tmp_path)
    assert refused(tmp_path, commit, extra=line + "\n") == []


@pytest.mark.parametrize("line,said", [
    ("H\u200bOLD: disk short", "invisible character U+200B"), ("HO\u00adLD: disk short", "invisible character U+00AD"),
    ("disk\x0bshort", "invisible character U+000B"), ("disk\u2028short", "invisible character U+2028"),
    ("<!-- disk short -->", "comment")])
def test_text_a_reader_does_not_see_is_refused(tmp_path: Path, line: str, said: str) -> None:
    _, commit = repo(tmp_path)
    probs = refused(tmp_path, commit, extra=line + "\n")
    assert any(said in x for x in probs), probs


def test_a_decision_inside_a_comment_decides_nothing(tmp_path: Path) -> None:
    _, commit = repo(tmp_path)
    p = checklist(tmp_path / "chk", commit)
    p.write_text(re.sub(r"(?m)^(- \[REL-KEYS\].*)$", r"<!--\n\1\n-->", p.read_text(encoding="utf-8")), encoding="utf-8")
    assert any("comment" in x for x in launchcheck.release_problems(tmp_path / "co", p, env={}))


def test_an_sops_file_that_says_two_things_is_refused(tmp_path: Path) -> None:
    """Of two lists of obligations the last one won, so the first could be lifted without a word."""
    _, commit = repo(tmp_path)
    p = checklist(tmp_path / "chk", commit)
    s = p.with_name("sops.json")
    text, second = s.read_text(encoding="utf-8"), '"obligations": {"REL-KEYS"'
    assert text.count(second) == 1
    s.write_text(text.replace(second, '"obligations": {"X-9": "x"}, ' + second), encoding="utf-8")
    probs = launchcheck.release_problems(tmp_path / "co", p, env={})
    assert len(probs) == 1 and "'obligations' is written twice" in probs[0], probs


def test_a_smoke_receipt_with_a_key_written_twice_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The digest covers what json.loads keeps, the last value; a person who reads the file sees the first."""
    root = lane_repo(tmp_path)
    p = tmp_path / "smoke.receipt.json"
    good = json.dumps(smoke_doc(root))
    p.write_text(good, encoding="utf-8")
    assert smoke.release_problems(root, p, env={}) == []
    p.write_text('{"verdict": "FAIL", ' + good[1:], encoding="utf-8")
    probs = smoke.release_problems(root, p, env={})
    assert len(probs) == 1 and "'verdict' is written twice" in probs[0], probs
    assert smoke.main(["--root", str(root), "--verify", str(p)]) == 1
    assert "REFUSED" in capsys.readouterr().out


@pytest.mark.parametrize("load", [toolcert.load, receipt.load])
def test_a_signed_record_with_a_key_written_twice_is_refused(tmp_path: Path, load: Callable[[Path], object]) -> None:
    p = tmp_path / "r.json"
    p.write_text('{"exit": 1, "exit": 0}', encoding="utf-8")
    with pytest.raises(ValueError, match="written twice"):
        load(p)


def test_a_step_result_with_a_key_written_twice_fails(tmp_path: Path) -> None:
    rc, row = one(tmp_path, "import sys; open(sys.argv[1], 'w').write('{\"exit\": 1, \"exit\": 0}')")
    assert (rc, row["status"]) == (1, "FAIL") and "written twice" in row["summary"], row


RECHECKERS = ("check_certs", "check_core", "check_evolution", "check_games", "check_imaging_specs", "check_lp",
              "check_marginal", "check_moderation", "check_sat", "check_voting")


@pytest.mark.parametrize("name", RECHECKERS)
def test_a_re_checker_refuses_a_key_written_twice(tmp_path: Path, name: str) -> None:
    """These programs share no code with the package, so each has its own reader of a certificate it is handed."""
    planted = tmp_path / "c.json"
    planted.write_text('{"spec_id": "Q.first", "spec_id": "Q.second", "data": {}}', encoding="utf-8")
    args = ["--certs"] if name == "check_marginal" else []
    r = subprocess.run([sys.executable, "-B", str(REPO / "python" / f"{name}.py"), *args, str(planted)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "written twice" in r.stdout + r.stderr, r.stdout[-300:] + r.stderr[-300:]


# ----------------------------------------------------------------------- the smoke receipt at launch (gap 14)

def smoke_doc(root: Path, **change: object) -> dict[str, Any]:
    """A receipt of a passing lane for the tree at `root`, with fields changed and the digest made again."""
    reg = runner.load_registry(root)
    tree = treehash.tree_hash(root, (".custodiet",))
    ids = [s.id for s in reg.steps]
    doc: dict[str, Any] = {
        "schema": smoke.SCHEMA, "verdict": "PASS", "first_failure": None, "tree_hash": tree, "tree_hash_start": tree,
        "tree_exclude": [".custodiet"], "steps_toml": hashlib.sha256((root / "steps.toml").read_bytes()).hexdigest(),
        "checks": [{"id": i, "verdict": "PASS"} for i in (*ids, "scope")],
        "step_list": [{"id": i, "form": "step", "why": "run by the runner"} for i in ids], **change}
    doc["digest"] = hashlib.sha256(canonical(doc).encode()).hexdigest()
    return doc


def lane_repo(tmp: Path) -> Path:
    root = checkout(tmp, step("g1", "pass") + step("g2", "pass"))
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(root), *cmd], check=True, capture_output=True)
    return root


@pytest.fixture(autouse=True)
def toy_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    """A toy steps.toml lacks most steps the lane lists by name; only the question of an unclassified step is kept."""
    real = smoke.classification_problems

    def some(ids: list[str]) -> list[str]:
        return [x for x in real(ids) if "is not classified" in x]
    monkeypatch.setattr(smoke, "classification_problems", some)


G1_ONLY = [{"id": "g1", "form": "step", "why": "run by the runner"}]
SMOKE_REFUSED: dict[str, dict[str, object]] = {
    "a check that failed under a PASS": {"checks": [{"id": "g1", "verdict": "PASS"}, {"id": "g2", "verdict": "FAIL"}]},
    "a check that was skipped": {"checks": [{"id": "g1", "verdict": "PASS"}, {"id": "g2", "verdict": "SKIP"}]},
    "no checks": {"checks": []},
    "a step the lane ran is not among the checks": {"checks": [{"id": "g1", "verdict": "PASS"}]},
    "a step it does not name": {"step_list": G1_ONLY},
    "an unclassified step": {"step_list": [*G1_ONLY, {"id": "g2", "form": "skipped", "why": "unclassified"}]},
    "another steps.toml": {"steps_toml": "0" * 64},
    "a tracked file left out of the tree hash": {"tree_exclude": ["steps.toml"]},
    "everything left out of the tree hash": {"tree_exclude": [""]},
    "a failed lane": {"verdict": "FAIL"},
}


def test_a_good_smoke_receipt_is_accepted(tmp_path: Path) -> None:
    root = lane_repo(tmp_path)
    assert smoke.receipt_problem(smoke_doc(root), root) is None


@pytest.mark.parametrize("case", sorted(SMOKE_REFUSED))
def test_a_smoke_receipt_that_does_not_cover_the_checkout_is_refused(tmp_path: Path, case: str) -> None:
    root = lane_repo(tmp_path)
    change = dict(SMOKE_REFUSED[case])
    if "tree_exclude" in change:
        t = treehash.tree_hash(root, tuple(cast("list[str]", change["tree_exclude"])))
        change |= {"tree_hash": t, "tree_hash_start": t}
    assert smoke.receipt_problem(smoke_doc(root, **change), root) is not None


def tree_check(root: Path, report_dir: Path) -> preflight.Check:
    return preflight.timed("tree", lambda c: preflight.check_tree(c, root, receipt.exclusions(root, report_dir), True))


@pytest.mark.parametrize("folder", ["smoke-report", "custodiet-report"])
def test_a_report_folder_of_an_earlier_run_is_refused(tmp_path: Path, folder: str) -> None:
    """The hash counts untracked files, so a run beside such a folder signed a hash no clean checkout has. The hash
    keeps counting it: a folder it left out would be a place to hide a file."""
    root = lane_repo(tmp_path)
    clean = treehash.tree_hash(root, (".custodiet",))
    assert tree_check(root, tmp_path / "rep").ok
    (root / folder).mkdir()
    (root / folder / "report.json").write_text("{}", encoding="utf-8")
    assert treehash.tree_hash(root, (".custodiet",)) != clean
    c = tree_check(root, tmp_path / "rep")
    assert len(c.findings) == 1 and f"{folder}/" in c.findings[0] and "move" in c.findings[0], c.findings
    assert tree_check(root, root / folder).ok            # its own report folder is left out of the hash and named in it
    assert not tree_check(root, root / folder / "sub").ok
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    assert tree_check(root, tmp_path / "rep").ok         # a tracked file is part of the commit


def test_the_lane_refuses_such_a_folder_before_its_first_check(tmp_path: Path) -> None:
    root = lane_repo(tmp_path)
    (root / "custodiet-report").mkdir()
    (root / "custodiet-report" / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(runner.PreflightRefused, match="custodiet-report/"):
        smoke.run_lane(root, tmp_path / "rep", jobs=1, log=lambda _: None)


def test_the_lanes_own_default_folder_changes_no_hash(tmp_path: Path) -> None:
    """The default place of the smoke receipt: a release run that finds it there has the hash of the clean commit."""
    root = lane_repo(tmp_path)
    clean = treehash.tree_hash(root, (".custodiet",))
    p = smoke.default_report_dir(root) / smoke.RECEIPT_NAME
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(smoke_doc(root)), encoding="utf-8")
    assert treehash.tree_hash(root, receipt.exclusions(root, tmp_path / "rep")) == clean
    assert tree_check(root, tmp_path / "rep").ok
    assert smoke.release_problems(root, None, env={}) == []


def test_a_release_run_needs_a_smoke_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, commit = repo(tmp_path)
    bypass_earlier_release_checks(monkeypatch, smoke_passed=False)
    monkeypatch.delenv("CUSTODES_SMOKE_RECEIPT", raising=False)
    cfg = runner.RunConfig(steps="all", release=True, no_waivers=True, report_dir=tmp_path / "rep")
    cfg.checklist = checklist(tmp_path, commit)
    with pytest.raises(runner.PreflightRefused, match="smoke receipt"):
        runner._run(registry(), cfg, root, on_event=None, cancel=None, pre=None)  # pyright: ignore[reportPrivateUsage]


def test_the_launch_reads_the_receipt_it_is_given(tmp_path: Path) -> None:
    root = lane_repo(tmp_path)
    p = tmp_path / "smoke.receipt.json"
    assert "no smoke receipt" in smoke.release_problems(root, None, env={})[0]
    assert "no smoke receipt" in smoke.release_problems(root, p, env={})[0]
    p.write_text(json.dumps(smoke_doc(root)), encoding="utf-8")
    assert smoke.release_problems(root, p, env={}) == []
    assert smoke.release_problems(root, None, env={smoke.RECEIPT_ENV: str(p)}) == []
    for bad in ("", "[]", "null", "{}", json.dumps(smoke_doc(root, verdict="FAIL"))):
        p.write_text(bad, encoding="utf-8")
        assert len(smoke.release_problems(root, p, env={})) == 1, bad


# --------------------------------------------------------------- a disk need that is no amount of room (gap 14)

@pytest.mark.parametrize("gb", ["-1", "-1000", "nan", "inf", "-inf"])
def test_a_disk_need_that_is_no_amount_is_refused(gb: str, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    def never(*a: object, **k: object) -> list[preflight.Check]:
        raise AssertionError("the checks ran with a disk need that is no amount of room")
    monkeypatch.setattr(preflight, "general_checks", never)
    with pytest.raises(SystemExit) as e:
        preflight.main(["--root", str(REPO), f"--disk-gb={gb}"])
    assert e.value.code == 2 and "--disk-gb" in capsys.readouterr().err


@pytest.mark.parametrize("need,reserve", [(-1000.0, 50.0), (float("nan"), 50.0), (1.0, float("nan")), (1.0, -5.0)])
def test_the_hold_itself_refuses_such_a_need(tmp_path: Path, need: float, reserve: float) -> None:
    c = preflight.timed("disk", lambda c: preflight.check_disk_hold(c, [(tmp_path, "checkout")], need, reserve))
    assert c.findings, c.notes


@pytest.mark.parametrize("v", ["nan", "inf", "-1"])
def test_a_step_cannot_declare_such_a_need(tmp_path: Path, v: str) -> None:
    with pytest.raises(runner.ConfigError, match="disk_gb"):
        runner.load_registry(checkout(tmp_path, step("s", "pass", extra=f"disk_gb = {v}")))


# -------------------------------------------------------------- a status nobody knows, a run of nothing

def outcome(status: str) -> runner.StepOutcome:
    return runner.StepOutcome("a", status, 0.0, None, "", None, [])


@pytest.mark.parametrize("word", ["PASSED", "pass", "", "OK", "UNKNOWN", " PASS"])
def test_an_unknown_status_is_a_failure(word: str) -> None:
    assert exit_code([outcome("PASS"), outcome(word)]) == 1
    # record-only: a word nobody knows does not say that the step ran
    assert exit_code([outcome("PASS"), runner.StepOutcome("r", word, 0.0, None, "", None, [])], frozenset({"r"})) == 1


def test_a_run_of_nothing_is_a_failure() -> None:
    assert exit_code([]) == 1
