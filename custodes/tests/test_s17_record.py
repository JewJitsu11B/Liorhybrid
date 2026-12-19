"""v0.1.8.1 step 17 (A2 + A6): the papers' advanced self-test runs in every release battery as a record-only step.

Its verdict is reported and signed into the receipt but never decides the exit code or the release; a release
run must select it, and the release policy refuses one where it is absent, SKIP or REUSED. The compiled policy
on planted reports is G0's job (gates/fixtures/policy/*record_selftest*); these tests cover the registry entry,
the runner's exit code and bottom line on the real registry, and the receipt entry of a run in which the
record-only step failed."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import receipt, runner  # noqa: E402
from tests.test_runner import checkout, go, obj, objs, report, signing, statuses, step  # noqa: E402

exit_code = runner._exit_code  # pyright: ignore[reportPrivateUsage]
bottom_line = runner._bottom_line  # pyright: ignore[reportPrivateUsage]

PAPERS = "selftest_advanced"


def outcome(sid: str, status: str) -> runner.StepOutcome:
    return runner.StepOutcome(sid, status, 0.0, 0, "", None, [])


def real_registry() -> runner.Registry:
    return runner.load_registry(REPO)


def test_papers_step_is_record_only_and_keeps_its_settings() -> None:
    reg = real_registry()
    st = next(s for s in reg.steps if s.id == PAPERS)
    assert st.kind == runner.RECORD
    # beside the battery, not alone after it (owner, 18 December 2026), with 8 jobs of its own
    assert st.exclusive is False
    cmd = list(st.command)
    i = cmd.index("--jobs")
    assert cmd[i + 1] == "8"
    # --sample (owner, 19 December 2026: the self-test is proof of install)
    assert cmd[-1] == "--sample"
    assert st.timeout_s == 12540
    assert list(st.needs) == ["python", "lean"]
    assert tuple(st.builds) == ("lean", "cli")
    assert "Record-only" in st.description and "never block" in st.description
    # the papers' step is the only record-only step, and no gate or the preflight is one
    assert [s.id for s in reg.steps if s.kind == runner.RECORD] == [PAPERS]
    assert all(s.kind == "decide" for s in reg.steps if s.id in runner.RELEASE_GATES or s.id == "preflight")


@pytest.mark.parametrize("verdict", ["PASS", "FAIL", "ERROR", "WAIVED"])
def test_papers_verdict_does_not_decide_the_exit_code(verdict: str) -> None:
    reg = real_registry()
    rec = frozenset(s.id for s in reg.steps if s.kind == runner.RECORD)
    outs = [outcome(s.id, "PASS") for s in reg.steps if s.id != PAPERS] + [outcome(PAPERS, verdict)]
    code = exit_code(outs, rec)
    assert code == 0
    line = bottom_line(outs, code, rec)
    assert line.startswith("PASS: all ")
    assert f"record-only, not deciding: {PAPERS} {verdict}" in line


@pytest.mark.parametrize(("verdict", "code"), [("SKIP", 3), ("REUSED", 5)])
def test_papers_step_that_did_not_run_counts(verdict: str, code: int) -> None:
    reg = real_registry()
    rec = frozenset(s.id for s in reg.steps if s.kind == runner.RECORD)
    outs = [outcome(s.id, "PASS") for s in reg.steps if s.id != PAPERS] + [outcome(PAPERS, verdict)]
    assert exit_code(outs, rec) == code
    # sabotage check: the same outcomes judged as if the step were deciding would differ for a FAIL
    assert exit_code([*outs[:-1], outcome(PAPERS, "FAIL")], frozenset()) == 1


RECORD_STEP = 'kind = "record"'


def test_release_run_must_select_the_papers_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = checkout(tmp_path, "".join(step(f"g{i}", "pass") for i in range(9))
                    + step(PAPERS, "import sys; sys.exit(1)", extra=RECORD_STEP, group="Self-tests"))
    signing(tmp_path, root, monkeypatch, "release@author")
    reg = runner.load_registry(root)
    cfg = runner.RunConfig(steps=[f"g{i}" for i in range(9)], release=True, no_waivers=True,
                           report_dir=root / "rep")
    with pytest.raises(runner.ConfigError, match=runner.R_RECORD_NOT_RUN):
        runner.run(reg, cfg, root)
    assert go(root, "--release", "--steps", ",".join(f"g{i}" for i in range(9))) == 2


def test_failed_papers_step_is_signed_into_the_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Case (a) through the runner: the record-only step FAILs, the run passes, and the receipt and the signed
    report carry the FAIL with kind "record"; the report names it as required."""
    root = checkout(tmp_path, step("a", "print('ok')")
                    + step(PAPERS, "import sys; print('papers: 2 claims failed'); sys.exit(1)", extra=RECORD_STEP,
                           group="Self-tests"))
    signing(tmp_path, root, monkeypatch)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    assert go(root) == 0
    assert statuses(root) == {"a": "PASS", PAPERS: "FAIL"}
    doc = report(root)
    assert doc["record_required"] == [PAPERS]
    assert f"record-only, not deciding: {PAPERS} FAIL" in str(doc["bottom_line"])
    entry = next(s for s in objs(doc["steps"]) if s["step"] == PAPERS)
    assert entry["kind"] == "record" and entry["status"] == "FAIL"
    rec = obj(json.loads((root / "rep" / "receipt.json").read_text(encoding="utf-8")))
    assert receipt.structure_problems(rec) == []
    got = {str(s["step"]): (s.get("status"), s.get("kind")) for s in objs(rec["steps"])}
    assert got == {"a": ("PASS", "decide"), PAPERS: ("FAIL", "record")}
    assert rec.get("exit_code") == 0
    assert runner.accept_receipt(root / "rep", root) == []


def test_papers_snapshot_ignores_concurrent_sabotage_copies(tmp_path: Path) -> None:
    """The papers' step runs beside pytest_scripts, whose sabotage tests write and delete *_sabotage_tmp copies;
    the snapshot must not count those as a change to the checkout, and must still see a real source change."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("sta", REPO / "tools" / "selftest_advanced.py")
    assert spec is not None and spec.loader is not None
    sta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sta)
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates" / "g1.py").write_text("x = 1\n", encoding="utf-8")
    before = sta.snapshot(tmp_path)
    (tmp_path / "gates" / "g1_sabotage_tmp.py").write_text("x = 2\n", encoding="utf-8")
    assert sta.snapshot(tmp_path) == before
    (tmp_path / "gates" / "g1.py").write_text("x = 3\n", encoding="utf-8")
    assert sta.snapshot(tmp_path) != before
