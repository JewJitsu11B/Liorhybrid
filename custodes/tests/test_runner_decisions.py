"""The runner and the program that decides for it (custodes_cert/stepdecide.py), v0.1.9.1, batch S4.

Without a usable program there is no pass and no traceback, only a sentence that says what is missing and how to get it.
With a program that answers something else than the facts suggest the runner does what the program says: it has no second
opinion. That the facts are the right ones is the matter of tests/test_step_status_table.py and test_stepreuse.py."""
# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import incidents, passledger, runner, stepdecide, stepreuse, timings  # noqa: E402
from tests import test_runner as tr  # noqa: E402
from tests.test_step_status_table import Lab, ended, no_weakness  # noqa: E402

RECORD = 'kind = "record"'
posix = pytest.mark.skipif(os.name == "nt", reason="the stand-ins are scripts with a #! line")
HOW = "cargo build --locked --release -p custodes-cli"


def script(place: Path, text: str) -> Path:
    place.write_text(f"#!/bin/sh\n{text}\n", encoding="utf-8")
    place.chmod(0o755)
    return place


def instead(mp: pytest.MonkeyPatch, exe: Path) -> None:
    def own_program() -> Path:
        return exe
    mp.setattr(stepdecide, "own_program", own_program)


class Says(stepdecide.Program):
    """A program with one fixed answer for some decisions; the real one answers the others."""

    def __init__(self, **fixed: str) -> None:
        super().__init__(stepdecide.own_program())
        self.fixed = fixed

    def ask(self, questions: Sequence[stepdecide.Question]) -> list[str]:
        return [self.fixed.get(q.block) or super(Says, self).ask([q])[0] for q in questions]


def decided_by(mp: pytest.MonkeyPatch, program: stepdecide.Program) -> None:
    def given(*a: object) -> stepdecide.Program:
        return program
    mp.setattr(runner, "_decision_program", given)


# ------------------------------------------------------------------------------------------ no usable program

OTHER = json.dumps({"schema": stepdecide.ANSWERS, "table": "0" * 64,
                    "answers": [{"block": "exit", "input": "-", "answer": "1"}]})
UNUSABLE = {"missing": None, "older": "echo 'usage: custodiet <command>' >&2; echo '  selftest' >&2; exit 2",
            "ends with an error": "exit 3", "killed": "kill -9 $$", "says nothing": "exit 0",
            "of another build": f"cat > /dev/null; echo '{OTHER}'"}


@posix
@pytest.mark.parametrize("how", UNUSABLE)
def test_without_a_usable_program_no_step_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    text = UNUSABLE[how]
    exe = tmp_path / "custodiet"
    instead(monkeypatch, exe if text is None else script(exe, text))
    root = tr.checkout(tmp_path, tr.step("a", "open('ran', 'w').close()"))
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 2
    said = capsys.readouterr()
    assert "no step was started: no usable answer from the program custodiet" in said.err and HOW in said.err
    assert "Traceback" not in said.err + said.out and "PASS" not in said.out
    assert how != "older" or ("of an older version" in said.err and "selftest" not in said.err)
    assert not (root / "ran").exists() and not (root / "rep" / "report.json").exists()
    log = incidents.read()[0]
    assert [(e["phase"], str(e["what"])[:23]) for e in log] == [("build", "no step was started: no")]


@posix
@pytest.mark.parametrize("kind", ["deciding", "record-only"])
def test_a_program_that_stops_answering_fails_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """The first step takes the program away while it runs. Nothing passes from there on, not even the exit code of a
    run whose steps all did."""
    real, gone = stepdecide.own_program(), tmp_path / "gone"
    instead(monkeypatch, script(tmp_path / "custodiet", f'[ -e "{gone}" ] && exit 9\nexec "{real}" "$@"'))
    root = tr.checkout(tmp_path, tr.step("a", f"open('{gone}', 'w').close()", extra=RECORD if kind == "record-only" else "")
                       + tr.step("b", "pass", extra='after = ["a"]'))
    captured: list[object] = []

    def capture(**k: object) -> None:
        captured.append(k["what"])
    monkeypatch.setattr(incidents, "capture", capture)
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root)
    assert [o.status for o in rep.outcomes] == ["ERROR" if kind == "deciding" else "SKIP", "ERROR"]
    assert rep.exit_code == 1 and all(HOW in o.summary for o in rep.outcomes)
    doc = json.loads(rep.report_json.read_text(encoding="utf-8"))
    assert doc["exit_code"] == 1 and doc["bottom_line"].startswith("FAIL: no decision: no usable answer")
    assert len(captured) == 1 and "no decision" in str(captured[0])       # one program, one incident


@posix
def test_no_receipt_is_accepted_without_a_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tr.checkout(tmp_path, tr.step("a", "pass"))
    tr.signing(tmp_path, root, monkeypatch)
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 0
    assert runner.accept_receipt(root / "rep", root) == []
    instead(monkeypatch, tmp_path / "none")
    probs = runner.accept_receipt(root / "rep", root)
    assert len(probs) == 1 and probs[0].startswith("receipt not accepted: ") and HOW in probs[0]
    said = runner.release_receipt_problem(root / "rep" / "receipt.json", root)
    assert said is not None and HOW in said


def test_an_installation_is_told_to_install_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stepdecide, "__file__", str(tmp_path / "lib" / "site-packages" / "custodes_cert" / "stepdecide.py"))
    monkeypatch.setenv("CUSTODIET_EXE", str(tmp_path / "none"))
    assert stepdecide.own_program() is None
    program = stepdecide.Program(stepdecide.own_program())
    assert program.missing == "" and program.ask([stepdecide.Exit([("PASS", False)])]) == ["1"]
    assert "CUSTODIET_EXE names no file" in program.missing and "pip install" in program.missing


# ------------------------------------------------------------------------------------------ the program of the checkout

def test_the_program_is_built_before_the_first_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[object, ...]] = []
    why: list[str | None] = [None]

    def build(what: str, argv: Sequence[str], cwd: Path, *a: object) -> str | None:
        built.append((tuple(argv), cwd))
        return why[0]

    def nothing(ev: runner.Event) -> None:
        return None

    def there(*a: object, **k: object) -> str:
        return "/somewhere/cargo"

    def nowhere(*a: object, **k: object) -> None:
        return None
    monkeypatch.setattr(runner, "_build_one", build)
    cfg = runner.RunConfig()
    monkeypatch.setattr(shutil, "which", there)
    assert runner._decision_program(REPO, cfg, nothing).exe == REPO / "rust" / "target" / "release" / "custodiet"
    assert built == [(runner.CLI_BUILD, REPO / "rust")]
    why[0] = "planted"                                      # an older program does not stand in for a failed build
    with pytest.raises(runner.NoDecisions, match="cannot be built: planted.*" + HOW):
        runner._decision_program(REPO, cfg, nothing)
    assert runner._decision_program(tmp_path, cfg, nothing).problem == "" and len(built) == 2    # another folder: no build
    monkeypatch.setattr(shutil, "which", nowhere)
    assert runner._decision_program(REPO, cfg, nothing).problem == "" and len(built) == 2       # no cargo: the one there


# ------------------------------------------------------------------------------------------ the runner has no opinion

@pytest.mark.parametrize("answer", ["FAIL", "SKIP", "ERROR", "WAIVED", "REUSED"])
def test_the_status_is_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    decided_by(monkeypatch, Says(step=answer, g8=answer))
    root = tr.checkout(tmp_path, tr.step("a", "pass") + tr.step("g8", "pass"))
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep", incidents=False), root)
    assert [o.status for o in rep.outcomes] == [answer, answer]
    assert rep.exit_code == {"FAIL": 1, "SKIP": 3, "ERROR": 1, "WAIVED": 4, "REUSED": 5}[answer]


@pytest.mark.parametrize("code", ["1", "3", "4", "5"])
def test_the_exit_code_is_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    decided_by(monkeypatch, Says(exit=code))
    root = tr.checkout(tmp_path, tr.step("a", "pass"))
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep", incidents=False), root)
    assert [o.status for o in rep.outcomes] == ["PASS"] and rep.exit_code == int(code)


def test_the_receipt_is_judged_by_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tr.checkout(tmp_path, tr.step("a", "pass"))
    tr.signing(tmp_path, root, monkeypatch)
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 0
    for answer in ("REFUSE problems,release-key", "REFUSE no-report", "REFUSE unreadable"):
        assert runner.accept_receipt(root / "rep", root, program=Says(receipt=answer)), answer
    (root / "rep" / "report.json").unlink()
    assert runner.accept_receipt(root / "rep", root) and not runner.accept_receipt(
        root / "rep", root, program=Says(receipt="ACCEPT"))


def test_a_reused_step_whose_inputs_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ERROR for a deciding step. For a record-only one that word would say that it ran, so it is SKIP; both keep the
    fault. With the same inputs both stay REUSED."""
    lab = Lab(tmp_path, monkeypatch)
    for diff, want in (([], {"plain": ("REUSED", False), "noted": ("REUSED", False)}),
                       (["file:x"], {"plain": ("ERROR", True), "noted": ("SKIP", True)})):
        def changed(*a: object, now: list[str] = diff) -> list[str]:
            return now
        monkeypatch.setattr(stepreuse, "changed", changed)
        outs = {sid: runner.StepOutcome(sid, "REUSED", 0.0, 0, "REUSED G3: planted", None, []) for sid in want}
        for sid in want:
            lab.ctx.copies[sid] = stepreuse.Prepared(sid, stepreuse.Spec((), no_weakness), lab.root, lab.root, "", {}, {},
                                                     None)
        runner._settle_reuse(lab.ctx, outs)
        assert {sid: (o.status, o.fault) for sid, o in outs.items()} == want
        assert lab.ctx.late == (set(want) if diff else set())


# ------------------------------------------------------------------------------------ what is kept of a broken step

BROKEN = {"slow": ("import time; time.sleep(30)", "timeout_s = 1\n"), "killed": ("import os; os.kill(os.getpid(), 9)", ""),
          "two": ("raise SystemExit(2)", ""), "unstartable": ("pass", "")}


class Kept:
    """What a run of `a`, the four BROKEN steps, `fails` and `ends_well` leaves in the records. With `stops` the
    first step takes the program away while it runs."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch, kind: str, stops: bool) -> None:
        tmp.mkdir()
        real, gone = stepdecide.own_program(), tmp / "gone"
        instead(mp, script(tmp / "custodiet", f'[ -e "{gone}" ] && exit 9\nexec "{real}" "$@"'))
        extra = 'after = ["a"]\n' + (RECORD if kind == "record-only" else "") + "\n"
        body = tr.step("a", f"open('{gone}', 'w').close()" if stops else "pass")
        for sid, (code, more) in {**BROKEN, "fails": ("raise SystemExit(1)", ""), "ends_well": ("pass", "")}.items():
            text = tr.step(sid, code, extra=extra + more)
            body += text.replace('"{python}"', '"/nonexistent/program"') if sid == "unstartable" else text
        self.root = tr.checkout(tmp, body)
        tr.signing(tmp, self.root, mp)
        self.ledger: dict[str, str] = {}
        self.timed: dict[str, int] = {}

        def record(where: Path, name: str, inputs: object, verdict: str, **k: object) -> tuple[None, str]:
            self.ledger[name.removeprefix(runner.LEDGER_PREFIX)] = verdict
            return None, "planted"

        def timing(r: timings.Run) -> None:
            self.timed[r.id.removeprefix("step:")] = r.rc
        mp.setattr(passledger, "record", record)
        mp.setattr(timings, "safe_record", timing)
        self.code = runner.main(["--ci", "--root", str(self.root), "--report-dir", str(self.root / "rep")])

    @staticmethod
    def incidents() -> dict[object, tuple[object, object, object]]:
        return {e.get("step"): (e["category"], e.get("exit_code"), e["what"]) for e in incidents.read()[0]}


@posix
@pytest.mark.parametrize("stops", [False, True], ids=["program there", "program gone"])
@pytest.mark.parametrize("kind", ["deciding", "record-only"])
def test_the_cause_of_a_broken_step_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stops: bool,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    """The incident log, the pass ledger, the timings and the printed log tail know every step that broke, also after
    the program that decides has failed. That failure is one more incident and replaces none."""
    run = Kept(tmp_path / "run", monkeypatch, kind, stops)
    assert run.code == 1 if stops or kind == "deciding" else run.code == 3
    got = run.incidents()
    program = got.pop("a", None)
    assert {sid: v[:2] for sid, v in got.items()} == {
        "slow": ("E-RES", None), "killed": ("E-RES", -9), "two": (got["two"][0], 2), "unstartable": ("E-LAUNCH", None)}
    assert got["slow"][2] == "step slow TIMEOUT: timeout after 1 s"
    assert got["killed"][2] == "step killed killed by signal 9 (exit code -9)"
    assert got["two"][2] == "step two ERROR: exit code 2"
    assert str(got["unstartable"][2]).startswith("step unstartable did not start: cannot start /nonexistent/program")
    assert "no decision" not in str(got)
    assert (program is not None) == stops and (program is None or HOW in str(program[2]))
    assert {sid: run.ledger[sid] for sid in BROKEN} == {"slow": "TIMEOUT", "killed": "ERROR", "two": "ERROR",
                                                       "unstartable": "ERROR"}
    assert {sid: run.timed[sid] for sid in BROKEN} == dict.fromkeys(BROKEN, 2)
    said = capsys.readouterr().out
    assert all(f"--- {sid}: " in said for sid in BROKEN)
    if stops:                       # nobody decided on these two either: never a pass, and no incident of their own
        assert run.ledger["fails"] == run.ledger["ends_well"] == "ERROR"
        assert run.timed["fails"] == run.timed["ends_well"] == 2 and "--- ends_well: " in said


@posix
@pytest.mark.parametrize("stops", [False, True], ids=["program there", "program gone"])
@pytest.mark.parametrize("kind", ["deciding", "record-only"])
def test_a_verified_incident_is_reopened_for_the_step_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
                                                             stops: bool) -> None:
    """A step that broke again reopens its incident, whatever its status. A step that only lacks a decision does not."""
    old = {sid: incidents.capture(source="runner", phase="gate", what="planted", step=sid)
           for sid in ("slow", "unstartable", "ends_well")}
    for name in old.values():
        assert name is not None
        incidents.verify(name, evidence="planted")
    Kept(tmp_path / "run", monkeypatch, kind, stops)
    now = incidents.lifecycles(incidents.read_lines()[0])
    assert {sid: now[str(name)].status for sid, name in old.items()} == {
        "slow": "reopened", "unstartable": "reopened", "ends_well": "verified"}


def test_the_mark_of_a_step_that_broke_says_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mark that forbids the reuse of a step names what went wrong and not SKIP; a cancel leaves none."""
    ctx = Lab(tmp_path, monkeypatch).ctx
    marks: list[str] = []
    freed: list[str] = []

    def failed(m: stepreuse.StepMark, copy: object, verdict: str) -> str:
        marks.append(verdict)
        return "planted"

    def release(m: stepreuse.StepMark) -> None:
        freed.append(m.step)
    monkeypatch.setattr(stepreuse, "failed", failed)
    monkeypatch.setattr(stepreuse, "release", release)
    ctx.begun["noted"] = stepreuse.StepMark(tmp_path, "noted", "r")
    for fault, undecided, summary, want in ((True, "", "not run", ["ERROR"]), (False, "; no decision: x", "ok", ["ERROR"]),
                                            (False, "", "no tool", ["SKIP"]),
                                            (False, "; no decision: x", "cancelled while running", [])):
        marks.clear()
        o = runner.StepOutcome("noted", "SKIP", 0.0, None, summary + undecided, None, [], fault, undecided)
        runner._record_step_reuse(ctx, [o])
        assert marks == want, summary
    assert freed == ["noted"]


def test_a_program_that_fails_at_the_exit_code_is_an_incident(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Late(stepdecide.Program):
        def ask(self, questions: Sequence[stepdecide.Question]) -> list[str]:
            if any(q.block == "exit" for q in questions):
                self.exe = tmp_path / "none"
            return super().ask(questions)
    decided_by(monkeypatch, Late(stepdecide.own_program()))
    root = tr.checkout(tmp_path, tr.step("a", "pass"))
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root)
    assert [o.status for o in rep.outcomes] == ["PASS"] and rep.exit_code == 1
    log = incidents.read()[0]
    assert len(log) == 1 and str(log[0]["what"]).startswith("the exit code has no decision: ") and not log[0].get("step")


def test_a_step_decided_before_the_program_failed_keeps_its_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Beside(stepdecide.Program):
        """It answers, and fails for another step before this one has written its summary."""

        def ask(self, questions: Sequence[stepdecide.Question]) -> list[str]:
            said = super().ask(questions)
            self.problem = "planted"
            return said
    lab = Lab(tmp_path, monkeypatch)
    lab.ctx.decider = Beside(stepdecide.own_program())
    lab.ctx.program = ended("0", "0", ["last"])
    o = runner._run_step(lab.ctx, lab.step("plain"))
    assert (o.status, o.summary, o.undecided, o.fault) == ("PASS", "last", "", False)


def test_words_of_a_step_are_not_a_missing_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two tool steps end with code 2 and name a tool in the words the runner has for a missing decision. The program
    is there, so each is an incident of its own."""
    code = "import sys; open(sys.argv[1], 'w').write('{\"tool\": \"no decision: x\"}'); sys.exit(2)"
    body = "".join(tr.step(sid, code).replace(json.dumps(code), json.dumps(code) + ', "{result}"') for sid in ("b", "c"))
    root = tr.checkout(tmp_path, body)
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root)
    assert all(o.status == "ERROR" and "no decision: x" in o.summary for o in rep.outcomes)
    assert [str(e["what"])[:14] for e in incidents.read()[0]] == ["step b ERROR: ", "step c ERROR: "]


def test_a_reuse_that_nobody_judged_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path, monkeypatch)
    lab.ctx.decider = stepdecide.Program(tmp_path / "none")
    assert lab.restored(("1", "read", "written", "010")) == "refuse"
    said = (lab.root / "restored.log").read_text(encoding="utf-8")
    assert "not judged; no decision: " in said and "only with waivers" not in said


@pytest.mark.parametrize("diff", [[], ["file:x"]], ids=["same inputs", "other inputs"])
def test_a_reused_step_nobody_decided_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diff: list[str]) -> None:
    lab = Lab(tmp_path, monkeypatch)
    lab.ctx.decider = stepdecide.Program(tmp_path / "none")

    def changed(*a: object) -> list[str]:
        return diff
    monkeypatch.setattr(stepreuse, "changed", changed)
    outs = {sid: runner.StepOutcome(sid, "REUSED", 0.0, 0, "REUSED G3: planted", None, []) for sid in ("plain", "noted")}
    for sid in outs:
        lab.ctx.copies[sid] = stepreuse.Prepared(sid, stepreuse.Spec((), no_weakness), lab.root, lab.root, "", {}, {}, None)
    runner._settle_reuse(lab.ctx, outs)
    assert [(o.status, o.fault, bool(o.undecided)) for o in outs.values()] == [
        ("ERROR", bool(diff), True), ("SKIP", bool(diff), True)]
    ids = runner._capture_incidents(lab.ctx, list(outs.values()))
    assert set(ids) == ({"plain", "noted", ""} if diff else {""})
