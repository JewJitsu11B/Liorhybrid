"""The release decision (v0.1.8 mechanism 4): the compiled Lean program `custodes-policy` and the runner's use
of it.

The program is lean/Custodes/Policy/Main.lean over lean/Custodes/Policy/Gate.lean, where `judge` and `runCode`
have their properties proved. These tests check the other half: that the runner's own exit code agrees with
`runCode` on every report of up to three steps (differential), that `judge` behaves as stated on every
single-gate deviation (9 gates by 5 deviations), and that the runner refuses a release whenever the program is
absent, crashes, answers nonsense or disagrees. REUSED (a verdict from a reuse receipt, A27) is its own status:
refused on every gate and step in a cold run (a report with "cold": true or no cold field), accepted as satisfying
its gate in a warm release ("cold": false, A30 as amended 19 December 2026), CODE 5 in both, and its theorems use
propext and Quot.sound only. The program-dependent
tests are skipped when it is not built
(`lake build custodes-policy` in lean/)."""
from __future__ import annotations

import itertools
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner, stepdecide  # noqa: E402
from tests.decisions import exit_code  # noqa: E402

EXE = REPO / runner.POLICY_EXE
VERDICTS = ("PASS", "FAIL", "SKIP", "ERROR", "WAIVED")
GATES = [f"g{i}" for i in range(9)]
needs_exe = pytest.mark.skipif(not EXE.is_file(), reason="custodes-policy is not built (lake build custodes-policy)")


def report(tmp: Path, steps: list[tuple[str, str]], name: str = "report.json") -> Path:
    p = tmp / name
    p.write_text(json.dumps({"schema": runner.REPORT_SCHEMA, "record_required": [],
                             "steps": [{"step": n, "status": s} for n, s in steps]}), encoding="utf-8")
    return p


def policy(path: Path) -> tuple[int, list[str]]:
    r = subprocess.run([str(EXE), str(path)], capture_output=True, text=True, timeout=60, check=False)
    return r.returncode, r.stdout.strip().splitlines()


def outcome(step: str, status: str) -> runner.StepOutcome:
    return runner.StepOutcome(step, cast("runner.Status", status), 0.0, None, "", None, [])


def all_pass() -> list[tuple[str, str]]:
    return [(g, "PASS") for g in GATES] + [("pytest", "PASS")]


def test_python_exit_code_order() -> None:
    code = exit_code
    assert code([outcome("a", "PASS")]) == 0
    assert code([outcome("a", "WAIVED")]) == 4
    assert code([outcome("a", "WAIVED"), outcome("b", "SKIP")]) == 4
    assert code([outcome("a", "WAIVED"), outcome("b", "FAIL")]) == 1
    assert code([outcome("a", "SKIP")]) == 3


@needs_exe
def test_exit_code_agrees_with_lean_runCode(tmp_path: Path) -> None:
    """Differential: every report of one to three steps (155 reports)."""
    n = 0
    for k in (1, 2, 3):
        for combo in itertools.product(VERDICTS, repeat=k):
            steps = [(f"s{i}", v) for i, v in enumerate(combo)]
            rc, out = policy(report(tmp_path, steps))
            want = exit_code([outcome(s, v) for s, v in steps])
            assert rc == 1 and out[0] == f"CODE {want}", (combo, out)   # no gate present: always REFUSE
            n += 1
    assert n == 155


@needs_exe
def test_all_pass_releases(tmp_path: Path) -> None:
    assert policy(report(tmp_path, all_pass())) == (0, ["CODE 0", "RELEASE"])


@needs_exe
def test_every_single_gate_deviation_refuses_naming_the_gate(tmp_path: Path) -> None:
    """9 gates by 5 deviations (FAIL, SKIP, ERROR, WAIVED, absent): 45 reports, each refused for that gate."""
    n = 0
    for g in GATES:
        for v in ("FAIL", "SKIP", "ERROR", "WAIVED", None):
            rows = [(x, v if x == g else "PASS") for x in GATES if x != g or v is not None]
            steps = [(x, s) for x, s in rows if s is not None] + [("pytest", "PASS")]
            rc, out = policy(report(tmp_path, steps))
            assert rc == 1 and out[1] == f"REFUSE {g} {v or 'absent'}", (g, v, out)
            n += 1
        # a gate listed twice, first PASS then FAIL: the first lookup passes, the second is still seen
        rc, out = policy(report(tmp_path, all_pass() + [(g, "FAIL")]))
        assert rc == 1 and out == ["CODE 1", f"REFUSE {g} FAIL"], out
    assert n == 45   # with the all-PASS report of test_all_pass_releases: every verdict of every gate


@needs_exe
def test_other_step_blocks_release(tmp_path: Path) -> None:
    rc, out = policy(report(tmp_path, all_pass()[:-1] + [("mypy", "SKIP")]))
    assert rc == 1 and out == ["CODE 3", "REFUSE mypy SKIP"]
    rc, out = policy(report(tmp_path, all_pass() + [("z3", "WAIVED")]))
    assert rc == 1 and out == ["CODE 4", "REFUSE z3 WAIVED"]


@needs_exe
def test_unreadable_report_is_no_decision(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert policy(bad)[0] == 2
    assert policy(report(tmp_path, [("g0", "PASSED")]))[0] == 2      # not a verdict the runner writes
    assert policy(tmp_path / "missing.json")[0] == 2


@needs_exe
def test_a_report_that_does_not_say_what_had_to_run_is_no_decision(tmp_path: Path) -> None:
    """Until v0.1.9.1 an absent `record_required` read as "nothing required": a report without the field was released
    whether its record-only steps ran or not. The runner always writes it."""
    p = report(tmp_path, all_pass())
    assert policy(p)[0] == 0
    doc = json.loads(p.read_text(encoding="utf-8"))
    for bad in ({k: v for k, v in doc.items() if k != "record_required"}, {**doc, "record_required": None},
                {**doc, "record_required": "papers"}, {**doc, "record_required": [1]}):
        p.write_text(json.dumps(bad), encoding="utf-8")
        assert policy(p) == (2, []), bad.get("record_required")


def lean_run_code(statuses: list[str]) -> int:
    """`runCode` of Gate.lean as specified there, REUSED included (the runner does not write REUSED yet)."""
    if any(s in ("FAIL", "ERROR") for s in statuses):
        return 1
    for word, code in (("WAIVED", 4), ("SKIP", 3), ("REUSED", 5)):
        if word in statuses:
            return code
    return 0


@needs_exe
def test_reused_is_not_pass(tmp_path: Path) -> None:
    """A27: a REUSED verdict on any gate, or on another step, is refused naming it; never CODE 0."""
    for g in GATES:
        steps = [(x, "REUSED" if x == g else "PASS") for x in GATES] + [("pytest", "PASS")]
        assert policy(report(tmp_path, steps)) == (1, ["CODE 5", f"REFUSE {g} REUSED (REUSED is not PASS)"]), g
    rc, out = policy(report(tmp_path, all_pass() + [("mypy", "REUSED")]))
    assert rc == 1 and out == ["CODE 5", "REFUSE mypy REUSED (REUSED is not PASS)"]


@needs_exe
def test_run_code_with_reused(tmp_path: Path) -> None:
    """Every report of one or two steps over all six verdicts (42 reports): CODE is runCode as specified."""
    n = 0
    for k in (1, 2):
        for combo in itertools.product((*VERDICTS, "REUSED"), repeat=k):
            rc, out = policy(report(tmp_path, [(f"s{i}", v) for i, v in enumerate(combo)]))
            assert rc == 1 and out[0] == f"CODE {lean_run_code(list(combo))}", (combo, out)
            n += 1
    assert n == 42


GATE_OLEAN = REPO / "lean" / ".lake" / "build" / "lib" / "lean" / "Custodes" / "Policy" / "Gate.olean"


@pytest.mark.lean_kernel
@pytest.mark.skipif(not GATE_OLEAN.is_file(), reason="Custodes.Policy.Gate is not built (lake build in lean/)")
def test_reused_theorems_axioms(tmp_path: Path) -> None:
    """The REUSED theorems exist and use no axiom beyond propext and Quot.sound (`#print axioms`)."""
    names = ["reused_ne_pass", "isPass_reused", "reused_refuses_cold", "reused_never_zero",
             "reused_step_refuses_cold", "runCode_eq_zero_iff", "judge_eq_release_iff", "judge_cold_eq_release_iff",
             "judge_warm_release_iff", "judge_cold_release_warm", "judge_cold_release_runCode",
             "judge_warm_release_runCode", "reused_record_refuses_cold", "release_warm_iff", "releaseAll_warm_iff"]
    src = tmp_path / "Axioms.lean"
    src.write_text("import Custodes.Policy.Gate\n" + "".join(f"#print axioms Custodes.Policy.{n}\n" for n in names),
                   encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(src)], cwd=REPO / "lean", capture_output=True, text=True,
                       timeout=600, check=False)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    lines = [ln for ln in out.splitlines() if ln.startswith("'Custodes.Policy.")]
    assert len(lines) == len(names), out
    for ln in lines:
        axioms = ln.split("axioms: [", 1)[1].rstrip("]").split(", ") if "axioms: [" in ln else []
        assert set(axioms) <= {"propext", "Quot.sound"}, ln


def fake_policy(root: Path, body: str) -> None:
    exe = root / runner.POLICY_EXE
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)


@pytest.mark.parametrize("body, why", [
    ("exit 0", "unreadable answer"),                                   # says nothing
    ("echo 'CODE 0'; echo RELEASE; exit 1", "inconsistent answer"),   # RELEASE with a refusing exit
    ("echo 'CODE 1'; echo RELEASE", "disagrees"),                      # code differs from the runner's
    ("echo 'CODE 0'; echo 'REFUSE g3 absent'; exit 1", "step g3 is absent"),
    ("echo 'CODE 0'; echo RELEASE; echo extra", "unreadable answer"),
    ("echo boom >&2; exit 9", "unreadable answer"),                    # crashes
])
def test_runner_refuses_unless_the_program_clearly_releases(tmp_path: Path, body: str, why: str) -> None:
    fake_policy(tmp_path, body)
    rj = report(tmp_path, all_pass())
    got = runner._release_policy(tmp_path, rj, 0)  # pyright: ignore[reportPrivateUsage]
    assert got["decision"] == "REFUSE" and why in str(got["detail"]), got


def test_runner_accepts_a_clear_release(tmp_path: Path) -> None:
    fake_policy(tmp_path, "echo 'CODE 0'; echo RELEASE; exit 0")
    got = runner._release_policy(tmp_path, report(tmp_path, all_pass()), 0)  # pyright: ignore[reportPrivateUsage]
    assert got["decision"] == "RELEASE", got


def test_runner_refuses_without_the_program(tmp_path: Path) -> None:
    got = runner._release_policy(tmp_path, report(tmp_path, all_pass()), 0)  # pyright: ignore[reportPrivateUsage]
    assert got["decision"] == "REFUSE" and "not built" in str(got["detail"])


# ------------------------------------------------------------------ record-only steps (A2, v0.1.8.1 step 15)

RECORD_THEOREMS = ["record_verdict_irrelevant", "record_pass_fail_same", "judgeK_release_judge",
                   "judgeK_refuse_of_judge", "judgeK_eq_release_iff", "absent_record_refuses",
                   "skipped_record_refuses", "record_pass_fail_same_code"]
NOT_RUN = "record-only step did not run"


def kreport(tmp: Path, steps: list[tuple[str, str, str]], required: list[str], name: str = "kreport.json") -> Path:
    """A report with kinds: (step, kind, status), and the record-only steps the release requires."""
    p = tmp / name
    p.write_text(json.dumps({"schema": runner.REPORT_SCHEMA, "record_required": required,
                             "steps": [{"step": n, "kind": k, "status": s} for n, k, s in steps]}), encoding="utf-8")
    return p


def deciding_all_pass() -> list[tuple[str, str, str]]:
    return [(n, "decide", s) for n, s in all_pass()]


# planted case -> (steps, required, expected program output)
PLANTED_RECORD: dict[str, tuple[list[tuple[str, str, str]], list[str], tuple[int, list[str]]]] = {
    # a record-only FAIL that tries to refuse: recorded, the release stands
    "record_fail_tries_to_refuse": (deciding_all_pass() + [("papers", "record", "FAIL")], ["papers"],
                                    (0, ["CODE 0", "RELEASE"])),
    "record_error_tries_to_refuse": (deciding_all_pass() + [("papers", "record", "ERROR")], ["papers"],
                                     (0, ["CODE 0", "RELEASE"])),
    # a record-only PASS that tries to stand in for a deciding step: the gate is still absent, the FAIL stands
    "record_pass_stands_in_for_gate": ([s for s in deciding_all_pass() if s[0] != "g3"] + [("g3", "record", "PASS")],
                                       [], (1, ["CODE 0", "REFUSE g3 absent"])),
    "record_pass_stands_in_for_step": ([s for s in deciding_all_pass() if s[0] != "pytest"]
                                       + [("pytest", "decide", "FAIL"), ("pytest", "record", "PASS")], [],
                                       (1, ["CODE 1", "REFUSE pytest FAIL"])),
    # an absent record-only step, and one that did not run
    "record_absent": (deciding_all_pass(), ["papers"], (1, ["CODE 0", f"REFUSE papers absent ({NOT_RUN})"])),
    "record_skipped": (deciding_all_pass() + [("papers", "record", "SKIP")], ["papers"],
                       (1, ["CODE 3", f"REFUSE papers SKIP ({NOT_RUN})"])),
    "record_reused": (deciding_all_pass() + [("papers", "record", "REUSED")], ["papers"],
                      (1, ["CODE 5", f"REFUSE papers REUSED ({NOT_RUN})"])),
    # a deciding refusal stands whatever the record-only verdict
    "deciding_fail_with_record_pass": ([s if s[0] != "g5" else ("g5", "decide", "FAIL") for s in deciding_all_pass()]
                                       + [("papers", "record", "PASS")], ["papers"],
                                       (1, ["CODE 1", "REFUSE g5 FAIL"])),
}


@needs_exe
@pytest.mark.parametrize("case", sorted(PLANTED_RECORD))
def test_record_only_planted_cases(tmp_path: Path, case: str) -> None:
    steps, required, want = PLANTED_RECORD[case]
    assert policy(kreport(tmp_path, steps, required)) == want


@needs_exe
def test_record_only_unknown_kind_is_no_decision(tmp_path: Path) -> None:
    assert policy(kreport(tmp_path, deciding_all_pass() + [("papers", "advisory", "PASS")], []))[0] == 2


@needs_exe
def test_record_only_exit_code_agrees_with_runCodeK(tmp_path: Path) -> None:
    """Differential: one deciding and one record-only step over all six verdicts each (36 reports)."""
    n = 0
    for dv, rv in itertools.product((*VERDICTS, "REUSED"), repeat=2):
        rc, out = policy(kreport(tmp_path, [("a", "decide", dv), ("r", "record", rv)], ["r"]))
        want = exit_code([outcome("a", dv), outcome("r", rv)], frozenset({"r"}))
        assert rc == 1 and out[0] == f"CODE {want}", (dv, rv, out)
        n += 1
    assert n == 36


def test_python_record_only_exit_code() -> None:
    code = exit_code
    rec = frozenset({"r"})
    for v in ("PASS", "FAIL", "ERROR", "WAIVED"):
        assert code([outcome("a", "PASS"), outcome("r", v)], rec) == 0, v   # ran: recorded, not deciding
    assert code([outcome("a", "PASS"), outcome("r", "SKIP")], rec) == 3
    assert code([outcome("a", "PASS"), outcome("r", "REUSED")], rec) == 5
    assert code([outcome("a", "PASS"), outcome("r", "FAIL")]) == 1          # the same step, deciding


@pytest.mark.lean_kernel
@pytest.mark.skipif(not GATE_OLEAN.is_file(), reason="Custodes.Policy.Gate is not built (lake build in lean/)")
def test_record_theorems_axioms(tmp_path: Path) -> None:
    src = tmp_path / "AxiomsK.lean"
    src.write_text("import Custodes.Policy.Gate\n"
                   + "".join(f"#print axioms Custodes.Policy.{n}\n" for n in RECORD_THEOREMS), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(src)], cwd=REPO / "lean", capture_output=True, text=True,
                       timeout=600, check=False)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    lines = [ln for ln in out.splitlines() if ln.startswith("'Custodes.Policy.")]
    assert len(lines) == len(RECORD_THEOREMS), out
    for ln in lines:
        axioms = ln.split("axioms: [", 1)[1].rstrip("]").split(", ") if "axioms: [" in ln else []
        assert set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, ln


# --- through the runner

HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def kstep(sid: str, code: str, extra: str = "") -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Self-tests"\ntitle = "{sid}"\ndescription = "test step {sid}"\n'
            f'command = {cmd}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n{extra}\n')


def kcheckout(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def test_runner_record_only_fail_is_recorded_not_deciding(tmp_path: Path) -> None:
    root = kcheckout(tmp_path, kstep("a", "pass") + kstep("papers", "import sys; sys.exit(1)", 'kind = "record"'))
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 0
    doc = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    kinds = {s["step"]: (s["kind"], s["status"]) for s in doc["steps"]}
    assert kinds == {"a": ("decide", "PASS"), "papers": ("record", "FAIL")}
    assert doc["record_required"] == ["papers"] and doc["exit_code"] == 0
    assert "record-only, not deciding: papers FAIL" in doc["bottom_line"]
    assert "FAIL (record-only, not deciding)" in (root / "rep" / "report.md").read_text(encoding="utf-8")
    if EXE.is_file():   # the report the runner wrote, judged by the compiled policy: a gate is absent, not papers
        rc, out = policy(root / "rep" / "report.json")
        assert rc == 1 and out == ["CODE 0", "REFUSE g0 absent"], out


def test_runner_record_only_skipped_is_not_a_run(tmp_path: Path) -> None:
    """A record-only step whose tool is missing is SKIP: it did not run, so the run exits 3, not 0."""
    absent = '[tool.absent]\npin = "1"\nversion_cmd = ["no-such-binary-xyz"]\nsetup = "none"\n\n'
    papers = kstep("papers", "pass", 'kind = "record"').replace('needs = ["python"]', 'needs = ["absent"]')
    root = kcheckout(tmp_path, absent + kstep("a", "pass") + papers)
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep")]) == 3
    doc = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    assert {s["step"]: s["status"] for s in doc["steps"]}["papers"] == "SKIP"


def test_registry_kind_rules(tmp_path: Path) -> None:
    for i, (extra, why) in enumerate((('kind = "advisory"', "unknown kind"), ('kind = 3', "must be a string"))):
        (tmp_path / str(i)).mkdir()
        bad = kcheckout(tmp_path / str(i), kstep("x", "pass", extra))
        with pytest.raises(runner.ConfigError, match=why):
            runner.load_registry(bad)
    for sid in ("g3", "preflight"):
        (tmp_path / sid).mkdir()
        bad = kcheckout(tmp_path / sid, kstep(sid, "pass", 'kind = "record"'))
        with pytest.raises(runner.ConfigError, match="cannot be record-only"):
            runner.load_registry(bad)


def test_release_must_select_every_record_only_step(tmp_path: Path) -> None:
    body = "".join(kstep(f"g{i}", "pass") for i in range(9)) + kstep("papers", "pass", 'kind = "record"')
    root = kcheckout(tmp_path, body)
    reg = runner.load_registry(root)
    cfg = runner.RunConfig(steps=[f"g{i}" for i in range(9)], release=True, no_waivers=True, report_dir=root / "rep")
    with pytest.raises(runner.ConfigError, match=NOT_RUN):
        runner.run(reg, cfg, root)


# --- sabotage: the policy treating record-only as deciding

SABOTAGE_PARSE = ('    | "record" => pure true\n', '    | "record" => pure false   -- sabotage: record-only decides\n')


def lean_run(main: Path, rep: Path) -> tuple[int, list[str]]:
    r = subprocess.run(["lake", "env", "lean", "--run", str(main), str(rep)], cwd=REPO / "lean", capture_output=True,
                       text=True, timeout=600, check=False)
    return r.returncode, r.stdout.strip().splitlines()


@pytest.mark.lean_kernel
@pytest.mark.skipif(not GATE_OLEAN.is_file(), reason="Custodes.Policy.Gate is not built (lake build in lean/)")
def test_sabotage_policy_treating_record_only_as_deciding_is_caught(tmp_path: Path) -> None:
    top = tmp_path / "custodes_policy_sabotage_tmp"
    top.mkdir()
    try:
        main = top / "Main.lean"
        text = (REPO / "lean" / "Custodes" / "Policy" / "Main.lean").read_text(encoding="utf-8")
        assert text.count(SABOTAGE_PARSE[0]) == 1
        main.write_text(text, encoding="utf-8")
        steps, required, want = PLANTED_RECORD["record_fail_tries_to_refuse"]
        rep = kreport(tmp_path, steps, required)
        assert lean_run(main, rep) == want                       # control: the copy as shipped releases
        main.write_text(text.replace(*SABOTAGE_PARSE), encoding="utf-8")
        got = lean_run(main, rep)
        assert got != want and got == (1, ["CODE 1", "REFUSE papers FAIL"]), got   # caught
    finally:
        shutil.rmtree(top)
    assert not top.exists()


def test_sabotage_runner_exit_code_treating_record_only_as_deciding_is_caught(tmp_path: Path) -> None:
    top = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(REPO / "python" / "custodes_cert", top / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    try:
        src = top / "custodes_cert" / "runner.py"
        text = src.read_text(encoding="utf-8")
        old = "stepdecide.Exit([(o.status, o.step in record) for o in outcomes])"
        assert text.count(old) == 1
        src.write_text(text.replace(old, old.replace("o.step in record", "False")), encoding="utf-8")   # all decide
        code = ("import pathlib, sys; sys.path.insert(0, sys.argv[1]); from custodes_cert import runner as r; "
                "p = r.stepdecide.Program(pathlib.Path(sys.argv[2])); "
                "o = lambda s, v: r.StepOutcome(s, v, 0.0, None, '', None, []); "
                "print(r._exit_code(p, [o('a', 'PASS'), o('r', 'FAIL')], frozenset({'r'})), p.problem)")
        out = subprocess.run([sys.executable, "-c", code, str(top), str(stepdecide.own_program())], capture_output=True, text=True, check=True,
                             timeout=120).stdout.strip()
        assert out == "1"   # test_python_record_only_exit_code expects 0: caught
    finally:
        shutil.rmtree(top)
    assert not top.exists()


# ------------------------------------------------------------- run mode (A30 as amended, 19 December 2026)

def mreport(tmp: Path, steps: list[tuple[str, str]], cold: object, name: str = "mreport.json") -> Path:
    """A report with the run mode: `cold` is the value of the "cold" field, or the string "absent" for none."""
    doc: dict[str, object] = {"schema": runner.REPORT_SCHEMA, "record_required": [],
                             "steps": [{"step": n, "status": s} for n, s in steps]}
    if cold != "absent":
        doc["cold"] = cold
    p = tmp / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


@needs_exe
@pytest.mark.parametrize("gate", GATES)
def test_warm_release_counts_reused_cold_and_absent_refuse(tmp_path: Path, gate: str) -> None:
    """A REUSED gate: RELEASE in a warm release, REFUSE in a cold one and in a report without the field (fail
    closed); CODE 5 in all three: REUSED is never relabeled PASS."""
    steps = [(n, "REUSED" if n == gate else s) for n, s in all_pass()]
    assert policy(mreport(tmp_path, steps, False)) == (0, ["CODE 5", "RELEASE"])
    for cold in (True, "absent"):
        assert policy(mreport(tmp_path, steps, cold)) == (1, ["CODE 5", f"REFUSE {gate} REUSED (REUSED is not PASS)"])


@needs_exe
@pytest.mark.parametrize("verdict", ["SKIP", "WAIVED", "FAIL", "ERROR"])
def test_warm_release_refuses_every_other_non_pass(tmp_path: Path, verdict: str) -> None:
    steps = [(n, verdict if n == "g3" else "REUSED" if n == "g4" else s) for n, s in all_pass()]
    rc, out = policy(mreport(tmp_path, steps, False))
    assert rc == 1 and out[1] == f"REFUSE g3 {verdict}", out


@needs_exe
def test_warm_release_absent_gate_refuses(tmp_path: Path) -> None:
    steps = [(n, "REUSED") for n, _ in all_pass() if n != "g5"]
    assert policy(mreport(tmp_path, steps, False))[1][1] == "REFUSE g5 absent"


@needs_exe
@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_cold_field_must_be_a_boolean(tmp_path: Path, bad: object) -> None:
    rc, _ = policy(mreport(tmp_path, all_pass(), bad))
    assert rc == 2                                            # not a report the runner writes: no decision


def test_runner_never_makes_a_release_cold_by_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_env: a release is warm unless --cold (nothing set); --cold sets both switches."""
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    monkeypatch.delenv("CUSTODES_G3_RELEASE_COLD", raising=False)
    warm = runner.run_env(tmp_path, runner.RunConfig(release=True))
    cold = runner.run_env(tmp_path, runner.RunConfig(release=True, cold=True))
    assert "CUSTODES_COLD" not in warm and "CUSTODES_G3_RELEASE_COLD" not in warm
    assert cold["CUSTODES_COLD"] == "1" and cold["CUSTODES_G3_RELEASE_COLD"] == "1"
