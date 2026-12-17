"""The release decision (v0.1.8 mechanism 4): the compiled Lean program `custodes-policy` and the runner's use
of it.

The program is lean/Custodes/Policy/Main.lean over lean/Custodes/Policy/Gate.lean, where `judge` and `runCode`
have their properties proved. These tests check the other half: that the runner's own exit code agrees with
`runCode` on every report of up to three steps (differential), that `judge` behaves as stated on every
single-gate deviation (9 gates by 5 deviations), and that the runner refuses a release whenever the program is
absent, crashes, answers nonsense or disagrees. REUSED (a verdict from a reuse receipt, A27) is its own status:
refused on every gate and step, CODE 5, and its theorems use propext and Quot.sound only. The program-dependent
tests are skipped when it is not built
(`lake build custodes-policy` in lean/)."""
from __future__ import annotations

import itertools
import json
import stat
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402

EXE = REPO / runner.POLICY_EXE
VERDICTS = ("PASS", "FAIL", "SKIP", "ERROR", "WAIVED")
GATES = [f"g{i}" for i in range(9)]
needs_exe = pytest.mark.skipif(not EXE.is_file(), reason="custodes-policy is not built (lake build custodes-policy)")


def report(tmp: Path, steps: list[tuple[str, str]], name: str = "report.json") -> Path:
    p = tmp / name
    p.write_text(json.dumps({"schema": runner.REPORT_SCHEMA, "steps": [{"step": n, "status": s} for n, s in steps]}),
                 encoding="utf-8")
    return p


def policy(path: Path) -> tuple[int, list[str]]:
    r = subprocess.run([str(EXE), str(path)], capture_output=True, text=True, timeout=60, check=False)
    return r.returncode, r.stdout.strip().splitlines()


def outcome(step: str, status: str) -> runner.StepOutcome:
    return runner.StepOutcome(step, cast("runner.Status", status), 0.0, None, "", None, [])


def all_pass() -> list[tuple[str, str]]:
    return [(g, "PASS") for g in GATES] + [("pytest", "PASS")]


def test_python_exit_code_order() -> None:
    code = runner._exit_code  # pyright: ignore[reportPrivateUsage]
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
            want = runner._exit_code([outcome(s, v) for s, v in steps])  # pyright: ignore[reportPrivateUsage]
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


@pytest.mark.skipif(not GATE_OLEAN.is_file(), reason="Custodes.Policy.Gate is not built (lake build in lean/)")
def test_reused_theorems_axioms(tmp_path: Path) -> None:
    """The REUSED theorems exist and use no axiom beyond propext and Quot.sound (`#print axioms`)."""
    names = ["reused_ne_pass", "isPass_reused", "reused_refuses", "reused_never_zero", "reused_step_refuses",
             "runCode_eq_zero_iff", "judge_eq_release_iff"]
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
