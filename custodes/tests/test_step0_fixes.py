"""v0.1.9 step 0 integration fixes, each with a sabotage that must make its test fail.

D1  custodes_cert.run: a refusal of the certificate is REJECT; infrastructure (a missing binary, a timeout, a kill
    signal such as the out-of-memory killer, a resource marker) is ERROR, even when a refusal marker also appears.
    Every marker is tested, and run_cert is driven end to end with a stand-in `lean`. Since the v0.1.9 audit repairs
    REJECT needs the value false: a refusal whose text leaves the value open is settled by a second question to the
    kernel (settle_failure). Its statement, its outcomes and one real wrong certificate per such kind are tested.
D2  python/check_certs.py refuses every malformed F0 fault of the s0b set (refused_by "schema") with a named
    reason, never a traceback.
D5  tools/build_conditions.py --check: the committed conditions.toml is current, and a stale one is refused.
D3 and D4 (the Q.det intlist route reads L; the witness re-checks of check_certs.py) are tested with their
sabotage by tools/f0_faults.py (--sabotage, and --lean for the kernel side), run from tests/test_f0_faults.py.
Sabotage copies are named `<stem>_<tag>_sabotage_tmp`, unique to this run, written in tmp_path as stubs of the
original (tools/sabotage_tmp.py), and deleted afterwards (D6)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import run as crun, selftest, specs  # noqa: E402
sys.path.insert(0, str(ROOT))
from gates import famcheck_check  # noqa: E402
from gates.common import GateError  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tests run on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("needs Python 3.11+ (tomllib)")

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

# ---------------------------------------------------------------- D1
KERNEL_REFUSAL = ("error: (kernel) application type mismatch\n"
                  "  decide (Finite.checkMonoid T e = true) = true → decide (Finite.checkMonoid T e = true) = true")
FALSE = "Tactic `decide` proved that the proposition"
STUCK = "Tactic `decide` failed to reduce"
# (log, return code, expected answer): one row per marker of each table, plus the kill signals and the precedence of
# infrastructure over refusal, and of a text that shows the value over one that leaves it open.
CASES: list[tuple[str, int | None, str]] = [
    *((f"x.lean:1:1: error: {m}", 1, "REJECT") for m in crun.REJECT_MARKERS),
    *((f"x.lean:1:1: error: {m}", 1, "UNSETTLED") for m in crun.UNSETTLED_MARKERS),
    *((f"x.lean:1:1: error: {m}\nx.lean:2:1: error: {FALSE}", 1, "REJECT") for m in crun.UNSETTLED_MARKERS),
    *((f"x.lean:1:1: error: {m}", 1, "ERROR") for m in crun.ERROR_MARKERS),
    *((f"x.lean:1:1: error: {m}\nx.lean:2:1: error: {r}", 1, "ERROR")
      for m in crun.ERROR_MARKERS for r in (FALSE, STUCK)),
    *((r, rc, "ERROR") for rc in sorted(crun.KILLED_RETURNCODES) for r in (FALSE, KERNEL_REFUSAL)),
    (FALSE, 1, "REJECT"), (STUCK, 1, "UNSETTLED"), (KERNEL_REFUSAL, 1, "UNSETTLED"),
    # the other texts of the two tables, written out: a text dropped from run.py is noticed here
    ("evaluates to `false`", 1, "REJECT"), ("evaluates to false", 1, "REJECT"), ("decide failed", 1, "UNSETTLED"),
    ("(kernel) declaration type mismatch", 1, "UNSETTLED"), ("(kernel) type mismatch", 1, "UNSETTLED"),
    ("x.lean:1:1: error: unknown identifier 'checkFoo'", 1, "ERROR"), ("", 1, "ERROR")]


def classify_table(mod: ModuleType) -> list[str]:
    """The cases `mod.classify_failure` gets wrong (empty for a correct classifier)."""
    return [f"{log[:70]!r} rc={rc}: {mod.classify_failure(log, rc)[0]}, expected {want}"
            for log, rc, want in CASES if mod.classify_failure(log, rc)[0] != want]


def test_every_marker_maps_to_its_outcome() -> None:
    assert classify_table(crun) == []


@pytest.mark.parametrize("old, new, seen", [
    ('"(kernel) application type mismatch", ', "", ("application type mismatch", "ERROR, expected UNSETTLED")),
    ('REJECT_MARKERS = (', 'REJECT_MARKERS = ("Tactic `decide` failed to reduce", ',
     ("failed to reduce", "REJECT, expected UNSETTLED"))], ids=["type_mismatch_dropped", "stuck_is_a_rejection"])
def test_classifier_sabotage_is_caught(tmp_path: Path, old: str, new: str, seen: tuple[str, str]) -> None:
    """run.py with the kernel's application type mismatch dropped from its table, and with a stuck evaluation counted
    as a rejection (the behavior until v0.1.8.2): the table must report the text as misclassified."""
    src = (ROOT / "python" / "custodes_cert" / "run.py").read_text(encoding="utf-8")
    assert src.count(old) == 1
    tmp = tmp_path / f"run_{SBT}_sabotage_tmp.py"
    name = f"custodes_cert.{tmp.stem}"      # its relative imports resolve in the real package
    try:
        tmp.write_text(sbt.stub(src.replace(old, new), Path(crun.__file__)), encoding="utf-8", newline="\n")
        spec = importlib.util.spec_from_file_location(name, tmp)
        assert spec is not None and spec.loader is not None
        weak = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(weak)
        bad = classify_table(weak)
    finally:
        tmp.unlink(missing_ok=True)
        sys.modules.pop(name, None)
    assert not tmp.exists()
    assert any(seen[0] in b and seen[1] in b for b in bad), bad


# The text of an emitted file with four checks (two rows, one row band whose proof stands on the next line, one more
# row) and a theorem that states none.
SRC = """set_option maxHeartbeats 5000
namespace CustodesRun.C0
def A := 0
theorem row_0 : rowEq A 0 = true := by decide +kernel
theorem row_1 : rowEq A 1 = true := by decide +kernel
theorem band2 : rowEq A 2 = true := by
  decide +kernel
theorem row_3 : rowEq A 3 = true := by decide +kernel
theorem result : True := by
  exact trivial
end CustodesRun.C0
"""


class Done:
    """What subprocess.run returns, with one stream."""
    def __init__(self, returncode: int, stdout: str) -> None:
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


# The reason when Lean's text shows a value for neither question. That text stands in place of the kernel's own error.
NEITHER = "the kernel evaluated neither the check nor its negation to true; the likely cause is"
PROVED = Done(0, "'CustodesRun.C0.refuted' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n")


def settle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[int], answer: Done | Exception,
           text: str = STUCK) -> tuple[dict[str, Any], list[str]]:
    """settle_failure for SRC with the error `text` on each of `lines`, the second question answered by `answer`;
    also the texts of the files that Lean was started on."""
    f, asked = tmp_path / "x.lean", list[str]()

    def lean(cmd: list[str], **kw: object) -> Done:
        assert kw["timeout"] == 60 and kw["cwd"] == tmp_path and cmd[-1] == str(tmp_path / "refuted" / "x.lean")
        asked.append(Path(cmd[-1]).read_text(encoding="utf-8"))
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(subprocess, "run", lean)   # the module object run.py calls it on
    log = "".join(f"{f}:{n}:36: error: {text}\n" for n in lines)
    return crun.settle_failure(SRC, f, log, 1, 60, tmp_path, 5000), asked


@pytest.mark.parametrize("lines, name, before, statement", [
    ([4], "row_0", 3, "rowEq A 0 = true"), ([5], "row_1", 4, "rowEq A 1 = true"),
    ([6], "band2", 5, "rowEq A 2 = true"), ([7], "band2", 5, "rowEq A 2 = true"),
    ([8], "row_3", 7, "rowEq A 3 = true"), ([8, 5, 7], "row_1", 4, "rowEq A 1 = true")])
def test_second_question_negates_the_statement_that_failed_first(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[int], name: str, before: int, statement: str) -> None:
    v, asked = settle(monkeypatch, tmp_path, lines, PROVED)
    assert asked == ["".join(SRC.splitlines(keepends=True)[:before])
                     + f"theorem refuted : ¬ ({statement}) := by decide +kernel\n\n#print axioms refuted\n"]
    assert (v["verdict"], v["cause"]) == ("REJECT", f"the kernel evaluated the check to false (theorem {name})")
    assert v["reason"].startswith(v["cause"] + "\n") and STUCK in v["reason"]


@pytest.mark.parametrize("answer, verdict, cause", [
    (PROVED, "REJECT", "the kernel evaluated the check to false (theorem row_1)"),
    (Done(0, "'C.refuted' does not depend on any axioms\n"), "REJECT", "the kernel evaluated the check to false"),
    (Done(0, "'C.refuted' depends on axioms: [propext, sorryAx]\n"), "ERROR", "non-standard axioms: ['sorryAx']"),
    (Done(0, ""), "ERROR", "axiom audit output missing"),
    (Done(1, f"y:5:9: error: {FALSE}\n" + PROVED.stdout), "ERROR",
     f"the kernel refuses the negation too: y:5:9: error: {FALSE}"),
    (Done(1, f"y:5:9: {KERNEL_REFUSAL}\n"), "ERROR",
     "the kernel refuses the negation too: y:5:9: error: (kernel) application type mismatch"),
    (Done(1, f"y:5:9: error: {STUCK}\n"), "ERROR", f"{NEITHER} its declared limit of 5000 heartbeats: y:5:9: error: {STUCK}"),
    (Done(0, f"y:5:9: error: {STUCK}\n" + PROVED.stdout), "ERROR", NEITHER),
    (Done(1, PROVED.stdout), "ERROR", "no refusal marker: no error line"),
    (Done(1, "y:5:9: error: (kernel) deterministic timeout\n"), "ERROR",
     "heartbeats-exceeded: the check used more than its declared limit of 5000 heartbeats"),
    (Done(1, "y:5:9: error: (kernel) deep recursion detected\n"), "ERROR", "(kernel) deep recursion: y:5:9: error:"),
    (Done(-9, PROVED.stdout), "ERROR", "killed (exit code -9)"),
    (subprocess.TimeoutExpired("lean", 60), "ERROR", "timeout after 60s"),
    (FileNotFoundError("lake"), "ERROR", "infrastructure: could not start Lean (lake)")],
    ids=["proved", "proved_without_axioms", "proved_by_sorry", "no_axiom_line", "check_is_true", "kernel_refuses",
         "stuck_again", "error_with_exit_0", "exit_1_without_error", "heartbeats", "deep_recursion", "killed", "time_limit",
         "not_started"])
def test_outcomes_of_the_second_question(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Done | Exception,
                                         verdict: str, cause: str) -> None:
    """Only a proof of the negation is a REJECT. Every other end is an ERROR whose reason starts with what happened
    and says that the check was not evaluated."""
    v, asked = settle(monkeypatch, tmp_path, [5], answer)
    assert len(asked) == 1 and v["verdict"] == verdict and v["cause"].startswith(cause), v
    assert v["reason"].startswith(cause)
    assert ("the check was not evaluated (theorem row_1)" in v["reason"]) == (verdict == "ERROR")


@pytest.mark.parametrize("lines, text", [
    ([3], STUCK), ([9], STUCK), ([10], STUCK), ([11], STUCK), ([], ""), ([3, 5], STUCK),
    ([9], f"{STUCK}\n/elsewhere/x.lean:5:1: error: {STUCK}")],
    ids=["definition", "result", "its_proof", "end", "no_error_line", "definition_first", "line_of_another_file"])
def test_no_second_question_when_no_check_failed_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                       lines: list[int], text: str) -> None:
    """The first error of the file is not at a theorem that states a check: there is nothing to ask, so an ERROR."""
    v, asked = settle(monkeypatch, tmp_path, lines, PROVED, text)
    assert not asked and not (tmp_path / "refuted").exists()
    assert v["verdict"] == "ERROR" and (not lines or v["reason"].startswith("the check was not evaluated")), v


def test_no_second_question_when_the_text_shows_the_value(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    v, asked = settle(monkeypatch, tmp_path, [5], PROVED, FALSE)
    assert not asked and (v["verdict"], v["cause"]) == ("REJECT", FALSE), v


EXAMPLE = ROOT / "python" / "examples" / "monoid_z4.json"


def run_with_lean(monkeypatch: pytest.MonkeyPatch, cmd: list[str], timeout: int = 60,
                  max_heartbeats: int | None = None) -> dict[str, Any]:
    monkeypatch.setattr(crun, "lean_cmd", lambda: cmd)
    return crun.run_cert(json.loads(EXAMPLE.read_text()), timeout=timeout, max_heartbeats=max_heartbeats)


# A stand-in for Lean ($1 is the file): it refuses the emitted file at `theorem cert` with the kernel's own message, and
# answers the second question by the command in $SECOND.
TWO_ANSWERS = ["bash", "-c", 'case "$1" in */refuted/*.lean) eval "$SECOND" ;; *) echo "$1:$(grep -n "^theorem cert" "$1" '
               '| cut -d: -f1):9: error: (kernel) application type mismatch"; exit 1 ;; esac', "x"]


SAY_PROVED = """echo "'C.refuted' does not depend on any axioms\""""


def test_run_cert_refuted_by_the_kernel_is_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECOND", SAY_PROVED)
    v = run_with_lean(monkeypatch, TWO_ANSWERS)
    assert (v["verdict"], v["cause"]) == ("REJECT", "the kernel evaluated the check to false (theorem cert)"), v
    assert "axioms" not in v and "result" not in v, v


@pytest.mark.parametrize("second, reason", [
    ("exit 1", "no refusal marker"), ("exec sleep 30", "timeout after 3s"), ("kill -9 $$", "killed (exit code -9)"),
    ("echo 'y:1:1: error: (kernel) deterministic timeout'; exit 1", "heartbeats-exceeded: the check used more than "
     "Lean's default limit"),
    (f"echo 'y:1:1: error: {STUCK}'; exit 1", f"{NEITHER} Lean's default limit of 200000 (no max_heartbeats declared)")])
def test_run_cert_refusal_not_settled_is_error(monkeypatch: pytest.MonkeyPatch, second: str, reason: str) -> None:
    monkeypatch.setenv("SECOND", second)
    v = run_with_lean(monkeypatch, TWO_ANSWERS, timeout=3)
    assert v["verdict"] == "ERROR" and v["reason"].startswith(reason), v
    assert "the check was not evaluated (theorem cert)" in v["reason"], v


def test_second_question_keeps_the_declared_limit_and_the_lean_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sidecar's heartbeat limit stands in the second file too, the reason names it, and Lean starts in lean/."""
    monkeypatch.setenv("PROJECT", str(crun.LEAN_DIR))
    monkeypatch.setenv("SECOND", 'grep -qx "set_option maxHeartbeats 300000" "$1" && test "$PWD" = "$PROJECT" && '
                                 'echo "y:1:1: error: (kernel) deterministic timeout"; exit 1')
    v = run_with_lean(monkeypatch, TWO_ANSWERS, max_heartbeats=300000)
    assert v["verdict"] == "ERROR" and v["reason"].startswith(
        "heartbeats-exceeded: the check used more than its declared limit of 300000 heartbeats: y:1:1: error: "), v


def test_family_gate_counts_a_refusal_only_when_the_kernel_says_false(monkeypatch: pytest.MonkeyPatch,
                                                                      tmp_path: Path) -> None:
    """gates/famcheck_check.py on a planted fault: refused when the negation is proved; otherwise the case could not
    run, it does not pass."""
    fault = ROOT / "python" / "faults" / "iis" / "iis_not_minimal.json"
    case = tmp_path / "case.toml"
    case.write_text('[famcheck]\nreal = "Custodes.IIS.checkIIS"\nchecker = "Custodes.IIS.checkIIS"\n'
                    f'[[cert]]\nfile = "{fault}"\nexpect = "refuse"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["famcheck_check.py", "--case", str(case)])
    monkeypatch.setattr(crun, "lean_cmd", lambda: TWO_ANSWERS)
    monkeypatch.setenv("SECOND", SAY_PROVED)
    assert famcheck_check.gate() == 0
    monkeypatch.setenv("SECOND", "exit 1")
    with pytest.raises(GateError, match="not a decision"):
        famcheck_check.gate()


def test_run_cert_missing_binary_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    v = run_with_lean(monkeypatch, [str(ROOT / f"no_such_lake_{SBT}")])
    assert v["verdict"] == "ERROR" and v["reason"].startswith("infrastructure:"), v


def test_run_cert_timeout_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    v = run_with_lean(monkeypatch, ["bash", "-c", "sleep 5", "x"], timeout=1)   # run.py appends the .lean path
    assert v["verdict"] == "ERROR" and v["reason"].startswith("timeout"), v


def test_run_cert_killed_is_error_even_with_a_refusal_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """An out-of-memory kill (SIGKILL) after the kernel printed a refusal is still not a verdict."""
    v = run_with_lean(monkeypatch, ["bash", "-c", "echo 'x: error: (kernel) application type mismatch'; kill -9 $$",
                                    "x"])
    assert v["verdict"] == "ERROR" and v["cause"].startswith("killed"), v


# Wrong certificates for which Lean's first text leaves the value open: (bundled certificate, the self-test's label of
# the change). In the signed 0.1.8.2 self-test that is 278 of 493 refusals, of 27 kinds, one row for each at least.
STUCK_VARIANTS = [
    ("coop_core_empty", "v last entry +1"), ("coop_core_member", "v last entry +1"),
    ("game_correlated", "u sign flip of a nonzero entry"), ("game_dominated", "a first entry +1"),
    ("game_eps_nash", "sigma first entry +1"), ("game_interval_abstain", "hi nonzero entry halved"),
    ("game_interval_accept", "hi nonzero entry halved"), ("game_interval_reject", "hi nonzero entry halved"),
    ("game_mixed_nash", "u first entry +1"), ("game_not_correlated", "spec_id relabelled to Q.game_correlated"),
    ("game_undominated", "beta first entry +1"), ("game_zero_sum_value", "sigma first entry +1"),
    ("lp_iis", "A first entry +1"), ("lp_infeasible", "A sign flip of a nonzero entry"),
    ("lp_optimal", "A first entry +1"), ("lp_unbounded", "A first entry +1"), ("marg_lower", "scopes first entry +1"),
    ("marg_no_joint", "y first entry +1"), ("marg_nonidentified", "c first entry +1"),
    ("marg_upper", "scopes first entry +1"), ("marg_verdict", "scopes first entry +1"),
    ("mod_conditional", "x first entry +1"), ("mod_contrast", "x first entry +1"), ("nullity_hodge", "A first entry +1"),
    ("posdef", "A first entry +1"), ("posdef_qi", "A first entry +1"), ("spin_boost", "M first entry +1"),
    ("unitary", "A first entry +1")]


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None, reason="needs lake (the kernel is asked twice)")
@pytest.mark.parametrize("name, label", STUCK_VARIANTS, ids=[n for n, _ in STUCK_VARIANTS])
def test_wrong_certificate_with_an_open_text_is_refuted_by_the_kernel(name: str, label: str) -> None:
    cert = json.loads((selftest.CERTS / f"{name}.json").read_text(encoding="utf-8"))
    wrong = next(c for _family, text, c in selftest.variants(cert) if text == label)
    v = crun.run_cert(wrong)
    assert v["verdict"] == "REJECT" and v["cause"].startswith("the kernel evaluated the check to false (theorem "), v


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None, reason="needs lake (the kernel is asked three times)")
def test_true_certificate_beyond_the_heartbeat_limit_is_not_called_refused() -> None:
    """A = M M^T + 1 (20 x 20) is positive definite. Under a limit of 10000 the kernel runs out of heartbeats in both
    questions, and Lean prints only that it "failed to reduce" (measured: from 7000 to 13000; 5000 and 6000 name the
    timeout). The reason must not say that the kernel refused anything, and it names the limit. Under Lean's default
    limit the same certificate is accepted, so the limit is the cause."""
    n = 20
    m = [[(3 * i + 5 * j * j + i * j) % 19 - 9 for j in range(n)] for i in range(n)]
    cert = specs.produce("Q.posdef", [[Fraction(sum(x * y for x, y in zip(r, s)) + (i == j)) for j, s in enumerate(m)]
                                      for i, r in enumerate(m)])
    v = crun.run_cert(cert, max_heartbeats=10000)
    assert v["verdict"] == "ERROR" and v["reason"].startswith(f"{NEITHER} its declared limit of 10000 heartbeats: "), v
    assert STUCK in v["cause"] and "the check was not evaluated (theorem cert)" in v["reason"], v
    assert crun.run_cert(cert)["verdict"] == "ACCEPT"


# ---------------------------------------------------------------- D2
def schema_faults() -> list[tuple[str, str]]:
    man = toml_loads((ROOT / "python" / "faults" / "f0" / "faults.toml").read_text(encoding="utf-8"))
    return [(str(f["id"]), str(f["file"])) for f in man["fault"] if "schema" in f["refused_by"]]


def malformed_refusals(script: Path) -> list[str]:
    """The malformed F0 faults `script` does not refuse with a named reason (empty when all are refused)."""
    bad: list[str] = []
    for fid, fname in schema_faults():
        r = subprocess.run([sys.executable, str(script), str(ROOT / "python" / "faults" / "f0" / fname)],
                           capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=300)
        out = r.stdout + r.stderr
        if r.returncode != 1 or "Traceback" in out or f"FAIL {fid}: malformed: " not in out:
            bad.append(f"{fid}: rc={r.returncode} {out.strip()[-200:]!r}")
    return bad


def test_malformed_f0_faults_refused_with_a_reason() -> None:
    assert len(schema_faults()) >= 8
    assert malformed_refusals(ROOT / "python" / "check_certs.py") == []


def test_malformed_check_sabotage_is_caught(tmp_path: Path) -> None:
    """check_certs.py with the form check skipped: the malformed faults crash or pass unnamed."""
    src = (ROOT / "python" / "check_certs.py").read_text(encoding="utf-8")
    old = "        form(s, d)\n"
    assert src.count(old) == 1
    tmp = tmp_path / f"check_certs_{SBT}_sabotage_tmp.py"
    try:
        tmp.write_text(sbt.stub(src.replace(old, "        pass\n"), ROOT / "python" / "check_certs.py"),
                       encoding="utf-8", newline="\n")
        bad = malformed_refusals(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    assert not tmp.exists()
    assert len(bad) >= 1, "the sabotaged copy still refused every malformed fault with a reason"


# ---------------------------------------------------------------- D5
def test_conditions_file_is_current() -> None:
    r = subprocess.run([sys.executable, "tools/build_conditions.py", "--check"], capture_output=True, text=True,
                       env=ENV, cwd=ROOT, timeout=600)
    assert r.returncode == 0 and "is current" in r.stdout, r.stdout[-600:] + r.stderr[-600:]


def test_conditions_check_sabotage_is_caught(tmp_path: Path) -> None:
    """A conditions.toml missing one tag (a hand edit, or a builder change not regenerated) is refused."""
    text = (ROOT / "python" / "faults" / "conditions.toml").read_text(encoding="utf-8")
    old = 'fault = "f0_det_l_diag_ignored"'
    assert text.count(old) == 1
    stale = tmp_path / f"conditions_{SBT}_sabotage_tmp.toml"
    stale.write_text(text.replace(old, 'fault = "f0_det_l_diag_renamed"'), encoding="utf-8", newline="\n")
    r = subprocess.run([sys.executable, "tools/build_conditions.py", "--check", "--out", str(stale)],
                       capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=600)
    stale.unlink()
    assert r.returncode == 1 and "is stale" in r.stdout, r.stdout[-600:]
