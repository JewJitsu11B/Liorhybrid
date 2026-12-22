"""The incident resolution lifecycle (docs/plans/INCIDENT_LOG_PLAN.md, "Resolution lifecycle"): resolution lines
(custodes.incident-resolution/1), the derived status, Hook A (Fixes-Incident trailers: sync and the commit-msg
hook), Hook B (settle: verify on PASS, reopen on ERROR again, in the runner and tools/timed.sh), the status line
and the report section, and the commutation table of STRUCTURES_PLAN.md S2.

Every test writes to its own log (the autouse fixture of conftest.py sets CUSTODES_INCIDENTS). Sabotages, each run
on a copy of the package by test_sabotage_is_caught: sync ignoring the trailers, verification ignoring the step
name, the reopen rule dropped, and the status ignoring event order."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CUSTODES_SABOTAGE_PY") or str(REPO / "python"))
from custodes_cert import incidents, runner  # noqa: E402

TIMED = REPO / "tools" / "timed.sh"
HOOK = REPO / "tools" / "hooks" / "commit-msg"
HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def log() -> Path:
    return Path(os.environ["CUSTODES_INCIDENTS"])


def lines() -> list[dict[str, object]]:
    got, bad = incidents.read_lines(log())
    assert bad == []
    return got


def resolutions(event: str | None = None) -> list[dict[str, object]]:
    return [o for o in lines() if o["schema"] == incidents.RESOLUTION_SCHEMA and (event is None or o["event"] == event)]


def status(iid: str) -> str:
    return incidents.lifecycles(lines())[iid].status


def new(step: str | None = None, source: str | None = None, **kw: object) -> str:
    return str(incidents.add({"phase": "gate", "category": "E-RES", "what": f"w {step}", "step": step,
                              "source": source, **kw})["id"])


# ------------------------------------------------------------------------------------- lines and status

def test_fixed_needs_a_fix_and_a_ref() -> None:
    iid = new()
    with pytest.raises(incidents.IncidentError, match="at least one ref"):
        incidents.resolve(iid, fix="patched", refs=[])
    with pytest.raises(incidents.IncidentError, match="not a commit sha"):
        incidents.resolve(iid, fix="patched", refs=["just words"])
    with pytest.raises(incidents.IncidentError, match="non-empty 'fix'"):
        incidents.resolve(iid, fix=" ", refs=["abc1234"])
    assert incidents.main(["resolve", iid, "--fix", "patched"]) == 2
    assert resolutions() == []
    for ref in ("abc1234", "PR 12", "python/custodes_cert/runner.py"):
        incidents.resolve(iid, fix="patched", refs=[ref])
    assert len(resolutions("fixed")) == 3 and status(iid) == "fixed"


def test_verify_and_reopen_need_their_fields_and_a_known_id() -> None:
    iid = new()
    with pytest.raises(incidents.IncidentError, match="non-empty 'evidence'"):
        incidents.verify(iid, evidence="")
    with pytest.raises(incidents.IncidentError, match="non-empty 'reason'"):
        incidents.reopen(iid, reason="")
    with pytest.raises(incidents.IncidentError, match="not an incident of the log"):
        incidents.verify("INC-20990101-01", evidence="test_x")
    assert resolutions() == []


def test_check_rejects_a_resolution_line_for_an_unknown_id(capsys: pytest.CaptureFixture[str]) -> None:
    iid = new()
    incidents.resolve(iid, fix="f", refs=["abc1234"])
    assert incidents.main(["check"]) == 0
    assert "1 incident(s) and 1 resolution line(s)" in capsys.readouterr().out
    with open(log(), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"schema": incidents.RESOLUTION_SCHEMA, "id": "INC-20990101-01", "event": "verified",
                             "time": "2026-12-18T10:00:00-07:00", "evidence": "test_x"}) + "\n")
        fh.write(json.dumps({"schema": incidents.RESOLUTION_SCHEMA, "id": iid, "event": "fixed",
                             "time": "2026-12-18T10:00:00-07:00", "fix": "f"}) + "\n")
    assert incidents.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "INC-20990101-01, which is not an incident of the log" in out
    assert "at least one ref" in out
    assert [e["id"] for e in incidents.read(log())[0]] == [iid]      # incidents unaffected


def test_derived_status_follows_every_transition(capsys: pytest.CaptureFixture[str]) -> None:
    iid = new()
    assert status(iid) == "open"
    incidents.resolve(iid, fix="patched", refs=["abc1234"], cause="the cause")
    assert status(iid) == "fixed"
    incidents.verify(iid, evidence="test_patched")
    assert status(iid) == "verified"                                  # prevention still missing
    incidents.reopen(iid, reason="failed again")
    assert status(iid) == "reopened"
    incidents.resolve(iid, fix="patched again", refs=["PR 7"], prevention="a test")
    assert status(iid) == "fixed"
    incidents.verify(iid, evidence="run r1 step s PASS")
    assert status(iid) == "closed"
    other = new(cause="c", prevention="p")
    assert status(other) == "open"                                    # cause and prevention alone do not close
    incidents.verify(other, evidence="test_y")
    assert status(other) == "closed"
    raw = log().read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0]) == incidents.read(log())[0][0]          # the incident line was never edited
    assert incidents.main(["status", "--brief"]) == 0
    assert capsys.readouterr().out.strip() == "incidents: 2 total, 0 open, 0 fixed, 0 verified, 2 closed"
    third = new()
    incidents.main(["reopen", third, "--reason", "r"])
    assert incidents.main(["open"]) == 0
    out = capsys.readouterr().out
    assert third in out and iid not in out and "1 incident(s) unresolved" in out
    assert "incidents: 3 total, 0 open, 0 fixed, 0 verified, 2 closed, 1 reopened" in out


# --------------------------------------------------------------------------------- commutation table (S2)

E: dict[str, tuple[str, dict[str, object]]] = {
    "F": ("fixed", {"fix": "f", "refs": ["abc1234"]}), "V": ("verified", {"evidence": "test_e"}),
    "R": ("reopened", {"reason": "again"})}
PRE = {"open": "", "fixed": "F", "verified": "V", "reopened": "R"}   # how to reach each starting status
COMMUTING = {("F", "V"): {"open": "verified", "fixed": "verified", "verified": "verified", "reopened": "verified"},
             ("F", "F"): {"open": "fixed", "fixed": "fixed", "verified": "verified", "reopened": "fixed"},
             ("V", "V"): {s: "verified" for s in PRE},
             ("R", "R"): {s: "reopened" for s in PRE}}
NON_COMMUTING = {("V", "R"): "reopened", ("R", "V"): "verified", ("F", "R"): "reopened", ("R", "F"): "fixed"}


def derive(path: str) -> str:
    """The status after applying the events of `path` (letters F, V, R) to one fresh incident, in that order."""
    inc: dict[str, object] = {"schema": incidents.SCHEMA, "id": "INC-20261218-01", "phase": "gate",
                              "category": "E-RES", "what": "w"}
    seq: list[dict[str, object]] = [inc]
    for n, k in enumerate(path):
        ev, fields = E[k]
        seq.append({"schema": incidents.RESOLUTION_SCHEMA, "id": inc["id"], "event": ev,
                    "time": f"2026-12-18T10:{n:02d}:00-07:00", **fields})
    return incidents.lifecycles(seq)["INC-20261218-01"].status


def test_commuting_pairs_give_the_same_status_in_both_orders() -> None:
    for (a, b), want in COMMUTING.items():
        for start, pre in PRE.items():
            assert derive(pre) == start
            assert derive(pre + a + b) == derive(pre + b + a) == want[start], (a, b, start)


def test_fixed_from_sync_and_verified_from_a_run_commute_through_the_real_paths(tmp_path: Path) -> None:
    iid = new(step="s", source="runner")
    other = new(step="s", source="runner")
    incidents.resolve(iid, fix="f", refs=["abc1234"], source="sync origin/main")
    incidents.settle(source="runner", run_id="r1", passed=["s"])
    incidents.resolve(other, fix="f", refs=["abc1234"], source="sync origin/main")
    assert status(iid) == status(other) == "verified"


def test_non_commuting_pairs_give_the_specified_state_in_each_order() -> None:
    for start, pre in PRE.items():
        for (a, b), want in NON_COMMUTING.items():
            assert derive(pre + a + b) == want, (start, a, b)
        assert derive(pre + "VR") != derive(pre + "RV")
        assert derive(pre + "FR") != derive(pre + "RF")


# ------------------------------------------------------------------------------------------ Hook B: settle

def test_verification_needs_a_pass_of_the_same_step() -> None:
    a = new(step="a", source="runner")
    t = new(step="b", source="timed.sh")
    assert incidents.settle(source="runner", run_id="r1", passed=["b"]) == ([], [])
    assert status(a) == "open" and status(t) == "open"               # a different step, a different source
    assert incidents.settle(source="runner", run_id="r2", passed=["a"]) == ([a], [])
    [v] = resolutions("verified")
    assert v["evidence"] == "run r2 step a PASS" and v["id"] == a
    assert incidents.settle(source="runner", run_id="r3", passed=["a"]) == ([], [])   # once


def test_an_error_after_verification_reopens() -> None:
    a = new(step="a", source="runner")
    incidents.settle(source="runner", run_id="r1", passed=["a"])
    assert status(a) == "verified"
    b = new(step="a", source="runner")                                # the same step fails again
    assert incidents.settle(source="runner", run_id="r2", errored={"a": b}) == ([], [a])
    assert status(a) == "reopened" and status(b) == "open"
    [r] = resolutions("reopened")
    assert r["incident"] == b and "run r2 step a ERROR again" in str(r["reason"])
    assert incidents.settle(source="runner", run_id="r3", passed=["a"]) == ([a, b], [])


def test_off_settles_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    new(step="a", source="runner")
    monkeypatch.setenv("CUSTODES_INCIDENTS", "off")
    assert incidents.settle(source="runner", run_id="r", passed=["a"]) == ([], [])


def step(sid: str, code: str) -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "test step {sid}"\n'
            f'command = {cmd}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\ntimeout_s = 5\n\n')


def run_steps(tmp: Path, name: str, body: str, incidents_on: bool = True) -> runner.RunReport:
    root = tmp / name
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    reg = runner.load_registry(root)
    return runner.run(reg, runner.RunConfig(jobs=2, report_dir=root / "rep", incidents=incidents_on), root)


def flaky(flag: Path) -> str:
    """A step that ends ERROR (exit 2) while `flag` exists, PASS otherwise."""
    return f"import os, sys; sys.exit(2 if os.path.exists({str(flag)!r}) else 0)"


def test_runner_verifies_reopens_and_reports(tmp_path: Path) -> None:
    flag = tmp_path / "broken"
    flag.write_text("x")
    body = step("fl", flaky(flag)) + step("ok", "pass")
    run_steps(tmp_path, "r1", body)
    [inc] = incidents.read(log())[0]
    assert inc["step"] == "fl" and status(str(inc["id"])) == "open"
    flag.unlink()
    rep = run_steps(tmp_path, "r2", body)
    assert status(str(inc["id"])) == "verified"
    md = rep.report_md.read_text(encoding="utf-8")
    assert "incidents: 1 total, 0 open, 0 fixed, 1 verified, 0 closed" in md
    assert f"This run verified {inc['id']} and reopened none" in md
    flag.write_text("x")
    rep3 = run_steps(tmp_path, "r3", body)
    assert status(str(inc["id"])) == "reopened"
    assert f"reopened {inc['id']}" in rep3.report_md.read_text(encoding="utf-8")


def test_planted_fault_runs_never_verify(tmp_path: Path) -> None:
    flag = tmp_path / "broken"
    flag.write_text("x")
    run_steps(tmp_path, "r1", step("fl", flaky(flag)))
    flag.unlink()
    rep = run_steps(tmp_path, "g0", step("fl", flaky(flag)), incidents_on=False)
    assert {o.step: o.status for o in rep.outcomes} == {"fl": "PASS"}
    assert resolutions() == []
    assert "Incident log:" not in rep.report_md.read_text(encoding="utf-8")


needs_time = pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="needs /usr/bin/time")


def timed(tmp: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CUSTODES_PYTHON": sys.executable, "CUSTODES_TIMINGS": str(tmp / "t.jsonl"),
           "CUSTODES_BUDGET_DIR": str(tmp / "b"), "CUSTODES_HEAVY_LOCK": str(tmp / "h.lock"),
           "CUSTODES_POOL_GB": "4", "CUSTODES_BUDGET_NOCAP": "1", "CUSTODES_BUDGET_POLL": "0.05"}
    return subprocess.run(["bash", str(TIMED), *args], capture_output=True, text=True, env=env, check=False,
                          timeout=120)


@needs_time
def test_timed_series_success_verifies_and_failure_reopens(tmp_path: Path) -> None:
    assert timed(tmp_path, "ser", "--", "sh", "-c", "kill -9 $$").returncode == 137
    assert timed(tmp_path, "other", "--", "true").returncode == 0
    [inc] = incidents.read(log())[0]
    iid = str(inc["id"])
    assert status(iid) == "open"                                      # another series' success
    assert timed(tmp_path, "ser", "--", "sh", "-c", "exit 1").returncode == 1
    assert status(iid) == "open"                                      # a FAIL result is not a success
    assert timed(tmp_path, "ser", "--", "true").returncode == 0
    assert status(iid) == "verified"
    [v] = resolutions("verified")
    assert str(v["evidence"]).startswith("run timed-ser-") and str(v["evidence"]).endswith(" step ser PASS")
    assert timed(tmp_path, "ser", "--", "sh", "-c", "kill -9 $$").returncode == 137
    assert status(iid) == "reopened"


# ------------------------------------------------------------------------------- Hook A: trailers and sync

def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}", *args],
                       capture_output=True, text=True, env=env, check=True, timeout=60)
    return r.stdout


def make_repo(tmp: Path, messages: Sequence[str]) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for n, msg in enumerate(messages):
        (repo / f"f{n}.txt").write_text(str(n), encoding="utf-8")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", msg)
    return repo


def test_trailer_ids_reads_every_trailer() -> None:
    msg = "Fix it (#4)\n\nbody\n\nFixes-Incident: INC-20261218-01, INC-20261218-02\nfixes-incident: INC-20261218-01\n" \
          "* Fixes-Incident: INC-20261217-03\n"
    assert incidents.trailer_ids(msg) == ["INC-20261218-01", "INC-20261218-02", "INC-20261217-03"]
    assert incidents.trailer_ids("no trailer here") == []


def test_sync_writes_one_fixed_line_per_incident_and_commit_and_is_idempotent(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = new(), new()
    repo = make_repo(tmp_path, ["unrelated", f"Fix a (#12)\n\nFixes-Incident: {a}",
                                f"Fix both\n\nFixes-Incident: {a}\nFixes-Incident: {b}",
                                "Fix a ghost\n\nFixes-Incident: INC-20990101-01"])
    shas = git(repo, "log", "--reverse", "--format=%H").split()
    written, warnings = incidents.sync(repo, "main")
    assert written == [f"{a} {shas[1][:12]}", f"{a} {shas[2][:12]}", f"{b} {shas[2][:12]}"]
    assert len(warnings) == 1 and "INC-20990101-01" in warnings[0]   # warned, not refused
    fixed = resolutions("fixed")
    assert fixed[0]["refs"] == [shas[1], "PR 12"] and fixed[1]["refs"] == [shas[2]]
    assert str(fixed[0]["fix"]).startswith(f"commit {shas[1][:12]}: Fix a (#12)")
    assert status(a) == status(b) == "fixed"
    before = log().read_text(encoding="utf-8")
    assert incidents.sync(repo, "main") == ([], warnings)
    assert log().read_text(encoding="utf-8") == before                # run twice, same lines
    assert incidents.main(["sync", "--repo", str(repo), "--branch", "main"]) == 0
    assert "0 fixed line(s) written" in capsys.readouterr().out
    assert incidents.main(["check"]) == 0


def test_sync_finds_the_pr_from_a_merge_commit(tmp_path: Path) -> None:
    a = new()
    repo = make_repo(tmp_path, ["base"])
    git(repo, "checkout", "-q", "-b", "topic")
    (repo / "t.txt").write_text("t", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", f"Fix a\n\nFixes-Incident: {a}")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "-m", "Merge pull request #34 from someone/topic", "topic")
    incidents.sync(repo, "main")
    [f] = resolutions("fixed")
    assert f["refs"] == [git(repo, "rev-parse", "topic").strip(), "PR 34"]


def test_sync_of_a_missing_branch_raises_and_the_cli_reports_it(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, ["base"])
    with pytest.raises(incidents.IncidentError, match="git log"):
        incidents.sync(repo, "origin/main")
    assert incidents.main(["sync", "--repo", str(repo)]) == 2


def run_hook(tmp: Path, msg: str) -> subprocess.CompletedProcess[str]:
    f = tmp / "COMMIT_EDITMSG"
    f.write_text(msg, encoding="utf-8")
    return subprocess.run(["bash", str(HOOK), str(f)], capture_output=True, text=True, check=False, timeout=60,
                          env={**os.environ, "CUSTODES_PYTHON": sys.executable})


def test_commit_msg_hook_refuses_an_unknown_id(tmp_path: Path) -> None:
    a = new()
    assert run_hook(tmp_path, "plain message\n").returncode == 0
    assert run_hook(tmp_path, f"fix\n\nFixes-Incident: {a}\n").returncode == 0
    r = run_hook(tmp_path, f"fix\n\nFixes-Incident: {a}, INC-20990101-01\n")
    assert r.returncode == 1 and "INC-20990101-01 is not an incident of the log" in r.stderr
    assert run_hook(tmp_path, "fix\n\nFixes-Incident: garbage\n").returncode == 1
    assert run_hook(tmp_path, "fix\n# Fixes-Incident: INC-20990101-01\n").returncode == 0   # a comment line


def test_install_hooks_is_opt_in_and_leaves_a_foreign_hook_alone(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, ["base"])
    co = repo / "custodes"
    shutil.copytree(REPO / "tools" / "hooks", co / "tools" / "hooks", ignore=shutil.ignore_patterns("*_sabotage_tmp*"))
    shutil.copy(REPO / "tools" / "install_hooks.sh", co / "tools" / "install_hooks.sh")
    hooks = repo / ".git" / "hooks"
    assert not (hooks / "commit-msg").exists()                        # nothing installed by itself
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    r = subprocess.run(["bash", str(co / "tools" / "install_hooks.sh")], capture_output=True, text=True, env=env,
                       check=False, timeout=60)
    assert r.returncode == 0, r.stderr
    assert str(co / "tools" / "hooks" / "commit-msg") in (hooks / "commit-msg").read_text(encoding="utf-8")
    (hooks / "commit-msg").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    r2 = subprocess.run(["bash", str(co / "tools" / "install_hooks.sh")], capture_output=True, text=True, env=env,
                        check=False, timeout=60)
    assert r2.returncode == 1 and "not ours" in r2.stderr


# ----------------------------------------------------------------------------------------------- report

def test_report_has_the_lifecycle_section() -> None:
    a, b, c = new(), new(), new(cause="c", prevention="p")
    incidents.resolve(a, fix="f", refs=["abc1234"])
    incidents.verify(c, evidence="test_c")
    text = incidents.report(incidents.read(log())[0], None, lines())
    sec = text.split("## 8. Resolution lifecycle")[1]
    assert "incidents: 3 total, 1 open, 1 fixed, 0 verified, 1 closed." in sec
    assert f"| {a} | E-RES | fixed |" in sec and f"| {b} | E-RES | open |" in sec and c not in sec
    assert "Detection-to-fix lag over 1 fixed incident(s)" in sec
    assert "—" not in text and " you" not in text.lower()
    for _ in range(7):
        new()
    saved = incidents.reports_dir(log()) / "report-0010.md"
    assert "## 8. Resolution lifecycle" in saved.read_text(encoding="utf-8")   # the tenth incident's report


# ----------------------------------------------------------------------------------------------- sabotage

SABOTAGES = {   # name -> (original, sabotaged, a test that must fail on the sabotaged copy); all in incidents.py
    "sync_ignores_trailers": (
        "        ids = trailer_ids(body)\n", "        ids: list[str] = []\n",
        "test_sync_writes_one_fixed_line_per_incident_and_commit_and_is_idempotent"),
    "verification_ignores_the_step": (
        '                elif step in passed and step not in err and lc.status in ("open", "fixed", "reopened"):',
        '                elif passed and step not in err and lc.status in ("open", "fixed", "reopened"):',
        "test_verification_needs_a_pass_of_the_same_step"),
    "reopen_rule_dropped": (
        '                if step in err and lc.status in ("verified", "closed"):',
        '                if False and step in err and lc.status in ("verified", "closed"):',
        "test_an_error_after_verification_reopens"),
    "status_ignores_event_order": (
        "    for line in lines:\n        iid = str(line.get(\"id\", \"\"))\n",
        "    for line in sorted(lines, key=lambda x: str(x.get(\"event\", \"\"))):\n"
        "        iid = str(line.get(\"id\", \"\"))\n",
        "test_non_commuting_pairs_give_the_specified_state_in_each_order"),
}


def run_test(py: Path, test: str) -> int:
    env = dict(os.environ, CUSTODES_SABOTAGE_PY=str(py), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                        f"{Path(__file__).resolve()}::{test}"], cwd=REPO, env=env, capture_output=True, text=True,
                       check=False, timeout=300)
    return r.returncode


@pytest.mark.parametrize("name", sorted(SABOTAGES))
def test_sabotage_is_caught(tmp_path: Path, name: str) -> None:
    old, new_text, test = SABOTAGES[name]
    top = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(REPO / "python" / "custodes_cert", top / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    try:
        assert run_test(top, test) == 0                               # control: the copy as shipped passes
        src = top / "custodes_cert" / "incidents.py"
        text = src.read_text(encoding="utf-8")
        assert text.count(old) == 1
        src.write_text(text.replace(old, new_text), encoding="utf-8")
        assert run_test(top, test) == 1                               # sabotaged: the test fails, caught
    finally:
        shutil.rmtree(top)
    assert not top.exists()
