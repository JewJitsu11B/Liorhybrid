"""The incident log (A5, v0.1.8.1 step 16): python/custodes_cert/incidents.py, its automatic capture in the runner
and tools/timed.sh, and the report.

Process errors only: a FAIL verdict is never logged, a TIMEOUT is. Every test writes to its own log (the autouse
fixture of conftest.py sets CUSTODES_INCIDENTS), never to ~/.cache/custodes/incidents. Sabotages: the report
dropping a category from its counts, and the runner logging a FAIL, are each caught by these tests run on a
sabotaged copy of the package."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CUSTODES_SABOTAGE_PY") or str(REPO / "python"))
from custodes_cert import incidents, runner  # noqa: E402

TIMED = REPO / "tools" / "timed.sh"
HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def log() -> Path:
    return Path(os.environ["CUSTODES_INCIDENTS"])


def logged() -> list[dict[str, object]]:
    entries, bad = incidents.read(log())
    assert bad == []
    return entries


# ------------------------------------------------------------------------------------------ schema, add

def test_the_log_is_private_to_the_test() -> None:
    assert not log().resolve().is_relative_to(Path.home() / ".cache" / "custodes")


def test_schema_accepts_the_existing_format_and_refuses_bad_entries() -> None:
    good = {"schema": "custodes.incident/1", "id": "INC-20261217-07", "phase": "build", "category": "E-RES",
            "what": "IC 7 Lean build waited for memory.", "cause": "c", "fix": "f", "prevention": "p",
            "time_lost_s": 1172, "reporter": "integrating session"}   # the shape of the lines already in the log
    assert incidents.problems(good) == []
    assert incidents.problems({**good, "time_lost_s": None}) == []
    for change, why in (({"category": "E-NOPE"}, "category"), ({"phase": "lunch"}, "phase"),
                        ({"id": "INC-1"}, "id"), ({"what": " "}, "what is empty"),
                        ({"schema": "custodes.incident/2"}, "schema"), ({"colour": "red"}, "unknown key"),
                        ({"time_lost_s": -1}, "time_lost_s"), ({"recurs": "INC-20261217-01"}, "recurs")):
        assert any(why in p for p in incidents.problems({**good, **change})), change
    no_what = {k: v for k, v in good.items() if k != "what"}
    assert incidents.problems(no_what) == ["lacks 'what'"]


def test_add_numbers_by_day_and_refuses_duplicates_and_bad_fields() -> None:
    a = incidents.add({"phase": "gate", "category": "E-RES", "what": "one"})
    b = incidents.add({"phase": "gate", "category": "E-ENV", "what": "two"})
    day = str(a["id"])[4:12]
    assert (a["id"], b["id"]) == (f"INC-{day}-01", f"INC-{day}-02")
    assert str(a["time"]).endswith("+00:00")                     # stored in UTC, with its marker
    with pytest.raises(incidents.IncidentError, match="already in the log"):
        incidents.add({"id": a["id"], "phase": "gate", "category": "E-RES", "what": "again"})
    with pytest.raises(incidents.IncidentError, match="category"):
        incidents.add({"phase": "gate", "category": "E-XX", "what": "bad"})
    assert [e["id"] for e in logged()] == [a["id"], b["id"]]


def test_safe_add_never_raises() -> None:
    blocked = log().parent / "a_file"
    blocked.write_text("x")
    assert incidents.safe_add({"phase": "gate", "category": "E-RES", "what": "w"}, blocked / "log.jsonl") is None
    assert incidents.safe_add({"phase": "nope", "category": "E-RES", "what": "w"}) is None


def test_off_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_INCIDENTS", "off")
    assert incidents.capture(source="t", phase="gate", what="timeout after 1 s") is None
    assert not Path("off").exists()


# ----------------------------------------------------------------------------------------------- report

def entries_for_report() -> list[dict[str, object]]:
    cats = ["E-RES", "E-RES", "E-ENV", "E-LAUNCH", "E-RULE", "E-SEM", "E-RES"]
    return [{"schema": incidents.SCHEMA, "id": f"INC-20261218-{i + 1:02d}", "phase": "gate" if i % 2 else "build",
             "category": c, "what": f"w{i}", "cause": "" if i == 6 else "c",
             "prevention": "a test" if i == 0 else "", "time_lost_s": 10 * i,
             "time": "2026-12-18T10:00:00-07:00", "detected": f"2026-12-18T10:0{i}:00-07:00"} for i, c in
            enumerate(cats)]


def test_report_groups_by_class_and_counts_every_incident() -> None:
    es = entries_for_report()
    c = incidents.counts(es)
    assert set(c["category"]) == set(incidents.CATEGORIES) and set(c["phase"]) == set(incidents.PHASES)
    assert sum(c["category"].values()) == len(es) == sum(c["phase"].values())
    assert c["category"]["E-RES"] == 3 and c["category"]["E-DOC"] == 0 and c["phase"]["build"] == 4
    text = incidents.report(es, None)
    for k in incidents.CATEGORIES:
        assert f"| {k} |" in text, k
    assert "| E-RES | resources: memory caps, disk, timeouts | 3 | first report |" in text
    assert "Total: 7." in text
    assert "- E-RES: INC-20261218-02 after the prevention recorded with INC-20261218-01" in text
    assert "INC-20261218-07" in text.split("## 7.")[1]               # a draft: no cause
    assert "- E-RES: 70 s" in text                                   # cost: 0 + 10 + 60
    assert "—" not in text and " you" not in text.lower()
    later = incidents.report(es + [dict(es[0], id="INC-20261218-08")], c)
    assert "| E-RES | resources: memory caps, disk, timeouts | 4 | +1 |" in later


def test_report_every_ten_incidents_and_on_demand(capsys: pytest.CaptureFixture[str]) -> None:
    for i in range(9):
        incidents.add({"phase": "gate", "category": "E-ENV", "what": f"n{i}"})
    reports = incidents.reports_dir(log())
    assert not reports.exists() or not list(reports.glob("report-*.md"))
    incidents.add({"phase": "gate", "category": "E-RES", "what": "tenth"})
    assert [p.name for p in reports.glob("report-*.md")] == ["report-0010.md"]
    assert "Total: 10." in (reports / "report-0010.md").read_text(encoding="utf-8")
    assert incidents.main(["report"]) == 0
    assert "| E-RES | resources: memory caps, disk, timeouts | 1 | +0 |" in capsys.readouterr().out


def test_seed_imports_the_plan_and_the_owed_entry_once() -> None:
    added = incidents.seed()
    assert added[:7] == ["INC-20261216-01"] + [f"INC-20261217-0{i}" for i in range(1, 7)]
    assert added[7] == "INC-20261217-07" and len(added) == 8         # the owed entry: next free number
    es = logged()
    owed = es[-1]
    assert incidents.OWED_KEY in str(owed["what"]) and owed["draft"] is True and owed["category"] == "E-LAUNCH"
    assert incidents.seed() == []                                     # idempotent
    assert incidents.main(["check"]) == 0


def test_seed_keeps_numbers_already_used() -> None:
    incidents.add({"id": "INC-20261217-07", "phase": "build", "category": "E-RES", "what": "already logged"})
    incidents.add({"id": "INC-20261217-19", "phase": "release", "category": "E-SEM", "what": "already logged"})
    added = incidents.seed()
    assert added[-1] == "INC-20261217-20" and len(added) == 8


# -------------------------------------------------------------------------------------- the runner

def step(sid: str, code: str, timeout_s: int = 1) -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "test step {sid}"\n'
            f'command = {cmd}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\ntimeout_s = {timeout_s}\n\n')


def run_steps(tmp: Path, body: str, **cfg: object) -> runner.RunReport:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    reg = runner.load_registry(root)
    return runner.run(reg, runner.RunConfig(jobs=2, report_dir=root / "rep", **cfg), root)  # type: ignore[arg-type]


def test_fail_verdict_is_not_an_incident(tmp_path: Path) -> None:
    rep = run_steps(tmp_path, step("verdict", "import sys; sys.exit(1)") + step("ok", "pass"))
    assert {o.step: o.status for o in rep.outcomes} == {"verdict": "FAIL", "ok": "PASS"}
    assert logged() == []


def test_timeout_is_an_incident(tmp_path: Path) -> None:
    # The verdict step has a generous limit: with a 1 s limit it also timed out when the interpreter started slowly
    # under load (smoke lane run 2, 19 Dec 2026), a second incident that this test does not expect.
    rep = run_steps(tmp_path, step("slow", "import time; time.sleep(30)")
                    + step("verdict", "import sys; sys.exit(1)", timeout_s=60))
    assert rep.exit_code == 1
    [inc] = logged()
    assert inc["category"] == "E-RES" and inc["step"] == "slow" and inc["draft"] is True
    assert str(inc["what"]).startswith("step slow TIMEOUT: timeout after 1 s")
    assert inc["source"] == "runner" and inc["cause"] == "" and inc["phase"] == "gate"
    assert "incident log" in rep.report_md.read_text(encoding="utf-8")


def test_killed_and_crashed_steps_are_incidents_cancel_is_not(tmp_path: Path) -> None:
    body = step("killed", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)") + \
        step("crashed", "import sys; sys.exit(2)")
    run_steps(tmp_path, body)
    got = {str(e["step"]): e for e in logged()}
    assert got["killed"]["category"] == "E-RES" and "killed by signal 9" in str(got["killed"]["what"])
    assert got["crashed"]["what"] == "step crashed ERROR: exit code 2" and got["crashed"]["exit_code"] == 2
    import threading
    cancel = threading.Event()
    cancel.set()
    root = tmp_path / "c2"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + step("never", "pass"), encoding="utf-8")
    runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root, cancel=cancel)
    assert len(logged()) == 2


def test_planted_fault_runs_record_nothing(tmp_path: Path) -> None:
    run_steps(tmp_path, step("slow", "import time; time.sleep(30)"), incidents=False)
    assert logged() == []


def test_a_ledger_failure_never_changes_the_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    blocked = tmp_path / "a_file"
    blocked.write_text("x")
    monkeypatch.setenv("CUSTODES_INCIDENTS", str(blocked / "incidents.jsonl"))
    rep = run_steps(tmp_path, step("slow", "import time; time.sleep(30)") + step("ok", "pass"))
    assert rep.exit_code == 1 and {o.step: o.status for o in rep.outcomes}["slow"] == "ERROR"
    assert "incident log: not recorded" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------- timed.sh

needs_time = pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="needs /usr/bin/time")


def timed(tmp: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CUSTODES_PYTHON": sys.executable, "CUSTODES_TIMINGS": str(tmp / "t.jsonl"),
           "CUSTODES_BUDGET_DIR": str(tmp / "b"), "CUSTODES_HEAVY_LOCK": str(tmp / "h.lock"),
           "CUSTODES_POOL_GB": "4", "CUSTODES_BUDGET_NOCAP": "1", "CUSTODES_BUDGET_POLL": "0.05"}
    return subprocess.run(["bash", str(TIMED), *args], capture_output=True, text=True, env=env, check=False,
                          timeout=120)


@needs_time
def test_timed_command_results_are_not_incidents(tmp_path: Path) -> None:
    for code in (0, 1, 2, 3):
        assert timed(tmp_path, "res", "--", "sh", "-c", f"exit {code}").returncode == code
    assert logged() == []


@needs_time
def test_timed_killed_and_unrunnable_commands_are_incidents(tmp_path: Path) -> None:
    r = timed(tmp_path, "kil", "--", "sh", "-c", "kill -9 $$")
    assert r.returncode == 137, r.stderr
    r2 = timed(tmp_path, "nf", "--", "no-such-command-xyz")
    assert r2.returncode == 127, r2.stderr
    got = {str(e["step"]): e for e in logged()}
    assert got["kil"]["category"] == "E-RES" and "killed by signal 9 (exit 137)" in str(got["kil"]["what"])
    assert got["nf"]["category"] == "E-LAUNCH" and got["nf"]["exit_code"] == 127
    assert all(e["source"] == "timed.sh" and e["draft"] is True for e in got.values())


@needs_time
def test_timed_budget_refusal_and_usage_errors_are_incidents(tmp_path: Path) -> None:
    r = timed(tmp_path, "big", "--budget", "64", "--", "true")    # 64 GB from a 4 GB pool: refused
    assert r.returncode == 2   # membudget's named refusal, never the exit code of a command FAIL
    r2 = timed(tmp_path, "use", "--bogus", "--", "true")
    assert r2.returncode == 2
    got = {str(e["step"]): e for e in logged()}
    assert got["big"]["category"] == "E-RES" and "not granted" in str(got["big"]["what"])
    assert got["use"]["category"] == "E-LAUNCH" and "unknown option --bogus" in str(got["use"]["what"])


@needs_time
def test_timed_incident_failure_never_changes_the_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = tmp_path / "a_file"
    blocked.write_text("x")
    monkeypatch.setenv("CUSTODES_INCIDENTS", str(blocked / "incidents.jsonl"))
    assert timed(tmp_path, "kil", "--", "sh", "-c", "kill -9 $$").returncode == 137
    assert timed(tmp_path, "use", "--bogus", "--", "true").returncode == 2


def test_tools_wrapper_runs_the_cli(tmp_path: Path) -> None:
    r = subprocess.run([sys.executable, str(REPO / "tools" / "incidents.py"), "check"], capture_output=True,
                       text=True, check=False, env=dict(os.environ), timeout=60)
    assert r.returncode == 0 and r.stdout.startswith("OK: 0 incident(s)"), r.stdout + r.stderr


# ----------------------------------------------------------------------------------------------- sabotage

SABOTAGES = {   # name -> (file, original, sabotaged, a test that must fail on the sabotaged copy)
    "report_drops_a_category": (
        "incidents.py", '    return {"category": {c: cat.get(c, 0) for c in CATEGORIES},',
        '    return {"category": {c: cat.get(c, 0) for c in CATEGORIES if c != "E-RES"},',
        "test_report_groups_by_class_and_counts_every_incident"),
    "runner_logs_a_fail": (
        "runner.py", '    return (o.status == "ERROR" or o.fault or bool(o.undecided)) and not o.summary.startswith("cancelled")',
        '    return (o.status in ("ERROR", "FAIL") or o.fault or bool(o.undecided)) and not o.summary.startswith("cancelled")',
        "test_fail_verdict_is_not_an_incident"),
    "runner_drops_timeouts": (
        "runner.py", '        elif said.startswith(TIMEOUT_REASON):\n',
        '        elif said.startswith(TIMEOUT_REASON):\n            continue\n',
        "test_timeout_is_an_incident"),
}


def run_test(py: Path, test: str) -> int:
    env = dict(os.environ, CUSTODES_SABOTAGE_PY=str(py), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                        f"{Path(__file__).resolve()}::{test}"], cwd=REPO, env=env, capture_output=True, text=True,
                       check=False, timeout=300)
    return r.returncode


@pytest.mark.parametrize("name", sorted(SABOTAGES))
def test_sabotage_is_caught(tmp_path: Path, name: str) -> None:
    fname, old, new, test = SABOTAGES[name]
    top = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(REPO / "python" / "custodes_cert", top / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    try:
        assert run_test(top, test) == 0                               # control: the copy as shipped passes
        src = top / "custodes_cert" / fname
        text = src.read_text(encoding="utf-8")
        assert text.count(old) == 1
        src.write_text(text.replace(old, new), encoding="utf-8")
        assert run_test(top, test) == 1                               # sabotaged: the test fails, caught
    finally:
        shutil.rmtree(top)
    assert not top.exists()
