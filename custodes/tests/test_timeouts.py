"""Declared timeouts (v0.1.8.1 step 8, item A3): every step of steps.toml declares timeout_s, the preflight refuses
a step without one, and the runner stops a step past its limit with every process it started, as ERROR with the
named reason `timeout after N s`. Then the sabotage of each part must be caught by G0 on the TIMEOUT cases."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import runner  # noqa: E402

FIXTURES = REPO / "gates" / "fixtures" / "timeout"
HEAD = ('schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
        'setup = "x"\n\n')
SPAWN = ("import os, subprocess, sys, time\n"
         "pids = [os.getpid()]\n"
         "pids.append(subprocess.Popen(['sleep', '120']).pid)\n"
         "pids.append(subprocess.Popen(['sleep', '120'], start_new_session=True).pid)\n"
         "o = subprocess.run([sys.executable, '-c', \"import subprocess; p = subprocess.Popen(['sleep', '120'], "
         "start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid)\"], "
         "capture_output=True, text=True, check=True)\n"
         "pids.append(int(o.stdout.split()[0]))\n"
         "open(sys.argv[1], 'w').write(' '.join(map(str, pids)))\n"
         "time.sleep(120)\n")


def step(sid: str, argv: list[str], extra: str = "") -> str:
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "d"\n'
            f'command = {json.dumps(argv)}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n{extra}\n')


def co(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


# ------------------------------------------------------------------------------------------------ registry

def test_every_step_of_the_registry_declares_its_timeout() -> None:
    reg = runner.load_registry(REPO)
    lacking = [s.id for s in reg.steps if s.timeout_s is None]
    assert not lacking, f"steps without timeout_s: {lacking}"
    assert all(s.timeout_s is not None and s.timeout_s >= 300 for s in reg.steps)   # the stated floor


def test_preflight_requires_an_own_timeout_by_default() -> None:
    c = pf.Check("timeouts")
    pf.check_timeouts(c, [pf.StepPlan("a", ("true",), 60), pf.StepPlan("b", ("true",), None)], 3600)
    assert c.findings == [f"{pf.R_TIMEOUT}: 1 step(s) declare no timeout_s: b"]


def test_preflight_cli_reads_the_registry_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    """Check 6 of the CLI reads timeout_s of every step in steps.toml (the other checks stubbed out)."""
    real = pf.general_checks

    def only_timeouts(p: pf.RunPlan) -> list[pf.Check]:
        return [c for c in real(p) if c.name == "timeouts"]
    monkeypatch.setattr(pf, "general_checks", only_timeouts)
    root = co(tmp_path, step("a", ["true"], "timeout_s = 60") + step("b", ["true"]))
    assert pf.main(["--root", str(root), "--no-lock", "--timeout-s", "3600"]) == 2
    assert f"{pf.R_TIMEOUT}: 1 step(s) declare no timeout_s: b" in capsys.readouterr().out
    (root / "steps.toml").write_text(HEAD + step("a", ["true"], "timeout_s = 60"), encoding="utf-8")
    assert pf.main(["--root", str(root), "--no-lock"]) == 0


# ------------------------------------------------------------------------------------------------- runner

@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc (Linux)")
def test_timeout_stops_every_process_the_step_started(tmp_path: Path) -> None:
    root = co(tmp_path, step("hang", ["{python}", "-c", SPAWN, "{root}/pids.txt"], "timeout_s = 2")
              + step("after", ["{python}", "-c", "print('after')"], "timeout_s = 60"))
    t0 = time.monotonic()
    rep = runner.run(runner.load_registry(root), runner.RunConfig(jobs=1, report_dir=root / "rep"), root)
    took = time.monotonic() - t0
    pids = [int(x) for x in (root / "pids.txt").read_text().split()]
    try:
        st = {o.step: o for o in rep.outcomes}
        assert st["hang"].status == "ERROR" and st["hang"].summary == "timeout after 2 s", st["hang"]
        assert st["after"].status == "PASS", st["after"]          # the run goes on
        assert took < 20, took                                       # and never hangs
        deadline = time.monotonic() + 3
        while any(alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert len(pids) == 4 and not [p for p in pids if alive(p)]
    finally:
        for p in pids:
            if alive(p):
                os.kill(p, 9)


# ----------------------------------------------------------------------------------------------- sabotage

SABOTAGE = {   # name -> (file, original text, sabotaged text, the TIMEOUT case that must catch it)
    "no_sweep": ("runner.py", "others = _step_processes(p.pid, token)", "others: list[int] = []",
                 "fail_children_past_limit"),
    "no_deadline": ("runner.py", "elif time.monotonic() > deadline:", "elif False:", "fail_sleep_past_limit"),
    "reason_renamed": ("runner.py", 'TIMEOUT_REASON = "timeout after"', 'TIMEOUT_REASON = "timed out after"',
                       "fail_sleep_past_limit"),
    "run_limit_suffices": ("preflight.py", "REQUIRE_OWN_TIMEOUT = True", "REQUIRE_OWN_TIMEOUT = False",
                           "fail_no_declared_timeout"),
}


def sabotaged_tree(tmp: Path, name: str | None, fail_case: str) -> Path:
    """The gate code and the package copied under custodes_sabotage_tmp, with one sabotage applied (None: the
    unaltered control), and a fixture folder of the planted case plus one pass case."""
    top = tmp / "custodes_sabotage_tmp"
    (top / "gates").mkdir(parents=True)
    for f in ("__init__.py", "common.py", "g0_meta.py", "timeout_check.py"):
        if (REPO / "gates" / f).exists():
            shutil.copy(REPO / "gates" / f, top / "gates" / f)
    shutil.copytree(REPO / "python" / "custodes_cert", top / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    if name is not None:
        f, old, new, _ = SABOTAGE[name]
        p = top / "python" / "custodes_cert" / f
        src = p.read_text(encoding="utf-8")
        assert src.count(old) == 1, old
        p.write_text(src.replace(old, new), encoding="utf-8")
    for case in (fail_case, "pass_preflight_declared"):
        shutil.copytree(FIXTURES / case, top / "gates" / "fixtures" / "timeout" / case)
    (top / "gates" / "gates.toml").write_text(
        '[[gate]]\nid = "TIMEOUT"\nscript = "timeout_check.py"\nfixtures = "fixtures/timeout"\n'
        'arg = "--case"\ncase_file = "case.toml"\n', encoding="utf-8")
    return top


def g0(top: Path) -> subprocess.CompletedProcess[str]:
    env = pf.run_env()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, str(top / "gates" / "g0_meta.py"), "--gates",
                           str(top / "gates" / "gates.toml")], capture_output=True, text=True, timeout=600,
                          env=env, check=False)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc (Linux)")
@pytest.mark.parametrize("name", sorted(SABOTAGE))
def test_sabotage_of_each_part_is_caught_by_g0(name: str, tmp_path: Path) -> None:
    fail_case = SABOTAGE[name][3]
    control = g0(sabotaged_tree(tmp_path / "control", None, fail_case))
    assert control.returncode == 0, control.stdout[-800:]
    top = sabotaged_tree(tmp_path / "sabotaged", name, fail_case)
    try:
        r = g0(top)
        assert r.returncode == 1, r.stdout[-800:]
        assert f"TIMEOUT fixture {fail_case}:" in r.stdout, r.stdout[-800:]
    finally:
        shutil.rmtree(top)
