"""The disk hold (owner, 19 Dec 2026): before any run, every filesystem the run writes to must have free at least the
run's declared need plus a reserve, else the run is held ("HOLD: insufficient disk", exit 2) before any step starts.
The preflight check (python/custodes_cert/preflight.py, check_disk_hold), the runner's refusal, the steps.toml
field disk_gb, and the same check in tools/timed.sh (--disk GB, a fake df first on PATH)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import runner  # noqa: E402

TIMED = REPO / "tools" / "timed.sh"
GB = 10**9


class Usage(NamedTuple):
    total: int
    used: int
    free: int


def short_disk(monkeypatch: pytest.MonkeyPatch, free_gb: float) -> None:
    """shutil.disk_usage (which the preflight calls) reports free_gb free on every path."""
    def usage(_p: object) -> Usage:
        return Usage(10**13, 0, int(free_gb * GB))
    monkeypatch.setattr(shutil, "disk_usage", usage)


# --------------------------------------------------------------------------------------- the preflight check

def test_pass_when_room(tmp_path: Path) -> None:
    c = pf.Check("disk")
    pf.check_disk_hold(c, [(tmp_path, "checkout"), (tmp_path / "missing" / "rep", "report folder")], 0.001, 0.0)
    assert c.ok, c.findings
    assert len(c.notes) == 1   # one filesystem, counted once


def test_hold_names_path_free_and_needed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    short_disk(monkeypatch, 5)
    c = pf.Check("disk")
    pf.check_disk_hold(c, [(tmp_path, "checkout")], 10.0, 50.0)
    assert len(c.findings) == 1
    f = c.findings[0]
    assert f.startswith("HOLD: insufficient disk: ") and f.startswith(pf.R_HOLD)
    assert str(tmp_path) in f and "5.0 GB free" in f and "60.0 GB needed" in f, f


def test_reserve_default_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert pf.disk_reserve_gb({}) == pf.DISK_RESERVE_GB == 50.0
    assert pf.disk_reserve_gb({"CUSTODES_DISK_RESERVE_GB": "2"}) == 2.0
    with pytest.raises(ValueError):
        pf.disk_reserve_gb({"CUSTODES_DISK_RESERVE_GB": "-1"})
    with pytest.raises(ValueError):
        pf.disk_reserve_gb({"CUSTODES_DISK_RESERVE_GB": "lots"})
    short_disk(monkeypatch, 5)
    plan = pf.RunPlan(root=tmp_path, steps=[pf.StepPlan("s", ("true",), 60, 1.0)], cache_dir=tmp_path)
    held = pf.general_checks(plan)[0]
    assert held.name == "disk" and held.findings and held.findings[0].startswith(pf.R_HOLD)
    plan.env = dict(os.environ, CUSTODES_DISK_RESERVE_GB="2")
    assert pf.general_checks(plan)[0].ok   # 5 GB free covers 1 GB declared + 2 GB reserve


def test_need_is_the_selected_steps_sum() -> None:
    steps = [pf.StepPlan("a", ("x",), 1, 20.0), pf.StepPlan("b", ("x",), 1), pf.StepPlan("c", ("x",), 1, 0.0)]
    assert pf.disk_need_gb(steps) == 20.0 + pf.STEP_DISK_DEFAULT_GB


def test_steps_toml_declares_the_heavy_writers() -> None:
    reg = runner.load_registry(REPO)
    declared = {s.id: s.disk_gb for s in reg.steps if s.disk_gb is not None}
    assert set(declared) == {"mutmut", "g3", "selftest_advanced", "pytest_lean", "sandboxbuild",
                             "beartype_part1", "beartype_part2", "beartype_part3", "beartype_part4",
                             "beartype_part5", "beartype_part6"}, declared   # F2: the suite's parts
    assert all(v > pf.STEP_DISK_DEFAULT_GB for v in declared.values())


def test_registry_rejects_a_bad_disk_gb(tmp_path: Path) -> None:
    root = co(tmp_path, step("s", "pass", "disk_gb = -3"))
    with pytest.raises(runner.ConfigError, match="disk_gb"):
        runner.load_registry(root)


# ----------------------------------------------------------------------------------------- the runner refuses

HEAD = ('schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
        'setup = "x"\n\n')


def step(sid: str, code: str, extra: str = "") -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "d"\ncommand = {cmd}\n'
            f'needs = ["python"]\nest_s = 1\ninterpreter = "venv"\ntimeout_s = 60\n{extra}\n')


def co(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


PRE = step("preflight", "pass", "run_first = true")
WRITER = step("writer", "import pathlib; pathlib.Path('ran').write_text('x')", "disk_gb = 1")


def test_runner_holds_before_any_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """A step declaring disk_gb brings in the preflight; too little room: exit 2, HOLD first, nothing ran."""
    monkeypatch.setenv("CUSTODES_INCIDENTS", "off")
    short_disk(monkeypatch, 5)
    root = co(tmp_path, PRE + WRITER)
    rc = runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), "--steps", "writer"])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("HOLD: insufficient disk: "), err[:400]
    assert not (root / "ran").exists() and not (root / "rep" / "report.json").exists()


def test_runner_passes_with_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[pf.RunPlan] = []

    def fake(p: pf.RunPlan) -> list[pf.Check]:
        seen.append(p)
        c = pf.Check("disk")
        pf.check_disk_hold(c, pf.disk_paths(p, p.report_dir or p.root), pf.disk_need_gb(p.steps), 0.0)
        return [c]
    monkeypatch.setattr(pf, "general_checks", fake)
    root = co(tmp_path, PRE + WRITER)
    assert runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), "--steps", "writer"]) == 0
    assert len(seen) == 1 and [s.disk_gb for s in seen[0].steps] == [1.0]
    assert (root / "ran").exists()


# ------------------------------------------------------------------------------------------------- timed.sh

def fake_df(tmp: Path, avail_kb: int) -> dict[str, str]:
    b = tmp / "fakebin"
    b.mkdir()
    df = b / "df"
    df.write_text("#!/bin/sh\necho 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
                  f"echo 'fakefs 999999999 1 {avail_kb} 1% /'\n", encoding="utf-8")
    df.chmod(0o755)
    env = dict(os.environ, PATH=f"{b}{os.pathsep}{os.environ.get('PATH', '')}", CUSTODES_INCIDENTS="off",
               CUSTODES_TIMINGS=str(tmp / "ledger.jsonl"), CUSTODES_BUDGET_NOCAP="1")
    env.pop("CUSTODES_DISK_RESERVE_GB", None)
    return env


def timed(tmp: Path, env: dict[str, str], *opts: str) -> subprocess.CompletedProcess[str]:
    marker = tmp / "marker"
    return subprocess.run(["bash", str(TIMED), "test-disk-hold", *opts, "--", "touch", str(marker)], cwd=tmp,
                          capture_output=True, text=True, env=env, timeout=120, check=False)


def test_timed_holds_with_a_full_disk(tmp_path: Path) -> None:
    env = fake_df(tmp_path, 1024)   # 1 MB free
    r = timed(tmp_path, env, "--disk", "1")
    assert r.returncode == 2, (r.stdout, r.stderr)
    first = r.stderr.splitlines()[0]
    assert first.startswith("HOLD: insufficient disk: ") and "GB free" in first and "51.0 GB needed" in first, first
    assert not (tmp_path / "marker").exists() and not (tmp_path / "ledger.jsonl").exists()


@pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="timed.sh needs /usr/bin/time")
def test_timed_runs_with_room_and_honors_the_reserve_override(tmp_path: Path) -> None:
    env = fake_df(tmp_path, 5 * GB // 1024)   # 5 GB free
    held = timed(tmp_path, env, "--disk", "1")
    assert held.returncode == 2 and "HOLD: insufficient disk" in held.stderr
    env["CUSTODES_DISK_RESERVE_GB"] = "2"
    r = timed(tmp_path, env, "--disk", "1")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert (tmp_path / "marker").exists() and "HOLD" not in r.stderr


def test_timed_rejects_a_malformed_disk(tmp_path: Path) -> None:
    env = fake_df(tmp_path, 10**12)
    r = timed(tmp_path, env, "--disk", "ten")
    assert r.returncode == 2 and "must be non-negative numbers" in r.stderr
    assert not (tmp_path / "marker").exists()
