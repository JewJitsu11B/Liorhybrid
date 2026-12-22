"""No serial tail (v0.1.8.2): a battery takes about as long as its longest chain of steps, not that plus a queue of
exclusive steps run one after another.

What made the tail, and what replaces it:
  * the suite ran twice (pytest_scripts, then beartype alone after it): it now runs once, in the beartype step, and
    pytest_scripts reports that run's counts (tools/pytest_verdict.py);
  * suites running side by side wrote the same sabotage copies: every copy now carries its run's tag
    (tools/sabotage_tmp.py), and a check that its copies are gone looks only for its own;
  * pytest_lean, docstats and attacks were exclusive: pytest_lean now runs beside the rest, admitted by its declared
    memory (mem_gb); docstats and attacks wait only for the steps whose output they read (`after`);
  * the main steps start longest estimate first, so the long ones take the first slots.

Every new check has a sabotage that must make its test fail (copies named with this run's tag, deleted after)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def step(sid: str, sleep: float, est: int = 1, extra: str = "") -> str:
    cmd = json.dumps(["{python}", "-c", f"import time; time.sleep({sleep})"])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "test step {sid}"\n'
            f"command = {cmd}\nneeds = [\"python\"]\nest_s = {est}\ninterpreter = \"venv\"\n{extra}\n")


def checkout(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def events(mod: ModuleType, root: Path, jobs: int) -> list[tuple[str, str]]:
    """(kind, step) of every start and end, in the order they happened, running `root` with `mod`'s runner."""
    order: list[tuple[str, str]] = []
    lock = threading.Lock()

    def on_event(ev: dict[str, object]) -> None:
        if ev.get("kind") in ("start", "end"):
            with lock:
                order.append((str(ev.get("kind")), str(ev.get("step"))))
    rep = mod.run(mod.load_registry(root), mod.RunConfig(jobs=jobs, report_dir=root / "rep"), root, on_event=on_event)
    assert rep.exit_code == 0
    return order


Make = Callable[[str, str], ModuleType]


@pytest.fixture
def sabotaged_runner(tmp_path: Path) -> Iterator[Make]:
    """A factory: runner.py copied to tmp_path under this run's tag with one replacement, loaded, and removed
    with its module afterwards."""
    made: list[tuple[Path, str]] = []
    src = Path(runner.__file__)

    def make(old: str, new: str) -> ModuleType:
        text = src.read_text(encoding="utf-8")
        assert text.count(old) == 1, old
        stem = f"runner_{SBT}_sabotage_tmp_{len(made)}"
        name = f"custodes_cert.{stem}"
        copy = tmp_path / f"{stem}.py"
        copy.write_text(sbt.stub(text.replace(old, new), src), encoding="utf-8", newline="\n")
        made.append((copy, name))
        spec = importlib.util.spec_from_file_location(name, copy)
        assert spec is not None and spec.loader is not None
        mod = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    yield make
    for copy, mod in made:
        copy.unlink(missing_ok=True)
        sys.modules.pop(mod, None)
    assert not any(c.exists() for c, _ in made)


# ------------------------------------------------------------------------------------ the shipped registry

def test_shipped_registry_has_no_exclusive_step_and_declares_its_waits() -> None:
    reg = runner.load_registry(REPO)
    assert [s.id for s in reg.steps if s.exclusive] == []
    by = {s.id: s for s in reg.steps}
    assert by["pytest_scripts"].after == ("beartype",)
    assert by["pytest_scripts"].command == ["{python}", "tools/pytest_verdict.py", "--from",
                                            "{results}/beartype.result.json"]
    assert set(by["docstats"].after) == {"selftest", "g1"}
    assert by["attacks"].after == ("g3", "g4")
    assert by["pytest_lean"].mem_gb == 8
    assert by["crosshair"].threads == 6   # tools/crosshair.toml jobs = 6 (F4)
    assert "tools/sabotage_tmp.py" in (by["beartype"].scope or {}).get("paths", [])


# ------------------------------------------------------------------------------------ scheduling

def test_longest_first_and_after_waits(tmp_path: Path) -> None:
    """File order short, dep, long; one slot. Longest estimate starts first, and dep (after = long) only after long
    has ended, though it is listed before it."""
    body = step("short", 0.1) + step("dep", 0.1, extra='after = ["long"]') + step("long", 0.4, est=50)
    order = events(runner, checkout(tmp_path, body), jobs=1)
    starts = [s for k, s in order if k == "start"]
    assert starts == ["long", "short", "dep"], order
    assert order.index(("end", "long")) < order.index(("start", "dep"))


def test_after_waits_with_free_slots(tmp_path: Path, sabotaged_runner: Make) -> None:
    """Four slots: dep still waits for long. Sabotage: the scheduler ignores `after`; dep then starts at once."""
    body = step("long", 0.5, est=50) + step("dep", 0.1, extra='after = ["long"]')
    root = checkout(tmp_path, body)
    order = events(runner, root, jobs=4)
    assert order.index(("end", "long")) < order.index(("start", "dep")), order
    make = sabotaged_runner
    bad = make("if all(a in done or a not in ids for a in s.after) and fits(s):", "if fits(s):")
    (root / "rep").rename(root / "rep0")
    order = events(bad, root, jobs=4)
    assert order.index(("start", "dep")) < order.index(("end", "long")), order   # the test above would fail


def test_mem_gb_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sabotaged_runner: Make) -> None:
    """Budget 10 GB, two steps of 8 GB: never side by side. Sabotage: admission always says it fits."""
    body = step("a", 0.4, est=5, extra="mem_gb = 8") + step("b", 0.4, est=4, extra="mem_gb = 8")
    root = checkout(tmp_path, body)
    monkeypatch.setenv("CUSTODES_BUDGET_GB", "10")
    order = events(runner, root, jobs=4)
    assert order.index(("end", "a")) < order.index(("start", "b")), order
    make = sabotaged_runner
    bad = make("return sum(r.mem_gb or 0 for r in running.values()) + s.mem_gb <= budget_gb", "return True")
    (root / "rep").rename(root / "rep0")
    order = events(bad, root, jobs=4)
    assert order.index(("start", "b")) < order.index(("end", "a")), order


def test_threads_take_slots(tmp_path: Path, sabotaged_runner: Make) -> None:
    """Two slots, a step of threads = 2: nothing starts beside it. Sabotage: every step takes one slot."""
    body = step("wide", 0.4, est=50, extra="threads = 2") + step("b", 0.1)
    root = checkout(tmp_path, body)
    order = events(runner, root, jobs=2)
    assert order.index(("end", "wide")) < order.index(("start", "b")), order
    bad = sabotaged_runner("        return min(s.threads, ctx.jobs)\n", "        return 1\n")
    (root / "rep").rename(root / "rep0")
    order = events(bad, root, jobs=2)
    assert order.index(("start", "b")) < order.index(("end", "wide")), order


def test_oversized_step_still_runs_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_BUDGET_GB", "4")
    order = events(runner, checkout(tmp_path, step("big", 0.1, extra="mem_gb = 8")), jobs=2)
    assert ("end", "big") in order


@pytest.mark.parametrize("extra,why", [
    ('after = ["nope"]', "unknown step 'nope'"),
    ('after = ["x"]', "cannot wait for itself"),
    ('after = ["y"]\n', "has a cycle"),
    ("mem_gb = 0", "mem_gb must be positive"),
    ("threads = 0", "threads must be positive"),
])
def test_registry_refuses_bad_after_and_mem(tmp_path: Path, extra: str, why: str) -> None:
    other = step("y", 0.1, extra='after = ["x"]') if "cycle" in why else step("y", 0.1)
    root = checkout(tmp_path, step("x", 0.1, extra=extra) + other)
    with pytest.raises(runner.ConfigError, match=why):
        runner.load_registry(root)


def test_after_on_an_exclusive_step_is_refused(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("x", 0.1, extra="exclusive = true") + step("y", 0.1, extra='after = ["x"]'))
    with pytest.raises(runner.ConfigError, match="already runs before or after"):
        runner.load_registry(root)


# ------------------------------------------------------------------------------------ sabotage copy names

NAME = ("import sys; sys.path.insert(0, sys.argv[1]); import sabotage_tmp as s; "
        "print(s.name('g2_axioms'), s.own_glob())")


def names(tools: Path, env_tag: str | None) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k != "CUSTODES_SABOTAGE_TAG"}
    if env_tag is not None:
        env["CUSTODES_SABOTAGE_TAG"] = env_tag
    return [subprocess.run([sys.executable, "-c", NAME, str(tools)], capture_output=True, text=True, env=env,
                           check=True).stdout.split()[0] for _ in range(2)]


def test_two_runs_never_share_a_sabotage_copy(tmp_path: Path) -> None:
    a, b = names(REPO / "tools", None)
    assert a != b and a.endswith("_sabotage_tmp.py") and b.endswith("_sabotage_tmp.py")
    assert names(REPO / "tools", "pX") == ["g2_axioms_pX_sabotage_tmp.py"] * 2   # one run's tools share its tag
    # sabotage: a constant tag; two runs then write the same copy, and this test's first assertion fails
    sab = tmp_path / "sab"
    sab.mkdir()
    text = (REPO / "tools" / "sabotage_tmp.py").read_text(encoding="utf-8")
    old = 'return os.environ.get(ENV) or f"p{os.getpid()}"'
    assert text.count(old) == 1
    (sab / "sabotage_tmp.py").write_text(text.replace(old, 'return "p0"'), encoding="utf-8")
    a, b = names(sab, None)
    assert a == b


def test_own_glob_sees_only_its_own_copies(tmp_path: Path) -> None:
    (tmp_path / "g2_axioms_pA_sabotage_tmp.py").write_text("", encoding="utf-8")
    (tmp_path / "g2_axioms_pB_sabotage_tmp.py").write_text("", encoding="utf-8")
    assert [p.name for p in tmp_path.glob("*_pA_sabotage_tmp*")] == ["g2_axioms_pA_sabotage_tmp.py"]
    assert len(list(tmp_path.glob("*_sabotage_tmp*"))) == 2   # the old, global check would see the other run's copy


def test_this_suite_has_one_tag() -> None:
    """tests/conftest.py sets the tag once per pytest process, so the fault tools the suite starts share it."""
    assert os.environ.get("CUSTODES_SABOTAGE_TAG") == SBT


# ------------------------------------------------------------------------------------ pytest_scripts' verdict

def verdict_module(path: Path) -> ModuleType:
    """tools/pytest_verdict.py (or a copy) by file path, under a name the claw does not cover."""
    spec = importlib.util.spec_from_file_location("pytest_verdict_for_tests", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def result(passed: int = 1699, fail: int = 0, code: int = 0, tool: str = "beartype",
           args: tuple[str, ...] = ("tests/", "-m", "not lean_kernel", "-q")) -> dict[str, object]:
    return {"tool": tool, "command": ["/x/python", "-m", "pytest", *args],
            "result": {"pass": passed, "fail": fail, "skipped": 12, "exit": code}}


def test_verdict_from_the_beartype_run() -> None:
    v = verdict_module(REPO / "tools" / "pytest_verdict.py")
    ok, line = v.verdict_from_result(result())
    assert ok and line.startswith("1699 passed, 0 failed, 12 skipped") and "not run again" in line
    assert v.verdict_from_result(result(fail=1, code=1))[0] is False
    assert v.verdict_from_result(result(passed=0))[0] is False


@pytest.mark.parametrize("bad", [result(tool="mutmut"), result(args=("tests/", "-q")),
                                 result(args=("tests/test_beartype_claw.py",))])
def test_verdict_refuses_another_run(bad: dict[str, object], tmp_path: Path) -> None:
    v = verdict_module(REPO / "tools" / "pytest_verdict.py")
    ok, line = v.verdict_from_result(bad)
    assert not ok and line.startswith(v.R_NOT_SUITE)
    # sabotage: the suite check dropped; a run of another suite (or tool) would then pass as pytest_scripts
    text = (REPO / "tools" / "pytest_verdict.py").read_text(encoding="utf-8")
    old = 'if i < 0 or [a for a in args[i + 1:] if a != "-q"] != SUITE_ARGS:'
    assert text.count(old) == 1
    copy = tmp_path / f"pytest_verdict_{SBT}_sabotage_tmp.py"
    copy.write_text(text.replace(old, "if False:").replace('if res.get("tool") != "beartype" or', "if"),
                    encoding="utf-8")
    sab = verdict_module(copy)
    assert sab.verdict_from_result(bad)[0] is True


def test_verdict_without_a_result_runs_the_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    v = verdict_module(REPO / "tools" / "pytest_verdict.py")
    ran: list[bool] = []

    def fake() -> tuple[bool, str]:
        ran.append(True)
        return True, "5 passed; run here (no beartype result in this run)"
    monkeypatch.setattr(v, "run_suite", fake)
    assert v.main(["--from", str(tmp_path / "absent.json")]) == 0 and ran == [True]
    assert "run here" in capsys.readouterr().out
    (tmp_path / "r.json").write_text(json.dumps(result(fail=2, code=1)), encoding="utf-8")
    assert v.main(["--from", str(tmp_path / "r.json")]) == 1 and ran == [True]   # a result: never run again
