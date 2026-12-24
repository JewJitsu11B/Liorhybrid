"""The battery step `imaging` (tools/imaging/battery_step.py, v0.1.9 step 13b). The tests that need a decoder skip inside pytest,
and pytest passes; this step is what keeps such a run from counting as a full pass. The tests here ask the runner itself, with the
registry of this checkout, once with an empty folder in place of the imaging environment and once with the environment."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from custodes_cert import runner, smoke  # noqa: E402

STEP = ROOT / "tools" / "imaging" / "battery_step.py"
VENV = Path(os.environ.get("CUSTODES_TEST_IMAGING_VENV") or Path.home() / ".venvs" / "imaging")
needs_decoders = pytest.mark.skipif(not (VENV / "bin" / "python").exists(), reason=f"imaging environment not installed ({VENV})")
REGISTRY = runner.load_registry(ROOT)
FAULTS = ["imaging_lock_names_another_wheel", "imaging_entry_with_another_error"]


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("imaging_battery_step_under_test", STEP)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TOOL = load()


def battery(tmp_path: Path) -> runner.RunReport:
    """A run of the one step, as `custodiet run` makes it, on a checkout with the same files. The folder of the signer list is left
    out, because a checkout that has it signs every run and conftest.py hides the key from the tests."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for entry in ROOT.iterdir():
        if entry.name not in ("keys", ".git"):
            (checkout / entry.name).symlink_to(entry)
    return runner.run(runner.load_registry(checkout), runner.RunConfig(steps=["imaging"], jobs=2, report_dir=tmp_path / "report", incidents=False),
                      checkout)


def test_without_the_environment_the_step_is_skip_and_the_run_does_not_end_with_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("CUSTODES_TEST_IMAGING_VENV", str(empty))
    r = battery(tmp_path)
    [step] = r.outcomes
    assert (step.step, step.status, r.exit_code) == ("imaging", "SKIP", 3)
    assert f"imaging environment not installed ({empty})" in step.summary and REGISTRY.tools["imaging"].setup in step.summary
    told = json.loads(r.report_json.read_text(encoding="utf-8"))
    assert "PASSED WITH SKIPS" in told["bottom_line"], told["bottom_line"]


@needs_decoders
def test_with_the_environment_the_step_passes_and_its_certificate_too(tmp_path: Path) -> None:
    r = battery(tmp_path)
    [step] = r.outcomes
    assert (step.step, step.status, r.exit_code) == ("imaging", "PASS", 0), step.summary
    assert step.toolcert is not None
    cert = json.loads(step.toolcert.read_text(encoding="utf-8"))
    assert cert["version"] == cert["pin"] == REGISTRY.tools["imaging"].pin and cert["coverage"] == {"checked": 13, "in_scope": 13}
    assert [(f["id"], f["caught"]) for f in cert["faults"]] == [(x, True) for x in FAULTS]


def test_the_tests_and_the_step_look_for_the_environment_in_one_place(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CUSTODES_TEST_IMAGING_VENV", str(tmp_path))
    assert TOOL.environment() == tmp_path
    monkeypatch.delenv("CUSTODES_TEST_IMAGING_VENV")
    assert TOOL.environment() == Path.home() / ".venvs" / "imaging"


@pytest.mark.parametrize("args", [["--probe"], []])
def test_without_the_environment_the_program_ends_with_2(args: list[str], tmp_path: Path) -> None:
    r = subprocess.run([sys.executable, str(STEP), *args], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "CUSTODES_TEST_IMAGING_VENV": str(tmp_path)})
    assert (r.returncode, r.stdout) == (2, f"imaging environment not installed ({tmp_path})\n"), r.stderr


def ends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: list[tuple[int, list[str]]], missed: str = "") -> int:
    """The exit code of the step when its two programs end like this."""
    calls = iter(runs)

    def installed_site(_venv: Path) -> Path:
        return tmp_path

    def program(*_command: object) -> tuple[int, list[str]]:
        return next(calls)

    def planted(_python: Path) -> list[dict[str, object]]:
        return [{"id": x, "caught": x != missed, "why": ""} for x in FAULTS]
    monkeypatch.setattr(TOOL, "installed_site", installed_site)
    monkeypatch.setattr(TOOL, "program", program)
    monkeypatch.setattr(TOOL, "planted", planted)
    return int(TOOL.main(["--result", str(tmp_path / "result.json")]))


GOOD = (0, ["PASS 9 files compared, 0 differences"]), (0, [f"ok {i}: right" for i in range(13)])


@pytest.mark.parametrize("first,second,missed,code", [
    (*GOOD, "", 0),
    ((1, ["REFUSED wheel_changed: x"]), GOOD[1], "", 1),
    ((2, ["NOT CARRIED OUT: x"]), GOOD[1], "", 1),
    (GOOD[0], (1, GOOD[1][1]), "", 1),
    (GOOD[0], (2, GOOD[1][1][:11]), "", 1),
    (GOOD[0], (0, GOOD[1][1][:12]), "", 1),
    (*GOOD, FAULTS[0], 1),
    (*GOOD, FAULTS[1], 1),
], ids=["good", "refused", "not carried out", "difference", "two entries left out", "an entry not named", "first fault missed", "second fault missed"])
def test_the_step_passes_only_when_all_of_it_does(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first: tuple[int, list[str]],
                                                  second: tuple[int, list[str]], missed: str, code: int) -> None:
    assert ends(monkeypatch, tmp_path, [first, second], missed) == code
    told = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert told["result"]["exit"] == code and told["coverage"]["in_scope"] == 13


def test_the_entries_of_the_step_in_the_registry() -> None:
    step = REGISTRY.step("imaging")
    assert step is not None and step.scope is not None
    assert list(step.needs) == ["python", "imaging"] and step.kind == "decide" and "imaging" in smoke.RUNNER_STEPS
    assert step.scope["paths"] == list(TOOL.FILES) and all((ROOT / f).is_file() for f in TOOL.FILES)
    lock = TOOL.read_lock((ROOT / "tools" / "imaging" / "requirements-imaging.lock").read_text(encoding="utf-8"))
    assert REGISTRY.tools["imaging"].pin == ", ".join(f"{name} {version}" for name, version in lock)


def test_the_setup_command_is_the_one_of_the_page() -> None:
    page = (ROOT / "docs" / "imaging" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    lines = page.split("```sh\n")[1].split("```")[0].splitlines()
    assert lines[1:3] == ['PIP="$HOME/.venvs/imaging/bin/python -m pip" W=$HOME/.cache/imaging-wheels',
                          'OPT="--no-deps --require-hashes -r tools/imaging/requirements-imaging.lock"']
    names = {"$PIP": "~/.venvs/imaging/bin/python -m pip", "$W": "~/.cache/imaging-wheels", "$OPT": lines[2][5:-1]}
    commands = [lines[0], *lines[3:5]]
    for name, value in names.items():
        commands = [c.replace(name, value) for c in commands]
    assert REGISTRY.tools["imaging"].setup == " && ".join(commands)
