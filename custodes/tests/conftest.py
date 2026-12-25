"""Shared setup for the tests: beartype.claw over the project's own code, the `slow` marker, and a G6-style
copy of python/.

beartype.claw: before any project module is imported, the claw is turned on for custodes_cert, gates, tools
and the python/ scripts (tools/beartype_step.py:activate), in this process and, through a generated
sitecustomize.py prepended to PYTHONPATH, in every Python subprocess the suite starts. Every annotated
function of a module imported by name is then checked at call time. Only during the test run: the shipped
package never imports beartype (G8 checks that). CUSTODES_BEARTYPE_CLAW=0 turns it off (the planted fault of
tests/test_beartype_claw.py and of the beartype step).

Every python/check_*.py is run the way gates/g6_python.py runs it: with this interpreter, cwd = a
copy of python/ (never the originals), env CUSTODES_TARGET_ROOT = the repo root.

CUSTODES_PY_SRC (optional) points the suite at another python/ tree instead of <repo>/python. It
exists so a planted fault can be run through the real tests on a scratch copy without touching the
sources (see .work/partition/report_U1.md, item 5).
"""
from __future__ import annotations

import atexit
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
# one tag for every sabotage copy this pytest process and the tools it starts write (tools/sabotage_tmp.py),
# so a suite running beside another never sees, needs the absence of, or deletes the other's copies
os.environ.setdefault("CUSTODES_SABOTAGE_TAG", f"p{os.getpid()}")


def _load_claw() -> ModuleType:
    """tools/beartype_step.py by file path, under a name outside the claw's packages (so it is the harness,
    not a covered module), before anything from the project is imported; one instance per process."""
    name = "custodes_beartype_claw"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / "beartype_step.py")
    assert spec is not None and spec.loader is not None
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CLAW = _load_claw()
# a module loaded by path is Any to the type checkers; these are the three functions' real signatures
_activate: Callable[[Path], str] = getattr(_CLAW, "activate")
_site_dir: Callable[[Path], Path] = getattr(_CLAW, "site_dir")
_snapshot: Callable[[], None] = getattr(_CLAW, "snapshot")


def _claw_on() -> str:
    activate, site_dir = _activate, _site_dir
    state = activate(REPO)
    if state == "new":
        site = site_dir(REPO)
        atexit.register(shutil.rmtree, site, True)
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(site) + (os.pathsep + old if old else "")
    return state


CLAW_STATE = _claw_on()   # "new", "already" (this module imported a second time as tests.conftest) or "off"

# no test of this process may write a weakened Python copy into the checkout, where a step that lists the sources
# would meet it (the fault tools guard their own processes the same way); after the claw, as every project import is
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
# the package under test is this checkout's, whichever test file is collected first: tests/test_certbatch.py and a few
# others import custodes_cert without putting python/ on the path; when such a file came first, the whole process tested
# the copy installed in the environment (22 Dec 2026: 421 failures in a worktree after a new balance of the parts)
sys.path.insert(1, str(REPO / "python"))
from tools import sabotage_tmp as _sbt  # noqa: E402

_sbt.refuse_in(REPO)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Before fixtures are torn down (a test may drop a module it imported), note what the claw decorated:
    the record the beartype step reads lists every decorated module of the run, not only those left at exit."""
    if CLAW_STATE != "off":
        _snapshot()

PY_SRC = Path(os.environ.get("CUSTODES_PY_SRC", REPO / "python")).resolve()
SLOW_SECONDS = 60.0


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", f"slow: a check script whose baseline run took over {SLOW_SECONDS:.0f} s (deselect with -m 'not slow')")


# The CI job (.github/workflows/custodes-ci.yml, tools/ci_pytest.sh) runs -m "not lean and not gpu and not signing".
# tests/ci_needs.toml lists the test files (or single tests of a file) that need a Lean build, a GPU or a signing
# key; each gets its marker here, at collection. The markers are declared in pyproject.toml.
CI_NEEDS = Path(__file__).resolve().parent / "ci_needs.toml"
CI_MARKERS = ("lean", "gpu", "signing")

if sys.version_info >= (3, 11):
    import tomllib

    def _load_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # pyproject's floor is 3.10, where tomllib does not exist; the suite itself runs on 3.14t
    def _load_toml(text: str) -> dict[str, Any]:
        raise RuntimeError("reading tests/ci_needs.toml needs Python 3.11 or newer")


def ci_needs(path: Path = CI_NEEDS) -> dict[str, tuple[str, str, frozenset[str]]]:
    """file name -> (marker, reason, the tests it applies to: a function name covers all its parameters, a name
    with [params] one instance; empty: every test of the file)."""
    doc = _load_toml(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[str, str, frozenset[str]]] = {}
    for e in doc.get("file", []):
        marker = str(e["marker"])
        if marker not in CI_MARKERS:
            raise ValueError(f"{path.name}: {e.get('path')}: unknown marker {marker!r}; known: {', '.join(CI_MARKERS)}")
        out[str(e["path"])] = (marker, str(e["why"]), frozenset(str(t) for t in e.get("tests", [])))
    return out


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    needs = ci_needs()
    for item in items:
        e = needs.get(item.path.name)
        if e is None:
            continue
        marker, why, only = e
        if not only or item.name in only or getattr(item, "originalname", item.name) in only:
            item.add_marker(getattr(pytest.mark, marker)(reason=why))


@pytest.fixture(scope="session", autouse=True)
def step_decisions() -> None:
    """The runner asks the custodiet program of this checkout for every step decision. It is built here if it is not
    there or is an older one. Where that is not possible, each test that needs it fails with the runner's own sentence:
    a skip would hide that nothing was decided. A test's own copy of the package, without rust/, counts as an
    installation; $CUSTODIET_EXE gives it this program and not the one that is installed beside this Python."""
    from custodes_cert import runner, stepdecide
    exe = stepdecide.own_program()
    program = stepdecide.Program(exe)
    program.ask([stepdecide.Exit()])
    if exe is not None and program.problem:
        env = {**os.environ, "PATH": runner.with_user_tool_dirs(os.environ.get("PATH", ""), Path.home())}
        subprocess.run([shutil.which("cargo", path=env["PATH"]) or "cargo", *runner.CLI_BUILD[1:]], cwd=exe.parents[2],
                       env=env, check=False, timeout=runner.BUILD_TIMEOUT_S)
    if exe is not None:
        os.environ.setdefault("CUSTODIET_EXE", str(exe))


def copy_python(work: Path, src: Path = PY_SRC) -> Path:
    """Copy python/ to `work`, without the sabotage copies (tools/sabotage_tmp.py) that a test running beside this
    one writes there for a moment: one may be deleted between the listing and the copy."""
    shutil.copytree(src, work, ignore=shutil.ignore_patterns("__pycache__", "*_sabotage_tmp*"))
    return work


@pytest.fixture(scope="session")
def py_copy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One copy of python/ per session, as G6 makes one copy per gate run."""
    return copy_python(tmp_path_factory.mktemp("g6") / "py")


@pytest.fixture(autouse=True)
def _private_timing_ledger(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test writes timings to its own ledger, never to ~/.cache/custodes/timings (tests that run the
    runner would otherwise add their toy steps to the real series). A test may still set CUSTODES_TIMINGS."""
    monkeypatch.setenv("CUSTODES_TIMINGS", str(tmp_path_factory.mktemp("timings") / "ledger.jsonl"))


@pytest.fixture(autouse=True)
def _private_incident_log(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test records incidents (A5) in its own log, never in ~/.cache/custodes/incidents: the runner and
    tools/timed.sh capture process errors automatically, and tests provoke them on purpose."""
    monkeypatch.setenv("CUSTODES_INCIDENTS", str(tmp_path_factory.mktemp("incidents") / "incidents.jsonl"))


@pytest.fixture(autouse=True)
def _private_release_pin(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test ever reads ~/.config/custodes/release.fpr, the real release fingerprint pin: every test points
    CUSTODES_RELEASE_FPR at a path that does not exist (a release run then refuses, pin missing). A test that needs
    a pin writes one for a throwaway key and sets CUSTODES_RELEASE_FPR itself."""
    monkeypatch.setenv("CUSTODES_RELEASE_FPR", str(tmp_path_factory.mktemp("release_pin") / "absent.fpr"))


@pytest.fixture(autouse=True)
def _private_pass_ledger(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test records pass-ledger entries in its own ledger, never in ~/.cache/custodes/passledger: the runner
    records each step verdict of a signed run (v0.1.8.1 wave 3). A test may still set CUSTODES_PASS_LEDGER."""
    monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(tmp_path_factory.mktemp("passledger")))


@pytest.fixture(autouse=True)
def _private_declaration_ledger(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reads or writes the real declaration ledger's checkpoint (~/.config/custodes/declledger), and G3 runs
    without the ledger (CUSTODES_DECLLEDGER=off), so tests written before the ledger keep testing the path they
    were written for. tests/test_declledger.py turns it on per test, with its own Alexandria store."""
    base = tmp_path_factory.mktemp("declledger")
    monkeypatch.setenv("CUSTODES_DECLLEDGER", "off")
    monkeypatch.setenv("CUSTODES_DECLLEDGER_PIN", str(base / "pin" / "declledger.pin"))


@pytest.fixture(autouse=True)
def _no_real_signing_key(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test ever signs with this machine's battery key (~/.config/custodes/keys/battery): every test points
    CUSTODES_SIGNING_KEY at a path that does not exist, so a signed run on a checkout without a throwaway key is
    refused (signing key not found) instead of signing with the real key and writing .custodiet/receipt.json into
    the checkout under test. A test that signs makes a throwaway key and sets CUSTODES_SIGNING_KEY itself."""
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(tmp_path_factory.mktemp("signing_key") / "absent_key"))


@pytest.fixture(autouse=True)
def _private_receipt_store(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test keeps reuse receipts in its own store, never in ~/.cache/custodes/receipts. A test signs with a
    throwaway key, so a receipt it left there made the next lookup of the same unit refuse (120 such receipts by
    22 December 2026). gates.common reads the variable once, at import, so its constant is set as well."""
    store = tmp_path_factory.mktemp("receipts") / "store"
    monkeypatch.setenv("CUSTODES_RECEIPT_STORE", str(store))
    common = sys.modules.get("gates.common")
    if common is not None:
        monkeypatch.setattr(common, "AUDIT_STORE", store)


@pytest.fixture(autouse=True)
def _private_alexandria_store(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test writes to ~/.cache/custodes/alexandria: the command line stores what it accepts (R040). A test that
    needs a store of its own sets CUSTODES_ALEXANDRIA itself."""
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path_factory.mktemp("alexandria") / "store"))


_G3_WRAPPED = ("open_ledger_run", "unit_key", "pathb_keys", "cached_unit", "finish_ledger")


def keep_g3(g3: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test that runs g3's gate: monkeypatch puts the five functions back at teardown, and the flag that says
    they are wrapped (an absent flag is deleted again), so no later test sees a wrapper."""
    for name in _G3_WRAPPED:
        monkeypatch.setattr(g3, name, getattr(g3, name))
    monkeypatch.setattr(g3, "_keycompat_installed", False, raising=False)


@pytest.fixture(autouse=True)
def _no_g3_wrapper_outlives_its_test() -> Any:
    """keycompat.install_g3 replaces five g3_replay functions for the life of the process. A test that runs g3's
    main must restore them (keep_g3 above); one that does not poisons every later test
    that reads those functions, as test_sabotage_project_path_in_unit_key read the wrapper's source and failed
    only after test_declledger_release.py (19 December 2026). Fails the leaking test itself, by name."""
    yield
    g3 = sys.modules.get("gates.g3_replay")
    if g3 is None:
        return
    leaked = [n for n in _G3_WRAPPED if getattr(getattr(g3, n, None), "__module__", "") == "custodes_cert.keycompat"]
    assert not leaked, f"a test left keycompat wrappers installed on g3_replay: {leaked}"


@pytest.fixture(autouse=True)
def _not_a_release_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suite runs inside a release battery, and the runner gives a release run CUSTODES_COLD=1 (nothing is
    reused, A30), which every step it starts inherits. A test must not depend on that: the three self-test
    compatibility tests of tests/test_keycompat.py record a full run, which a cold environment refuses, and refused
    the 19 Dec 2026 cold battery. Every test starts without it; a test of the cold rule sets it itself."""
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
