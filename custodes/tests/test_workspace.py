"""v0.1.8.2 items 2 to 5: the GUI without Tk, a workspace without a clone, `custodiet setup lean`, the self-test from
an install (custodes_cert/gui.py, workspace.py, leansetup.py, selftest.py; runner.find_root and load_registry;
run._is_checkout), and the WORKSPACE gate (gates/workspace_check.py) with its sabotage.

No network and no Lean build here: `setup lean` runs with a fake command runner and the checkout as its source.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_workspace.py -q
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import leansetup, run, runner, selftest, workspace  # noqa: E402

# the private helpers under test (item 5: where the self-test finds a Lean project)
is_checkout = run._is_checkout  # pyright: ignore[reportPrivateUsage]
find_kernel_root = selftest._find_root  # pyright: ignore[reportPrivateUsage]
kernel_status = selftest._kernel_status  # pyright: ignore[reportPrivateUsage]
FAKE_ELAN_INIT = b"#!/bin/sh\n"


@pytest.fixture()
def lean_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty CUSTODIET_LEAN_HOME: Lean is not set up."""
    h = tmp_path / "leanhome"
    h.mkdir()
    monkeypatch.setenv(leansetup.HOME_ENV, str(h))
    monkeypatch.delenv("CUSTODES_ROOT", raising=False)
    # the steps and probes the runner starts import custodes_cert from this checkout, not an installed copy
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(REPO / "python") + (os.pathsep + old if old else ""))
    # FakeTools downloads FAKE_ELAN_INIT; the pinned-hash refusal itself is tested in tests/test_elan_installer_pin.py
    monkeypatch.setattr(leansetup, "ELAN_INIT_SHA256", hashlib.sha256(FAKE_ELAN_INIT).hexdigest())
    return h


@pytest.fixture()
def ws(tmp_path: Path, lean_home: Path) -> Path:
    d = tmp_path / "ws"
    workspace.init(d)
    return d


def _env(lean_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env[leansetup.HOME_ENV] = str(lean_home)
    env["PYTHONPATH"] = str(REPO / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUSTODES_INCIDENTS"] = "off"
    env.pop("CUSTODES_ROOT", None)
    return env


# ------------------------------------------------------------------------------------- item 3: workspace

def test_init_writes_the_workspace_and_refuses_to_overwrite(tmp_path: Path) -> None:
    d = tmp_path / "w"
    written = workspace.init(d)
    assert sorted(p.relative_to(d).as_posix() for p in written) == [
        "custodiet.toml", "steps.toml", "targets/det.json", "targets/unitary.json"]
    assert workspace.is_workspace(d)
    assert not workspace.is_workspace(REPO)   # a checkout is not a workspace
    with pytest.raises(FileExistsError, match="--force"):
        workspace.init(d)
    (d / "steps.toml").write_text("changed", encoding="utf-8")
    workspace.init(d, force=True)
    assert (d / "steps.toml").read_bytes() == (workspace.DATA / "steps.toml").read_bytes()


def test_find_root_accepts_a_workspace_and_its_subfolders(ws: Path) -> None:
    (ws / "targets" / "deep").mkdir()
    assert runner.find_root(ws / "targets" / "deep") == ws
    (ws / "steps.toml").unlink()   # the [workspace] table alone still marks it
    assert runner.find_root(ws / "targets") == ws
    with pytest.raises(runner.CheckoutError, match="workspace init"):
        runner.load_registry(ws)


def test_find_root_names_workspace_init_when_nothing_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUSTODES_ROOT", raising=False)
    with pytest.raises(runner.CheckoutError, match="custodiet workspace init"):
        runner.find_root(tmp_path)


def test_shipped_registry_loads_and_its_lean_steps_need_lean(ws: Path) -> None:
    reg = runner.load_registry(ws)
    ids = [s.id for s in reg.steps]
    assert ids == ["validate", "recheck", "selftest", "kernel", "selftest_kernel"]
    for s in reg.steps:
        assert ("lean" in s.needs) == (s.id in workspace.LEAN_STEPS), s.id
        assert s.timeout_s is not None
    assert reg.tools["lean"].version_cmd == workspace.LEAN_PROBE
    assert reg.tools["lean"].setup == "custodiet setup lean"
    assert reg.tools["lean"].pin == leansetup.pin()   # the pin is the manifest's toolchain


@pytest.mark.parametrize("plant,reason", [
    ('needs = ["python", "lean"]\ninterpreter', workspace.R_LEAN_UNDECLARED),
    ("probe", workspace.R_LEAN_PROBE),
    ("kernel_word", workspace.R_LEAN_UNDECLARED),
])
def test_planted_registries_are_refused(ws: Path, plant: str, reason: str) -> None:
    reg = ws / "steps.toml"
    text = reg.read_text(encoding="utf-8")
    if plant == "probe":
        new = text.replace('version_cmd = ["{python}", "-m", "custodes_cert.leansetup", "status"]',
                           'version_cmd = ["{python}", "-c", "print(1)"]')
    elif plant == "kernel_word":   # a new step under another id whose command names the kernel, without lean
        new = text + ('\n[[step]]\nid = "mine"\ngroup = "Proof checks"\ntitle = "t"\ndescription = "d"\n'
                      'command = ["{python}", "-m", "custodes_cert.selftest", "--kernel"]\nneeds = ["python"]\n'
                      'est_s = 1\ntimeout_s = 300\ninterpreter = "venv"\n')
    else:
        k = text.index('id = "kernel"')
        new = text[:k] + text[k:].replace('needs = ["python", "lean"]', 'needs = ["python"]', 1)
    assert new != text
    reg.write_text(new, encoding="utf-8")
    with pytest.raises(runner.ConfigError, match=reason):
        runner.load_registry(ws)


def test_the_same_registry_in_a_checkout_is_not_held_to_workspace_rules(tmp_path: Path) -> None:
    """The rules are a workspace's: a checkout-like folder (steps.toml, no [workspace]) with the planted registry loads."""
    d = tmp_path / "co"
    d.mkdir()
    text = (workspace.DATA / "steps.toml").read_text(encoding="utf-8")
    (d / "steps.toml").write_text(text.replace('needs = ["python", "lean"]', 'needs = ["python"]'), encoding="utf-8")
    assert runner.load_registry(d).step("kernel") is not None


def test_run_without_lean_skips_the_lean_steps_with_the_setup_line(ws: Path) -> None:
    reg = runner.load_registry(ws)
    cfg = runner.RunConfig(steps=["validate", "kernel", "selftest_kernel"], incidents=False)
    rep = runner.run(reg, cfg, ws)
    by = {o.step: o for o in rep.outcomes}
    assert by["validate"].status == "PASS"
    for sid in workspace.LEAN_STEPS:
        assert by[sid].status == "SKIP"
        assert "set up with: custodiet setup lean" in by[sid].summary
    assert rep.exit_code == 3   # passed with skips: a SKIP is never a PASS
    data = json.loads(rep.report_json.read_text(encoding="utf-8"))
    assert data["bottom_line"].startswith("PASSED WITH SKIPS")


def test_check_layers(ws: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert workspace.check(ws, "validate") == 0
    assert "validate: PASS=2 FAIL=0 ERROR=0" in capsys.readouterr().out
    assert workspace.check(ws, "kernel") == 2   # never PASS without Lean
    assert "custodiet setup lean" in capsys.readouterr().out
    for p in workspace.certificates(ws):
        p.unlink()
    assert workspace.check(ws, "validate") == 2   # nothing to check is never PASS
    assert "nothing was checked" in capsys.readouterr().out


def test_check_refuses_a_broken_certificate(ws: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = ws / "targets" / "det.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    c["spec_id"] = "Q.no_such_spec"
    p.write_text(json.dumps(c), encoding="utf-8")
    assert workspace.check(ws, "validate") == 1
    assert "FAIL targets/det.json" in capsys.readouterr().out


@pytest.mark.skipif(workspace.custodiet_exe() is None, reason="no custodiet command next to this Python or on PATH")
def test_recheck_layer_gives_no_verdict_where_no_recheck_covers(ws: Path, capsys: pytest.CaptureFixture[str],
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """With a stand-in for an older custodiet program that knows one kind. The one of this version covers every kind,
    and which one is installed beside this Python must not matter here."""
    older = ws.parent / "older"
    older.write_text("""#!/bin/sh
if grep -qi unitary "$4"; then echo '{"verdict": "PASS"}'
else echo '{"verdict": "ERROR", "reason": "no Rust re-check for this kind"}'; fi
""", encoding="utf-8")
    older.chmod(0o755)
    monkeypatch.setenv("CUSTODIET_EXE", str(older))
    assert workspace.check(ws, "recheck") == 0
    out = capsys.readouterr().out
    assert "PASS targets/unitary.json" in out and "NO VERDICT targets/det.json" in out
    (ws / "targets" / "unitary.json").unlink()
    assert workspace.check(ws, "recheck") == 2   # only no-verdicts: nothing passed


def test_the_docstring_of_check_says_what_the_recheck_covers() -> None:
    """Every kind, as the table of the Rust program does (tests/test_selftest_faults.py compares it with the registry)."""
    doc = " ".join((workspace.check.__doc__ or "").split())
    assert "The re-check layer covers every certificate kind" in doc and "few specs" not in doc


# ------------------------------------------------------------------------------- item 2: the GUI without Tk

NOTK = """
import sys
sys.modules["tkinter"] = None
sys.modules["tkinter.ttk"] = None
import custodes_cert.runner, custodes_cert.api, custodes_cert.workspace, custodes_cert.leansetup
from custodes_cert import gui
sys.exit(gui.main(["--root", sys.argv[1]]))
"""


def test_gui_without_tk_is_one_line_and_exit_2(ws: Path, lean_home: Path) -> None:
    r = subprocess.run([sys.executable, "-c", NOTK, str(ws)], capture_output=True, text=True, timeout=120,
                       env=_env(lean_home))
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert r.returncode == 2, r.stderr
    assert "Traceback" not in r.stderr
    assert len(lines) == 1 and "python3-tk" in lines[0], r.stderr


def test_runner_api_and_gui_modules_never_import_tkinter_at_import_time(lean_home: Path) -> None:
    code = ("import sys\nimport custodes_cert.runner, custodes_cert.api, custodes_cert.gui\n"
            "print('tkinter' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=_env(lean_home))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


# ------------------------------------------------------------------------------------- item 4: setup lean

def test_manifest_matches_the_checkouts_lean_project() -> None:
    """The shipped manifest is the checkout's lean/ (regenerate with `python -m custodes_cert.leansetup manifest
    --lean lean` after any change there)."""
    shipped = json.loads(leansetup.MANIFEST.read_text(encoding="utf-8"))
    assert shipped == leansetup.make_manifest(REPO / "lean")
    assert leansetup.verify_source(REPO, shipped["files"]) == []
    assert shipped["toolchain"] == (REPO / "lean" / "lean-toolchain").read_text(encoding="utf-8").strip()


def test_tampered_source_is_refused(tmp_path: Path) -> None:
    _, files = leansetup.load_manifest()
    src = tmp_path / "src"
    for rel in files:
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, src / rel)
    assert leansetup.verify_source(src, files) == []
    victim = next(r for r in files if r.endswith(".lean"))
    (src / victim).write_text((src / victim).read_text(encoding="utf-8") + "\n-- planted\n", encoding="utf-8")
    (src / "lean" / "lean-toolchain").unlink()
    probs = leansetup.verify_source(src, files)
    assert any(victim in p and leansetup.R_MANIFEST in p for p in probs)
    assert any("lean-toolchain is missing" in p for p in probs)


class FakeTools:
    """The setup's command runner and downloader without a network or Lean: elan's installer leaves elan, lake and
    lean in elan/bin; `lake build` leaves lean/.lake/build. Fails the command whose word is in `fail`."""

    def __init__(self, home: Path, fail: str = "") -> None:
        self.home, self.fail, self.calls = home, fail, list[list[str]]()

    def get(self, url: str, dest: Path) -> None:
        self.calls.append(["GET", url])
        dest.write_bytes(FAKE_ELAN_INIT)

    def run(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str]) -> tuple[int, str]:
        self.calls.append(list(argv))
        assert env["ELAN_HOME"] == str(self.home / "elan")
        if self.fail and self.fail in argv:
            return 1, f"planted failure of {self.fail}"
        if argv[0] == "sh":
            b = self.home / "elan" / "bin"
            b.mkdir(parents=True, exist_ok=True)
            for n in ("elan", "lake", "lean"):
                (b / n).write_text("", encoding="utf-8")
        if list(argv[:2]) == ["lake", "build"]:
            (cwd / ".lake" / "build").mkdir(parents=True, exist_ok=True)
        return 0, ""


def test_setup_lean_with_fake_tools_reaches_ready(lean_home: Path) -> None:
    assert leansetup.status()[0] is False
    fake = FakeTools(lean_home)
    plan = leansetup.Plan(home=lean_home, source=str(REPO))
    assert leansetup.setup(plan, run=fake.run, get=fake.get, say=lambda s: None) == 0
    words = [c[1] if c[0] == "GET" else " ".join(c[-3:]) for c in fake.calls]
    assert words[0] == leansetup.ELAN_INIT_URL
    assert [c for c in fake.calls if c[0] != "GET"][1:] == [
        [str(lean_home / "elan" / "bin" / "elan"), "toolchain", "install", leansetup.load_manifest()[0]],
        ["lake", "exe", "cache", "get"], ["lake", "build", "Custodes"]]
    ok, why = leansetup.status()
    assert ok, why
    root = leansetup.kernel_root()
    assert leansetup.is_kernel_root(root) and is_checkout(root)
    assert (root / "python" / "custodes_cert" / "leansetup.py").is_file()
    env = leansetup.lean_env({"PATH": "/usr/bin"}, root)
    assert env["ELAN_HOME"] == str(lean_home / "elan")
    assert env["PATH"].split(os.pathsep)[0] == str(lean_home / "elan" / "bin")
    # the workspace's lean probe now answers, with the pin in its first line
    r = subprocess.run([sys.executable, "-m", "custodes_cert.leansetup", "status"], capture_output=True, text=True,
                       env=_env(lean_home), timeout=60)
    assert r.returncode == 0 and leansetup.pin() in r.stdout.splitlines()[0]


def test_setup_lean_failure_is_never_ready(lean_home: Path) -> None:
    fake = FakeTools(lean_home, fail="cache")
    out: list[str] = []
    assert leansetup.setup(leansetup.Plan(home=lean_home, source=str(REPO)), run=fake.run, get=fake.get,
                           say=out.append) == 2
    assert any("FAILED at step 4 (Mathlib cache)" in s for s in out)
    ok, why = leansetup.status()
    assert not ok and "custodiet setup lean" in why


def test_setup_lean_refuses_a_tampered_source_before_any_download(lean_home: Path, tmp_path: Path) -> None:
    src = tmp_path / "clone"
    shutil.copytree(REPO / "lean", src / "lean", ignore=shutil.ignore_patterns(".lake"))
    with (src / "lean" / "lakefile.toml").open("a", encoding="utf-8") as f:
        f.write("# planted\n")
    fake = FakeTools(lean_home)
    out: list[str] = []
    assert leansetup.setup(leansetup.Plan(home=lean_home, source=str(src)), run=fake.run, get=fake.get,
                           say=out.append) == 2
    assert fake.calls == []
    assert any(leansetup.R_MANIFEST in s and "lakefile.toml" in s for s in out)


def test_setup_lean_dry_run_changes_nothing(lean_home: Path) -> None:
    out: list[str] = []
    assert leansetup.setup(leansetup.Plan(home=lean_home, source=None, dry_run=True), say=out.append) == 0
    assert list(lean_home.iterdir()) == []
    assert len([s for s in out if s.startswith("[")]) == 7


def test_archive_source_is_extracted_and_checked(lean_home: Path, tmp_path: Path) -> None:
    import tarfile
    arc = tmp_path / "custodiet-scientiam-0.1.8.2.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        t.add(REPO / "lean", arcname="custodiet-scientiam-0.1.8.2/lean",
              filter=lambda ti: None if "/.lake" in ti.name else ti)
    fake = FakeTools(lean_home)
    assert leansetup.setup(leansetup.Plan(home=lean_home, source=str(arc)), run=fake.run, get=fake.get,
                           say=lambda s: None) == 0
    assert leansetup.status()[0]


# ------------------------------------------------------------------------- item 5: self-test from an install

def test_selftest_finds_the_setup_lean_root_when_no_checkout(lean_home: Path, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert find_kernel_root(None) is None
    ok, why = kernel_status(None)
    assert not ok and "custodiet setup lean" in why
    fake = FakeTools(lean_home)
    assert leansetup.setup(leansetup.Plan(home=lean_home, source=str(REPO)), run=fake.run, get=fake.get,
                           say=lambda s: None) == 0
    assert find_kernel_root(None) == leansetup.kernel_root()
    ok, why = kernel_status(leansetup.kernel_root())
    assert ok, why
    # a workspace named as the root is not a Lean project: the setup's root stands in for it
    w = tmp_path / "w"
    workspace.init(w)
    monkeypatch.setenv("CUSTODES_ROOT", str(w))
    assert find_kernel_root(None) == leansetup.kernel_root()
    assert find_kernel_root(str(w)) == leansetup.kernel_root()


def test_selftest_kernel_without_lean_exits_2_naming_what_is_missing(lean_home: Path, tmp_path: Path) -> None:
    exe = workspace.custodiet_exe()
    if exe is None:
        pytest.skip("no custodiet command")
    r = subprocess.run([sys.executable, "-m", "custodes_cert.selftest", "--kernel", "--quiet", "--exe", exe,
                        "--out", str(tmp_path / "o")], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=_env(lean_home))
    assert r.returncode == 2
    assert "custodiet setup lean" in r.stderr


# ------------------------------------------------------------------------------------- the WORKSPACE gate

def _gate(script: Path, case: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--case", str(REPO / "gates/fixtures/workspace" / case /
                                                                      "case.toml")],
                          capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_gate_registry_rule_sabotage_is_caught(tmp_path: Path) -> None:
    """With the runner's workspace rule broken (registry_problems finds nothing) in a scratch copy, the planted Lean
    step is no longer refused by the registry: the case's expected line is missing, so G0 fails the gate."""
    for d in ("gates", "python"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__", "*_sabotage_tmp*", ".lake"))
    shutil.copyfile(REPO / "steps.toml", tmp_path / "steps.toml")
    wsp = tmp_path / "python" / "custodes_cert" / "workspace.py"
    src = wsp.read_text(encoding="utf-8")
    old = "    out: list[str] = []\n    for sid, command, needs in steps:"
    assert src.count(old) == 1
    sab = wsp.with_name(f"workspace_{SBT}_sabotage_tmp.py")
    sab.write_text(src.replace(old, "    return []\n" + old), encoding="utf-8")
    shutil.copyfile(sab, wsp)   # the package imports workspace by name: the sabotaged text goes in its place
    r = _gate(tmp_path / "gates" / "workspace_check.py", "fail_lean_need_removed")
    sab.unlink()
    assert not sab.exists()
    assert "registry refused" not in r.stdout, r.stdout
    assert workspace.R_LEAN_UNDECLARED not in r.stdout
    # the second line still holds: the kernel step ran without Lean and is not PASS
    assert "Lean step ran without Lean: kernel is ERROR" in r.stdout, r.stdout


def test_gate_report_check_sabotage_is_caught(tmp_path: Path) -> None:
    """The gate with its SKIP-as-PASS check gutted must let the planted report through."""
    gates = tmp_path / "gates"
    shutil.copytree(REPO / "gates", gates, ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__", "fixtures"))
    shutil.copytree(REPO / "python", tmp_path / "python", ignore=shutil.ignore_patterns("__pycache__", "corpus", "*_sabotage_tmp*"))
    sab = gates / f"workspace_check_{SBT}_sabotage_tmp.py"
    src = (gates / "workspace_check.py").read_text(encoding="utf-8")
    old = "    out: list[str] = []\n    steps = step_rows(rep)"
    assert src.count(old) == 1
    sab.write_text(src.replace(old, "    return []\n" + old), encoding="utf-8")
    assert _gate(REPO / "gates" / "workspace_check.py", "fail_report_skip_exit_0").returncode == 1
    r = _gate(sab, "fail_report_skip_exit_0")
    sab.unlink()
    assert not sab.exists()
    assert r.returncode == 0, r.stdout


def test_gate_fixtures_behave() -> None:
    for case in sorted((REPO / "gates/fixtures/workspace").iterdir()):
        exp = (case / "expect").read_text(encoding="utf-8").splitlines()
        r = _gate(REPO / "gates" / "workspace_check.py", case.name)
        assert r.returncode == (1 if exp[0] == "fail" else 0), (case.name, r.stdout[-600:])
        for line in exp[1:]:
            assert line in r.stdout, (case.name, line, r.stdout[-600:])
