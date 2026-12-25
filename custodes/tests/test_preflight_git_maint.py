"""The preflight's git maintenance check (python/custodes_cert/preflight.py, check_git_maint): the warnings of
`tools/git_maint.py check --preflight` become notes of the check, and nothing (a warning, a crash, a hang, a
missing script) ever becomes a finding, so it never refuses a run. Sabotage: a copy of the package whose check
turns a warning into a refusal must be caught."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import preflight as pf  # noqa: E402

WARN1 = "WARN generated-stale: custodes/REPO_MAP.md is stale (resolve: python3 custodes/tools/git_maint.py fix)"
WARN2 = "WARN unpushed: branch x has 2 commit(s) not on origin (resolve: git push -u origin x)"


def stub(root: Path, body: str) -> Path:
    """A stand-in tools/git_maint.py that records its argv and environment, then runs `body`."""
    p = root / pf.GIT_MAINT_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("import json, os, sys, time\n"
                 "open(os.path.join(os.path.dirname(__file__), 'argv.json'), 'w').write(json.dumps("
                 "{'argv': sys.argv[1:], 'nobytecode': os.environ.get('PYTHONDONTWRITEBYTECODE')}))\n"
                 + body, encoding="utf-8")
    return p


def run(root: Path, timeout: int = pf.GIT_MAINT_TIMEOUT_S, python: str | None = None) -> pf.Check:
    c = pf.Check("git maintenance")
    pf.check_git_maint(c, root, dict(os.environ), timeout=timeout, python=python)
    return c


def test_warnings_become_notes_never_findings(tmp_path: Path) -> None:
    stub(tmp_path, f"print({WARN1!r}); print(); print({WARN2!r})\n")
    c = run(tmp_path)
    assert c.ok and c.findings == []
    assert c.notes == [WARN1, WARN2]
    got = json.loads((tmp_path / "tools" / "argv.json").read_text(encoding="utf-8"))
    assert got == {"argv": ["check", "--preflight", "--repo", str(tmp_path)], "nobytecode": "1"}


def test_clean_checkout_is_one_note(tmp_path: Path) -> None:
    stub(tmp_path, "")
    c = run(tmp_path)
    assert c.ok and c.notes == ["git_maint: no generated-stale, unpushed or no-pr finding"]


def test_absent_script_is_a_note(tmp_path: Path) -> None:
    c = run(tmp_path)
    assert c.ok and c.notes == ["git_maint: not checked (tools/git_maint.py is absent in this checkout)"]


def test_nonzero_exit_is_a_note(tmp_path: Path) -> None:
    stub(tmp_path, "print('boom'); sys.exit(3)\n")
    c = run(tmp_path)
    assert c.ok and len(c.notes) == 1 and c.notes[0].startswith("git_maint: check --preflight exited 3: boom")


def test_hang_is_a_note(tmp_path: Path) -> None:
    stub(tmp_path, "time.sleep(30)\n")
    c = run(tmp_path, timeout=1)
    assert c.ok and c.notes == ["git_maint: not checked (no answer within 1 s)"]


def test_interpreter_that_cannot_start_is_a_note(tmp_path: Path) -> None:
    stub(tmp_path, "")
    c = run(tmp_path, python=str(tmp_path / "no-such-python"))
    assert c.ok and len(c.notes) == 1 and c.notes[0].startswith("git_maint: not checked (FileNotFoundError")


@pytest.mark.parametrize("release", [False, True])
def test_general_checks_include_it_and_it_never_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        release: bool) -> None:
    def skip(c: pf.Check, *a: object, **k: object) -> None:
        return None
    for name in ("check_disk_hold", "check_toolchain", "check_binaries", "check_ssh_keygen", "check_keys", "check_tree",
                 "check_setup", "check_resources", "check_timeouts", "check_flags", "check_release_pin", "check_docs"):
        monkeypatch.setattr(pf, name, skip)
    stub(tmp_path, f"print({WARN1!r}); sys.exit(1)\n")
    checks = pf.general_checks(pf.RunPlan(root=tmp_path, release=release, env=dict(os.environ)))
    names = [c.name for c in checks]
    want = ["disk", "toolchain", "binaries"] + (["ssh-keygen", "keys"] if release else []) + [
        "tree", "setup", "sidecar scope", "resources", "timeouts", "flags", "git maintenance"] + (
        ["release pin", "documents"] if release else [])
    assert names == want
    gm = checks[names.index("git maintenance")]
    assert gm.ok and gm.findings == [] and gm.notes[0].startswith("git_maint: check --preflight exited 1")
    assert pf.Result(checks).ok


def test_real_git_maint_on_this_checkout_is_note_only() -> None:
    """The real tool on this checkout: whatever it finds, the check passes. Its cost is the check's seconds."""
    c = pf.timed("git maintenance", lambda c: pf.check_git_maint(c, REPO, dict(os.environ)))
    assert c.ok, c.findings
    assert c.notes


# ------------------------------------------------------------------------------------------------- sabotage

SAB_OLD = "    for x in lines:\n        c.note(x)\n"
SAB_NEW = "    for x in lines:\n        c.fail(R_SETUP, x)\n"
PROBE = ("import os, sys\nfrom pathlib import Path\nfrom custodes_cert import preflight as pf\n"
         "c = pf.Check('git maintenance')\npf.check_git_maint(c, Path(sys.argv[1]), dict(os.environ))\n"
         "print('OK' if c.ok and c.notes else 'REFUSED')\n")


def probe(pkg_root: Path, co: Path) -> str:
    env = dict(os.environ, PYTHONPATH=str(pkg_root), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", PROBE, str(co)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_sabotage_warning_turned_refusal_is_caught(tmp_path: Path) -> None:
    co = tmp_path / "co"
    stub(co, f"print({WARN1!r})\n")
    good = tmp_path / "good"
    shutil.copytree(REPO / "python" / "custodes_cert", good / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    assert probe(good, co) == "OK"
    bad = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(good, bad)
    src = (bad / "custodes_cert" / "preflight.py").read_text(encoding="utf-8")
    assert src.count(SAB_OLD) == 1
    (bad / "custodes_cert" / "preflight.py").write_text(src.replace(SAB_OLD, SAB_NEW), encoding="utf-8")
    assert probe(bad, co) == "REFUSED", "sabotage (a warning made a refusal) not caught"
