"""The release launch checklist, enforced by the runner (Phase 0 item 3; python/custodes_cert/launchcheck.py).

A guard on command text misses an indirect launch, so the runner refuses a release run itself unless a METT-TC
checklist is named, validates, is fresh and was made for the commit being run. Fixtures: no checklist, a stale
one and one for another commit are refused; a valid one passes. Sabotage: with the check removed from the runner,
the no-checklist release gets past the point where it is refused. Non-release runs never read a checklist."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import launchcheck as lc, receipt as receipt_mod, release_pin as pin_mod, runner, sign as sign_mod, smoke as smoke_mod  # noqa: E402
from tests.release_checklist_helper import checklist  # noqa: E402

def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def repo(tmp: Path) -> tuple[Path, str]:
    root = tmp / "co"
    root.mkdir()
    (root / "f").write_text("x\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "c")
    return root, git(root, "rev-parse", "HEAD")


def test_release_without_a_checklist_is_refused(tmp_path: Path) -> None:
    root, _ = repo(tmp_path)
    probs = lc.release_problems(root, None, env={})
    assert len(probs) == 1 and probs[0].startswith("no checklist"), probs


def test_valid_checklist_passes(tmp_path: Path) -> None:
    root, commit = repo(tmp_path)
    assert lc.release_problems(root, checklist(tmp_path, commit), env={}) == []
    # by environment variable, as a script launching the runner would name it
    assert lc.release_problems(root, None, env={lc.CHECKLIST_ENV: str(tmp_path / "chk_release.md")}) == []


def test_stale_checklist_is_refused(tmp_path: Path) -> None:
    root, commit = repo(tmp_path)
    p = checklist(tmp_path, commit, created=time.time() - 13 * 3600)
    assert any("h old (limit 12 h)" in x for x in lc.release_problems(root, p, env={}))


def test_checklist_for_another_commit_is_refused(tmp_path: Path) -> None:
    root, _ = repo(tmp_path)
    p = checklist(tmp_path, "0123456789abcdef0123456789abcdef01234567")
    assert any("is not the commit being run" in x for x in lc.release_problems(root, p, env={}))


def test_hold_missing_obligation_and_unreadable_sops_are_refused(tmp_path: Path) -> None:
    root, commit = repo(tmp_path)
    p = checklist(tmp_path, commit, extra="- [X-1] HOLD: disk short\n")
    assert any("[X-1] is HOLD" in x for x in lc.release_problems(root, p, env={}))
    p.write_text(p.read_text(encoding="utf-8").replace("- [REL-KEYS]", "- [OTHER]"), encoding="utf-8")
    assert any("[REL-KEYS] required by SOP-REL is missing" in x for x in lc.release_problems(root, p, env={}))
    assert any("not checkable" in x for x in
               lc.release_problems(root, p, env={lc.SOPS_ENV: str(tmp_path / "absent.json")}))


# ------------------------------------------------------------------------------------------ in the runner

def release_run(root: Path, tmp: Path) -> runner.RunConfig:
    return runner.RunConfig(steps="all", release=True, no_waivers=True,
                            report_dir=tmp / "rep")


def bypass_earlier_release_checks(monkeypatch: pytest.MonkeyPatch, smoke_passed: bool = True) -> None:
    """Get a release run to the checklist check: signing and the release pin are tested elsewhere."""
    def yes(root: Path) -> bool:
        return True

    def key(root: Path) -> Path:
        return Path("/nonexistent/release")

    def principal(k: Path, root: Path) -> str:
        return runner.RELEASE_PRINCIPAL

    def no_problem(root: Path) -> None:
        return None

    monkeypatch.setattr(sign_mod, "enabled", yes)
    monkeypatch.setattr(sign_mod, "signing_key", key)
    monkeypatch.setattr(receipt_mod, "principal_of", principal)
    monkeypatch.setattr(pin_mod, "problem", no_problem)

    def no_problems(root: Path, path: Path | None) -> list[str]:
        return []

    if smoke_passed:   # the smoke receipt, read after the checklist, is tested in tests/test_fail_closed.py
        monkeypatch.setattr(smoke_mod, "release_problems", no_problems)

    class Reached(Exception):
        pass

    def stop(*a: object, **k: object) -> None:
        raise Reached("past the checklist check")

    monkeypatch.setattr(runner, "_prepare_report_dir", stop)


def registry() -> runner.Registry:
    return runner.load_registry(REPO)


def test_runner_refuses_a_release_without_a_checklist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = repo(tmp_path)
    monkeypatch.delenv(lc.CHECKLIST_ENV, raising=False)
    bypass_earlier_release_checks(monkeypatch)
    with pytest.raises(runner.PreflightRefused, match=lc.R_CHECKLIST):
        runner._run(registry(), release_run(root, tmp_path), root,  # pyright: ignore[reportPrivateUsage]
                    on_event=None, cancel=None, pre=None)


def test_runner_accepts_a_release_with_a_valid_checklist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, commit = repo(tmp_path)
    bypass_earlier_release_checks(monkeypatch)
    cfg = release_run(root, tmp_path)
    cfg.checklist = checklist(tmp_path, commit)
    with pytest.raises(Exception, match="past the checklist check"):
        runner._run(registry(), cfg, root, on_event=None, cancel=None, pre=None)  # pyright: ignore[reportPrivateUsage]


def test_sabotage_without_the_check_no_checklist_gets_through(tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: the runner's call to the checklist check removed, the no-checklist release is not refused."""
    root, _ = repo(tmp_path)
    monkeypatch.delenv(lc.CHECKLIST_ENV, raising=False)
    bypass_earlier_release_checks(monkeypatch)
    def none_found(*a: object, **k: object) -> list[str]:
        return []

    monkeypatch.setattr(lc, "release_problems", none_found)
    with pytest.raises(Exception, match="past the checklist check"):
        runner._run(registry(), release_run(root, tmp_path), root,  # pyright: ignore[reportPrivateUsage]
                    on_event=None, cancel=None, pre=None)


def test_non_release_run_never_reads_a_checklist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = repo(tmp_path)

    def boom(*a: object, **k: object) -> list[str]:
        raise AssertionError("a non-release run read the checklist")

    monkeypatch.setattr(lc, "release_problems", boom)
    def no(root: Path) -> bool:
        return False

    monkeypatch.setattr(sign_mod, "enabled", no)

    class Reached(Exception):
        pass

    def stop(*a: object, **k: object) -> None:
        raise Reached("non-release run proceeds")

    monkeypatch.setattr(runner, "_prepare_report_dir", stop)
    with pytest.raises(Reached):
        runner._run(registry(), runner.RunConfig(steps=["g0"], report_dir=tmp_path / "rep"), root,  # pyright: ignore[reportPrivateUsage]
                    on_event=None, cancel=None, pre=None)
