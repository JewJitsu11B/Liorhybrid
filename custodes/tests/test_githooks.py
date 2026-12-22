"""The tracked post-merge and post-rewrite hooks (<repository top>/.githooks, beside pre-commit, active with
core.hooksPath=.githooks): each runs custodes/tools/hooks/<name> (git_maint fix --only generated-stale) and never
fails a git command, whatever that hook does or when it is missing. They supplement the mandatory checks: they
call nothing but the maintenance hook and skip nothing. Sabotage: a wrapper that no longer calls the hook, and one
that passes the hook's failure on, must both be caught.

In a checkout without the Liorhybrid top (the custodes mirror) there is no tracked .githooks/post-merge; skipped."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent          # custodes/
TOP = REPO.parent                                      # the repository top holding .githooks/
HOOKS = ("post-merge", "post-rewrite")
CALL = 'hook="$top/custodes/tools/hooks/{name}"'

pytestmark = pytest.mark.skipif(not all((TOP / ".githooks" / h).is_file() for h in HOOKS),
                                reason="no tracked .githooks/ beside custodes/ (custodes mirror)")


def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    r = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    if check:
        assert r.returncode == 0, (args, r.stdout, r.stderr)
    return r


def world(tmp: Path, inner: str | None, wrappers: dict[str, str] | None = None) -> Path:
    """A repository with the tracked wrappers (or the given texts) in .githooks and core.hooksPath set; `inner` is
    the body of custodes/tools/hooks/<name> (None: no such hook). Every hook run appends a line to hooks.log."""
    w = tmp / "w"
    (w / ".githooks").mkdir(parents=True)
    for h in HOOKS:
        p = w / ".githooks" / h
        p.write_text(wrappers[h] if wrappers else (TOP / ".githooks" / h).read_text(encoding="utf-8"),
                     encoding="utf-8")
        p.chmod(0o755)
        if inner is not None:
            q = w / "custodes" / "tools" / "hooks" / h
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(f'#!/bin/bash\necho "{h} $*" >> "{tmp}/hooks.log"\n{inner}\n', encoding="utf-8")
            q.chmod(0o755)
    git(w, "init", "-q", "-b", "main")
    git(w, "config", "core.hooksPath", ".githooks")
    (w / "a.txt").write_text("a\n", encoding="utf-8")
    git(w, "add", "-A")
    git(w, "commit", "-q", "-m", "a")
    return w


def merge_and_amend(w: Path) -> tuple[int, int]:
    git(w, "checkout", "-q", "-b", "side")
    (w / "b.txt").write_text("b\n", encoding="utf-8")
    git(w, "add", "b.txt")
    git(w, "commit", "-q", "-m", "b")
    git(w, "checkout", "-q", "main")
    (w / "c.txt").write_text("c\n", encoding="utf-8")
    git(w, "add", "c.txt")
    git(w, "commit", "-q", "-m", "c")
    m = git(w, "merge", "-q", "--no-edit", "side", check=False)
    a = git(w, "commit", "-q", "--amend", "-m", "c amended", check=False)
    return m.returncode, a.returncode


def log(tmp: Path) -> list[str]:
    p = tmp / "hooks.log"
    return p.read_text(encoding="utf-8").splitlines() if p.is_file() else []


@pytest.mark.parametrize("inner", ["exit 0", "exit 1", "kill -9 $$"])
def test_hooks_run_and_never_fail_git(tmp_path: Path, inner: str) -> None:
    w = world(tmp_path, inner)
    assert merge_and_amend(w) == (0, 0)
    assert log(tmp_path) == ["post-merge 0", "post-rewrite amend"]
    assert git(w, "log", "-1", "--format=%s").stdout.strip() == "c amended"


def test_missing_maintenance_hook_never_fails_git(tmp_path: Path) -> None:
    w = world(tmp_path, None)
    assert merge_and_amend(w) == (0, 0)
    assert log(tmp_path) == []


@pytest.mark.parametrize("name", HOOKS)
def test_wrapper_exits_zero_when_the_hook_fails(tmp_path: Path, name: str) -> None:
    w = world(tmp_path, "exit 7")
    r = subprocess.run(["sh", str(w / ".githooks" / name), "x"], cwd=w, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and log(tmp_path) == [f"{name} x"]


@pytest.mark.parametrize("name", HOOKS)
def test_wrappers_call_only_the_maintenance_hook(name: str) -> None:
    text = (TOP / ".githooks" / name).read_text(encoding="utf-8")
    assert os.access(TOP / ".githooks" / name, os.X_OK)
    code = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    assert code == ["top=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0", CALL.format(name=name),
                    '[ -f "$hook" ] && bash "$hook" "$@"', "exit 0"]
    assert (REPO / "tools" / "hooks" / name).is_file()
    assert (TOP / ".githooks" / "pre-commit").is_file()           # beside the tracked pre-commit, unchanged


def test_sabotage_wrapper_that_skips_the_hook_is_caught(tmp_path: Path) -> None:
    texts = {h: (TOP / ".githooks" / h).read_text(encoding="utf-8").replace(
        '[ -f "$hook" ] && bash "$hook" "$@"\n', "") for h in HOOKS}
    assert all(t != (TOP / ".githooks" / h).read_text(encoding="utf-8") for h, t in texts.items())
    w = world(tmp_path, "exit 0", texts)
    assert merge_and_amend(w) == (0, 0)
    assert log(tmp_path) != ["post-merge 0", "post-rewrite amend"], "sabotage (hook not called) not caught"


def test_sabotage_wrapper_that_passes_the_failure_on_is_caught(tmp_path: Path) -> None:
    texts = {h: (TOP / ".githooks" / h).read_text(encoding="utf-8").replace(
        '[ -f "$hook" ] && bash "$hook" "$@"\nexit 0\n', '[ -f "$hook" ] && bash "$hook" "$@"\nexit $?\n')
        for h in HOOKS}
    assert all(t != (TOP / ".githooks" / h).read_text(encoding="utf-8") for h, t in texts.items())
    w = world(tmp_path, "exit 7", texts)
    r = subprocess.run(["sh", str(w / ".githooks" / "post-merge"), "0"], cwd=w, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode != 0, "sabotage (failure passed on) not caught"


def test_install_hooks_leaves_the_tracked_wrappers_alone(tmp_path: Path) -> None:
    """tools/install_hooks.sh in a clone whose core.hooksPath is the tracked .githooks: the tracked post-merge and
    post-rewrite are not overwritten (no dirty tree), and commit-msg is still installed."""
    w = world(tmp_path, "exit 0")
    shutil.copy(REPO / "tools" / "install_hooks.sh", w / "custodes" / "tools" / "install_hooks.sh")
    shutil.copy(REPO / "tools" / "hooks" / "commit-msg", w / "custodes" / "tools" / "hooks" / "commit-msg")
    git(w, "add", "-A")
    git(w, "commit", "-q", "-m", "tools")
    before = {h: (w / ".githooks" / h).read_bytes() for h in HOOKS}
    r = subprocess.run(["bash", str(w / "custodes" / "tools" / "install_hooks.sh")], cwd=w / "custodes",
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert {h: (w / ".githooks" / h).read_bytes() for h in HOOKS} == before
    assert git(w, "status", "--porcelain", "--", ".githooks/post-merge", ".githooks/post-rewrite").stdout == ""
    assert "commit-msg installed" in r.stdout
