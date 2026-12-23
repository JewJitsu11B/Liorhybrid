"""tools/git_maint.py on throwaway repositories in a temporary folder: every finding kind of `check` on a planted
case and its clean control, `fix` (regeneration, copy sync, copy-conflict, other work left alone), `rebase-main`
(the PR 94 case end to end, and a source conflict that aborts), `publish` refusing a stale branch, `prune` (dry run,
dirty and unmerged worktrees kept), and the post-rewrite and post-merge hooks (install, run, never fail a git command).

Nothing here touches a real repository, the real copies config or the real incident log: git runs with a private
global config, gh is a fake printing a planted PR list, CUSTODES_COPIES points into the temporary folder, and the
incident log is the private one of conftest.py (checked unchanged around every test). Sabotages, each run on a copy
of git_maint.py by test_sabotage_is_caught: fix staging non-generated files, rebase-main resolving a source
conflict, prune ignoring the dirty check, and check dropping the unpushed kind."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent                       # custodes/
GM = Path(os.environ.get("CUSTODES_SABOTAGE_GITMAINT") or REPO / "tools" / "git_maint.py")
REAL_LOG = Path.home() / ".cache" / "custodes" / "incidents" / "incidents.jsonl"
REAL_COPIES = Path.home() / ".config" / "custodes" / "copies.toml"
FIX_MESSAGE = "Generated files regenerated (git_maint fix)"
SYNC_MESSAGE = "Copy synced (git_maint fix)"

GEN_TOY = '''"""A toy generator: GEN.md lists the tracked files (like the repository maps); --check exits 1 when stale."""
import os
import subprocess
import sys

files = sorted(p for p in subprocess.run(["git", "ls-files"], capture_output=True, text=True,
                                         check=True).stdout.splitlines() if p != "GEN.md")
text = "# generated\\n" + "".join(f"- {p}\\n" for p in files)
old = open("GEN.md", encoding="utf-8").read() if os.path.exists("GEN.md") else None
if "--check" in sys.argv:
    sys.exit(0 if old == text else 1)
if old != text:
    with open("GEN.md", "w", encoding="utf-8") as fh:
        fh.write(text)
'''
REGISTRY = '''schema = "custodes.generated/1"
behind_main = 20
[[generated]]
name = "toy map"
paths = ["GEN.md"]
generate = ["{python}", "custodes/tools/gen_toy.py"]
check = ["{python}", "custodes/tools/gen_toy.py", "--check"]
requires = "custodes/tools/gen_toy.py"
'''
FAKE_GH = '#!/bin/sh\nif [ "$1 $2" = "pr list" ]; then cat "$FAKE_GH_JSON"; else exit 1; fi\n'


def _stat(p: Path) -> tuple[int, int] | None:
    return (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A private git config, a fake gh with no PRs, no copies config; the real log and config stay unchanged."""
    d = tmp_path_factory.mktemp("gitmaint_env")
    cfg = d / "gitconfig"
    cfg.write_text("[user]\n\tname = t\n\temail = t@example.invalid\n[commit]\n\tgpgsign = false\n"
                   "[init]\n\tdefaultBranch = main\n[advice]\n\tdetachedHead = false\n", encoding="utf-8")
    gh = d / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (d / "prs.json").write_text("[]", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("CUSTODES_GH", str(gh))
    monkeypatch.setenv("FAKE_GH_JSON", str(d / "prs.json"))
    monkeypatch.setenv("CUSTODES_COPIES", str(d / "absent-copies.toml"))
    monkeypatch.delenv("CUSTODES_GIT_MAINT_HOOK", raising=False)
    assert Path(os.environ["CUSTODES_INCIDENTS"]).resolve() != REAL_LOG.resolve()
    before = (_stat(REAL_LOG), _stat(REAL_COPIES))
    yield
    assert (_stat(REAL_LOG), _stat(REAL_COPIES)) == before


# --------------------------------------------------------------------------------------------- helpers

def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, timeout=60,
                       env={**os.environ, "GIT_EDITOR": "true"})
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout


def gm(repo: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(GM), *args, "--repo", str(repo)], capture_output=True, text=True,
                          check=False, timeout=300, env={**os.environ, **(env or {})})


def regen(repo: Path) -> None:
    subprocess.run([sys.executable, "custodes/tools/gen_toy.py"], cwd=repo, check=True, timeout=60)


def commit(repo: Path, name: str, text: str, msg: str, fresh: bool = True) -> str:
    """Write and commit a file; with fresh=True GEN.md is regenerated into the same commit."""
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    git(repo, "add", name)
    if fresh:
        regen(repo)
        git(repo, "add", "GEN.md")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD").strip()


def world(tmp: Path) -> Path:
    """A repository `work` on main with a toy registry and generator, pushed to a bare `origin`."""
    origin, work = tmp / "origin.git", tmp / "work"
    git(tmp, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp, "init", "-q", "-b", "main", str(work))
    (work / "custodes" / "tools").mkdir(parents=True)
    (work / "custodes" / "tools" / "gen_toy.py").write_text(GEN_TOY, encoding="utf-8")
    (work / "custodes" / "tools" / "generated.toml").write_text(REGISTRY, encoding="utf-8")
    (work / "README.txt").write_text("base\n", encoding="utf-8")
    git(work, "add", "-A")
    regen(work)
    git(work, "add", "GEN.md")
    git(work, "commit", "-q", "-m", "base")
    git(work, "remote", "add", "origin", str(origin))
    git(work, "push", "-q", "-u", "origin", "main")
    return work


def worktree(work: Path, branch: str) -> Path:
    path = work.parent / branch
    git(work, "worktree", "add", "-q", "-b", branch, str(path), "origin/main")
    return path


def set_prs(prs: Sequence[dict[str, object]]) -> None:
    Path(os.environ["FAKE_GH_JSON"]).write_text(json.dumps(list(prs)), encoding="utf-8")


def incidents() -> list[dict[str, object]]:
    p = Path(os.environ["CUSTODES_INCIDENTS"])
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def kinds(r: subprocess.CompletedProcess[str]) -> set[str]:
    return {ln.split(":", 1)[0] for ln in r.stdout.splitlines() if ln and not ln.startswith((" ", "note", "git_"))}


def copies(tmp: Path, external: Path, repo_path: str, source: str = "external") -> Path:
    cfg = tmp / "copies.toml"
    cfg.write_text(f'schema = "custodes.copies/1"\n[[copy]]\nexternal = "{external}"\nrepo = "{repo_path}"\n'
                   f'source = "{source}"\n', encoding="utf-8")
    os.environ["CUSTODES_COPIES"] = str(cfg)   # restored by the fixture's monkeypatch
    return cfg


# ------------------------------------------------------------------------------------------- check: kinds

def test_generated_stale_detected_and_clean_control(tmp_path: Path) -> None:
    work = world(tmp_path)
    assert gm(work, "check", "--kinds", "generated-stale").returncode == 0
    commit(work, "new.txt", "x", "new file, map not regenerated", fresh=False)
    r = gm(work, "check", "--kinds", "generated-stale")
    assert r.returncode == 1 and kinds(r) == {"generated-stale"}
    assert "resolve:" in r.stdout and "fix --repo" in r.stdout


def test_unpushed_detected_and_clean_control(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    assert gm(feat, "check", "--kinds", "unpushed").returncode == 0           # no commit of its own yet
    commit(feat, "a.txt", "a", "a")
    r = gm(feat, "check", "--kinds", "unpushed")
    assert r.returncode == 1 and kinds(r) == {"unpushed"} and "no remote branch" in r.stdout
    assert "push -u origin feat" in r.stdout
    git(feat, "push", "-q", "-u", "origin", "feat")
    assert gm(feat, "check", "--kinds", "unpushed").returncode == 0
    commit(feat, "b.txt", "b", "b")
    r = gm(feat, "check", "--kinds", "unpushed")
    assert r.returncode == 1 and "not on origin/feat" in r.stdout


def test_no_pr_detected_and_clean_controls(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    sha = commit(feat, "a.txt", "a", "a")
    git(feat, "push", "-q", "-u", "origin", "feat")
    r = gm(feat, "check", "--kinds", "no-pr")
    assert r.returncode == 1 and kinds(r) == {"no-pr"} and "publish" in r.stdout
    set_prs([{"number": 5, "state": "CLOSED", "headRefName": "feat", "headRefOid": sha}])
    assert gm(feat, "check", "--kinds", "no-pr").returncode == 1                # closed unmerged: still no PR
    set_prs([{"number": 6, "state": "OPEN", "headRefName": "feat", "headRefOid": sha}])
    assert gm(feat, "check", "--kinds", "no-pr").returncode == 0
    set_prs([{"number": 7, "state": "MERGED", "headRefName": "feat", "headRefOid": sha}])
    assert gm(feat, "check", "--kinds", "no-pr").returncode == 0                # squash merged: read from gh
    set_prs([{"number": 8, "state": "OPEN", "headRefName": "feat", "headRefOid": sha, "isCrossRepository": True}])
    assert gm(feat, "check", "--kinds", "no-pr").returncode == 1                # a fork's branch is not ours
    r = gm(feat, "check", "--kinds", "no-pr", env={"CUSTODES_GH": "false"})
    assert r.returncode == 0 and "gh unavailable" in r.stdout                   # skipped with a warning


def test_behind_main_detected_and_clean_control(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    for n in range(3):
        commit(work, f"m{n}.txt", "m", f"main {n}")
    git(work, "push", "-q", "origin", "main")
    r = gm(feat, "check", "--kinds", "behind-main", "--behind", "2")
    assert r.returncode == 1 and kinds(r) == {"behind-main"} and "3 commits behind origin/main" in r.stdout
    assert "rebase-main" in r.stdout
    assert gm(feat, "check", "--kinds", "behind-main", "--behind", "3").returncode == 0
    assert gm(feat, "check", "--kinds", "behind-main").returncode == 0           # the registry's 20


def test_dirty_kinds_detected_and_clean_control(tmp_path: Path) -> None:
    work = world(tmp_path)
    k = ("--kinds", "dirty,dirty-generated-only")
    assert gm(work, "check", *k).returncode == 0
    (work / "GEN.md").write_text("hand edited\n", encoding="utf-8")
    r = gm(work, "check", *k)
    assert r.returncode == 1 and kinds(r) == {"dirty-generated-only"}
    (work / "README.txt").write_text("changed\n", encoding="utf-8")
    r = gm(work, "check", *k)
    assert r.returncode == 1 and kinds(r) == {"dirty"} and "never touched" in r.stdout


def test_prunable_detected_and_controls(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat, opened = worktree(work, "feat"), worktree(work, "opened")
    sha = commit(feat, "a.txt", "a", "a")
    sha2 = commit(opened, "b.txt", "b", "b")
    set_prs([{"number": 1, "state": "MERGED", "headRefName": "feat", "headRefOid": sha},
             {"number": 2, "state": "OPEN", "headRefName": "opened", "headRefOid": sha2}])
    r = gm(work, "check", "--all-worktrees", "--kinds", "prunable")
    assert r.returncode == 1 and kinds(r) == {"prunable"}
    assert f"prunable: {feat} " in r.stdout and str(opened) not in r.stdout.split("note:")[0]
    r = gm(feat, "check", "--kinds", "prunable")                                # never the worktree run in
    assert r.returncode == 0
    commit(feat, "c.txt", "c", "after the PR")
    assert gm(work, "check", "--all-worktrees", "--kinds", "prunable").returncode == 0


def test_copy_drift_detected_and_clean_control(tmp_path: Path) -> None:
    work = world(tmp_path)
    r = gm(work, "check", "--kinds", "copy-drift")
    assert r.returncode == 0 and "copies config" in r.stdout                    # no config: skipped, noted
    commit(work, "docs/PLAN.md", "v1\n", "plan")
    ext = tmp_path / "briefs" / "PLAN.md"
    ext.parent.mkdir()
    ext.write_text("v1\n", encoding="utf-8")
    copies(tmp_path, ext, "docs/PLAN.md")
    assert gm(work, "check", "--kinds", "copy-drift").returncode == 0
    ext.write_text("v2\n", encoding="utf-8")
    r = gm(work, "check", "--kinds", "copy-drift")
    assert r.returncode == 1 and kinds(r) == {"copy-drift"} and "source:" in r.stdout


def test_preflight_mode_warns_and_always_exits_0(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    r = gm(feat, "check", "--preflight")
    assert r.returncode == 0 and r.stdout == ""                                 # clean: silent
    commit(feat, "a.txt", "a", "a", fresh=False)
    (feat / "README.txt").write_text("dirty is not a preflight warning here\n", encoding="utf-8")
    r = gm(feat, "check", "--preflight")
    assert r.returncode == 0
    assert {ln.split(":")[0] for ln in r.stdout.splitlines()} == {"WARN generated-stale", "WARN unpushed"}
    (tmp_path / "plain").mkdir()
    r = gm(tmp_path / "plain", "check", "--preflight")
    assert r.returncode == 0 and r.stdout.startswith("WARN git_maint: not checked")


def test_setup_error_exits_2(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    assert gm(tmp_path / "plain", "check").returncode == 2                     # not a repository
    work = world(tmp_path)
    (work / "custodes" / "tools" / "generated.toml").write_text('schema = "other/1"\n', encoding="utf-8")
    r = gm(work, "check")
    assert r.returncode == 2 and "schema" in r.stderr


# ---------------------------------------------------------------------------------------------------- fix

def test_fix_regenerates_commits_records_and_is_idempotent(tmp_path: Path) -> None:
    work = world(tmp_path)
    commit(work, "new.txt", "x", "new file, map not regenerated", fresh=False)
    remote_before = git(work, "rev-parse", "origin/main")
    r = gm(work, "fix")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "regenerate toy map" in r.stdout and "committed" in r.stdout
    msg = git(work, "log", "-1", "--format=%B")
    assert msg.startswith(FIX_MESSAGE) and "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" in msg
    assert git(work, "show", "--name-only", "--format=", "HEAD").split() == ["GEN.md"]
    assert gm(work, "check", "--kinds", "generated-stale,dirty,dirty-generated-only").returncode == 0
    assert git(work, "rev-parse", "origin/main") == remote_before              # never pushes
    (inc,) = incidents()
    assert inc["category"] == "E-STALE" and inc["draft"] is True and inc["source"] == "git_maint"
    assert inc["refs"] == [git(work, "rev-parse", "HEAD").strip()] and "git_maint fix" in str(inc["fix"])
    head = git(work, "rev-parse", "HEAD")
    r = gm(work, "fix")
    assert r.returncode == 0 and "current" in r.stdout
    assert git(work, "rev-parse", "HEAD") == head and len(incidents()) == 1


def test_fix_resolves_dirty_generated_only(tmp_path: Path) -> None:
    work = world(tmp_path)
    (work / "GEN.md").write_text("hand edited\n", encoding="utf-8")
    assert gm(work, "fix").returncode == 0
    assert git(work, "status", "--porcelain") == ""
    assert gm(work, "check", "--kinds", "generated-stale,dirty-generated-only").returncode == 0


def test_fix_leaves_a_dirty_worktrees_other_files_alone(tmp_path: Path) -> None:
    work = world(tmp_path)
    commit(work, "new.txt", "x", "new file, map not regenerated", fresh=False)
    (work / "README.txt").write_text("work in progress\n", encoding="utf-8")
    (work / "notes.txt").write_text("untracked\n", encoding="utf-8")
    r = gm(work, "fix")
    assert r.returncode == 0 and "left as they are" in r.stdout
    assert git(work, "show", "--name-only", "--format=", "HEAD").split() == ["GEN.md"]
    assert git(work, "diff", "--cached", "--name-only") == ""                 # nothing else staged
    status = sorted(git(work, "status", "--porcelain").splitlines())
    assert status == [" M README.txt", "?? notes.txt"]
    assert (work / "README.txt").read_text(encoding="utf-8") == "work in progress\n"


def test_copy_sync_records_syncs_and_reports_conflict(tmp_path: Path) -> None:
    work = world(tmp_path)
    commit(work, "docs/PLAN.md", "v1\n", "plan")
    ext = tmp_path / "briefs" / "PLAN.md"
    ext.parent.mkdir()
    ext.write_text("v0\n", encoding="utf-8")
    cfg = copies(tmp_path, ext, "docs/PLAN.md")
    head = git(work, "rev-parse", "HEAD")
    r = gm(work, "fix")                                                         # differ, no sync recorded
    assert r.returncode == 1 and "copy-conflict" in r.stdout and "no sync recorded" in r.stdout
    assert git(work, "rev-parse", "HEAD") == head and ext.read_text(encoding="utf-8") == "v0\n"
    ext.write_text("v1\n", encoding="utf-8")                                    # reconciled by hand
    r = gm(work, "fix")
    assert r.returncode == 0 and "sync recorded" in r.stdout and cfg.with_name("copies.state.json").is_file()
    ext.write_text("v2\n", encoding="utf-8")                                    # the source moves on
    r = gm(work, "fix")
    assert r.returncode == 0, r.stdout
    assert (work / "docs" / "PLAN.md").read_text(encoding="utf-8") == "v2\n"
    assert git(work, "log", "-1", "--format=%s").startswith(SYNC_MESSAGE)
    assert git(work, "show", "--name-only", "--format=", "HEAD").split() == ["docs/PLAN.md"]
    assert any("copy drift" in str(i["what"]) for i in incidents())
    commit(work, "docs/PLAN.md", "edited in the repository\n", "local edit")    # the target edited since
    ext.write_text("v3\n", encoding="utf-8")
    head = git(work, "rev-parse", "HEAD")
    r = gm(work, "fix")
    assert r.returncode == 1 and "copy-conflict" in r.stdout and "edited since the last sync" in r.stdout
    assert git(work, "rev-parse", "HEAD") == head
    assert (work / "docs" / "PLAN.md").read_text(encoding="utf-8") == "edited in the repository\n"
    assert ext.read_text(encoding="utf-8") == "v3\n"


# -------------------------------------------------------------------------------------------- rebase-main

def diverge(work: Path, feat: Path, same_file: bool) -> None:
    """feat and main each add a file (GEN.md then conflicts); with same_file both also edit README.txt."""
    if same_file:
        (feat / "README.txt").write_text("feat's README\n", encoding="utf-8")
        git(feat, "add", "README.txt")
    commit(feat, "a.txt", "a", "feat adds a")
    if same_file:
        (work / "README.txt").write_text("main's README\n", encoding="utf-8")
        git(work, "add", "README.txt")
    commit(work, "b.txt", "b", "main adds b")
    git(work, "push", "-q", "origin", "main")


def test_rebase_main_pr94_case_completes_and_leaves_check_clean(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    diverge(work, feat, same_file=False)
    r = gm(feat, "rebase-main")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "conflict in generated GEN.md" in r.stdout
    git(feat, "merge-base", "--is-ancestor", "origin/main", "HEAD")
    gen = (feat / "GEN.md").read_text(encoding="utf-8")
    assert "- a.txt" in gen and "- b.txt" in gen
    assert gm(feat, "check", "--kinds", "generated-stale,dirty,dirty-generated-only,behind-main").returncode == 0
    (inc,) = incidents()
    assert "rebase of feat" in str(inc["what"]) and inc["refs"] == [git(feat, "rev-parse", "HEAD").strip()]


def test_rebase_main_source_conflict_aborts_and_changes_nothing(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    diverge(work, feat, same_file=True)
    head = git(feat, "rev-parse", "HEAD")
    r = gm(feat, "rebase-main")
    assert r.returncode == 1 and "source conflicts in README.txt" in r.stdout
    assert git(feat, "rev-parse", "HEAD") == head
    assert git(feat, "status", "--porcelain") == ""
    assert (feat / "README.txt").read_text(encoding="utf-8") == "feat's README\n"
    assert not Path(git(feat, "rev-parse", "--path-format=absolute", "--git-path", "rebase-merge").strip()).exists()
    assert incidents() == []


# ---------------------------------------------------------------------------------------- publish, prune

def test_publish_refuses_a_stale_branch(tmp_path: Path) -> None:
    work = world(tmp_path)
    feat = worktree(work, "feat")
    commit(feat, "a.txt", "a", "a", fresh=False)
    body = tmp_path / "body.md"
    body.write_text("body\n", encoding="utf-8")
    r = gm(feat, "publish", "--title", "t", "--body", str(body))
    assert r.returncode == 1 and "publish refused" in r.stdout and "generated-stale" in r.stdout
    assert git(work, "ls-remote", "origin", "feat") == ""


def test_prune_dry_run_and_never_dirty_or_unmerged(tmp_path: Path) -> None:
    work = world(tmp_path)
    done, dirty, later = worktree(work, "done"), worktree(work, "dirty"), worktree(work, "later")
    prs: list[dict[str, object]] = []
    for n, wt in enumerate((done, dirty, later)):
        prs.append({"number": n + 1, "state": "MERGED", "headRefName": wt.name,
                    "headRefOid": commit(wt, f"{wt.name}.txt", "x", wt.name)})
    set_prs(prs)
    (dirty / "README.txt").write_text("uncommitted\n", encoding="utf-8")
    commit(later, "after.txt", "x", "after the PR's head")
    r = gm(work, "prune")
    assert r.returncode == 0 and "dry run" in r.stdout
    assert f"prunable: {done} " in r.stdout
    assert str(dirty) not in r.stdout and str(later) not in r.stdout
    assert done.is_dir() and dirty.is_dir() and later.is_dir()                 # nothing removed without --yes
    r = gm(work, "prune", "--yes")
    assert r.returncode == 0, r.stdout
    assert not done.exists() and dirty.is_dir() and later.is_dir()
    assert (dirty / "README.txt").read_text(encoding="utf-8") == "uncommitted\n"
    assert "done" in git(work, "branch", "--list", "done")                    # the branch is kept


# --------------------------------------------------------------------------------------------------- hooks

def hooked(tmp: Path) -> Path:
    """world() with this checkout's git_maint, hooks, install script and incident package, hooks installed."""
    work = world(tmp)
    tools = work / "custodes" / "tools"
    shutil.copy(GM, tools / "git_maint.py")
    shutil.copytree(REPO / "tools" / "hooks", tools / "hooks", ignore=shutil.ignore_patterns("*_sabotage_tmp*"))
    shutil.copy(REPO / "tools" / "install_hooks.sh", tools / "install_hooks.sh")
    shutil.copytree(REPO / "python" / "custodes_cert", work / "custodes" / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    git(work, "add", "-A")
    regen(work)
    git(work, "add", "GEN.md")
    git(work, "commit", "-q", "-m", "tools")
    git(work, "push", "-q", "origin", "main")
    r = subprocess.run(["bash", str(tools / "install_hooks.sh")], capture_output=True, text=True, check=False,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    for name in ("commit-msg", "post-rewrite", "post-merge"):
        assert str(tools / "hooks" / name) in (work / ".git" / "hooks" / name).read_text(encoding="utf-8")
    return work


def test_hooks_install_run_and_never_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_PYTHON", sys.executable)
    work = hooked(tmp_path)
    # post-rewrite: the PR 94 case by hand; `rebase --continue` runs no pre-commit hook, the post-rewrite hook fixes
    feat = worktree(work, "feat")
    diverge(work, feat, same_file=False)
    r = subprocess.run(["git", "-C", str(feat), "rebase", "origin/main"], capture_output=True, text=True,
                       check=False, timeout=120)
    assert r.returncode != 0 and "GEN.md" in r.stdout + r.stderr
    git(feat, "checkout", "--ours", "--", "GEN.md")
    git(feat, "add", "GEN.md")
    r = subprocess.run(["git", "-C", str(feat), "rebase", "--continue"], capture_output=True, text=True,
                       check=False, timeout=120, env={**os.environ, "GIT_EDITOR": "true"})
    assert r.returncode == 0, r.stderr
    assert "git_maint: committed" in r.stdout + r.stderr                       # the hook printed what it did
    assert git(feat, "log", "-1", "--format=%s").strip() == FIX_MESSAGE
    assert gm(feat, "check", "--kinds", "generated-stale,dirty,dirty-generated-only").returncode == 0
    # post-merge: a fast-forward merge of a branch that never regenerated
    git(work, "switch", "-q", "-c", "side")
    commit(work, "side.txt", "s", "side, map not regenerated", fresh=False)
    git(work, "switch", "-q", "main")
    r = subprocess.run(["git", "-C", str(work), "merge", "-q", "--ff-only", "side"], capture_output=True, text=True,
                       check=False, timeout=120)
    assert r.returncode == 0, r.stderr
    assert git(work, "log", "-1", "--format=%s").strip() == FIX_MESSAGE
    assert gm(work, "check", "--kinds", "generated-stale").returncode == 0
    # never fails a git command: git_maint missing, then a broken registry
    commit(work, "late.txt", "x", "late, map not regenerated", fresh=False)
    script = work / "custodes" / "tools" / "git_maint.py"
    script.rename(script.with_suffix(".away"))
    r = subprocess.run(["git", "-C", str(work), "commit", "-q", "--amend", "--no-edit"], capture_output=True,
                       text=True, check=False, timeout=120)
    script.with_suffix(".away").rename(script)
    assert r.returncode == 0 and "post-rewrite: git_maint fix exited" in r.stderr
    (work / "custodes" / "tools" / "generated.toml").write_text("not toml [", encoding="utf-8")
    git(work, "add", "-A")
    r = subprocess.run(["git", "-C", str(work), "commit", "-q", "--amend", "--no-edit"], capture_output=True,
                       text=True, check=False, timeout=120)
    assert r.returncode == 0 and "setup error" in r.stderr
    r = subprocess.run(["git", "-C", str(work), "commit", "-q", "--amend", "--no-edit"], capture_output=True,
                       text=True, check=False, timeout=120, env={**os.environ, "CUSTODES_GIT_MAINT_HOOK": "off"})
    assert r.returncode == 0 and "git_maint" not in r.stdout + r.stderr       # off: nothing at all


def test_install_hooks_leaves_a_foreign_hook_alone(tmp_path: Path) -> None:
    work = hooked(tmp_path)
    hook = work / ".git" / "hooks" / "post-merge"
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    r = subprocess.run(["bash", str(work / "custodes" / "tools" / "install_hooks.sh")], capture_output=True,
                       text=True, check=False, timeout=60)
    assert r.returncode == 1 and "not ours" in r.stderr and "nothing installed" in r.stderr
    assert hook.read_text(encoding="utf-8") == "#!/bin/sh\nexit 0\n"


# ------------------------------------------------------------------------------------------------ sabotage

SABOTAGES = {   # name -> (original, sabotaged, a test that must fail on the sabotaged copy); all in git_maint.py
    "fix_stages_non_generated_files": (
        '    r = git(top, "add", "--", *present)\n', '    r = git(top, "add", "-A")\n',
        "test_fix_leaves_a_dirty_worktrees_other_files_alone"),
    "rebase_main_resolves_a_source_conflict": (
        "        if not conflicted or any(c not in gen for c in conflicted):\n", "        if not conflicted:\n",
        "test_rebase_main_source_conflict_aborts_and_changes_nothing"),
    "prune_ignores_the_dirty_check": (
        "        if f.changed:\n            f.notes.append(f\"not prunable: PR",
        "        if False:\n            f.notes.append(f\"not prunable: PR",
        "test_prune_dry_run_and_never_dirty_or_unmerged"),
    "check_drops_unpushed": (
        "    if unpushed_n:\n", "    if False and unpushed_n:\n",
        "test_unpushed_detected_and_clean_control"),
}


def run_test(gm_copy: Path, test: str) -> int:
    env = dict(os.environ, CUSTODES_SABOTAGE_GITMAINT=str(gm_copy), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                        f"{Path(__file__).resolve()}::{test}"], cwd=REPO, env=env, capture_output=True, text=True,
                       check=False, timeout=600)
    return r.returncode


@pytest.mark.parametrize("name", sorted(SABOTAGES))
def test_sabotage_is_caught(tmp_path: Path, name: str) -> None:
    old, new_text, test = SABOTAGES[name]
    top = tmp_path / "gitmaint_sabotage_tmp" / "custodes"
    (top / "tools").mkdir(parents=True)
    shutil.copy(REPO / "tools" / "git_maint.py", top / "tools" / "git_maint.py")
    shutil.copytree(REPO / "python" / "custodes_cert", top / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    copy = top / "tools" / "git_maint.py"
    try:
        assert run_test(copy, test) == 0                              # control: the copy as shipped passes
        text = copy.read_text(encoding="utf-8")
        assert text.count(old) == 1
        copy.write_text(text.replace(old, new_text), encoding="utf-8")
        assert run_test(copy, test) == 1                              # sabotaged: the test fails, caught
    finally:
        shutil.rmtree(top.parent)
    assert not top.parent.exists()
