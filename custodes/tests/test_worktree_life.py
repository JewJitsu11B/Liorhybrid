"""tools/worktree_life.py on throwaway repositories in a temporary folder: provision (packages hard-linked, a shared
packages link kept as a link, refused under a diskguard hold with a draft incident), the lifecycle end to end
(provisioned, active, completed, retired, reclaimed), complete and retire refusing uncommitted, untracked or unpushed
work, reclaim refusing without the owner's authorization or after the worktree changed, retire and reclaim refusing
a load-bearing worktree (a venv .pth pointing into it, or a load_bearing registry reason), the hash chain catching an
edited or deleted line, and backfill keeping git's prunable metadata apart from reclaimable bytes.

Nothing here touches a real repository, the real registry or the real incident log: git runs with a private global
config, gh is a fake printing a planted PR list, the diskguard is a fake script, CUSTODES_WORKTREE_REGISTRY points
into the temporary folder and the incident log is the private one of conftest.py. Sabotages, each run on a copy of
worktree_life.py by test_sabotage_is_caught: reclaim without authorization, retire ignoring the inventory,
provision ignoring a hold, the chain not checking a line's own sha256, and prunable metadata counted as reclaimable."""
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
WL = Path(os.environ.get("CUSTODES_SABOTAGE_WTLIFE") or REPO / "tools" / "worktree_life.py")
REAL_REG = Path.home() / ".cache" / "custodes" / "worktrees" / "registry.jsonl"
REAL_LOG = Path.home() / ".cache" / "custodes" / "incidents" / "incidents.jsonl"
FAKE_GH = '#!/bin/sh\nif [ "$1 $2" = "pr list" ]; then cat "$FAKE_GH_JSON"; else exit 1; fi\n'
FAKE_GUARD = 'echo "${FAKE_DG_OUT:-ok: fake diskguard}"; exit "${FAKE_DG_RC:-0}"\n'
LAKE = "custodes/lean/.lake"


def _stat(p: Path) -> tuple[int, int] | None:
    return (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    d = tmp_path_factory.mktemp("wtlife_env")
    cfg = d / "gitconfig"
    cfg.write_text("[user]\n\tname = t\n\temail = t@example.invalid\n[commit]\n\tgpgsign = false\n"
                   "[init]\n\tdefaultBranch = main\n[advice]\n\tdetachedHead = false\n", encoding="utf-8")
    gh = d / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (d / "prs.json").write_text("[]", encoding="utf-8")
    (d / "guard.sh").write_text(FAKE_GUARD, encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("CUSTODES_GH", str(gh))
    monkeypatch.setenv("FAKE_GH_JSON", str(d / "prs.json"))
    monkeypatch.setenv("CUSTODES_DISKGUARD", str(d / "guard.sh"))
    monkeypatch.setenv("CUSTODES_WORKTREE_REGISTRY", str(d / "registry.jsonl"))
    monkeypatch.setenv("CUSTODES_COPIES", str(d / "absent-copies.toml"))
    monkeypatch.setenv("CUSTODES_WT_OWNER", "agent-test")
    monkeypatch.setenv("CUSTODES_WT_REF_GLOBS", str(d / "site-packages" / "*.pth"))   # never the real venvs
    monkeypatch.delenv("FAKE_DG_RC", raising=False)
    assert Path(os.environ["CUSTODES_INCIDENTS"]).resolve() != REAL_LOG.resolve()
    before = (_stat(REAL_REG), _stat(REAL_LOG))
    yield
    assert (_stat(REAL_REG), _stat(REAL_LOG)) == before


# --------------------------------------------------------------------------------------------- helpers

def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, timeout=60,
                       env={**os.environ, "GIT_EDITOR": "true"})
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout


def wl(repo: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(WL), *args, "--repo", str(repo)], capture_output=True, text=True,
                          check=False, timeout=300, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})


def registry() -> list[dict[str, object]]:
    p = Path(os.environ["CUSTODES_WORKTREE_REGISTRY"])
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def incidents() -> list[dict[str, object]]:
    p = Path(os.environ["CUSTODES_INCIDENTS"])
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def world(tmp: Path, shared_link: bool = False) -> Path:
    """A repository `work` on main pushed to a bare `origin`, with an ignored Lean .lake (packages, build, config)."""
    origin, work = tmp / "origin.git", tmp / "work"
    git(tmp, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp, "init", "-q", "-b", "main", str(work))
    (work / ".gitignore").write_text(".lake/\n", encoding="utf-8")
    (work / "README.txt").write_text("base\n", encoding="utf-8")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "base")
    git(work, "remote", "add", "origin", str(origin))
    git(work, "push", "-q", "-u", "origin", "main")
    lake = work / LAKE
    pk = tmp / "shared-pkgs" if shared_link else lake / "packages"
    (pk / "mathlib").mkdir(parents=True)
    (pk / "mathlib" / "Big.olean").write_bytes(b"m" * 200_000)
    if shared_link:
        lake.mkdir(parents=True)
        (lake / "packages").symlink_to(pk)
    (lake / "build").mkdir(parents=True)
    (lake / "build" / "Own.olean").write_bytes(b"b" * 100_000)
    (lake / "config").mkdir()
    (lake / "config" / "c.json").write_text("{}", encoding="utf-8")
    return work


def set_prs(prs: Sequence[dict[str, object]]) -> None:
    Path(os.environ["FAKE_GH_JSON"]).write_text(json.dumps(list(prs)), encoding="utf-8")


def pr(num: int, state: str, branch: str, oid: str = "") -> dict[str, object]:
    return {"number": num, "state": state, "headRefName": branch, "headRefOid": oid, "isCrossRepository": False}


def provision(work: Path, branch: str) -> Path:
    path = work.parent / branch
    r = wl(work, "provision", str(path), branch, "--task", f"task-{branch}")
    assert r.returncode == 0, r.stdout + r.stderr
    return path


def commit_push(path: Path, branch: str, name: str = "f.txt") -> str:
    (path / name).write_text("work\n", encoding="utf-8")
    git(path, "add", name)
    git(path, "commit", "-q", "-m", f"work {name}")
    git(path, "push", "-q", "-u", "origin", branch)
    return git(path, "rev-parse", "HEAD").strip()


def token(out: str) -> str:
    line = next(ln for ln in out.splitlines() if "authorization token" in ln)
    return line.split("token for reclaim: ")[1].split()[0]


# ------------------------------------------------------------------------------------------- provision

def test_provision_hard_links_packages_copies_build_and_records(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    src, dst = work / LAKE / "packages/mathlib/Big.olean", path / LAKE / "packages/mathlib/Big.olean"
    assert dst.stat().st_ino == src.stat().st_ino and src.stat().st_nlink == 2          # hard link, no copy
    assert (path / LAKE / "build/Own.olean").stat().st_ino != (work / LAKE / "build/Own.olean").stat().st_ino
    assert (path / LAKE / "config/c.json").is_file()
    regs = registry()
    assert [r["state"] for r in regs] == ["provisioned"]
    assert regs[0]["path"] == str(path.resolve()) and regs[0]["branch"] == "feat" and regs[0]["task"] == "task-feat"
    assert regs[0]["owner"] == "agent-test" and str(regs[0]["time"]).endswith("Z")       # stored in UTC
    assert cast_int(regs[0]["bytes"]) > cast_int(regs[0]["bytes_exclusive"]) > 0       # shared packages not exclusive
    assert wl(work, "verify").returncode == 0
    assert git(path, "status", "--porcelain") == ""                                     # .lake is ignored


def cast_int(v: object) -> int:
    assert isinstance(v, int)
    return v


def test_provision_keeps_a_shared_packages_link(tmp_path: Path) -> None:
    work = world(tmp_path, shared_link=True)
    path = provision(work, "feat")
    link = path / LAKE / "packages"
    assert link.is_symlink() and link.resolve() == (tmp_path / "shared-pkgs").resolve()
    assert "shared folder" in str(registry()[0]["reason"])


def test_provision_refused_under_diskguard_hold(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = work.parent / "feat"
    r = wl(work, "provision", str(path), "feat", "--task", "t",
           env={"FAKE_DG_RC": "3", "FAKE_DG_OUT": "HOLD: / has 40 GB free, needs 10 + 50 reserve = 60 GB"})
    assert r.returncode == 1 and "diskguard holds" in r.stderr and "HOLD" in r.stdout
    assert not path.exists() and registry() == []
    assert "feat" not in git(work, "branch", "--list", "feat")
    inc = incidents()
    assert len(inc) == 1 and inc[0]["category"] == "E-RES" and inc[0]["draft"] is True


# ------------------------------------------------------------------------------------------- lifecycle

def test_lifecycle_end_to_end_and_reclaim_needs_authorization(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    assert wl(work, "activate", str(path), "--task", "T-1").returncode == 0
    head = commit_push(path, "feat")
    assert wl(work, "complete", str(path)).returncode == 0
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "merged PR or --abandon" in r.stderr                  # no PR yet
    set_prs([pr(7, "MERGED", "feat", head)])
    r = wl(work, "retire", str(path))
    assert r.returncode == 0, r.stderr
    tok = token(r.stdout)
    r = wl(work, "reclaim", str(path))
    assert r.returncode == 1 and "no owner authorization" in r.stderr and path.is_dir()
    r = wl(work, "reclaim", str(path), "--authorize", "sam:000000000000")
    assert r.returncode == 1 and "no owner authorization" in r.stderr and path.is_dir()
    r = wl(work, "reclaim", str(path), "--dry-run")
    assert r.returncode == 0 and "dry run" in r.stdout and "still needed" in r.stdout and path.is_dir()
    r = wl(work, "reclaim", str(path), "--authorize", f"sam:{tok}")
    assert r.returncode == 0, r.stderr
    assert not path.exists() and (work / LAKE / "packages/mathlib/Big.olean").stat().st_nlink == 1
    regs = registry()
    assert [x["state"] for x in regs] == ["provisioned", "active", "completed", "retired", "reclaimed"]
    last = regs[-1]
    assert last["authorization"] == {"by": "sam", "token": tok, "retired_sha256": regs[-2]["sha256"]}
    assert cast_int(last["bytes_recovered"]) >= 100_000                                 # the build copy
    assert cast_int(last["bytes_recovered"]) < 200_000 + 100_000                        # not the shared packages
    assert "pr" not in regs[2] and regs[3]["pr"] == 7 and last["pr"] == 7             # read from gh at retire
    assert wl(work, "verify").returncode == 0
    s = wl(work, "status")
    assert s.returncode == 0 and "reclaimed" in s.stdout


def test_complete_refuses_uncommitted_or_unpushed(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    (path / "README.txt").write_text("changed\n", encoding="utf-8")
    r = wl(work, "complete", str(path))
    assert r.returncode == 1 and "uncommitted" in r.stderr
    git(path, "commit", "-q", "-am", "local only")
    r = wl(work, "complete", str(path))
    assert r.returncode == 1 and "not on origin" in r.stderr
    git(path, "push", "-q", "-u", "origin", "feat")
    assert wl(work, "complete", str(path)).returncode == 0


def test_retire_refuses_uncommitted_untracked_or_unpushed_work(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    head = commit_push(path, "feat")
    set_prs([pr(8, "MERGED", "feat", head)])
    (path / "g.txt").write_text("local\n", encoding="utf-8")
    git(path, "add", "g.txt")
    git(path, "commit", "-q", "-m", "unpushed")
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "unpushed: " in r.stdout and "--accept-loss" in r.stderr
    git(path, "push", "-q")
    (path / "notes.txt").write_text("scratch\n", encoding="utf-8")
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "untracked: notes.txt" in r.stdout
    (path / "notes.txt").unlink()
    (path / "README.txt").write_text("edited\n", encoding="utf-8")
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "uncommitted: README.txt" in r.stdout
    assert [x["state"] for x in registry()] == ["provisioned"]
    r = wl(work, "retire", str(path), "--accept-loss")
    assert r.returncode == 0, r.stderr
    rec = registry()[-1]
    assert rec["state"] == "retired" and rec["accept_loss"] is True
    inv = rec["inventory"]
    assert isinstance(inv, dict) and inv["dirty"] == ["README.txt"]


def test_retire_without_merged_pr_needs_abandon_reason(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    commit_push(path, "feat")
    set_prs([pr(9, "OPEN", "feat")])
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "#9 OPEN" in r.stderr
    assert wl(work, "retire", str(path), "--abandon", " ").returncode == 1
    r = wl(work, "retire", str(path), "--abandon", "superseded by PR 10")
    assert r.returncode == 0 and registry()[-1]["reason"] == "abandoned: superseded by PR 10"


def test_reclaim_refused_when_changed_since_retirement(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    head = commit_push(path, "feat")
    set_prs([pr(11, "MERGED", "feat", head)])
    tok = token(wl(work, "retire", str(path)).stdout)
    (path / "late.txt").write_text("written after retirement\n", encoding="utf-8")
    r = wl(work, "reclaim", str(path), "--authorize", f"sam:{tok}")
    assert r.returncode == 1 and "changed since it was retired" in r.stderr and path.is_dir()


def test_transitions_follow_the_lifecycle(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    r = wl(work, "provision", str(path), "feat", "--task", "again")
    assert r.returncode == 1 and "already exists" in r.stderr
    plain = work.parent / "plain"
    git(work, "worktree", "add", "-q", "-b", "plain", str(plain), "origin/main")
    r = wl(work, "reclaim", str(plain), "--authorize", "sam:x")
    assert r.returncode == 1 and "unregistered" in r.stderr
    assert wl(work, "activate", str(plain), "--task", "adopt").returncode == 0
    assert registry()[-1]["adopted"] is True and registry()[-1]["owner"] == "agent-test"


def test_load_bearing_worktree_refused_by_retire_and_reclaim(tmp_path: Path) -> None:
    """A venv .pth importing from a worktree (the ~/custodes-local case), or a load_bearing reason in the registry,
    makes retire and reclaim refuse; backfill proposes it as load-bearing (keep)."""
    work = world(tmp_path)
    path = provision(work, "feat")
    head = commit_push(path, "feat")
    set_prs([pr(30, "MERGED", "feat", head)])
    site = Path(os.environ["CUSTODES_WT_REF_GLOBS"]).parent
    site.mkdir(parents=True)
    pth = site / "custodiet_scientiam.pth"
    pth.write_text(f"{path}/custodes/python\n", encoding="utf-8")
    r = wl(work, "retire", str(path))
    assert r.returncode == 1 and "load-bearing" in r.stderr and str(pth) in r.stderr
    out = tmp_path / "p.json"
    assert wl(work, "backfill", "--json", str(out), "--markdown", str(tmp_path / "p.md")).returncode == 0
    rows = {Path(x["path"]).name: x for x in json.loads(out.read_text(encoding="utf-8"))["rows"]}
    assert rows["feat"]["proposed"] == "load-bearing (keep)" and str(pth) in rows["feat"]["why"]
    pth.unlink()                                                   # dependency moved off: retire proceeds
    tok = token(wl(work, "retire", str(path)).stdout)
    pth.write_text(f"import sys; sys.path.insert(0, '{path}/custodes/python')\n", encoding="utf-8")
    r = wl(work, "reclaim", str(path), "--authorize", f"sam:{tok}")
    assert r.returncode == 1 and "load-bearing" in r.stderr and path.is_dir()
    other = provision(work, "other")
    assert wl(work, "activate", str(other), "--load-bearing", "shared venv imports from it").returncode == 0
    r = wl(work, "retire", str(other), "--abandon", "test")
    assert r.returncode == 1 and "registry: load-bearing infrastructure (shared venv imports from it)" in r.stderr
    assert [x["state"] for x in registry() if x["path"] == str(other.resolve())] == ["provisioned", "active"]


# ----------------------------------------------------------------------------------------------- chain

def test_registry_chain_tamper_detected(tmp_path: Path) -> None:
    work = world(tmp_path)
    path = provision(work, "feat")
    assert wl(work, "activate", str(path), "--task", "T").returncode == 0
    assert wl(work, "activate", str(path), "--task", "T").returncode == 1                # active cannot follow active
    regp = Path(os.environ["CUSTODES_WORKTREE_REGISTRY"])
    good = regp.read_text(encoding="utf-8")
    regp.write_text(good.replace('"owner":"agent-test"', '"owner":"someone-else"', 1), encoding="utf-8")
    r = wl(work, "verify")
    assert r.returncode == 1 and "does not match its own sha256" in r.stdout
    r = wl(work, "complete", str(path))
    assert r.returncode == 1 and "registry chain broken" in r.stderr
    lines = good.splitlines(keepends=True)
    regp.write_text(lines[1], encoding="utf-8")                                          # first line deleted
    r = wl(work, "verify")
    assert r.returncode == 1 and "prev does not match" in r.stdout
    regp.write_text(good, encoding="utf-8")
    assert wl(work, "verify").returncode == 0


# --------------------------------------------------------------------------------------------- backfill

def test_backfill_separates_prunable_metadata_from_reclaimable_bytes(tmp_path: Path) -> None:
    work = world(tmp_path)
    done = provision(work, "done")
    head = commit_push(done, "done")
    gone = work.parent / "gone"
    git(work, "worktree", "add", "-q", "-b", "gone", str(gone), "origin/main")
    shutil.rmtree(gone)                                                 # git now lists it as prunable
    assert "prunable" in git(work, "worktree", "list", "--porcelain")
    live = provision(work, "live")
    commit_push(live, "live")
    set_prs([pr(20, "MERGED", "done", head), pr(21, "OPEN", "live")])
    out = tmp_path / "proposal.json"
    md = tmp_path / "proposal.md"
    r = wl(work, "backfill", "--json", str(out), "--markdown", str(md))
    assert r.returncode == 0, r.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["counts"]["prunable metadata"] == 1 and data["prunable_metadata"] == 1
    assert data["counts"]["retire"] == 1 and data["counts"]["completed"] == 1
    rows = {Path(x["path"]).name: x for x in data["rows"]}
    assert rows["gone"]["proposed"] == "prunable metadata" and rows["gone"]["bytes"] == 0
    assert rows["done"]["proposed"] == "retire"
    recl = data["reclaimable_retire"]
    assert recl == rows["done"]["bytes_exclusive"] and recl >= 100_000                 # its own build copy
    assert recl < 200_000 + 100_000                    # packages hard-linked from the kept main checkout excluded
    text = md.read_text(encoding="utf-8")
    assert "Prunable metadata" in text and "—" not in text
    assert done.is_dir() and registry()[-1]["state"] == "provisioned"                   # report only


# ------------------------------------------------------------------------------------------------ sabotage

SABOTAGES = {   # name -> (original, sabotaged, a test that must fail on the sabotaged copy); all in worktree_life.py
    "reclaim_without_authorization": (
        "    if not dry and not authorized:\n", "    if False:\n",
        "test_lifecycle_end_to_end_and_reclaim_needs_authorization"),
    "retire_ignores_the_inventory": (
        "        if not a.accept_loss:\n", "        if False:\n",
        "test_retire_refuses_uncommitted_untracked_or_unpushed_work"),
    "provision_ignores_a_hold": (
        "    if rc != 0:\n        gm.record_incident(", "    if False:\n        gm.record_incident(",
        "test_provision_refused_under_diskguard_hold"),
    "chain_skips_the_line_digest": (
        "        if obj.get(\"sha256\") != digest(obj):\n", "        if False:\n",
        "test_registry_chain_tamper_detected"),
    "retire_ignores_load_bearing": (
        '    refuse_if_load_bearing(path, cur, "retire")\n', "",
        "test_load_bearing_worktree_refused_by_retire_and_reclaim"),
    "prunable_metadata_counted_as_reclaimable": (
        '        return "prunable metadata", "directory missing;', '        return "retire", "directory missing;',
        "test_backfill_separates_prunable_metadata_from_reclaimable_bytes"),
}


def run_test(copy: Path, test: str) -> int:
    env = dict(os.environ, CUSTODES_SABOTAGE_WTLIFE=str(copy), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                        f"{Path(__file__).resolve()}::{test}"], cwd=REPO, env=env, capture_output=True, text=True,
                       check=False, timeout=600)
    return r.returncode


@pytest.mark.parametrize("name", sorted(SABOTAGES))
def test_sabotage_is_caught(tmp_path: Path, name: str) -> None:
    old, new_text, test = SABOTAGES[name]
    top = tmp_path / "wtlife_sabotage_tmp" / "custodes"
    (top / "tools").mkdir(parents=True)
    for f in ("worktree_life.py", "git_maint.py"):
        shutil.copy(REPO / "tools" / f, top / "tools" / f)
    shutil.copytree(REPO / "python" / "custodes_cert", top / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    copy = top / "tools" / "worktree_life.py"
    try:
        assert run_test(copy, test) == 0                              # control: the copy as shipped passes
        text = copy.read_text(encoding="utf-8")
        assert text.count(old) == 1
        copy.write_text(text.replace(old, new_text), encoding="utf-8")
        assert run_test(copy, test) == 1                              # sabotaged: the test fails, caught
    finally:
        shutil.rmtree(top.parent)
    assert not top.parent.exists()
