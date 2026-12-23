"""R039 (owner decision, 2026-12-19, Option A): regenerable documentation is untracked and published by CI.

Every path of a tools/generated.toml entry with `tracked = false` (the feature audit, the custodes repository map, the
Liorhybrid repository map) must be absent from git's index and ignored, so a stale copy cannot be committed again
(it caused the 0.1.8.3 smoke failure and conflicts on four pull requests). Each check has its refusing twin: the same
check on a planted case where the file is tracked, which it must refuse. git_maint's handling of such entries (never
committed, judged by "runs, exits 0, deterministic") is exercised on throwaway repositories."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent                       # custodes/
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import smoke  # noqa: E402

GM = REPO / "tools" / "git_maint.py"
EXPECTED = {"REPO_MAP.md", "REPO_MAP.pdf", "custodes/REPO_MAP.md", "custodes/REPO_MAP.pdf",
            "custodes/FEATURES_AND_FIXTURES.md", "custodes/FEATURES_AND_FIXTURES.pdf"}


def _gm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("git_maint_r039", GM)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _top() -> Path | None:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
    return Path(r.stdout.strip()) if r.returncode == 0 else None


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, timeout=60)
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout


@pytest.fixture(autouse=True)
def _git_env(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    d = tmp_path_factory.mktemp("untracked_env")
    cfg = d / "gitconfig"
    cfg.write_text("[user]\n\tname = t\n\temail = t@example.invalid\n[commit]\n\tgpgsign = false\n[init]\n\tdefaultBranch = main\n",
                   encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("CUSTODES_COPIES", str(d / "absent-copies.toml"))
    yield


# ------------------------------------------------------------------ the real registry

def test_the_registered_generated_documentation_is_untracked_and_ignored() -> None:
    top = _top()
    if top is None or not (top / "custodes" / "tools" / "generated.toml").is_file():
        pytest.skip("not the Liorhybrid checkout (the standalone custodes copy registers no paths)")
    reg = _gm().load_registry(top / "custodes" / "tools" / "generated.toml")
    assert reg.untracked_paths() == EXPECTED, "a generated set was added, removed or re-tracked in the registry"
    assert reg.paths() == set(), "no generated set is tracked any more"
    assert _gm().tracked_violations(top, reg) == [], "a registered generated file is tracked again (git rm --cached)"
    for p in sorted(reg.untracked_paths()):
        assert subprocess.run(["git", "-C", str(top), "check-ignore", "-q", p], check=False).returncode == 0, \
            f"{p} is not gitignored"


def test_the_registry_is_what_the_smoke_lane_reads() -> None:
    top = _top()
    if top is None or not (top / "custodes" / "tools" / "generated.toml").is_file():
        pytest.skip("not the Liorhybrid checkout")
    problems, note = smoke.generated_problems(REPO)
    assert problems == [], problems
    assert note == "3 generated sets sound"


# ------------------------------------------------------------------ the publishing workflow's own staging step

def stage(workflow: Path, work: Path, leave_out: str = "", sha_in_file: str = "abc123") -> tuple[int, str, list[str]]:
    """Run the shell text of the workflow's `Stage the ...` step over stand-ins for the files it copies."""
    text = workflow.read_text(encoding="utf-8")
    body = text[text.index("- name: Stage the "):]
    body = body[body.index("run: |\n") + 7:body.index("      - name: Workflow artifact")]
    src, tmp = work / "src", work / "tmp"
    (src / "custodes").mkdir(parents=True)
    tmp.mkdir()
    for p in EXPECTED - {leave_out}:
        for q in {src / p, src / Path(p).name}:         # the Liorhybrid layout and the standalone one
            q.write_text(f"Source commit: `{sha_in_file}`\n", encoding="utf-8")
    if leave_out:
        (src / Path(leave_out).name).unlink(missing_ok=True)
    r = subprocess.run(["bash", "-e", "-c", body], cwd=src, capture_output=True, text=True, check=False, timeout=60,
                       env={**os.environ, "RUNNER_TEMP": str(tmp), "SHA": "abc123"})
    return r.returncode, r.stdout + r.stderr, sorted(p.name for p in (tmp / "generated-docs").iterdir())


WORKFLOWS = {"liorhybrid": (REPO.parent / ".github/workflows/generated-docs.yml", 6),
             "standalone": (REPO / ".github/workflows/generated-docs.yml", 4)}


@pytest.mark.parametrize("which", WORKFLOWS)
def test_the_staging_step_runs(which: str, tmp_path: Path) -> None:
    """The first run on main failed here: the step made an empty folder beside the six files and counted seven."""
    workflow, count = WORKFLOWS[which]
    if not workflow.is_file():
        pytest.skip("not the Liorhybrid checkout")
    rc, out, names = stage(workflow, tmp_path / "good")
    assert rc == 0 and len(names) == count, out
    assert stage(workflow, tmp_path / "stale", sha_in_file="other")[0] != 0
    assert stage(workflow, tmp_path / "missing", leave_out="custodes/FEATURES_AND_FIXTURES.pdf")[0] != 0


def commits_or_expects_a_copy(text: str, names: set[str], scripts: set[str]) -> list[str]:
    """The lines of a hook or workflow that stage a generated file, or check one that no earlier line generated."""
    bad: list[str] = []
    made: set[str] = set()
    for ln in text.splitlines():
        if ln.lstrip().startswith("#"):
            continue
        if "git add" in ln and any(n in ln for n in names):
            bad.append(ln.strip())
        for s in scripts:
            if s in ln and "--check" not in ln:
                made.add(s)
            elif s in ln and s not in made:
                bad.append(ln.strip())
    return bad


def test_no_hook_or_workflow_commits_or_expects_a_generated_file() -> None:
    """A branch older than R039 brings back a pre-commit hook that regenerates and stages these files, or a CI job that
    checks a committed copy; git merges either without a conflict where main did not touch the line."""
    names = {Path(p).name for p in EXPECTED}
    scripts = {"feature_audit.py", "repo_map.py"}
    top = _top() or REPO
    files = [p for r in {top, REPO} for d in (".githooks", ".github/workflows") for p in sorted((r / d).glob("*"))
             if p.is_file()]
    assert files
    bad = {str(p): b for p in files if (b := commits_or_expects_a_copy(p.read_text(encoding="utf-8"), names, scripts))}
    assert not bad, bad
    # the refusing twins, as step 0's branch had them
    assert commits_or_expects_a_copy("git add custodes/FEATURES_AND_FIXTURES.md\n", names, scripts)
    assert commits_or_expects_a_copy('"$py" custodes/tools/audit/feature_audit.py --check\n', names, scripts)


# ------------------------------------------------------------------ throwaway repository (and its refusing twin)

TOY = ('"""toy generator; --nondeterministic writes a different file each run"""\n'
       "import os, sys, time\n"
       "text = 'x\\n' if 'ND' not in os.environ else f'{time.time_ns()}\\n'\n"
       "old = open('GEN.md').read() if os.path.exists('GEN.md') else None\n"
       "if '--check' in sys.argv:\n    sys.exit(0 if old == text else 1)\n"
       "open('GEN.md', 'w').write(text)\n")
REG = ('schema = "custodes.generated/1"\n[[generated]]\nname = "toy"\npaths = ["GEN.md"]\n'
       'generate = ["{python}", "custodes/tools/gen_toy.py"]\ncheck = ["{python}", "custodes/tools/gen_toy.py", "--check"]\n'
       'requires = "custodes/tools/gen_toy.py"\ntracked = false\n')


def toy_repo(tmp_path: Path) -> Path:
    top = tmp_path / "repo"
    (top / "custodes" / "tools").mkdir(parents=True)
    (top / "custodes" / "tools" / "gen_toy.py").write_text(TOY, encoding="utf-8")
    (top / "custodes" / "tools" / "generated.toml").write_text(REG, encoding="utf-8")
    (top / ".gitignore").write_text("/GEN.md\n", encoding="utf-8")
    git(top.parent, "init", "-q", str(top))
    git(top, "add", "-A")
    git(top, "commit", "-q", "-m", "init")
    return top


def test_a_tracked_file_registered_untracked_is_refused(tmp_path: Path) -> None:
    gm = _gm()
    top = toy_repo(tmp_path)
    reg = gm.load_registry(top / "custodes" / "tools" / "generated.toml")
    assert reg.untracked_paths() == {"GEN.md"} and reg.paths() == set()
    assert gm.tracked_violations(top, reg) == []                      # the clean control
    git(top, "add", "-f", "GEN.md") if (top / "GEN.md").exists() else (top / "GEN.md").write_text("x\n", encoding="utf-8")
    git(top, "add", "-f", "GEN.md")                                    # the sabotage: the generated file is committed
    assert gm.tracked_violations(top, reg) == ["GEN.md"]
    problems, _ = smoke.generated_problems(top / "custodes")
    assert any("GEN.md is tracked by git but registered tracked = false" in p for p in problems), problems


def test_fix_and_check_never_commit_an_untracked_set_and_judge_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    top = toy_repo(tmp_path)
    head = git(top, "rev-parse", "HEAD")
    r = subprocess.run([sys.executable, str(GM), "fix", "--repo", str(top)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert git(top, "rev-parse", "HEAD") == head, "fix committed something for a tracked = false entry"
    assert git(top, "ls-files", "--", "GEN.md") == ""
    r = subprocess.run([sys.executable, str(GM), "check", "--repo", str(top), "--kinds", "generated-stale"],
                       capture_output=True, text=True, check=False)
    assert "generated-stale" not in r.stdout, r.stdout                   # the clean control: deterministic generator
    monkeypatch.setenv("ND", "1")                                       # the refusing twin: a nondeterministic generator
    r = subprocess.run([sys.executable, str(GM), "check", "--repo", str(top), "--kinds", "generated-stale"],
                       capture_output=True, text=True, check=False, env=dict(os.environ))
    assert "generated-stale" in r.stdout and "not deterministic" in r.stdout, r.stdout + r.stderr
    assert git(top, "rev-parse", "HEAD") == head and git(top, "ls-files", "--", "GEN.md") == ""


def test_rebase_main_resolves_a_leftover_edit_of_an_untracked_file_by_taking_mains_deletion() -> None:
    """Static: git_maint's rebase set includes the untracked paths, so a branch that still edits a file main untracked
    does not abort the rebase (take_main_side removes it); fix never commits them (Registry.paths() excludes them)."""
    text = GM.read_text(encoding="utf-8")
    assert "gen = reg.paths() | reg.untracked_paths()" in text
    assert "return {p for g in self.entries if g.tracked for p in g.paths}" in text
