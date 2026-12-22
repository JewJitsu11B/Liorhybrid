"""custodes_cert.lakepkgs: one shared, read-only Lake packages folder per dependency key (2026-12-19).

What is pinned here: which inputs change the key and which do not; the $CUSTODES_LAKE_PACKAGES override and its
empty fallback; population once under a lock (two processes at once populate once); the freeze; the hard-link
seed (no mode change on the source); and, with bubblewrap, that tools/sandbox.py's build profile reads the
shared folder through the link but cannot write it even where the file mode would allow it."""
from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import lakepkgs  # noqa: E402
from gates import g7_pins  # noqa: E402
from gates.common import Report  # noqa: E402
from tools import sandbox  # noqa: E402

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None or shutil.which("systemd-run") is None,
                                 reason="bubblewrap or systemd-run not installed")
not_root = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes")
TOOLCHAIN = "leanprover/lean4:v4.35.0"


def fake_lake(proj: Path) -> str:
    return "Lake version test"


def _git(*args: str) -> str:
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], capture_output=True,
                       text=True, check=True)
    return r.stdout.strip()


@pytest.fixture
def dep(tmp_path: Path) -> tuple[Path, str]:
    """A one-commit git repository standing in for a dependency (Mathlib), and its revision."""
    d = tmp_path / "deprepo"
    d.mkdir()
    (d / "f.txt").write_text("dep\n")
    _git("init", "-q", str(d))
    _git("-C", str(d), "add", "-A")
    _git("-C", str(d), "commit", "-q", "-m", "c")
    return d, _git("-C", str(d), "rev-parse", "HEAD")


def project(d: Path, dep: tuple[Path, str], *, toolchain: str = TOOLCHAIN, toml_extra: str = "",
            manifest_note: str = "") -> Path:
    repo, rev = dep
    d.mkdir(parents=True, exist_ok=True)
    (d / "lean-toolchain").write_text(toolchain + "\n")
    (d / "lakefile.toml").write_text(f'name = "P"\n{toml_extra}\n[[require]]\nname = "dep"\n'
                                     f'git = "{repo}"\nrev = "{rev}"\n\n[[lean_lib]]\nname = "P"\n')
    man = {"version": "1.3.0", "packagesDir": ".lake/packages", "note": manifest_note,
           "packages": [{"type": "git", "name": "dep", "url": str(repo), "rev": rev, "inherited": False}]}
    (d / "lake-manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return d


def populate_cmd(dep: tuple[Path, str]) -> tuple[str, ...]:
    return ("cp", "-a", str(dep[0]), ".lake/packages/dep")


def _thaw_rm(p: Path) -> None:
    if not p.exists() and not p.is_symlink():
        return
    for dirpath, dirnames, _ in os.walk(p):
        os.chmod(dirpath, 0o755)
        for n in dirnames:
            q = Path(dirpath) / n
            if not q.is_symlink():
                os.chmod(q, 0o755)
    shutil.rmtree(p)


@pytest.fixture
def base(tmp_path: Path) -> Iterator[Path]:
    b = tmp_path / "shared"
    yield b
    _thaw_rm(b)


def env_for(b: Path) -> dict[str, str]:
    return {lakepkgs.ENV: str(b)}


# ------------------------------------------------------------------------------------------------ the key

def test_different_manifest_different_folder(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    a = project(tmp_path / "a", dep)
    b = project(tmp_path / "b", dep, manifest_note="another lock")
    assert lakepkgs.key(a, fake_lake) != lakepkgs.key(b, fake_lake)
    for p in (a, b):
        assert lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None) == 0
    ta, tb = ((p / ".lake" / "packages").readlink() for p in (a, b))
    assert ta != tb and ta.parent == tb.parent == base


def test_build_configuration_changes_the_key(tmp_path: Path, dep: tuple[Path, str]) -> None:
    k0 = lakepkgs.key(project(tmp_path / "p0", dep), fake_lake)
    changed = {
        "leanOptions": project(tmp_path / "p1", dep, toml_extra="leanOptions = { autoImplicit = false }"),
        "moreLeanArgs": project(tmp_path / "p2", dep, toml_extra='moreLeanArgs = ["-DmaxHeartbeats=0"]'),
        "toolchain": project(tmp_path / "p3", dep, toolchain="leanprover/lean4:v4.36.0"),
    }
    for what, p in changed.items():
        assert lakepkgs.key(p, fake_lake) != k0, what
    assert lakepkgs.key(tmp_path / "p0", lambda p: "Lake version other") != k0          # Lake version
    req = tmp_path / "p4"
    project(req, dep)
    (req / "lakefile.toml").write_text((req / "lakefile.toml").read_text().replace(
        'rev = "', 'options = { bench = "1" }\nrev = "'))                                # options passed to a dependency
    assert lakepkgs.key(req, fake_lake) != k0


def test_platform_is_in_the_key(tmp_path: Path, dep: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    p = project(tmp_path / "p", dep)
    k0 = lakepkgs.key(p, fake_lake)
    monkeypatch.setattr(platform, "machine", lambda: "riscv128")
    assert lakepkgs.key(p, fake_lake) != k0


def test_project_only_settings_keep_the_key(tmp_path: Path, dep: tuple[Path, str]) -> None:
    """A new lean_lib or lean_exe of the project itself does not change what its dependencies build."""
    p = project(tmp_path / "p", dep)
    k0 = lakepkgs.key(p, fake_lake)
    with open(p / "lakefile.toml", "a") as fh:
        fh.write('\n[[lean_exe]]\nname = "tool"\nroot = "Tool"\n')
    assert lakepkgs.key(p, fake_lake) == k0


def test_path_requirement_carries_the_other_projects_key(tmp_path: Path, dep: tuple[Path, str]) -> None:
    """physcheck reads Mathlib from ../lean/.lake/packages: its key follows ../lean's."""
    lean = project(tmp_path / "w" / "lean", dep)
    phys = project(tmp_path / "w" / "physcheck", dep, toml_extra="")
    (phys / "lakefile.toml").write_text('name = "Phys"\n[[require]]\nname = "dep"\npath = "../lean/.lake/packages/dep"\n'
                                        '[[require]]\nname = "P"\npath = "../lean"\n')
    k0 = lakepkgs.key(phys, fake_lake)
    assert set(lakepkgs.key_material(phys, fake_lake)["path_deps"].values()) == {lakepkgs.key(lean, fake_lake)}
    project(lean, dep, manifest_note="lean's lock moved")
    assert lakepkgs.key(phys, fake_lake) != k0


# ------------------------------------------------------------------------------- where: override and fallback

def test_default_override_and_empty(tmp_path: Path) -> None:
    assert lakepkgs.base_dir({}) == Path.home() / ".cache" / "custodes" / "lake-packages"
    assert lakepkgs.base_dir({lakepkgs.ENV: str(tmp_path / "x")}) == tmp_path / "x"
    assert lakepkgs.base_dir({lakepkgs.ENV: ""}) is None


def test_override_links_into_the_named_folder(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    p = project(tmp_path / "p", dep)
    assert lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None) == 0
    target = (p / ".lake" / "packages").readlink()
    assert target == base / lakepkgs.key(p, fake_lake)
    assert (p / ".lake" / "packages" / "dep" / "f.txt").read_text() == "dep\n"
    assert lakepkgs.is_ready(target)
    assert lakepkgs.status(p, env=env_for(base), lake=fake_lake, say=lambda s: None) == 0


def test_empty_fallback_keeps_packages_in_tree(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    p = project(tmp_path / "p", dep)
    lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None)
    shared = (p / ".lake" / "packages").readlink()
    said: list[str] = []
    assert lakepkgs.ensure(p, env={lakepkgs.ENV: ""}, populate=("false",), lake=fake_lake, say=said.append) == 0
    assert not (p / ".lake" / "packages").exists() and not (p / ".lake" / "packages").is_symlink()
    assert (shared / "dep" / "f.txt").is_file()            # the link went, the shared folder stayed
    assert "empty" in said[0]
    q = project(tmp_path / "q", dep)
    (q / ".lake" / "packages" / "dep").mkdir(parents=True)
    assert lakepkgs.ensure(q, env={lakepkgs.ENV: ""}, populate=("false",), lake=fake_lake, say=lambda s: None) == 0
    assert (q / ".lake" / "packages" / "dep").is_dir()     # an in-tree folder is never removed


def test_real_packages_folder_is_left_alone(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    p = project(tmp_path / "p", dep)
    (p / ".lake" / "packages" / "dep").mkdir(parents=True)
    said: list[str] = []
    assert lakepkgs.ensure(p, env=env_for(base), populate=("false",), lake=fake_lake, say=said.append) == 0
    assert not (p / ".lake" / "packages").is_symlink() and "rm -rf" in said[0]


# ------------------------------------------------------------------------------------- population and freeze

@not_root
def test_ready_folder_is_read_only_and_reused(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    a = project(tmp_path / "a", dep)
    lakepkgs.ensure(a, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None)
    shared = (a / ".lake" / "packages").readlink()
    for p in (shared, shared / "dep", shared / "dep" / "f.txt", shared / "dep" / ".git"):
        assert stat.S_IMODE(p.stat().st_mode) & 0o222 == 0, p
    with pytest.raises(PermissionError):
        (shared / "dep" / "f.txt").write_text("changed\n")
    with pytest.raises(PermissionError):
        (shared / "dep" / "new.txt").write_text("new\n")
    b = project(tmp_path / "b", dep)                        # same key: linked, never populated again
    assert lakepkgs.ensure(b, env=env_for(base), populate=("false",), lake=fake_lake, say=lambda s: None) == 0
    assert (b / ".lake" / "packages").readlink() == shared


def test_failed_population_is_not_ready_and_resumes(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    p = project(tmp_path / "p", dep)
    assert lakepkgs.ensure(p, env=env_for(base), populate=("false",), lake=fake_lake, say=lambda s: None) != 0
    shared = base / lakepkgs.key(p, fake_lake)
    assert not lakepkgs.is_ready(shared)
    assert lakepkgs.ensure(p, env=env_for(base), link_only=True, lake=fake_lake, say=lambda s: None) == 3
    assert lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None) == 0
    assert lakepkgs.is_ready(shared)


def test_population_at_wrong_revision_is_refused(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    p = project(tmp_path / "p", dep)
    repo, _ = dep
    (repo / "f.txt").write_text("moved\n")
    _git("-C", str(repo), "commit", "-q", "-am", "moved")
    with pytest.raises(lakepkgs.LakePkgsError, match="manifest pins"):
        lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None)
    assert not lakepkgs.is_ready(base / lakepkgs.key(p, fake_lake))


def test_two_processes_populate_once(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    projs = [project(tmp_path / n, dep) for n in ("a", "b")]
    counter = tmp_path / "count"
    cmd = ["sh", "-c", f'echo x >> "{counter}"; sleep 2; cp -a "{dep[0]}" .lake/packages/dep']
    pp = os.pathsep.join(x for x in (str(REPO / "python"), os.environ.get("PYTHONPATH", "")) if x)
    env = dict(os.environ, PYTHONPATH=pp, **env_for(base))
    procs = [subprocess.Popen([sys.executable, "-m", "custodes_cert.lakepkgs", "ensure", str(p), "--", *cmd], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for p in projs]
    outs = [pr.communicate(timeout=300)[0] for pr in procs]
    assert [pr.returncode for pr in procs] == [0, 0], outs
    assert counter.read_text() == "x\n", outs                  # populated exactly once
    targets = {(p / ".lake" / "packages").readlink() for p in projs}
    assert len(targets) == 1 and lakepkgs.is_ready(targets.pop())


# ------------------------------------------------------------------------------------------- hard-link seed

@not_root
def test_seed_hard_links_and_leaves_source_modes(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    src = project(tmp_path / "src", dep)
    (src / ".lake" / "packages").mkdir(parents=True)
    shutil.copytree(dep[0], src / ".lake" / "packages" / "dep")
    f_src = src / ".lake" / "packages" / "dep" / "f.txt"
    mode_before = stat.S_IMODE(f_src.stat().st_mode)
    p = project(tmp_path / "p", dep)
    assert lakepkgs.ensure(p, env=env_for(base), seed=src, populate=("false",), lake=fake_lake, say=lambda s: None) == 0
    f_shared = p / ".lake" / "packages" / "dep" / "f.txt"
    assert f_shared.stat().st_ino == f_src.stat().st_ino                   # no copy
    assert stat.S_IMODE(f_src.stat().st_mode) == mode_before               # the other checkout is not touched
    assert stat.S_IMODE((src / ".lake" / "packages" / "dep").stat().st_mode) & 0o200
    assert stat.S_IMODE(f_shared.parent.stat().st_mode) & 0o222 == 0       # the shared folders are frozen
    ready = json.loads((f_shared.parent.parent / lakepkgs.READY).read_text())
    assert ready["files_sharing_an_inode"] >= 1


def test_seed_with_other_dependencies_is_refused(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    src = project(tmp_path / "src", dep, manifest_note="other")
    (src / ".lake" / "packages").mkdir(parents=True)
    p = project(tmp_path / "p", dep)
    with pytest.raises(lakepkgs.LakePkgsError, match="has key"):
        lakepkgs.ensure(p, env=env_for(base), seed=src, lake=fake_lake, say=lambda s: None)


# ------------------------------------------------------------- G7: the checked-out packages, not only the manifest

def _g7(proj: Path) -> Report:
    rep = Report("G7")
    g7_pins.lean_project_checks(rep, proj, "target", TOOLCHAIN)
    return rep


def test_g7_accepts_shared_packages_at_manifest_commit(tmp_path: Path, dep: tuple[Path, str], base: Path) -> None:
    rev = dep[1]
    p = project(tmp_path / "p", dep)
    man = json.loads((p / "lake-manifest.json").read_text())
    man["packages"][0]["inputRev"] = rev
    (p / "lake-manifest.json").write_text(json.dumps(man))
    assert _g7(p).findings == [] and "not fetched yet" in _g7(p).notes[-1]
    lakepkgs.ensure(p, env=env_for(base), populate=populate_cmd(dep), lake=fake_lake, say=lambda s: None)
    rep = _g7(p)
    assert rep.findings == [] and "1 checked-out" in rep.notes[-1]


def test_g7_rejects_a_package_whose_head_drifted(tmp_path: Path, dep: tuple[Path, str]) -> None:
    """Pinning audit finding 9: the manifest is right, the checkout under it is not."""
    repo, rev = dep
    p = project(tmp_path / "p", dep)
    man = json.loads((p / "lake-manifest.json").read_text())
    man["packages"][0]["inputRev"] = rev
    (p / "lake-manifest.json").write_text(json.dumps(man))
    co = p / ".lake" / "packages" / "dep"
    shutil.copytree(repo, co)
    (co / "f.txt").write_text("drifted\n")
    _git("-C", str(co), "commit", "-q", "-am", "drift")
    rep = _g7(p)
    assert any("package dep checked out at" in f and "manifest pins" in f for f in rep.findings), rep.findings


# ---------------------------------------------------------------------------------- sandbox read-only bind

@pytest.fixture
def home_base() -> Iterator[Path]:
    """A base outside /tmp: the sandbox mounts a fresh /tmp, while the real base (~/.cache) is under `/`."""
    b = Path.home() / ".cache" / "custodes" / f"lakepkgs-test-{uuid.uuid4().hex[:8]}"
    yield b
    _thaw_rm(b)


@needs_bwrap
def test_sandbox_build_profile_reads_but_cannot_write_shared(tmp_path: Path, dep: tuple[Path, str],
                                                            home_base: Path) -> None:
    root = tmp_path / "r"
    lean = project(root / "lean", dep)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("lean/.lake/\n")
    assert lakepkgs.ensure(lean, env=env_for(home_base), populate=populate_cmd(dep), lake=fake_lake,
                           say=lambda s: None) == 0
    shared = (lean / ".lake" / "packages").readlink()
    os.chmod(shared / "dep", 0o755)                          # open the file mode: only the bind may stop the write
    os.chmod(shared / "dep" / "f.txt", 0o644)
    res = sandbox.run_sandboxed(root, ["sh", "-c", "cat lean/.lake/packages/dep/f.txt > lean/.lake/seen"],
                                sandbox.PROFILES["build"], mem="1G", timeout=120)
    assert res.exit_code == 0 and (lean / ".lake" / "seen").read_text() == "dep\n"
    res = sandbox.run_sandboxed(root, ["sh", "-c", "echo x >> lean/.lake/packages/dep/f.txt"],
                                sandbox.PROFILES["build"], mem="1G", timeout=120)
    assert res.returncode != 0
    res = sandbox.run_sandboxed(root, ["sh", "-c", "echo x > lean/.lake/packages/dep/new.txt"],
                                sandbox.PROFILES["build"], mem="1G", timeout=120)
    assert res.returncode != 0
    assert (shared / "dep" / "f.txt").read_text() == "dep\n" and not (shared / "dep" / "new.txt").exists()
