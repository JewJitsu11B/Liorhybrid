"""tools/sandbox.py (v0.1.8 step 6.1), the registry-derived-from-lock check of G4 (step 6.4, attack A21) and
the challenge library build of G4 (step 6, option a).

The sandbox tests run bubblewrap for real and are skipped where bwrap or systemd-run is missing."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gates import g4_registry  # noqa: E402
from gates.common import GateError, Report  # noqa: E402
from tools import sandbox  # noqa: E402

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None or shutil.which("systemd-run") is None,
                                 reason="bubblewrap or systemd-run not installed")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "r"
    (r / "gates").mkdir(parents=True)
    (r / "gates" / "g.py").write_text("print(1)\n")
    (r / ".gitignore").write_text("lean/.lake/\n")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    return r


def test_parse_counters() -> None:
    text = ("Ip: Forwarding OutRequests OutNoRoutes\nIp: 2 0 3\n"
            "Tcp: ActiveOpens MaxConn\nTcp: 1 -1\nIp6OutNoRoutes                  \t4\n")
    c = sandbox.parse_counters(text)
    assert c == {"Ip.Forwarding": 2, "Ip.OutRequests": 0, "Ip.OutNoRoutes": 3, "Tcp.ActiveOpens": 1,
                 "Tcp.MaxConn": -1, "Ip6OutNoRoutes": 4}


def test_result_messages() -> None:
    assert sandbox.SandboxResult(0).violations == []
    assert sandbox.SandboxResult(0).exit_code == 0
    assert sandbox.SandboxResult(5).exit_code == 5
    r = sandbox.SandboxResult(0, escaped=["gates/g.py"], net={"Ip.OutNoRoutes": 1})
    assert r.exit_code == 3
    assert r.violations[0] == f"{sandbox.ESCAPE}: gates/g.py"
    assert r.violations[1].startswith(sandbox.NETWORK)
    silent = sandbox.SandboxResult(0, net_read=False)        # counters never arrived: fail closed
    assert silent.exit_code == 3 and silent.violations[0].startswith(sandbox.NETWORK)


def test_allowed_paths_must_stay_inside(repo: Path) -> None:
    for bad in ("../x", "/etc", "", "a/../../b"):
        with pytest.raises(sandbox.SandboxError):
            sandbox.check_allowed(repo.resolve(), (bad,))
    (repo / "link").symlink_to(repo.parent)
    with pytest.raises(sandbox.SandboxError):
        sandbox.check_allowed(repo.resolve(), ("link",))


@needs_bwrap
def test_clean_run_and_scratch(repo: Path) -> None:
    res = sandbox.run_sandboxed(repo, ["sh", "-c", "echo o > lean/.lake/o && echo s > \"$TMPDIR/s\""],
                                ("lean/.lake",), mem="1G", timeout=120)
    assert res.violations == [] and res.returncode == 0
    assert (repo / "lean" / ".lake" / "o").read_text() == "o\n"


@needs_bwrap
def test_checkout_is_read_only(repo: Path) -> None:
    res = sandbox.run_sandboxed(repo, ["sh", "-c", "echo x >> gates/g.py"], ("lean/.lake",), mem="1G", timeout=120)
    assert res.returncode != 0
    assert (repo / "gates" / "g.py").read_text() == "print(1)\n"


@needs_bwrap
def test_tree_hash_catches_write_through_hard_link(repo: Path) -> None:
    (repo / "lean" / ".lake").mkdir(parents=True)
    (repo / "lean" / ".lake" / "g.py").hardlink_to(repo / "gates" / "g.py")
    res = sandbox.run_sandboxed(repo, ["sh", "-c", "echo x >> lean/.lake/g.py"], ("lean/.lake",), mem="1G",
                                timeout=120)
    assert res.escaped == ["gates/g.py"] and res.exit_code == 3


@needs_bwrap
def test_hidden_network_attempt_is_reported(repo: Path) -> None:
    code = ("import socket\ntry:\n    socket.create_connection(('192.0.2.1', 443), timeout=5)\n"
            "except OSError:\n    pass\n")
    res = sandbox.run_sandboxed(repo, [sys.executable, "-c", code], (), mem="1G", timeout=120)
    assert res.returncode == 0 and res.net and res.exit_code == 3


LOCK = {"double_le": {"name": "double_le", "digest": "aa"}, "quad_one": {"name": "quad_one", "digest": "bb"}}


def _check(current: dict[str, dict[str, str]], reg: dict[str, dict[str, str]]) -> list[str]:
    rep = Report("G4")
    g4_registry.check_registry_against_lock(rep, current, dict(reg), dict(LOCK))
    return rep.findings


def test_registry_must_carry_the_lock_digest() -> None:
    cur = {"double_le": {"decl": "double_le"}}
    assert _check(cur, {"double_le": {"challenge_digest": "aa"}}) == []
    bad = _check(cur, {"double_le": {"challenge_digest": "cc"}})          # re-derived from a weakened solution
    assert len(bad) == 1 and bad[0].startswith(g4_registry.REGISTRY_VS_LOCK)
    old = _check(cur, {"double_le": {}})                                   # older registry, no digest at all
    assert len(old) == 1 and "no challenge digest" in old[0]


def test_cited_declaration_outside_the_lock_fails() -> None:
    f = _check({"extra": {"decl": "extra"}}, {"extra": {"challenge_digest": "aa"}})
    assert len(f) == 1 and "which the lock does not state" in f[0]


# ---------------------------------------------------------------- the challenge library (option a)

def _ctx() -> g4_registry.LeanCtx:
    return g4_registry.LeanCtx(Path("."), "", "", "", ["Proj"], ["Proj"], False)


def _files(d: Path, texts: dict[str, str]) -> list[Path]:
    for n, t in texts.items():
        (d / n).write_text(t, encoding="utf-8")
    return sorted(d.glob("*.lean"))


def test_challenge_module_graph(tmp_path: Path) -> None:
    fs = _files(tmp_path, {"A.lean": "import Mathlib.Data.Nat.Basic\n-- c\ndef a := 1\n",
                           "B.lean": "import Challenge.A\nimport Mathlib.Logic.Basic\ntheorem b : a = 1 := sorry\n"})
    g = g4_registry.challenge_imports(_ctx(), fs, tmp_path)
    assert {m: deps for m, (_, deps) in g.items()} == {"Challenge.A": [], "Challenge.B": ["Challenge.A"]}


def test_challenge_may_not_import_the_target(tmp_path: Path) -> None:
    fs = _files(tmp_path, {"A.lean": "import Proj.Basic\ndef a := 1\n"})
    with pytest.raises(GateError, match="a module of the target itself"):
        g4_registry.challenge_imports(_ctx(), fs, tmp_path)


def test_challenge_import_must_be_a_file(tmp_path: Path) -> None:
    fs = _files(tmp_path, {"A.lean": "import Challenge.Missing\ndef a := 1\n"})
    with pytest.raises(GateError, match="not a file of the challenge folder"):
        g4_registry.challenge_imports(_ctx(), fs, tmp_path)


def test_challenge_file_name_is_a_module_name(tmp_path: Path) -> None:
    with pytest.raises(GateError, match="must be a Lean identifier"):
        g4_registry.challenge_module(tmp_path / "00-Bad.lean")


def test_import_cycle_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fs = _files(tmp_path, {"A.lean": "import Challenge.B\n", "B.lean": "import Challenge.A\n"})
    def no_lake(cwd: Path) -> str:
        return "/nonexistent"
    monkeypatch.setattr(g4_registry, "lake_lean_path", no_lake)
    with pytest.raises(GateError, match="cycle"):
        g4_registry.build_challenge_lib(_ctx(), fs, tmp_path, tmp_path / "out")
