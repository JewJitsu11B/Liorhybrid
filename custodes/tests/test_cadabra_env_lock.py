"""Pinning audit item 10: Cadabra2's Python 3.12 sympy comes from a hashed two-line lock
(tools/independent/cadabra/requirements-py312.txt), installed --require-hashes --no-deps by build_env.sh only,
into one folder keyed by the lock's sha256, which both run.sh scripts and tools/setup_env.sh use.

The build itself needs the network and python3.12; it runs only with CUSTODES_CADABRA_BUILD_TEST=1 (and then into
a temporary folder, with a planted wrong hash that must be refused).

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_cadabra_env_lock.py -q
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from tools import selftest_sample  # noqa: E402

CAD = REPO / "tools" / "independent" / "cadabra"
LOCK = CAD / "requirements-py312.txt"
LINE = re.compile(r"^([a-z0-9-]+)==(\S+) --hash=sha256:([0-9a-f]{64})$")


def _pins(path: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip() and not raw.startswith("#"):
            m = LINE.match(raw.split("  ")[0].strip())
            assert m, raw
            out[m[1]] = (m[2], m[3])
    return out


def test_lock_pins_exactly_sympy_and_mpmath_with_hashes() -> None:
    assert _pins(LOCK) == {
        "sympy": ("1.14.0", "e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5"),
        "mpmath": ("1.3.0", "a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c"),
    }


def test_same_wheels_as_the_main_lock() -> None:
    """Both are py3-none-any wheels, so the main venv lock pins the very same files."""
    main = {k: v for k, v in _pins_loose(REPO / "tools" / "requirements-lock.txt").items() if k in ("sympy", "mpmath")}
    assert main == _pins(LOCK)


def _pins_loose(path: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+) --hash=sha256:([0-9a-f]{64})", raw)
        if m:
            out[m[1].lower()] = (m[2], m[3])
    return out


def test_folder_is_keyed_by_the_lock(tmp_path: Path) -> None:
    env = {**os.environ, "CUSTODES_CADABRA_ENV_ROOT": str(tmp_path)}
    r = subprocess.run(["bash", str(CAD / "build_env.sh"), "--path"], capture_output=True, text=True, env=env,
                       check=True, timeout=60)
    key = hashlib.sha256(LOCK.read_bytes()).hexdigest()[:16]
    assert r.stdout.strip() == str(tmp_path / f"cadabra-py312-{key}")


def test_one_install_place() -> None:
    """Only build_env.sh installs; no script installs sympy by version or reads the old unkeyed folders."""
    for p in (REPO / "tools" / "setup_env.sh", REPO / "cadabra" / "run.sh", CAD / "run.sh"):
        text = "\n".join(x for x in p.read_text(encoding="utf-8").splitlines() if not x.lstrip().startswith("#"))
        assert "sympy==" not in text and "--target" not in text, p
        assert "build_env.sh" in text, p
        assert ".py312" not in text and 'cadabra-py312"' not in text, p
    assert "--require-hashes --no-deps" in (CAD / "build_env.sh").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["requirements-py312.txt", "build_env.sh"])
def test_lock_and_installer_are_in_the_selftest_input_key(name: str, tmp_path: Path) -> None:
    """The installer too: cadabra/run.sh, which the key covers, held the install command until build_env.sh took it."""
    rel = f"tools/independent/cadabra/{name}"
    (tmp_path / rel).parent.mkdir(parents=True)
    shutil.copy(REPO / rel, tmp_path / rel)

    def inputs() -> dict[str, str]:
        return dict(selftest_sample.key_inputs(tmp_path, env={}))
    before = inputs()
    with open(tmp_path / rel, "a", encoding="utf-8") as f:
        f.write("# edited\n")
    after = inputs()
    assert [k for k in before if before[k] != after[k]] == [f"file:{rel}"]


build_test = pytest.mark.skipif(os.environ.get("CUSTODES_CADABRA_BUILD_TEST") != "1" or shutil.which("python3.12")
                                is None, reason="opt-in: needs the network and python3.12")


@build_test
def test_build_and_refuse_a_wrong_hash(tmp_path: Path) -> None:
    env = {**os.environ, "CUSTODES_CADABRA_ENV_ROOT": str(tmp_path / "envs")}
    r = subprocess.run(["bash", str(CAD / "build_env.sh")], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr
    dest = Path(r.stdout.strip())
    assert (dest / "sympy").is_dir() and (dest / "mpmath").is_dir()
    assert (dest / ".custodes-lock-sha256").read_text().strip() == hashlib.sha256(LOCK.read_bytes()).hexdigest()
    assert not os.access(dest, os.W_OK) or os.geteuid() == 0
    # sabotage: a copy of the builder beside a lock whose sympy hash is wrong must refuse, and leave no folder
    bad = tmp_path / "bad"
    bad.mkdir()
    shutil.copy(CAD / "build_env.sh", bad / "build_env.sh")
    (bad / "requirements-py312.txt").write_text(LOCK.read_text(encoding="utf-8").replace("e091cc3e", "00000000"),
                                                encoding="utf-8")
    r2 = subprocess.run(["bash", str(bad / "build_env.sh")], capture_output=True, text=True, env=env, timeout=600)
    assert r2.returncode != 0 and "hash" in (r2.stdout + r2.stderr).lower(), r2.stdout + r2.stderr
    assert sorted(p.name for p in (tmp_path / "envs").iterdir()) == [dest.name]
