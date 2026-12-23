"""Pinning audit item 7: Pyright's Node.js runtime is the locked nodejs-wheel-binaries wheel (exact version and
sha256 in tools/requirements-lock.txt), not whatever nodeenv downloads on first use.

The last test runs only in a venv that has the wheel (a venv built from the current lock); in an older venv it is
skipped, and G7's whole-set comparison (item 4) reports the missing package instead. The one before it needs no wheel.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_node_runtime_pin.py -q
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
LOCK = REPO / "tools" / "requirements-lock.txt"


def _version_in(path: Path, sep: str) -> str | None:
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"^nodejs[-_]wheel[-_]binaries\s*{sep}\s*\"?([^\s\"]+)", raw)
        if m:
            return m[1]
    return None


def test_wheel_is_locked_with_a_hash_and_pinned_directly() -> None:
    lines = [x for x in LOCK.read_text(encoding="utf-8").splitlines() if x.startswith("nodejs-wheel-binaries==")]
    assert len(lines) == 1 and re.search(r"--hash=sha256:[0-9a-f]{64}$", lines[0]), lines
    v = _version_in(LOCK, "==")
    assert v and v == _version_in(REPO / "tools" / "requirements-full.txt", "==")
    target = (REPO / "targets" / "custodes.toml").read_text(encoding="utf-8")
    assert f'\nnodejs-wheel-binaries = "{v}"' in target


def test_setup_refuses_any_other_node_strategy() -> None:
    text = (REPO / "tools" / "setup_env.sh").read_text(encoding="utf-8")
    assert '_resolve_strategy("node")' in text and 's.type == "nodejs_wheel"' in text


def test_pyright_prefers_the_wheel_to_a_node_on_path(tmp_path: Path) -> None:
    """The choice itself, with an empty module in the wheel's place: a `node` first on PATH is not used, and nothing is
    downloaded. Without the module the same wrapper takes the one on PATH, so the lock is what decides."""
    fake, bin_ = tmp_path / "fake", tmp_path / "bin"
    fake.mkdir()
    bin_.mkdir()
    (fake / "nodejs_wheel.py").write_text("", encoding="utf-8")
    (bin_ / "node").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (bin_ / "node").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYRIGHT_")}
    env["PATH"] = f"{bin_}{os.pathsep}{env['PATH']}"
    # argument 1: the folder with the stand-in, or nothing to hide the wheel, also where the real one is installed
    code = "import importlib.util as u, sys; where = sys.argv[1]; real = u.find_spec; sys.path.insert(0, where or '.'); " \
           "u.find_spec = lambda n, *a: None if n == 'nodejs_wheel' and not where else real(n, *a); " \
           "from pyright import node; print(node._resolve_strategy('node').type)"

    def choice(where: str) -> str:
        r = subprocess.run([sys.executable, "-c", code, where], capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()
    assert choice(str(fake)) == "nodejs_wheel"
    assert choice("") == "global"


@pytest.mark.skipif(importlib.util.find_spec("nodejs_wheel") is None, reason="venv predates the Node wheel pin")
def test_pyright_resolves_node_from_the_wheel() -> None:
    from importlib import import_module, metadata
    node = import_module("pyright.node")   # the wrapper ships no type information
    s: Any = getattr(node, "_resolve_strategy")("node")
    assert s.type == "nodejs_wheel", s
    assert metadata.version("nodejs-wheel-binaries") == _version_in(LOCK, "==")
