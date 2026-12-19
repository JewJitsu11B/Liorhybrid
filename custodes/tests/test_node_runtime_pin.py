"""Pinning audit item 7: Pyright's Node.js runtime is the locked nodejs-wheel-binaries wheel (exact version and
sha256 in tools/requirements-lock.txt), not whatever nodeenv downloads on first use.

The strategy test runs only in a venv that has the wheel (a venv built from the current lock); in an older venv it
is skipped, and G7's whole-set comparison (item 4) reports the missing package instead.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_node_runtime_pin.py -q
"""
from __future__ import annotations

import importlib.util
import re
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


@pytest.mark.skipif(importlib.util.find_spec("nodejs_wheel") is None, reason="venv predates the Node wheel pin")
def test_pyright_resolves_node_from_the_wheel() -> None:
    from importlib import import_module, metadata
    node = import_module("pyright.node")   # the wrapper ships no type information
    s: Any = getattr(node, "_resolve_strategy")("node")
    assert s.type == "nodejs_wheel", s
    assert metadata.version("nodejs-wheel-binaries") == _version_in(LOCK, "==")
