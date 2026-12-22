"""Two static checks of the advanced self-test's inputs. Both defects cost a full run on 22 December 2026: a planted
fault whose text was no longer in the paper, and a Cadabra launcher that saw only its own checkout's sympy."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tests run on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("tomllib needs Python 3.11 or later")

ROOT = Path(__file__).resolve().parents[1]


def missing_sites(root: Path) -> list[str]:
    """The planted faults of the manifest whose text is not in the file they change."""
    man = toml_loads((root / "docs" / "explainer" / "claims.toml").read_text(encoding="utf-8"))
    return [m["id"] for m in man["mutant"] if "find" in m and "file" in m
            and m["find"] not in (root / m["file"]).read_text(encoding="utf-8")]


def test_every_planted_fault_has_its_site() -> None:
    assert missing_sites(ROOT) == []


def test_a_stale_site_is_named(tmp_path: Path) -> None:
    d = tmp_path / "docs" / "explainer"
    d.mkdir(parents=True)
    (d / "p.tex").write_text("14,832 checks", encoding="utf-8")
    entry = '[[mutant]]\nid = "{}"\nfile = "docs/explainer/p.tex"\nfind = "{}"\n'
    (d / "claims.toml").write_text(entry.format("current", "14,832") + entry.format("stale", "14,767"),
                                   encoding="utf-8")
    assert missing_sites(tmp_path) == ["stale"]


@pytest.mark.parametrize("where", ["checkout", "shared", "none"])
def test_cadabra_launcher_finds_sympy(tmp_path: Path, where: str) -> None:
    """The launcher uses the checkout's sympy, else the shared one, and installs only when neither exists."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("needs bash")
    here, cache, bin_ = tmp_path / "cadabra", tmp_path / "cache", tmp_path / "bin"
    for d in (here, cache, bin_):
        d.mkdir()
    text = (ROOT / "cadabra" / "run.sh").read_text(encoding="utf-8")
    assert text.count("exec env -i PATH=/usr/bin:/bin") == 1
    (here / "run.sh").write_text(text.replace("exec env -i PATH=/usr/bin:/bin", "exec echo"), encoding="utf-8")
    (bin_ / "python3.12").write_text('#!/bin/sh\necho "install $*"\n', encoding="utf-8")
    (bin_ / "python3.12").chmod(0o755)
    own, shared = here / ".py312", cache / "custodes" / "cadabra-py312"
    if where != "none":
        (shared / "sympy").mkdir(parents=True)
    if where == "checkout":
        (own / "sympy").mkdir(parents=True)
    env = {**os.environ, "XDG_CACHE_HOME": str(cache), "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run([bash, str(here / "run.sh")], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert f"CADABRA_SYMPY={shared if where == 'shared' else own} " in r.stdout
    assert ("install" in r.stdout) == (where == "none")
