"""v0.1.8.2 items 1, 6, 7 and 8: the README that becomes the PyPI page has no relative link and an "Install and
first run" section in the order the install test follows; Liorhybrid's Rust workflow runs the mirror's format check;
the release workflow verifies its binaries; the built wheel carries the package data and leaves steps.toml alone.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_install_docs.py -q   (the wheel test is marked slow)
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BLOB = "https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/"
LINK = re.compile(r"\]\(([^)\s]+)\)|(?:href|src)=\"([^\"]+)\"")


def long_description_path() -> Path:
    """The file pyproject.toml names as `readme`: the PyPI long description."""
    m = re.search(r'^readme = "([^"]+)"', (REPO / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert m, "pyproject.toml has no readme"
    return REPO / m.group(1)


def relative_links(text: str) -> list[str]:
    """Every link target that does not resolve on PyPI: no scheme and not a same-page anchor."""
    out: list[str] = []
    for m in LINK.finditer(text):
        t = m.group(1) or m.group(2)
        if not (re.match(r"^[a-z][a-z0-9+.-]*:", t) or t.startswith("#")):
            out.append(t)
    return out


# ------------------------------------------------------------------------------------- item 1: README links

def test_long_description_has_no_relative_link() -> None:
    text = long_description_path().read_text(encoding="utf-8")
    assert relative_links(text) == []


def test_the_relative_link_check_can_fail() -> None:
    assert relative_links("see [the plan](docs/PLAN.md) and ![x](img/a.png) and <a href=\"ELI15.md\">") == [
        "docs/PLAN.md", "img/a.png", "ELI15.md"]
    assert relative_links(f"[a]({BLOB}docs/PLAN.md) [b](#install) [c](mailto:x@y.z)") == []


def test_repository_links_name_files_that_exist() -> None:
    """An absolute link into this repository's main branch points at a file of the checkout (the mirror's root is
    custodes/), so the rewrite to absolute links cannot leave a dead one behind."""
    text = long_description_path().read_text(encoding="utf-8")
    dead = [t for t in re.findall(re.escape(BLOB) + r"([^)\s\"#]+)", text) if not (REPO / t).exists()]
    assert dead == []


# ---------------------------------------------------------------------------- item 6: Install and first run

def install_section() -> str:
    text = long_description_path().read_text(encoding="utf-8")
    head = "## Install and first run\n"
    assert text.count(head) == 1
    return text.split(head, 1)[1].split("\n## ", 1)[0]


def test_install_section_commands_in_order() -> None:
    """The commands of items 1 to 5 appear in this order, each on its own line in a code block."""
    sec = install_section()
    blocks = re.findall(r"```\n(.*?)```", sec, re.S)
    lines = [ln.strip() for b in blocks for ln in b.splitlines() if ln.strip()]
    want = ["pip install custodiet-scientiam", "custodiet selftest", "custodiet workspace init ~/custodiet-work",
            "cd ~/custodiet-work", "custodiet run --ci", "custodiet gui", "custodiet setup lean",
            "custodiet setup status", "custodiet run --ci", "custodiet selftest --kernel"]
    pos = 0
    for w in want:
        assert w in lines[pos:], (w, lines)
        pos = lines.index(w, pos) + 1
    for needed in ("python3-tk", "exits 3", "never a passed step", "~/.cache/custodiet/lean", "Python 3.11"):
        assert needed in sec, needed


def test_install_section_has_no_second_person_or_em_dash() -> None:
    sec = install_section()
    assert "—" not in sec
    assert not re.search(r"\b(you|your|yours)\b", sec, re.I)


# ------------------------------------------------------------------------- item 7: the Rust format check

def _runs(wf: Path) -> list[str]:
    return [m.strip() for m in re.findall(r"^\s*run: (.+)$", wf.read_text(encoding="utf-8"), re.M)]


def test_liorhybrid_rust_workflow_runs_every_cargo_check_of_the_mirror() -> None:
    """Liorhybrid is the source of truth and the mirror runs custodes/.github/workflows/rust.yml: every cargo command
    there (format, build, clippy, tests) must run in Liorhybrid's own Rust workflow first, so a push that passes in
    Liorhybrid cannot fail the mirror (the v0.1.8.1 release: `cargo fmt --check` failed only in the mirror)."""
    lior = REPO.parent / ".github" / "workflows" / "rust.yml"
    if not lior.is_file():
        pytest.skip("not inside Liorhybrid (the mirror has no parent workflow)")
    mirror = [r for r in _runs(REPO / ".github" / "workflows" / "rust.yml") if r.startswith("cargo ")]
    assert "cargo fmt --check" in mirror
    assert [r for r in mirror if r not in _runs(lior)] == []


def test_rust_sources_are_formatted() -> None:
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo).is_file() and shutil.which("cargo") is None:
        pytest.skip("no cargo")
    r = subprocess.run([cargo, "fmt", "--check"], cwd=REPO / "rust", capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-800:]


# --------------------------------------------------------------------------- item 8: the release binaries

def test_release_workflow_verifies_its_binaries() -> None:
    wf = (REPO / ".github" / "workflows" / "custodes-release.yml").read_text(encoding="utf-8")
    targets = re.findall(r"target: ([a-z0-9_-]+),", wf)
    assert targets == ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"]
    verify = wf.split("\n  verify:\n", 1)
    assert len(verify) == 2, "custodes-release.yml has no verify job"
    body = verify[1]
    assert "needs: build" in body
    assert "gh release view" in body
    for t in targets:
        assert t in body, t
    assert "exit $missing" in body


def test_pypi_workflow_calls_the_release_workflow_after_the_publish() -> None:
    """Phase 0 item 0.5: the release (and its tag) is created by tools/release_attach.py with the signed decision
    attached; pypi.yml publishes the verified files, then builds the CLI binaries into the same release."""
    wf = (REPO / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
    binaries = wf.split("\n  binaries:\n", 1)[1]
    assert "needs: [preflight, publish]" in binaries
    assert "uses: ./.github/workflows/custodes-release.yml" in binaries
    assert "tag: v${{ needs.preflight.outputs.version }}" in binaries
    assert "contents: write" in binaries


# ------------------------------------------------------------------------------------- wheel contents

def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.slow
def test_wheel_carries_the_package_data_and_leaves_steps_toml_alone(tmp_path: Path) -> None:
    maturin = shutil.which("maturin") or str(Path(sys.executable).with_name("maturin"))
    if not Path(maturin).is_file():
        pytest.skip("no maturin")
    before = _sha(REPO / "steps.toml")
    env = dict(os.environ)
    env["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + env.get("PATH", "")
    r = subprocess.run([maturin, "build", "--out", str(tmp_path)], cwd=REPO, capture_output=True, text=True,
                       timeout=1800, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as z:
        names = set(z.namelist())
        meta = next(n for n in names if n.endswith(".dist-info/METADATA"))
        metadata = z.read(meta).decode("utf-8")
        shipped_steps = z.read("custodes_cert/data/workspace/steps.toml")
    for n in ("custodes_cert/data/workspace/steps.toml", "custodes_cert/data/workspace/custodiet.toml",
              "custodes_cert/data/lean_manifest.json", "custodes_cert/workspace.py", "custodes_cert/leansetup.py",
              "custodes_cert/selftest_certs/det.json", "custodes_cert/selftest_certs/unitary.json",
              "custodes_cert/stepdecide.py", "custodes_cert/data/step_decisions.json",
              "custodes_cert/beacon.py", "custodes_cert/data/beacon/nist_5b6386e6.pem",
              "custodes_cert/data/beacon/drand_quicknet.json"):
        assert n in names, n
    # the version comes from pyproject.toml, so a release bump never needs a test edit (0.1.8.3 bump, 19 December 2026)
    pin = re.search(r'^version = "([^"]+)"', (REPO / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert pin is not None
    assert f"Version: {pin.group(1)}" in metadata
    assert relative_links(metadata) == []
    assert "## Install and first run" in metadata
    assert shipped_steps == (REPO / "python/custodes_cert/data/workspace/steps.toml").read_bytes()
    assert _sha(REPO / "steps.toml") == before   # the checkout's registry is not what ships, and is unchanged
    assert not any(n.endswith("/steps.toml") and not n.startswith("custodes_cert/data/") for n in names)


def test_every_rust_file_is_in_clippys_scope() -> None:
    """Smoke lane 39 (24 December 2026): a new build.rs was compiled by Clippy and named by no scope, which showed only
    in the lane. The scope patterns of the step are compared with the Rust files of the crates."""
    line = re.search(r'^id = "clippy"$.*?^scope = \{ paths = \[(.*?)\]', (REPO / "steps.toml").read_text(encoding="utf-8"),
                     re.M | re.S)
    assert line is not None
    patterns = re.findall(r'"([^"]+)"', line.group(1))
    assert "rust/custodes-*/src/**/*.rs" in patterns
    declared = {f for p in patterns for f in REPO.glob(p)}
    present = {f for crate in REPO.glob("rust/custodes-*") for f in crate.rglob("*.rs") if "target" not in f.relative_to(REPO).parts}
    assert present
    assert sorted(str(f.relative_to(REPO)) for f in present - declared) == []
