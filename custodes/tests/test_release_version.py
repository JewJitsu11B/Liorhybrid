"""The release version: static in pyproject.toml (v0.1.8.1 is not valid semver for Cargo), read by the
PyPI workflow with the same sed expression this test runs."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sed(expr: str, path: Path) -> str:
    out = subprocess.run(["sed", "-n", expr, str(path)], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0] if out else ""


def test_pyproject_version_is_static_and_pep440() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' not in text
    v = _sed(r's/^version = "\([^"]*\)".*/\1/p', ROOT / "pyproject.toml")
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.\d+)?", v), v


def test_version_is_this_release() -> None:
    """v0.1.8.2 item 10: the release this branch builds. Bumped with every release, so a release commit that forgets
    the bump (and would publish nothing, since the old version is already tagged) fails here."""
    v = _sed(r's/^version = "\([^"]*\)".*/\1/p', ROOT / "pyproject.toml")
    assert v == "0.1.8.3", v


def test_workflow_reads_pyproject_first() -> None:
    wf = (ROOT / ".github/workflows/pypi.yml").read_text(encoding="utf-8")
    assert wf.count("pyproject.toml | head -1") == 2
    for line in wf.splitlines():
        if "rust/Cargo.toml | head -1" in line and "v=$(" in line:
            assert line.index("pyproject.toml") < line.index("rust/Cargo.toml"), line


def test_cargo_version_is_the_three_part_prefix() -> None:
    v = _sed(r's/^version = "\([^"]*\)".*/\1/p', ROOT / "pyproject.toml")
    c = _sed(r's/^version = "\(.*\)"/\1/p', ROOT / "rust/Cargo.toml")
    assert v.startswith(c), (v, c)
