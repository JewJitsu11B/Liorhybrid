"""tools/audit/feature_audit.py: FEATURES_AND_FIXTURES.md is generated from the repository, deterministically.

R039: the file is not tracked (CI publishes it from each commit), so these tests generate it into a temporary folder and
never read a committed copy: the counts a test or claim reads come from running the generator."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit" / "feature_audit.py"
SHA = "0123456789abcdef0123456789abcdef01234567"


def _run(out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(ROOT), "--out", str(out), "--no-pdf", *extra],
                          capture_output=True, text=True, env=env, timeout=900)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("audit") / "FEATURES_AND_FIXTURES.md"
    r = _run(out)
    assert r.returncode == 0, r.stderr + r.stdout
    return out


def test_generation_is_deterministic(generated: Path) -> None:
    """A second generation equals the first: --check against the file just written passes."""
    r = _run(generated, "--check")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "is current" in r.stdout


def test_check_refuses_a_hand_edited_count(generated: Path, tmp_path: Path) -> None:
    text = generated.read_text(encoding="utf-8")
    m = re.search(r"\*\*Total:\*\* (\d+)", text)
    assert m is not None
    edited = text[: m.start(1)] + str(int(m.group(1)) + 1) + text[m.end(1):]
    copy = tmp_path / "FEATURES_AND_FIXTURES.md"
    copy.write_text(edited, encoding="utf-8")
    r = _run(copy, "--check")
    assert r.returncode == 1, r.stdout
    assert "is stale" in r.stderr


def test_check_refuses_a_missing_file(tmp_path: Path) -> None:
    r = _run(tmp_path / "absent.md", "--check")
    assert r.returncode == 1


def test_source_sha_is_stated_and_checked(generated: Path, tmp_path: Path) -> None:
    """R039: a published copy names the commit it was built from; without --source-sha the file has no commit id."""
    assert "Source commit" not in generated.read_text(encoding="utf-8")
    out = tmp_path / "FEATURES_AND_FIXTURES.md"
    r = _run(out, "--source-sha", SHA)
    assert r.returncode == 0, r.stderr
    assert f"Source commit: `{SHA}`" in out.read_text(encoding="utf-8").splitlines()[2]
    assert _run(out, "--check", "--source-sha", SHA).returncode == 0
    assert _run(out, "--check").returncode == 1, "the stamped copy must differ from an unstamped generation"


def test_source_sha_must_be_a_full_commit_id(tmp_path: Path) -> None:
    r = _run(tmp_path / "x.md", "--source-sha", "HEAD")
    assert r.returncode == 2 and "40-hex-digit" in r.stderr
