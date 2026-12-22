"""v0.1.9 step 0 integration fixes, each with a sabotage that must make its test fail.

D1  custodes_cert.run.classify_failure: the kernel's own refusals are REJECT; infrastructure (a missing binary, a
    timeout, a kill signal such as the out-of-memory killer, a resource marker) is ERROR, even when a refusal
    marker also appears. Every marker is tested, and run_cert is driven end to end with a stand-in `lean`.
D2  python/check_certs.py refuses every malformed F0 fault of the s0b set (refused_by "schema") with a named
    reason, never a traceback.
D5  tools/build_conditions.py --check: the committed conditions.toml is current, and a stale one is refused.
D3 and D4 (the Q.det intlist route reads L; the witness re-checks of check_certs.py) are tested with their
sabotage by tools/f0_faults.py (--sabotage, and --lean for the kernel side), run from tests/test_f0_faults.py.
Sabotage copies are named `<stem>_<tag>_sabotage_tmp`, unique to this run, written in tmp_path as stubs of the
original (tools/sabotage_tmp.py), and deleted afterwards (D6)."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import run as crun  # noqa: E402
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tests run on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("needs Python 3.11+ (tomllib)")

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

# ---------------------------------------------------------------- D1
KERNEL_REFUSAL = ("error: (kernel) application type mismatch\n"
                  "  decide (Finite.checkMonoid T e = true) = true → decide (Finite.checkMonoid T e = true) = true")
# (log, return code, expected verdict): one row per marker of each table, plus the kill signals and the
# precedence of infrastructure over refusal.
CASES: list[tuple[str, int | None, str]] = [
    *((f"x.lean:1:1: error: {m}", 1, "REJECT") for m in crun.REJECT_MARKERS),
    *((f"x.lean:1:1: error: {m}", 1, "ERROR") for m in crun.ERROR_MARKERS),
    *((f"x.lean:1:1: error: {m}\nx.lean:2:1: error: (kernel) application type mismatch", 1, "ERROR")
      for m in crun.ERROR_MARKERS),
    *((KERNEL_REFUSAL, rc, "ERROR") for rc in sorted(crun.KILLED_RETURNCODES)),
    (KERNEL_REFUSAL, 1, "REJECT"), ("x.lean:1:1: error: unknown identifier 'checkFoo'", 1, "ERROR"),
    ("", 1, "ERROR")]


def classify_table(mod: ModuleType) -> list[str]:
    """The cases `mod.classify_failure` gets wrong (empty for a correct classifier)."""
    return [f"{log[:70]!r} rc={rc}: {mod.classify_failure(log, rc)[0]}, expected {want}"
            for log, rc, want in CASES if mod.classify_failure(log, rc)[0] != want]


def test_every_marker_maps_to_its_outcome() -> None:
    assert classify_table(crun) == []


def test_classifier_sabotage_is_caught(tmp_path: Path) -> None:
    """run.py with the kernel's application type mismatch dropped from REJECT_MARKERS (the old behavior): the
    table must report the kernel refusal as misclassified."""
    src = (ROOT / "python" / "custodes_cert" / "run.py").read_text(encoding="utf-8")
    old = '"(kernel) application type mismatch", '
    assert src.count(old) == 1
    tmp = tmp_path / f"run_{SBT}_sabotage_tmp.py"
    name = f"custodes_cert.{tmp.stem}"      # its relative imports resolve in the real package
    try:
        tmp.write_text(sbt.stub(src.replace(old, ""), Path(crun.__file__)), encoding="utf-8", newline="\n")
        spec = importlib.util.spec_from_file_location(name, tmp)
        assert spec is not None and spec.loader is not None
        weak = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(weak)
        bad = classify_table(weak)
    finally:
        tmp.unlink(missing_ok=True)
        sys.modules.pop(name, None)
    assert not tmp.exists()
    assert any("application type mismatch" in b and "expected REJECT" in b for b in bad), bad


EXAMPLE = ROOT / "python" / "examples" / "monoid_z4.json"


def run_with_lean(monkeypatch: pytest.MonkeyPatch, cmd: list[str], timeout: int = 60) -> dict[str, Any]:
    import json
    monkeypatch.setattr(crun, "lean_cmd", lambda: cmd)
    return crun.run_cert(json.loads(EXAMPLE.read_text()), timeout=timeout)


def test_run_cert_kernel_refusal_is_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    v = run_with_lean(monkeypatch, ["bash", "-c", f"printf '%s\\n' {KERNEL_REFUSAL.splitlines()[0]!r}; exit 1", "x"])
    assert v["verdict"] == "REJECT" and v["cause"] == "(kernel) application type mismatch", v


def test_run_cert_missing_binary_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    v = run_with_lean(monkeypatch, [str(ROOT / f"no_such_lake_{SBT}")])
    assert v["verdict"] == "ERROR" and v["reason"].startswith("infrastructure:"), v


def test_run_cert_timeout_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    v = run_with_lean(monkeypatch, ["bash", "-c", "sleep 5", "x"], timeout=1)   # run.py appends the .lean path
    assert v["verdict"] == "ERROR" and v["reason"].startswith("timeout"), v


def test_run_cert_killed_is_error_even_with_a_refusal_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """An out-of-memory kill (SIGKILL) after the kernel printed a refusal is still not a verdict."""
    v = run_with_lean(monkeypatch, ["bash", "-c", "echo 'x: error: (kernel) application type mismatch'; kill -9 $$",
                                    "x"])
    assert v["verdict"] == "ERROR" and v["cause"].startswith("killed"), v


# ---------------------------------------------------------------- D2
def schema_faults() -> list[tuple[str, str]]:
    man = toml_loads((ROOT / "python" / "faults" / "f0" / "faults.toml").read_text(encoding="utf-8"))
    return [(str(f["id"]), str(f["file"])) for f in man["fault"] if "schema" in f["refused_by"]]


def malformed_refusals(script: Path) -> list[str]:
    """The malformed F0 faults `script` does not refuse with a named reason (empty when all are refused)."""
    bad: list[str] = []
    for fid, fname in schema_faults():
        r = subprocess.run([sys.executable, str(script), str(ROOT / "python" / "faults" / "f0" / fname)],
                           capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=300)
        out = r.stdout + r.stderr
        if r.returncode != 1 or "Traceback" in out or f"FAIL {fid}: malformed: " not in out:
            bad.append(f"{fid}: rc={r.returncode} {out.strip()[-200:]!r}")
    return bad


def test_malformed_f0_faults_refused_with_a_reason() -> None:
    assert len(schema_faults()) >= 8
    assert malformed_refusals(ROOT / "python" / "check_certs.py") == []


def test_malformed_check_sabotage_is_caught(tmp_path: Path) -> None:
    """check_certs.py with the form check skipped: the malformed faults crash or pass unnamed."""
    src = (ROOT / "python" / "check_certs.py").read_text(encoding="utf-8")
    old = "        form(s, d)\n"
    assert src.count(old) == 1
    tmp = tmp_path / f"check_certs_{SBT}_sabotage_tmp.py"
    try:
        tmp.write_text(sbt.stub(src.replace(old, "        pass\n"), ROOT / "python" / "check_certs.py"),
                       encoding="utf-8", newline="\n")
        bad = malformed_refusals(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    assert not tmp.exists()
    assert len(bad) >= 1, "the sabotaged copy still refused every malformed fault with a reason"


# ---------------------------------------------------------------- D5
def test_conditions_file_is_current() -> None:
    r = subprocess.run([sys.executable, "tools/build_conditions.py", "--check"], capture_output=True, text=True,
                       env=ENV, cwd=ROOT, timeout=600)
    assert r.returncode == 0 and "is current" in r.stdout, r.stdout[-600:] + r.stderr[-600:]


def test_conditions_check_sabotage_is_caught(tmp_path: Path) -> None:
    """A conditions.toml missing one tag (a hand edit, or a builder change not regenerated) is refused."""
    text = (ROOT / "python" / "faults" / "conditions.toml").read_text(encoding="utf-8")
    old = 'fault = "f0_det_l_diag_ignored"'
    assert text.count(old) == 1
    stale = tmp_path / f"conditions_{SBT}_sabotage_tmp.toml"
    stale.write_text(text.replace(old, 'fault = "f0_det_l_diag_renamed"'), encoding="utf-8", newline="\n")
    r = subprocess.run([sys.executable, "tools/build_conditions.py", "--check", "--out", str(stale)],
                       capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=600)
    stale.unlink()
    assert r.returncode == 1 and "is stale" in r.stdout, r.stdout[-600:]
