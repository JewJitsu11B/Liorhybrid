"""Heartbeat limits of emitted certificates (decision 4; v0.1.8.1 step hb): emit.py writes a maxHeartbeats option
only for a limit the certificate's sidecar declares, run.py names a check that runs out (`heartbeats-exceeded`),
and G2 applies its heartbeat rule to the emitted source of every shipped certificate. The planted cases and the
sabotages live in tools/hb_faults.py; its Lean layer (`--lean`) needs the built library and is run apart.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_heartbeats.py -q
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402


@pytest.mark.parametrize(("part", "passes"), [("python", 32), ("g2", 29)], ids=["python", "g2"])
def test_hb_faults_and_sabotage(part: str, passes: int) -> None:
    """g2: the cases of G2's rule, which asks Lean where each word stands; the CI job has no Lean."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "tools/hb_faults.py", "--part", part, "--sabotage"], capture_output=True, text=True, env=env,
                       cwd=REPO, timeout=600)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "FAIL" not in out.replace("FAIL=0", ""), out[-3000:]
    assert f"PASS={passes} FAIL=0" in out, out[-500:]
    for d in ("gates", "python", "tools"):
        assert not list((REPO / d).rglob(f"*_{SBT}_sabotage_tmp*"))


# ------------------------------------------------- G0 cases for G2 (wave 3 integration request: EM_CASES, G2_SABOTAGE)

def _hb() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hb_faults_for_tests", REPO / "tools" / "hb_faults.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_g2_heartbeat_fixtures_are_current() -> None:
    """Every EM_CASES entry is a G2 fixture under gates/fixtures/g2 (G0 runs them), generated, never edited by hand."""
    r = subprocess.run([sys.executable, "tools/hb_faults.py", "--g0-fixtures", "--check"], capture_output=True,
                       text=True, cwd=REPO, timeout=120, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1000:]
    hb = _hb()
    cases = [d for d in (REPO / "gates" / "fixtures" / "g2").iterdir() if f"_{hb.FIXTURE_PREFIX}" in d.name]
    assert len(cases) == len(hb.EM_CASES)
    assert {d.name.split("_", 1)[0] for d in cases} == {"pass", "fail"}


def test_the_fixtures_are_made_without_signing(monkeypatch: pytest.MonkeyPatch) -> None:
    """G2 asks Lean about the emitted faults here too, and would sign the answers (v0.1.9.1)."""
    hb, seen = _hb(), list[tuple[str | None, str | None]]()

    def fixtures(check: bool) -> int:
        seen.append((os.environ.get("CUSTODES_COLD"), os.environ.get("CUSTODES_RECEIPT_WRITE")))
        return 0
    monkeypatch.setattr(hb, "g0_fixtures", fixtures)
    for v in ("CUSTODES_COLD", "CUSTODES_RECEIPT_WRITE"):
        monkeypatch.setenv(v, "")           # put back after the test
    assert hb.main(["--g0-fixtures", "--check"]) == 0 and seen == [("1", "0")]


def _g0(tmp: Path, script: Path, cases: list[Path]) -> subprocess.CompletedProcess[str]:
    fx = tmp / "fixtures"
    fx.mkdir(parents=True)
    for c in cases:
        (fx / c.name).symlink_to(c)
    (tmp / "gates.toml").write_text(f'[[gate]]\nid = "G2"\nscript = "{script}"\nfixtures = "{fx}"\n', encoding="utf-8")
    return subprocess.run([sys.executable, str(REPO / "gates" / "g0_meta.py"), "--gates", str(tmp / "gates.toml")],
                          capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None, reason="needs lake (the G2 fixtures run the axiom audit)")
def test_g2_sabotage_is_caught_by_g0(tmp_path: Path) -> None:
    """Each G2_SABOTAGE entry, applied to a copy of gates/g2_axioms.py, lets the EM_CASES fixture it aims at
    through, and G0 rejects that copy; the unaltered G2 passes G0 on the same fixtures (control)."""
    hb = _hb()
    g2 = REPO / "gates" / "g2_axioms.py"
    fx = REPO / "gates" / "fixtures" / "g2"
    by_name = {name: fx / f"{'fail' if want else 'pass'}_{hb.FIXTURE_PREFIX}{hb._slug(name)}"
               for name, _s, _f, want in hb.EM_CASES}
    passing = by_name["default, no sidecar"]
    targets = [by_name[case] for _l, _o, _n, case in hb.G2_SABOTAGE]
    control = _g0(tmp_path / "control", g2, [passing, *targets])
    assert control.returncode == 0, control.stdout[-2000:]
    src = g2.read_text(encoding="utf-8")
    copy = tmp_path / f"g2_axioms_g0_{SBT}_sabotage_tmp.py"
    try:
        for i, (label, old, new, case) in enumerate(hb.G2_SABOTAGE):
            assert src.count(old) == 1, label
            copy.write_text(sbt.stub(src.replace(old, new), g2), encoding="utf-8", newline="\n")
            r = _g0(tmp_path / f"sab{i}", copy, [passing, by_name[case]])
            assert r.returncode == 1 and f"G2 fixture {by_name[case].name}:" in r.stdout, (label, r.stdout[-1500:])
    finally:
        copy.unlink(missing_ok=True)
    assert not copy.exists()


# ------------------------------------------------- the API check and the reuse key (wave 3 integration request 12)

def test_api_check_refuses_a_bad_declaration_before_lean_and_keys_reuse_on_the_limit(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO / "python"))
    import json

    from custodes_cert import api, heartbeats
    cert = json.loads((REPO / "python" / "examples" / "det.json").read_text(encoding="utf-8"))
    p = tmp_path / "det.json"
    p.write_text(json.dumps(cert), encoding="utf-8")
    (tmp_path / "det.meta.toml").write_text("max_heartbeats = 0\n", encoding="utf-8")
    r = api.check(cert, cert_path=p, store=tmp_path / "store")
    assert r["verdict"] == "ERROR" and r["data"]["stage"] == "heartbeats", r
    assert "lean_sha256" not in r["data"]                    # refused before the emitter or Lean ran
    assert any(heartbeats.R_ABOVE in str(e) for e in r["errors"]), r["errors"]
    plain, raised = api.reuse_inputs(cert), api.reuse_inputs(cert, 300000)
    assert "max_heartbeats" not in plain and raised["max_heartbeats"] == "300000"
    assert raised["lean_sha256"] != plain["lean_sha256"] and api.reuse_key(raised) != api.reuse_key(plain)
