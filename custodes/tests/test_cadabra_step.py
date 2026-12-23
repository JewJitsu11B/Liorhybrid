"""Fast test of tools/independent/cadabra_tensors.py (unit U14).

Cadabra is never imported here (it is a python3.12 extension module; this process is 3.14t): the tool runs
as a subprocess and starts the Cadabra worker as its own isolated python3.12 subprocess. The whole step
(23 claims, 5 planted faults) takes about 1.5 s, so the test runs all of it, then runs it once more on a
copy of the Lean sources with one Pauli matrix entry corrupted, which must fail.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "independent" / "cadabra_tensors.py"
SOURCES = ["lean/Custodes/Algebra/Cl3.lean", "lean/Custodes/Algebra/Killing.lean",
           "lean/Custodes/Algebra/Kronecker.lean", "lean/Custodes/Algebra/Lorentz.lean",
           "lean/Custodes/Algebra/Pauli.lean"]
SCRIPTS = ["tools/independent/cadabra/build_env.sh", "tools/independent/cadabra/cadabra_worker.py",
           "tools/independent/cadabra/requirements-py312.txt", "tools/independent/cadabra/run.sh"]
CLAIMS = ["cl3_clifford_relation", "cl3_pseudoscalar_sq", "congr_herm", "det_carrier", "det_herm", "gm_killing",
          "gm_trace_pairs", "killing_closed_gl2", "killing_closed_gl3", "kron_closure", "kron_mulvec_vecJ",
          "kron_ptrace1", "kron_ptrace1_vecJ", "kron_ptrace2", "kron_ptrace2_vecJ", "lorentz_boost_cert",
          "lorentz_boost_wrong", "lorentz_rotY_cert", "lorentz_rotZ_cert", "pauli_expand", "pauli_killing",
          "pauli_product", "quat_product"]
FAULTS = ["cadabra_cl3_epsilon_symmetric", "cadabra_killing_gl2_dropped_term", "cadabra_kron_mulvec_index_order",
          "cadabra_pauli_product_wrong_sign", "cadabra_pauli_sigma_y_entry"]


def gil_off() -> bool:
    probe = getattr(sys, "_is_gil_enabled", None)
    return callable(probe) and not bool(probe())


def cadabra_version() -> str | None:
    try:
        r = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "cadabra2"], capture_output=True, text=True,
                           check=False)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


VERSION = cadabra_version()
needs_cadabra = pytest.mark.skipif(VERSION is None, reason="cadabra2 is not installed (apt package cadabra2)")


@pytest.fixture(scope="module")
def sympy_for_cadabra() -> None:
    """Skips, in the launcher's own words, where the folder of the hashed lock has not been built (it is built by
    tools/setup_env.sh, which downloads). The battery skips its step there for the same reason, by the same probe."""
    r = subprocess.run(["bash", str(TOOL.parent / "cadabra" / "run.sh"), "--probe"], capture_output=True, text=True,
                       timeout=120, check=False)
    if r.returncode == 3 and r.stderr.startswith("cadabra: no sympy for Python 3.12"):
        pytest.skip(r.stderr.strip())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_gil_off_and_cadabra_not_imported() -> None:
    assert gil_off(), "this test process must run on 3.14t with the GIL off"
    assert "cadabra2" not in sys.modules


@needs_cadabra
@pytest.mark.usefixtures("sympy_for_cadabra")
def test_step_all_claims_and_planted_faults(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    r = subprocess.run([sys.executable, str(TOOL), "--result", str(out)], cwd=REPO, capture_output=True,
                       text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[-1] == f"PASS={len(CLAIMS) + len(FAULTS)} FAIL=0"
    for cid in CLAIMS:      # every claim is reported with the file:line that states it
        [ln] = [x for x in lines if x.startswith(f"PASS {cid} at ")]
        assert "lean/Custodes/Algebra/" in ln and "NOT FOUND" not in ln
    res: dict[str, Any] = json.loads(out.read_text())   # json gives Any
    assert (res["tool"], res["interpreter"], res["version"]) == ("cadabra", "cadabra", VERSION)
    assert res["scope_actual"] == {"files": {f: sha(REPO / f) for f in sorted(SOURCES + SCRIPTS)},
                                   "families": ["tensor_identities"], "items": CLAIMS}
    assert res["coverage"] == {"checked": len(CLAIMS), "in_scope": len(CLAIMS)}
    assert res["result"] == {"pass": len(CLAIMS) + len(FAULTS), "fail": 0, "exit": 0}
    faults: list[dict[str, Any]] = res["faults"]
    assert sorted(f["id"] for f in faults) == FAULTS
    assert all(f["caught"] is True and "residual" in str(f["why"]) for f in faults)
    assert gil_off() and "cadabra2" not in sys.modules


@needs_cadabra
@pytest.mark.usefixtures("sympy_for_cadabra")
def test_corrupted_source_fails(tmp_path: Path) -> None:
    """sigma_y with +i in its (0,1) entry, in a copy of the sources: the Pauli product and everything built on
    sigma_y must disagree, and the run must exit 1."""
    for rel in SOURCES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, tmp_path / rel)
    pauli = tmp_path / "lean/Custodes/Algebra/Pauli.lean"
    good = "def σy : M2 := !![0, -QI.I; QI.I, 0]"
    src = pauli.read_text(encoding="utf-8")
    assert src.count(good) == 1
    pauli.write_text(src.replace(good, "def σy : M2 := !![0, QI.I; QI.I, 0]"), encoding="utf-8")
    r = subprocess.run([sys.executable, str(TOOL), "--no-faults"], cwd=REPO, capture_output=True, text=True,
                       timeout=300, check=False, env={**os.environ,
                                                      "CUSTODES_TARGET_ROOT": str(tmp_path)})
    assert r.returncode == 1, r.stdout + r.stderr
    failed = {ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith("FAIL ")}
    assert {"pauli_product", "quat_product", "pauli_killing", "det_herm"} <= failed
    assert "killing_closed_gl2" not in failed and "kron_closure" not in failed   # untouched claims still agree
