"""Family F4, moderation (lean/Custodes/Inference/Moderation.lean): producer, specs, corpus, the independent
re-check in python/check_moderation.py and the Z3 decision in tools/independent/z3_certs.py.

Every check here ships with a planted fault it must refuse for a named reason, and the two independent
checks are sabotaged on a scratch copy (`*_sabotage_tmp`, under pytest's tmp_path, deleted afterwards): the
sabotaged copy must miss a planted fault, so a re-check that cannot fail does not pass this file.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_moderation.py -q
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import emit, moderation, schema, specs  # noqa: E402

CORPUS = REPO / "python" / "corpus" / "moderation"
Ext = F | None
N = 5
LIP: list[list[Ext]] = [[F(abs(u - v)) for v in range(N)] for u in range(N)]
MONO: list[list[Ext]] = [[F(0) if u >= v else None for v in range(N)] for u in range(N)]


def corpus() -> list[Path]:
    return sorted(CORPUS.glob("*.json"))


def cert(name: str) -> dict[str, Any]:
    c: dict[str, Any] = json.loads((CORPUS / f"{name}.json").read_text())
    return c


def resigned(c: dict[str, Any]) -> dict[str, Any]:
    return schema.make(c["spec_id"], c["field"], c["data"])


# ---------- the untrusted producer: exact values on the corpus settings ----------

def test_bounds_lipschitz_and_monotone() -> None:
    assert moderation.bounds(LIP, [0, 4], [F(2), F(6)], 2) == (F(4), F(4))
    assert moderation.bounds(LIP, [0, 4], [F(1), F(2)], 2) == (F(0), F(3))
    assert moderation.bounds(MONO, [1, 3], [F(2), F(5)], 2) == (F(2), F(5))
    assert moderation.bounds(MONO, [1, 3], [F(2), F(5)], 4) == (F(5), None)   # no upper bound
    assert moderation.bounds(MONO, [1, 3], [F(2), F(5)], 0) == (F(0), F(2))


def test_metric_and_consistency() -> None:
    assert moderation.metric_ok(LIP) and moderation.metric_ok(MONO)
    broken = [list(r) for r in LIP]
    broken[0][4] = F(5)
    assert not moderation.metric_ok(broken)
    assert not moderation.metric_ok([[F(0), F(-1)], [F(1), F(0)]])
    assert not moderation.metric_ok([[F(1)]])
    assert not moderation.metric_ok([[F(0), F(1)]])
    assert moderation.consistent(LIP, [0, 4], [F(2), F(6)])
    assert not moderation.consistent(LIP, [0, 4], [F(2), F(7)])
    assert moderation.consistent(MONO, [1, 3], [F(2), F(5)])
    assert not moderation.consistent(MONO, [1, 3], [F(5), F(2)])


@pytest.mark.parametrize(("lo", "up", "tau", "want"), [
    (F(4), F(4), F(7, 2), "accept"), (F(0), F(3), F(7, 2), "reject"), (F(0), F(3), F(3), "abstain"),
    (F(1), F(3), F(1), "abstain"), (F(5), None, F(4), "accept"), (F(5), None, F(9), "abstain")])
def test_cond_verdict(lo: F, up: Ext, tau: F, want: str) -> None:
    assert moderation.cond_verdict(lo, up, tau) == want


@pytest.mark.parametrize(("tau", "want"), [(F(1, 2), "accept"), (F(1), "abstain"), (F(2), "abstain"),
                                           (F(4), "abstain"), (F(9, 2), "reject"), (F(5), "reject")])
def test_contrast_verdict_ties_abstain(tau: F, want: str) -> None:
    # bands [4, 4] and [0, 3]: accept iff 3 + tau < 4, reject iff 4 < 0 + tau; equality abstains both ways
    assert moderation.contrast_verdict(F(4), F(4), F(0), F(3), tau) == want


def test_contrast_with_infinite_bounds() -> None:
    assert moderation.contrast_verdict(F(5), None, F(0), F(1), F(1)) == "accept"
    assert moderation.contrast_verdict(F(5), None, F(0), None, F(1)) == "abstain"
    assert moderation.contrast_verdict(F(0), F(1), F(5), None, F(0)) == "reject"


def test_ext_helpers() -> None:
    assert moderation.ext_add(F(1), None) is None and moderation.ext_add(F(1), F(2)) == 3
    assert moderation.ext_le(None, None) and not moderation.ext_le(None, F(1)) and moderation.ext_le(F(1), F(1))
    assert not moderation.ext_lt(None, None) and moderation.ext_lt(F(1), None) and not moderation.ext_lt(F(1), F(1))
    assert moderation.low_term(F(3), None) == 0 and moderation.low_term(F(3), F(5)) == 0
    assert moderation.low_term(F(3), F(1)) == 2


# ---------- specs: produce, decode, render; refusals ----------

def test_registered() -> None:
    assert {"Q.mod_conditional", "Q.mod_contrast"} <= set(specs.SPECS) and "Q.mod_contrast" in specs.PRODUCERS


@pytest.mark.parametrize("path", corpus(), ids=lambda p: p.stem)
def test_corpus_renders(path: Path) -> None:
    src, result = emit.emit(json.loads(path.read_text()))
    assert "by decide +kernel" in src and result.endswith(".result")
    assert ("checkContrast_sound cert" in src) == ("contrast" in path.stem)


def test_corpus_is_current() -> None:
    r = subprocess.run([sys.executable, str(REPO / "python" / "gen_moderation_corpus.py"), "--check"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(corpus()) == 9
    for p in corpus():
        assert p.with_suffix("").with_suffix(".meta.toml").is_file(), f"{p.name}: no sidecar"


def test_producer_refuses_bad_data() -> None:
    broken = [list(r) for r in LIP]
    broken[0][4] = F(5)
    with pytest.raises(schema.SchemaError, match="not a Lawvere metric"):
        specs.produce("Q.mod_conditional", broken, [0, 4], [F(2), F(6)], 2, F(1))
    with pytest.raises(schema.SchemaError, match="inconsistent"):
        specs.produce("Q.mod_conditional", LIP, [0, 4], [F(2), F(7)], 2, F(1))
    with pytest.raises(schema.SchemaError, match="nonnegative"):
        specs.produce("Q.mod_conditional", LIP, [0, 4], [F(2), F(6)], 2, F(-1))
    with pytest.raises(schema.SchemaError, match="share the point set"):
        specs.produce("Q.mod_contrast", (LIP, [0], [F(1)]), ([[F(0)]], [0], [F(1)]), 0, F(0))


@pytest.mark.parametrize(("field", "value", "msg"), [
    ("verdict", "maybe", "verdict must be one of"), ("x", 7, "x must be an integer"), ("tau", "1.5", "canonical"),
    ("n", 0, "n must be an integer"), ("U", "infinity", "canonical")])
def test_decode_refuses_malformed(field: str, value: object, msg: str) -> None:
    c = cert("dose_cond_tie")
    c["data"][field] = value
    with pytest.raises(schema.SchemaError, match=msg):
        emit.emit(resigned(c))


def test_decode_refuses_inf_value_and_bad_point() -> None:
    c = cert("dose_cond_tie")
    c["data"]["stratum"]["vals"][0] = "inf"
    with pytest.raises(schema.SchemaError):
        emit.emit(resigned(c))
    c = cert("dose_cond_tie")
    c["data"]["stratum"]["pts"][0] = 9
    with pytest.raises(schema.SchemaError, match="pts entry"):
        emit.emit(resigned(c))
    c = cert("dose_contrast_tie")
    c["data"]["strata"] = c["data"]["strata"][:1]
    with pytest.raises(schema.SchemaError, match="exactly two strata"):
        emit.emit(resigned(c))


# ---------- the independent re-check (check_moderation.py) and its planted faults ----------

@pytest.fixture(scope="module")
def kan() -> ModuleType:
    # Imported by its module name (v0.1.8.2 item 9), not loaded by file path under another name: beartype.claw
    # covers the python/ scripts by module name (tools/beartype_step.py, claw_packages), so only this import puts
    # the re-check under runtime type checks in the beartype step.
    return importlib.import_module("check_moderation")


def test_check_moderation_is_imported_by_name_and_in_beartype_scope(kan: ModuleType) -> None:
    """The re-check is the module `check_moderation` from python/, and the beartype step declares it in scope."""
    assert kan.__name__ == "check_moderation"
    assert Path(str(kan.__file__)).resolve() == (REPO / "python" / "check_moderation.py").resolve()
    text = (REPO / "steps.toml").read_text(encoding="utf-8")
    step = text.split('id = "beartype"', 1)[1].split("[[step]]", 1)[0]
    scope = next(line for line in step.splitlines() if line.startswith("scope = "))
    assert '"python/check_moderation.py"' in scope


@pytest.mark.parametrize("path", corpus(), ids=lambda p: p.stem)
def test_recheck_accepts_corpus(kan: ModuleType, path: Path) -> None:
    assert kan.recheck(json.loads(path.read_text())) is None


def test_recheck_planted_faults(kan: ModuleType) -> None:
    for name, how, want in kan.PLANTED:
        why = kan.recheck(kan.corrupt(cert(name), how))
        assert why is not None and why.startswith(want), (name, how, why)
    assert kan.recheck({"spec_id": "Q.det"}).startswith("out_of_scope")
    c = cert("dose_cond_tie")
    c["data"]["tau"] = "0.5"
    assert kan.recheck(c).startswith("malformed")


def test_recheck_sabotage_is_caught(tmp_path: Path) -> None:
    """The re-check with its tie rule broken must fail its own run: (a) a contrast tie that accepts lets the
    planted ABSTAIN-to-ACCEPT fault through; (b) a conditional tie at the upper bound that rejects refuses
    the genuine tie certificate."""
    work = tmp_path / "py"
    shutil.copytree(REPO / "python", work, ignore=shutil.ignore_patterns("__pycache__", "*_sabotage_tmp*"))
    src = (work / "check_moderation.py").read_text()
    cases = [("    if add(u2, tau) < l1:\n", "    if add(u2, tau) <= l1:\n",
              "FAIL: planted fault dose_contrast_tie/verdict_to_accept"),
             ('else "reject" if hi < tau else', 'else "reject" if hi <= tau else',
              "FAIL: moderation certificate dose_cond_tie.json: verdict_mismatch")]
    for old, new, caught in cases:
        assert src.count(old) == 1, old
        sab = work / "check_moderation_sabotage_tmp.py"
        sab.write_text(src.replace(old, new))
        r = subprocess.run([sys.executable, sab.name], cwd=work, capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        sab.unlink()
        assert not sab.exists()
        assert r.returncode == 1, r.stdout[-400:]
        assert caught in r.stdout, (old, r.stdout[-600:])


# ---------- Z3 (tools/independent/z3_certs.py) ----------

def run_z3(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_z3_decides_corpus() -> None:
    r = run_z3(REPO / "tools" / "independent" / "z3_certs.py", *[a for p in corpus() for a in ("--cert", str(p))])
    assert r.returncode == 0, r.stdout[-600:]
    assert r.stdout.count("CONFIRMED moderation") == 9


def test_z3_planted_faults() -> None:
    fix = REPO / "tools" / "independent" / "fixtures" / "z3"
    files = sorted(fix.glob("mod_*.json"))
    assert len(files) == 5
    r = run_z3(REPO / "tools" / "independent" / "z3_certs.py", *[a for p in files for a in ("--cert", str(p))])
    assert r.returncode == 1
    assert r.stdout.count("REFUTED") == 5, r.stdout[-800:]


def test_z3_sabotage_is_caught(tmp_path: Path) -> None:
    """Z3's moderation decider with abstain and accept merged must miss the planted tie faults."""
    shutil.copytree(REPO / "tools" / "independent", tmp_path / "independent",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    sab = tmp_path / "independent" / "z3_certs_sabotage_tmp.py"
    src = (tmp_path / "independent" / "z3_certs.py").read_text()
    old = 'v = "abstain" if below and above else "accept" if above else "reject"'
    assert src.count(old) == 1
    sab.write_text(src.replace(old, 'v = "accept" if above else "reject"')
                   .replace("ROOT = Path(__file__).resolve().parents[2]", f"ROOT = Path({str(REPO)!r})"))
    r = run_z3(sab)     # the full sweep: genuine certificates and every planted fault
    assert r.returncode == 1, r.stdout[-600:]
    missed = {ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("MISSED")}
    assert missed == {"z3_mod_contrast_tie_accept", "z3_mod_cond_tie_accept"}, r.stdout[-800:]
    sab.unlink()
    assert not sab.exists()


def test_kan_helpers_in_check_moderation_are_verbatim_copies() -> None:
    """check_moderation.py copies the Kan helpers of check_kan_bounds.py (the re-check scripts are standalone).
    A copy that drifts from the original would let the two families disagree on what a Lawvere band is."""
    import ast
    def funcs(p: Path) -> dict[str, str]:
        src = p.read_text()
        return {n.name: ast.get_source_segment(src, n) or "" for n in ast.parse(src).body
                if isinstance(n, ast.FunctionDef)}
    kan_f, mod_f = funcs(REPO / "python" / "check_kan_bounds.py"), funcs(REPO / "python" / "check_moderation.py")
    shared = ("ok", "add", "sub", "lawvere", "U", "L", "admissible", "nonexpansive_random")
    for name in shared:
        assert mod_f.get(name) == kan_f[name], f"{name} differs between check_kan_bounds.py and check_moderation.py"


def test_kan_script_counts_only_the_kan_family() -> None:
    """The explainer states 255,831 checks for the Kan re-check; the moderation checks are counted on their own."""
    src = (REPO / "python" / "check_kan_bounds.py").read_text()
    assert "moderation" not in src.lower() and "run_contrast" not in src
