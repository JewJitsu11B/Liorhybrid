"""Marginal problems (lean/Custodes/Inference/MarginalBounds.lean): producer, specs, corpus, the independent
re-check in python/check_marginal.py and the Z3 decision in tools/independent/z3_certs.py.

Every check here ships with a planted fault it must refuse for a named reason, and the two independent
checks are sabotaged on a scratch copy (`*_sabotage_tmp`, under pytest's tmp_path, deleted afterwards): the
sabotaged copy must miss a planted fault or refuse a genuine certificate, so a re-check that cannot fail
does not pass this file.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_marginal_bounds.py -q
"""
from __future__ import annotations

import importlib.util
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
from custodes_cert import emit, marginal, schema, specs  # noqa: E402

CORPUS = REPO / "python" / "corpus" / "marginal"
AR2, SC2 = [2, 2], [[0], [1]]
T64 = [[F(2, 5), F(3, 5)], [F(3, 5), F(2, 5)]]
BOTH = [F(0), F(0), F(0), F(1)]
PAIRS = [[0, 1], [1, 2], [0, 2]]
UNIF = [[F(1, 4)] * 4] * 3
ALL3 = [F(0)] * 7 + [F(1)]
MARG = ("Q.marg_upper", "Q.marg_lower", "Q.marg_verdict", "Q.marg_nonidentified", "Q.marg_no_joint")


def load_script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def corpus() -> list[Path]:
    return sorted(CORPUS.glob("*.json"))


def cert(name: str) -> dict[str, Any]:
    c: dict[str, Any] = json.loads((CORPUS / f"{name}.json").read_text())
    return c


def resigned(c: dict[str, Any]) -> dict[str, Any]:
    return schema.make(c["spec_id"], c["field"], c["data"])


# ---------- the untrusted producer ----------

def test_matrix_convention() -> None:
    # joint cell g = A + 2 B; rows A=0, A=1, B=0, B=1
    assert marginal.matrix(AR2, SC2) == [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]]
    # mixed radix: arities (3, 2), scope [1, 0] reads B fastest
    assert marginal.loc([3, 2], [1, 0], 5) == 1 + 2 * 2 and marginal.rows([3, 2], [[1, 0]])[-1] == (0, 5)


def test_bounds_sixty_forty_and_xor() -> None:
    u, _, p = marginal.bound(AR2, SC2, T64, BOTH, "upper")
    assert u == F(2, 5) and sum(p) == 1
    lo, _, _ = marginal.bound(AR2, SC2, T64, BOTH, "lower")
    assert lo == 0
    assert marginal.bound([2, 2, 2], PAIRS, UNIF, ALL3, "upper")[0] == F(1, 4)
    assert marginal.bound([2, 2, 2], PAIRS, UNIF, ALL3, "lower")[0] == 0


def test_no_joint_and_verdict() -> None:
    specker = [[F(1, 2), F(0), F(0), F(1, 2)]] * 2 + [[F(0), F(1, 2), F(1, 2), F(0)]]
    y = marginal.no_joint([2, 2, 2], PAIRS, specker)
    assert sum(a * b for a, b in zip(y, marginal.flat(specker))) < 0
    with pytest.raises(ValueError, match="admit a joint"):
        marginal.no_joint([2, 2, 2], PAIRS, UNIF)
    assert [marginal.verdict(F(0), F(2, 5), t) for t in (F(0), F(2, 5), F(1, 2), F(-1))] == \
        ["abstain", "abstain", "reject", "accept"]


# ---------- specs: produce, decode, render; refusals ----------

def test_registered() -> None:
    assert set(MARG) <= set(specs.SPECS) and set(MARG) <= set(specs.PRODUCERS)


@pytest.mark.parametrize("path", corpus(), ids=lambda p: p.stem)
def test_corpus_renders(path: Path) -> None:
    src, result = emit.emit(json.loads(path.read_text()))
    assert "by decide +kernel" in src and result.endswith(".result")
    assert "Custodes.MarginalBounds.margM ar sc" in src and "{k}" not in src and "{c}" not in src


def test_corpus_is_current() -> None:
    r = subprocess.run([sys.executable, str(REPO / "python" / "gen_marginal_corpus.py"), "--check"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(corpus()) == 14
    for p in corpus():
        assert p.with_suffix("").with_suffix(".meta.toml").is_file(), f"{p.name}: no sidecar"


def test_producer_refuses() -> None:
    bad = [[F(1, 4)] * 4, [F(1, 8), F(3, 8), F(1, 8), F(3, 8)], [F(1, 4)] * 4]
    with pytest.raises(schema.SchemaError, match="vacuous"):
        specs.produce("Q.marg_upper", [2, 2, 2], PAIRS, bad, ALL3)
    with pytest.raises(schema.SchemaError, match="identified"):
        specs.produce("Q.marg_nonidentified", [2, 2, 2], PAIRS + [[0, 1, 2]], UNIF + [[F(1, 8)] * 8], ALL3)
    with pytest.raises(schema.SchemaError, match="admit a joint"):
        specs.produce("Q.marg_no_joint", [2, 2, 2], PAIRS, UNIF)
    with pytest.raises(schema.SchemaError, match="sum to one"):
        specs.produce("Q.marg_upper", AR2, SC2, [[F(1, 2), F(1, 3)], T64[1]], BOTH)
    with pytest.raises(schema.SchemaError, match="distinct variables"):
        specs.produce("Q.marg_upper", AR2, [[0, 0]], [[F(1, 4)] * 4], BOTH)
    with pytest.raises(schema.SchemaError, match="cells"):
        specs.produce("Q.marg_upper", [4] * 6, [[0]], [[F(1, 4)] * 4], [F(0)] * 4096)


@pytest.mark.parametrize(("field", "value", "msg"), [
    ("verdict", "maybe", "verdict must be one of"), ("tau", "0.5", "canonical"),
    ("vars", [2, 0], "arity"), ("scopes", [[0], [5]], "distinct variables in range"), ("c", ["1"], "expected length"),
    ("tables", [["1/2", "1/2"]], "one table per scope")])
def test_decode_refuses_malformed(field: str, value: object, msg: str) -> None:
    c = cert("sixty_forty_tie")
    c["data"][field] = value
    with pytest.raises(schema.SchemaError, match=msg):
        emit.emit(resigned(c))


# ---------- the independent re-check (check_marginal.py) and its planted faults ----------

@pytest.fixture(scope="module")
def cm() -> ModuleType:
    return load_script(REPO / "python" / "check_marginal.py", "check_marginal_t")


@pytest.mark.parametrize("path", corpus(), ids=lambda p: p.stem)
def test_recheck_accepts_corpus(cm: ModuleType, path: Path) -> None:
    assert cm.recheck_marginal(json.loads(path.read_text())) is None


def test_recheck_planted_faults(cm: ModuleType) -> None:
    assert len(cm.PLANTED) == 10
    for name, how, want in cm.PLANTED:
        why = cm.recheck_marginal(cm.corrupt(cert(name), how))
        assert why is not None and why.startswith(want), (name, how, why)
    assert cm.recheck_marginal({"spec_id": "Q.det"}).startswith("out_of_scope")
    c = cert("sixty_forty_upper")
    c["data"]["u"] = 0.4
    assert cm.recheck_marginal(c).startswith("malformed")


def test_recheck_sabotage_is_caught(tmp_path: Path) -> None:
    """check_marginal.py with (a) its tie rule accepting at equality, (b) the sign check of the attaining
    joint removed, must fail its own run: (a) refuses the genuine tie certificate, (b) lets the planted
    negative-cell fault through."""
    work = tmp_path / "py"
    shutil.copytree(REPO / "python", work, ignore=shutil.ignore_patterns("__pycache__", "*_sabotage_tmp*"))
    src = (work / "check_marginal.py").read_text()
    cases = [('want_v = "accept" if tau < lo else', 'want_v = "accept" if tau <= lo else',
              "FAIL marginal certificate sixty_forty_tie.json: verdict_mismatch"),
             ("    if min(p) < 0:\n        return \"a negative cell\"\n", "",
              "FAIL planted fault sixty_forty_lower/p_star_negative")]
    for old, new, caught in cases:
        assert src.count(old) == 1, old
        sab = work / "check_marginal_sabotage_tmp.py"
        sab.write_text(src.replace(old, new))
        r = subprocess.run([sys.executable, sab.name], cwd=work, capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUSTODES_TARGET_ROOT=str(REPO)))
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
    assert r.stdout.count("CONFIRMED lp") == 14


def test_z3_planted_faults() -> None:
    fix = REPO / "tools" / "independent" / "fixtures" / "z3"
    files = sorted(fix.glob("marg_*.json"))
    assert len(files) == 7   # 5, plus the two Q.marg_lower faults of v0.1.9 step 0
    r = run_z3(REPO / "tools" / "independent" / "z3_certs.py", *[a for p in files for a in ("--cert", str(p))])
    assert r.returncode == 1
    assert r.stdout.count("REFUTED") == 7, r.stdout[-800:]


def test_z3_sabotage_is_caught(tmp_path: Path) -> None:
    """Z3's sharp-bound decision without the 'nothing beyond u' query must miss the bound one unit below."""
    shutil.copytree(REPO / "tools" / "independent", tmp_path / "independent",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    sab = tmp_path / "independent" / "z3_certs_sabotage_tmp.py"
    src = (tmp_path / "independent" / "z3_certs.py").read_text()
    old = "return attained and not beyond, "
    assert src.count(old) == 1
    sab.write_text(src.replace(old, "return attained, ")
                   .replace("ROOT = Path(__file__).resolve().parents[2]", f"ROOT = Path({str(REPO)!r})"))
    r = run_z3(sab)     # the full sweep: genuine certificates and every planted fault
    assert r.returncode == 1, r.stdout[-600:]
    missed = {ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("MISSED")}
    assert missed == {"z3_marg_upper_unit_below", "z3_marg_lower_too_high"}, r.stdout[-800:]
    sab.unlink()
    assert not sab.exists()
