"""Minimal-infeasibility certificates (IIS on F1; v0.1.8.1 step 10): producer, decoder, re-check, corpus, faults.

The Lean layer (decide +kernel on every corpus certificate and kernel fault, plus the Lean sabotage) runs in
tools/iis_faults.py --lean; it needs the built Lean library, so it is not part of this file."""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import api, iis, schema, specs  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
S3_A = [[F(-1), F(-1)], [F(1), F(0)], [F(0), F(1)]]
S3_b = [F(-3), F(1), F(1)]


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=600)


def test_corpus_is_current() -> None:
    r = run("python/gen_iis_corpus.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_faults_and_sabotage_python_layers() -> None:
    r = run("tools/iis_faults.py", "--sabotage")
    assert r.returncode == 0 and " FAIL=0" in r.stdout, r.stdout[-2000:]
    assert not list((REPO / "python").rglob(f"*_{SBT}_sabotage_tmp*"))


def _feasible(A: list[list[F]], b: list[F], rows: list[int], x: list[F]) -> bool:
    return all(t >= 0 for t in x) and all(sum(a * t for a, t in zip(A[i], x)) <= b[i] for i in rows)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_deletion_filter_on_random_systems(seed: int) -> None:
    """On seeded random systems the deletion filter returns one of the brute-force IISs, and its witness holds."""
    rng = random.Random(20261217 + seed)
    seen = 0
    for _ in range(120):
        m, n = rng.choice([2, 3, 4, 5]), rng.choice([1, 2, 3])
        A = [[F(rng.randint(-3, 3)) for _ in range(n)] for _ in range(m)]
        b = [F(rng.randint(-3, 3), rng.choice([1, 2])) for _ in range(m)]
        every = iis.all_iis(A, b)
        try:
            rows = iis.deletion_filter(A, b)
        except ValueError:
            assert every == []
            continue
        seen += 1
        assert rows in every
        y, pts = iis.witness(A, b, rows)
        assert all(t >= 0 for t in y) and all(y[i] == 0 for i in range(m) if i not in rows)
        assert all(sum(y[i] * A[i][j] for i in range(m)) >= 0 for j in range(n))
        assert sum(y[i] * b[i] for i in range(m)) < 0
        for r, x in zip(rows, pts):
            assert _feasible(A, b, [i for i in rows if i != r], x)
    assert seen > 10


def test_known_answers() -> None:
    assert iis.deletion_filter(S3_A, S3_b) == [0, 1, 2]
    two_A, two_b = [[F(-1)], [F(1)], [F(1)]], [F(-2), F(1), F(0)]
    assert iis.all_iis(two_A, two_b) == [[0, 1], [0, 2]]
    with pytest.raises(ValueError, match="feasible"):
        iis.deletion_filter([[F(1)]], [F(1)])
    with pytest.raises(ValueError, match="not minimal"):
        iis.witness(S3_A + [[F(1), F(0)]], S3_b + [F(5)], [0, 1, 2, 3])


def test_producer_refuses_false_claims() -> None:
    with pytest.raises(schema.SchemaError, match="feasible"):
        specs.produce("Q.lp_iis", S3_A, S3_b, [1, 2])
    with pytest.raises(schema.SchemaError, match="not minimal"):
        specs.produce("Q.lp_iis", S3_A + [[F(1), F(0)]], S3_b + [F(5)], [0, 1, 2, 3])


@pytest.mark.parametrize("bad, reason", [
    ({"rows": []}, "nonempty list"),
    ({"rows": [0, 1, True]}, "rows[2] must be an integer"),
    ({"rows": [0, 1, 3]}, "rows[2] must be an integer in [0, 3)"),
    ({"rows": [-1, 1, 2]}, "rows[0] must be an integer in [0, 3)"),
    ({"rows": [0, 2, 1]}, "strictly increasing"),
    ({"points": [["0", "0"]]}, "one point per row"),
    ({"points": [["0", "0"], ["3", "0"], ["1"]]}, "expected length 2"),
    ({"farkas": ["1/3", "1/3"]}, "expected length 3"),
    ({"farkas": ["2/6", "1/3", "1/3"]}, "lowest terms"),
])
def test_decoder_refuses(bad: dict[str, object], reason: str) -> None:
    data: dict[str, object] = {"A": [["-1", "-1"], ["1", "0"], ["0", "1"]], "b": ["-3", "1", "1"],
                               "rows": [0, 1, 2], "farkas": ["1/3", "1/3", "1/3"],
                               "points": [["0", "0"], ["3", "0"], ["1", "2"]], **bad}
    with pytest.raises(schema.SchemaError, match=re.escape(reason)):
        specs.get("Q.lp_iis").render(data, None, "auto")


def test_emitted_lean_names_the_proved_claim() -> None:
    c = json.loads((REPO / "python" / "corpus" / "iis" / "three_rows_pairwise_feasible.json").read_text())
    body = specs.get(c["spec_id"]).render(c["data"], None, "auto")
    assert "theorem cert : Custodes.IIS.checkIIS A b rows y pts = true := by decide +kernel" in body
    assert ("theorem result : (¬ ∃ x' : Fin 2 → ℝ, Custodes.IIS.FeasibleOn (Custodes.LP.rm A) (Custodes.LP.rv b) "
            "(Custodes.IIS.rowSet rows) x') ∧ ∀ j ∈ (Custodes.IIS.rowSet rows : Finset (Fin 3)), "
            "∃ x' : Fin 2 → ℝ, Custodes.IIS.FeasibleOn (Custodes.LP.rm A) (Custodes.LP.rv b) "
            "((Custodes.IIS.rowSet rows).erase j) x'") in body
    assert "Custodes.IIS.iis_sound cert" in body


def test_iis_is_family_f1_and_rechecked_by_check_lp() -> None:
    assert api.family("Q.lp_iis") == "F1"
    assert api.PY_RECHECKS["F1"] == "check_lp.py"


def test_check_lp_reads_the_iis_lean_examples() -> None:
    """The IIS.lean smoke examples are re-decided from the Lean source (true ones pass, false ones fail)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_lp_under_test", REPO / "python" / "check_lp.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.lean_iis_examples(mod.LEAN_IIS)
    assert mod.nfail == 0 and mod.npass > 20, (mod.npass, mod.nfail)
    # a true example turned false in a copy of the source must be caught
    src = mod.LEAN_IIS.read_text(encoding="utf-8")
    bad = src.replace("[![0, 0], ![2, 1], ![1, 2]] = true", "[![0, 0], ![0, 1], ![1, 2]] = true", 1)
    assert bad != src
    tmp = REPO / ".work" / f"IIS_check_lp_{SBT}_sabotage_tmp.lean"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.write_text(bad, encoding="utf-8")
        setattr(mod, "npass", 0)   # the module's counters, reset for the second run
        setattr(mod, "nfail", 0)
        mod.lean_iis_examples(tmp)
        assert mod.nfail >= 1
    finally:
        tmp.unlink(missing_ok=True)
