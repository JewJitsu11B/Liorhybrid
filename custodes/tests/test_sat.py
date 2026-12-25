"""Family F3b, Boolean certificates (field B; lean/Custodes/Social/Rup.lean, Arrow.lean; v0.1.8.1 step 14): the B
field tag, the specs B.sat_unsat and B.arrow_base, the corpus and planted faults, the proof re-check python/check_sat.py,
the Z3 family `sat`, the heartbeat rule of G2 (decision 4) and the Arrow scope rule.

The Lean layer (decide +kernel on every corpus certificate, satisfiable CNF and kernel fault, and the Lean sabotage)
runs in tools/sat_faults.py --lean; it needs the built Lean library, so it is not part of this file. The Rust arms are
tested by `cargo test -p custodes-cert --test sat_arms` and sabotaged by tools/rust_sat_sabotage.py.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_sat.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import emit, sat, schema, specs, specs_sat  # noqa: E402

if TYPE_CHECKING:
    from gates import lean_text       # imported where it is used: the mutmut stage has no gates/

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
CORPUS = REPO / "python" / "corpus" / "sat"
# tools/mutmut_run.sh sets CUSTODES_MUTMUT_STAGE=1: the tests that only run checkout scripts in a subprocess
# run unmutated code there (they cannot kill a mutant), and sat_faults.py --sabotage writes its copies into the
# checkout, which parallel mutmut workers must not do.
checkout_subprocess = pytest.mark.skipif(os.environ.get("CUSTODES_MUTMUT_STAGE") == "1",
                                         reason="runs checkout scripts only; skipped in the mutmut stage")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=900)


def load(p: Path) -> dict[str, object]:
    c: dict[str, object] = json.loads(p.read_text(encoding="utf-8"))
    return c


@checkout_subprocess
def test_corpus_is_current() -> None:
    r = run("python/gen_sat_corpus.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


@checkout_subprocess
def test_recheck_passes_corpus() -> None:
    r = run("python/check_sat.py")
    assert r.returncode == 0 and r.stdout.strip().endswith("FAIL=0"), r.stdout


@checkout_subprocess
@pytest.mark.parametrize("part", ["python", "g2"])
def test_faults_and_sabotage_python_z3_heartbeat_scope(part: str) -> None:
    """g2: the heartbeat rule, which asks Lean where each word stands; the CI job has no Lean."""
    r = run("tools/sat_faults.py", "--part", part, "--sabotage")
    assert r.returncode == 0 and " FAIL=0" in r.stdout, r.stdout[-2000:]
    for d in ("python", "tools", "gates"):
        assert not list((REPO / d).rglob(f"*_{SBT}_sabotage_tmp*"))


def test_recheck_shares_no_code() -> None:
    src = (REPO / "python" / "check_sat.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+(custodes_cert|gen_sat_corpus|specs|sat)\b", src, re.M)


def test_recheck_never_encodes() -> None:
    """Decision 2: check_sat.py re-checks the proof only; it has no Arrow encoder (no rankings, no profiles)."""
    src = (REPO / "python" / "check_sat.py").read_text(encoding="utf-8")
    for word in ("permutations", "itertools", "arrow_cnf", "def build", "profiles"):
        assert word not in src, word


def test_field_b_in_schema() -> None:
    c = schema.make("B.sat_unsat", "B", {"nvars": 1, "cnf": [[1], [-1]], "lrat": [[3, [], [1, 2]]]})
    schema.validate(c)
    bad = schema.make("B.sat_unsat", "Z", {})
    with pytest.raises(schema.SchemaError, match="unknown field"):
        schema.validate(bad)
    q = schema.make("B.sat_unsat", "Q", c["data"])
    with pytest.raises(schema.SchemaError, match="does not match spec"):
        emit.emit(q)


@pytest.mark.parametrize("data,msg", [  # pyright: ignore[reportUnknownArgumentType]  # mixed literal rows
    ({"nvars": 2, "cnf": [[1, 0]], "lrat": [[2, [], [1]]]}, "literal 0"),
    ({"nvars": 2, "cnf": [[3]], "lrat": [[2, [], [1]]]}, "variable 3 outside 1..2"),
    ({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[2, [], [1]]]}, "above 2"),
    ({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [1], [1]], [3, [], [1, 2]]]}, "ids strictly increase"),
    ({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [], [1, 4]]]}, "earlier id"),
    ({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [], [-1, 2]]]}, "positive clause id"),
    ({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [], [True]]]}, "positive clause id"),
    ({"nvars": 0, "cnf": [[1]], "lrat": [[2, [], [1]]]}, "nvars must be"),
    ({"nvars": 2, "cnf": [], "lrat": [[2, [], [1]]]}, "cnf must be"),
    ({"nvars": 2, "cnf": [[1]], "lrat": []}, "lrat must be"),
    ({"nvars": 2, "cnf": [[1]], "lrat": [[2, []]]}, "must be \\[id"),
    ({"nvars": 2, "cnf": [[1]], "lrat": [[2, [], [1]]], "extra": 1}, "data keys"),
])
def test_sat_decoder_refuses_form(data: dict[str, object], msg: str) -> None:
    with pytest.raises(schema.SchemaError, match=msg):
        specs_sat.BSatUnsat().decode(data)


@pytest.mark.parametrize("data,msg", [  # pyright: ignore[reportUnknownArgumentType]  # mixed literal rows
    ({"voters": 4, "alts": 3, "iia_mode": "all", "lrat": [[1, [], []]]}, "voters must be"),
    ({"voters": 2, "alts": 3, "iia_mode": "chain", "lrat": [[1, [], []]]}, "iia_mode"),
    ({"voters": 2, "alts": 3, "iia_mode": "all", "lrat": [[1, [109], []]]}, "variable 109 outside 1..108"),
    ({"voters": 2, "alts": 3, "iia_mode": "all", "lrat": [[0, [], []]]}, "above 0"),
    ({"voters": 2, "alts": 3, "lrat": [[1, [], []]]}, "data keys"),
])
def test_arrow_decoder_refuses_form(data: dict[str, object], msg: str) -> None:
    with pytest.raises(schema.SchemaError, match=msg):
        specs_sat.BArrowBase().decode(data)


def test_values_are_left_to_the_kernel() -> None:
    """A proof that does not check, a dangling hint, a missing empty clause: all decode (the kernel refuses)."""
    sp = specs_sat.BSatUnsat()
    sp.decode({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [], [1]]]})          # no conflict
    sp.decode({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[5, [], [4]]]})          # hint names no clause
    sp.decode({"nvars": 2, "cnf": [[1], [-1]], "lrat": [[3, [2], [1]]]})         # no empty clause


def test_emitted_statements() -> None:
    poc = load(CORPUS / "poc_3var.json")
    src, _res = emit.emit(poc)
    assert "theorem result : Custodes.Social.Rup.UnsatZ f :=" in src
    assert "def f : List (List Int) := [[(.ofNat 1), (.ofNat 2)], [(.negSucc 0), (.ofNat 2)]" in src
    assert "maxHeartbeats" not in src   # step hb: no limit option unless the sidecar declares one
    a = load(CORPUS / "arrow_3x3.json")
    src, _ = emit.emit(a)
    stmt = ("theorem result : ¬ ∃ F : Custodes.Social.Arrow.SWF 3 3, Custodes.Social.Arrow.Pareto F ∧ "
            "Custodes.Social.Arrow.IIA F ∧ Custodes.Social.Arrow.NonDictatorial F :=")
    assert stmt in src
    assert "Custodes.Social.Rup.check (Custodes.Social.Arrow.arrowCNF 3 3) proof = true" in src
    assert "List Int" not in src   # the Arrow CNF is never data


def test_arrow_statement_is_the_library_theorem() -> None:
    """The B.arrow_base result states exactly what ArrowBase.arrow_3x3 states (names qualified)."""
    lib = (REPO / "lean" / "Custodes" / "Social" / "ArrowBase.lean").read_text(encoding="utf-8")
    for v in (2, 3):
        m = re.search(rf"theorem arrow_{v}x3 : (.*) :=", lib)
        assert m is not None
        ours = specs_sat.BArrowBase.statement.format(voters=v, alts=3).replace("Custodes.Social.Arrow.", "")
        assert m.group(1) == ours


def test_no_definition_over_128_elements() -> None:
    src, _ = emit.emit(load(CORPUS / "arrow_3x3.json"))
    for line in src.splitlines():
        if line.startswith("def "):
            body = line.split(":=", 1)[1]
            depth = 0
            top = 0
            for ch in body:
                depth += ch == "["
                depth -= ch == "]"
                top += ch == "," and depth == 1
            assert top < 128, line[:80]


def test_lrat_reader_trims_and_drops_deletions() -> None:
    text = "5 2 0 1 2 0\n5 d 1 0\n6 -3 0 4 0\n7 0 5 3 4 0\n"
    steps = sat.read_lrat(text, 4)
    assert steps == [(5, [2], [1, 2]), (7, [], [5, 3, 4])]
    assert len(sat.read_lrat(text, 4, trim=False)) == 3
    nv, cl = sat.read_dimacs("c x\np cnf 3 2\n1 -2 0\n3 0\n")
    assert nv == 3 and cl == [[1, -2], [3]]


def test_rust_spec_table_has_field_b() -> None:
    rs = (REPO / "rust" / "custodes-cert" / "src" / "spec.rs").read_text(encoding="utf-8")
    table = rs[rs.index("pub const SPECS"):rs.index("];", rs.index("pub const SPECS"))]
    rust = dict(re.findall(r'\("([^"]+)", "([^"]+)"\)', table))
    assert rust.get("B.sat_unsat") == "B" and rust.get("B.arrow_base") == "B"
    assert rust == {k: s.field for k, s in specs.SPECS.items()}
    lib = (REPO / "rust" / "custodes-cert" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert 'pub const FIELDS: [&str; 4] = ["Q", "QI", "Fin", "B"];' in lib


def _g2() -> ModuleType:
    spec = importlib.util.spec_from_file_location("g2_axioms_t", REPO / "gates" / "g2_axioms.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _every_place_is_code(path: Path, text: str, hits: list[lean_text.Hit], host: Path) -> lean_text.Answer:
    """Stands for Lean, which these tests do not need: they are about the rule, and tests/test_lean_text.py about the reader."""
    from gates import lean_text
    return lean_text.Answer([{"is": "code", "value": text.encode()[h.stop:].decode().split()[0]} for h in hits])


def test_heartbeat_policy_and_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g2 = _g2()
    monkeypatch.setenv("CUSTODES_COLD", "1")
    monkeypatch.setenv("CUSTODES_RECEIPT_WRITE", "0")
    ceiling = g2.load_heartbeat_policy()
    assert ceiling == 400000
    gen = tmp_path / "tools" / "gen.py"
    gen.parent.mkdir()
    gen.write_text("# generator\n")
    f = tmp_path / "M.lean"
    f.write_text("set_option maxHeartbeats 400001 in\ntheorem t : True := trivial\n")
    (tmp_path / "M.meta.toml").write_text('generated_by = "tools/gen.py"\nmax_heartbeats = 400001\n')
    fails, _ = g2.heartbeat_findings([f], tmp_path, ceiling, REPO / "lean", _every_place_is_code)
    assert fails and all(x.startswith("heartbeats-above-ceiling:") for x in fails)
    f.write_text("set_option maxHeartbeats 400000 in\ntheorem t : True := trivial\n")
    (tmp_path / "M.meta.toml").write_text('generated_by = "tools/gen.py"\nmax_heartbeats = 400000\n')
    fails, notes = g2.heartbeat_findings([f], tmp_path, ceiling, REPO / "lean", _every_place_is_code)
    assert not fails and notes and "max_heartbeats = 400000" in notes[0]
    (tmp_path / "M.meta.toml").unlink()
    fails, _ = g2.heartbeat_findings([f], tmp_path, ceiling, REPO / "lean", _every_place_is_code)
    assert [x.split(":")[0] for x in fails] == ["heartbeats-undeclared"]
    bad = tmp_path / "bad.toml"
    bad.write_text("ceiling = 0\n")
    with pytest.raises(g2.GateError):
        g2.load_heartbeat_policy(bad)


def test_library_has_no_heartbeat_raise() -> None:
    g2 = _g2()
    files = sorted((REPO / "lean").rglob("*.lean"))
    files = [p for p in files if ".lake" not in p.parts]
    fails, notes = g2.heartbeat_findings(files, REPO, g2.load_heartbeat_policy())
    assert not fails and not notes


def test_generated_modules_have_sidecars() -> None:
    for m in ("ArrowBase", "ArrowDimacs"):
        side = REPO / "lean" / "Custodes" / "Social" / f"{m}.meta.toml"
        assert 'generated_by = "tools/sat/arrow_lean.py"' in side.read_text(encoding="utf-8")


@checkout_subprocess
def test_arrow_lean_regenerates_the_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """arrow_lean.py, re-pointed to the corpus copies, writes the shipped modules byte for byte."""
    monkeypatch.setenv("CUSTODES_COLD", "1")
    monkeypatch.setenv("CUSTODES_RECEIPT_WRITE", "0")
    (tmp_path / "Custodes" / "Social").mkdir(parents=True)
    r = run("tools/sat/arrow_lean.py", "--out", str(tmp_path))
    assert r.returncode == 0, r.stderr
    for m in ("ArrowBase.lean", "ArrowDimacs.lean", "ArrowBase.meta.toml", "ArrowDimacs.meta.toml"):
        assert (tmp_path / "Custodes" / "Social" / m).read_bytes() == \
            (REPO / "lean" / "Custodes" / "Social" / m).read_bytes(), m
    r = run("tools/sat/arrow_lean.py", "--out", str(tmp_path), "--max-heartbeats", "300000")
    assert r.returncode == 0
    base = (tmp_path / "Custodes" / "Social" / "ArrowBase.lean").read_text(encoding="utf-8")
    assert base.count("set_option maxHeartbeats 300000 in") == 2
    g2 = _g2()
    fails, notes = g2.heartbeat_findings([tmp_path / "Custodes" / "Social" / "ArrowBase.lean"], REPO,
                                         g2.load_heartbeat_policy(), REPO / "lean", _every_place_is_code)
    assert not fails and notes


def test_scope_rule() -> None:
    v = specs_sat.scope_violations("The certificate arrow_3x3 (B.arrow_base) proves Arrow's theorem.")
    assert v and v[0].startswith("arrow-base-scope:")
    assert not specs_sat.scope_violations(
        "arrow_3x3: no social welfare function for 3 voters and 3 alternatives satisfies Pareto, IIA and "
        "non-dictatorship.")
    assert not specs_sat.scope_violations("By Tang and Lin's reduction, arrow_2x3 yields Arrow's theorem.")
    assert "finite instance only" in specs_sat.SCOPE["B.arrow_base"]


def test_sidecars_cite_the_library_theorems() -> None:
    for v in (2, 3):
        side = (CORPUS / f"arrow_{v}x3.meta.toml").read_text(encoding="utf-8")
        assert f'library_theorem = "Custodes.Social.ArrowBase.arrow_{v}x3"' in side
        assert 'iia_mode = "all"' in side
