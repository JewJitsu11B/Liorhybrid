"""Planted faults for the F0 specs and Q.marg_lower, the step 0c faults in python/faults/alone/, and the
condition declarations and fault tags in python/faults/conditions.toml (v0.1.9 step 0, s0b).

The kernel route (decide +kernel on every fault naming "kernel", and the two Lean checker sabotages) runs in
tools/f0_faults.py --lean; it needs the built Lean library, so it is not part of this file."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))
import fault_conditions  # noqa: E402
from condition_eval import broken  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tests run on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("needs Python 3.11+ (tomllib)")

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # this run's sabotage copies (D6)
EVALUATED = "evaluated by tools/condition_eval.py"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=1200)


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_faults_are_current() -> None:
    r = run("python/gen_f0_faults.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_faults_and_sabotage_python_layers() -> None:
    """Schema and re-check refusals for their named reasons, tags checked by the evaluator, and every re-check
    sabotage caught (a weakened copy accepts the fault aimed at it)."""
    r = subprocess.run([sys.executable, "tools/f0_faults.py", "--sabotage"], capture_output=True, text=True,
                       env={**ENV, "CUSTODES_SABOTAGE_TAG": SBT}, cwd=REPO, timeout=1200)
    assert r.returncode == 0 and " FAIL=0" in r.stdout, r.stdout[-3000:]
    assert "sabotage [" in r.stdout
    assert not list((REPO / "python").rglob(f"*_{SBT}_sabotage_tmp*"))


def test_conditions_consistent_and_covered() -> None:
    assert fault_conditions.errors(REPO) == []
    assert fault_conditions.uncovered(REPO) == []
    specs, _ = fault_conditions.load(REPO)
    sys.path.insert(0, str(REPO / "python"))
    from custodes_cert import api, specs as registry   # noqa: F401  (api registers every family)
    assert set(specs) == set(registry.SPECS), set(specs) ^ set(registry.SPECS)


def planted_faults() -> set[tuple[str, str]]:
    """Every planted fault the audit counts (section 9): faults.toml entries, loose fixture files, Rust cases."""
    sys.path.insert(0, str(REPO / "tools" / "audit"))
    import feature_audit as fa  # type: ignore[import-not-found]  # tools/audit is not a package on MYPYPATH
    out: set[tuple[str, str]] = set()
    for src, entries in fa.fault_entries(REPO):
        out |= {(src, str(e.get("id", ""))) for e in entries}
    for d in sorted((REPO / "tools" / "independent" / "fixtures").glob("*")):
        if d.is_dir() and not (d / "faults.toml").is_file():
            out |= {(str(d.relative_to(REPO)), x.stem) for x in d.iterdir() if x.is_file()}
    for p in sorted((REPO / "tools").glob("rust_*sabotage*.py")):   # CASES and RECHECK_CASES (v0.1.9 step 0)
        out |= {(str(p.relative_to(REPO)), label) for label in fa.rust_sabotage_labels(p)}  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return out


def test_every_planted_fault_is_tagged() -> None:
    _, tags = fault_conditions.load(REPO)
    tagged = {(t["source"], t["fault"]) for t in tags}
    missing = planted_faults() - tagged
    assert not missing, sorted(missing)


def recompute(src: str, fault: str) -> set[str]:
    if src == "gates/g5_certs.py":
        sys.path.insert(0, str(REPO.parent))
        from gates import g5_certs
        name, lbl = fault.split("/", 1)
        cert = json.loads((REPO / "python" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
        return broken(dict(g5_certs.value_mutations(cert))[lbl])
    if src == "python/check_marginal.py":
        import check_marginal as cm
        name, how = fault.split("/", 1)
        cert = json.loads((REPO / "python" / "corpus" / "marginal" / f"{name}.json").read_text(encoding="utf-8"))
        return broken(cm.corrupt(cert, how))
    man = toml_loads((REPO / src).read_text(encoding="utf-8"))
    f = next(x for x in man["fault"] if x["id"] == fault)
    return broken(json.loads(((REPO / src).parent / f["file"]).read_text(encoding="utf-8")))


def test_evaluated_tags_are_current() -> None:
    """Every tag the evaluator produced still matches it (G5 value corruptions, check_marginal's built-in
    faults, the Z3 fixtures and the manifests)."""
    _, tags = fault_conditions.load(REPO)
    ev = [t for t in tags if t.get("note") == EVALUATED]
    assert len(ev) > 100
    bad = [(t["source"], t["fault"], t["breaks"], sorted(recompute(t["source"], t["fault"]))) for t in ev
           if recompute(t["source"], t["fault"]) != set(t["breaks"])]
    assert not bad, bad


def copy_tree(tmp: Path) -> Path:
    (tmp / "python" / "faults").mkdir(parents=True)
    shutil.copy(REPO / fault_conditions.REL, tmp / fault_conditions.REL)
    return tmp


def drop_alone(root: Path, spec_id: str, cond: str) -> None:
    """Remove every tag of `spec_id` that breaks `cond` alone (at least one must exist)."""
    p = root / fault_conditions.REL
    blocks = p.read_text(encoding="utf-8").split("\n\n")
    keep = [b for b in blocks if not (f'spec_id = "{spec_id}"' in b and f'breaks = ["{cond}"]' in b)]
    assert len(keep) < len(blocks)
    p.write_text("\n\n".join(keep), encoding="utf-8")


def test_gap_rule_sees_a_removed_fault(tmp_path: Path) -> None:
    """Planted gap: every fault breaking Fin.monoid's associativity alone is untagged; the rule must list it."""
    root = copy_tree(tmp_path)
    assert fault_conditions.uncovered(root) == []
    drop_alone(root, "Fin.monoid", "associative")
    assert fault_conditions.uncovered(root) == [("Fin.monoid", "associative")]


def test_gap_rule_sabotage_is_caught(tmp_path: Path) -> None:
    """The rule itself weakened (implied_by read as always set): the planted gap above goes unseen."""
    root = copy_tree(tmp_path)
    drop_alone(root, "Fin.monoid", "associative")
    src = (REPO / "tools" / "fault_conditions.py").read_text(encoding="utf-8")
    old = 'if not c.get("implied_by") and'
    assert src.count(old) == 1
    tmp = REPO / "tools" / f"fault_conditions_{SBT}_sabotage_tmp.py"
    try:
        tmp.write_text(src.replace(old, "if False and"), encoding="utf-8")
        assert load_module(tmp, tmp.stem).uncovered(root) == []
    finally:
        tmp.unlink(missing_ok=True)
    assert not tmp.exists()


def test_unknown_condition_tag_is_an_error(tmp_path: Path) -> None:
    root = copy_tree(tmp_path)
    p = root / fault_conditions.REL
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace('breaks = ["right_identity"]', 'breaks = ["right_unit"]', 1), encoding="utf-8")
    assert any("declares no condition 'right_unit'" in e for e in fault_conditions.errors(root))


def test_evaluator_sabotage_is_caught() -> None:
    """The evaluator with the right identity law dropped: f0_mon_right_zero then breaks nothing, so its tag
    check (breaks exactly right_identity) fails."""
    src = (REPO / "tools" / "condition_eval.py").read_text(encoding="utf-8")
    old = 'out.add("right_identity")'
    assert src.count(old) == 1
    tmp = REPO / "tools" / f"condition_eval_{SBT}_sabotage_tmp.py"
    cert = json.loads((REPO / "python" / "faults" / "f0" / "f0_mon_right_zero.json").read_text(encoding="utf-8"))
    try:
        tmp.write_text(src.replace(old, "pass"), encoding="utf-8")
        weak = load_module(tmp, tmp.stem)
        assert broken(cert) == {"right_identity"}
        assert weak.broken(cert) == set()
    finally:
        tmp.unlink(missing_ok=True)
    assert not tmp.exists()
