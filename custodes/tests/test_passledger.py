"""The pass ledger and G3's use of it (v0.1.8.1 step 18, speed items 1 to 3): the key, the lookup decisions, the
nanoda thread count from the budget reservation, where G3 consults the ledger, and the self-test's plan line.
Then the sabotage of each part of the ledger must be caught by G0 on the PASSLEDGER cases."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import passledger  # noqa: E402
from gates import g3_replay  # noqa: E402
from gates.common import GateError  # noqa: E402

FIXTURES = REPO / "gates" / "fixtures" / "passledger"
HEX = "a" * 64


def ins(**over: str) -> list[passledger.Input]:
    base = {"tree:target": "1" * 64, "binary:nanoda_bin@tc": "2" * 64, "code:gates/g3_replay.py": "3" * 64}
    base.update(over)
    return sorted(base.items())


# ------------------------------------------------------------------------------------------------- the key

def test_key_is_full_sha256_and_changes_with_every_input() -> None:
    k = passledger.key_of(ins())
    assert len(k) == 64 and all(c in "0123456789abcdef" for c in k)
    for name in ("tree:target", "binary:nanoda_bin@tc", "code:gates/g3_replay.py"):
        assert passledger.key_of(ins(**{name: "f" * 64})) != k, name
    assert passledger.key_of([*ins(), ("config:mode", "4" * 64)]) != k          # an input added
    assert passledger.key_of(ins()[1:]) != k                                    # an input dropped
    assert passledger.key_of(list(reversed(ins()))) == k                        # order does not matter


@pytest.mark.parametrize("bad", [[], [("tree:a", "x")], [("tree:a", HEX), ("tree:a", HEX)], [("ledger_format", HEX)],
                                 [("bad name", HEX)]])
def test_key_refuses_malformed_inputs(bad: list[passledger.Input]) -> None:
    with pytest.raises(passledger.LedgerError):
        passledger.key_of(bad)


def test_missing_file_is_an_error_never_an_absent_input(tmp_path: Path) -> None:
    with pytest.raises(passledger.LedgerError, match="cannot hash"):
        passledger.file_input("code:x", tmp_path / "nope.py")


def test_ledger_inside_the_checkout_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(tmp_path / "ledger"))
    with pytest.raises(passledger.LedgerError, match="inside the checkout"):
        passledger.ledger_dir(tmp_path)


def test_cold_refuses_lookup_and_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_COLD", "1")
    assert passledger.lookup(tmp_path, "g3:x", ins()).decision == passledger.REFUSED
    p, why = passledger.record(tmp_path, "g3:x", ins(), "PASS")
    assert p is None and "cold" in why
    monkeypatch.setenv("CUSTODES_COLD", "0")
    monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(tmp_path.parent / f"{tmp_path.name}-ledger"))
    # A30 as amended 19 December 2026: a warm release reads the ledger like any run (an empty one: verify) ...
    a = passledger.lookup(tmp_path, "g3:x", ins(), release=True)
    assert a.decision == passledger.VERIFY, a
    # ... and records nothing (the release key is not allowed the pass ledger namespace)
    p, why = passledger.record(tmp_path, "g3:x", ins(), "PASS", release=True)
    assert p is None and "release run" in why
    assert passledger.record(tmp_path, "g3:x", ins(), "PASS", g0=True)[0] is None


def test_unsigned_checkout_never_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_COLD", "0")
    monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(tmp_path / "ledger"))
    root = tmp_path / "checkout"
    root.mkdir()
    a = passledger.lookup(root, "g3:x", ins())
    assert a.decision == passledger.VERIFY and "signing not enabled" in a.reason
    assert passledger.record(root, "g3:x", ins(), "PASS")[0] is None


def test_unknown_verdict_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_COLD", "0")
    with pytest.raises(passledger.LedgerError, match="unknown verdict"):
        passledger.record(tmp_path, "g3:x", ins(), "REUSED")


# ------------------------------------------------------------------------------------------------- the G0 cases

def run_case(case: str, check: Path = REPO / "gates" / "passledger_check.py") -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(check), "--case", str(FIXTURES / case / "case.toml")],
                          capture_output=True, text=True, timeout=300, env=env, check=False)


@pytest.mark.parametrize("case", sorted(p.name for p in FIXTURES.iterdir() if p.is_dir()))
def test_each_case_is_decided_for_its_named_reason(case: str) -> None:
    r = run_case(case)
    exp = (FIXTURES / case / "expect").read_text(encoding="utf-8").splitlines()
    assert r.returncode == (0 if exp[0] == "pass" else 1), r.stdout[-800:]
    for line in exp[1:]:
        assert line in r.stdout, (line, r.stdout[-800:])


def test_every_planted_kind_is_present() -> None:
    names = {p.name for p in FIXTURES.iterdir() if p.is_dir()}
    assert {"pass_reuse", "fail_fail_entry", "fail_error_entry", "fail_timeout_entry", "fail_stale_key",
            "fail_forged", "fail_record_only", "fail_release", "fail_g0", "pass_release_warm"} <= names


# ------------------------------------------------------------------------------------------------- G3

def test_g3_consults_the_ledger_only_in_ordinary_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_COLD", "0")
    real = REPO / "targets" / "custodes.toml"
    assert g3_replay.ledger_applies(real, False, False) == ""
    monkeypatch.delenv(g3_replay.LEDGER_ENV, raising=False)
    monkeypatch.delenv(g3_replay.RELEASE_COLD_ENV, raising=False)
    assert g3_replay.ledger_applies(real, True, False).startswith("release run (read only when asked")
    monkeypatch.setenv(g3_replay.LEDGER_ENV, "reuse")
    assert g3_replay.ledger_applies(real, True, False) == ""               # a warm release, asked (A30 amended)
    monkeypatch.setenv(g3_replay.RELEASE_COLD_ENV, "1")
    assert g3_replay.ledger_applies(real, True, False).startswith("cold release")
    monkeypatch.delenv(g3_replay.RELEASE_COLD_ENV)
    monkeypatch.delenv(g3_replay.LEDGER_ENV)
    assert g3_replay.ledger_applies(real, False, True) == "--fresh-closure audit"
    fixture = next((REPO / "gates" / "fixtures" / "g3").glob("*/target.toml"))
    assert g3_replay.ledger_applies(fixture, False, False) == "G0 fixture target"
    monkeypatch.setenv("CUSTODES_COLD", "1")
    assert g3_replay.ledger_applies(real, False, False).startswith("cold run")


def test_g3_ledger_code_covers_its_own_code() -> None:
    names = {p.name for p in g3_replay.ledger_code()}
    assert {"g3_replay.py", "common.py", "passledger.py", "treehash.py", "binaries.toml"} <= names
    assert all(p.is_file() for p in g3_replay.ledger_code())


@pytest.mark.parametrize("gb,units,want", [(40, 1, 12), (40, 3, 4), (40, 9, 4), (12, 1, 4), (6, 2, 1), (2, 1, 1),
                                           (64, 1, 12)])
def test_nanoda_threads_from_the_reservation(gb: int, units: int, want: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(g3_replay.NANODA_THREADS_ENV, raising=False)
    monkeypatch.setenv("CUSTODES_BUDGET_GB", str(gb))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    n, why = g3_replay.nanoda_threads({}, units)
    assert n == want and f"reservation {gb}G" in why
    assert n is not None and n * min(units, g3_replay.UNIT_JOBS) <= g3_replay.NANODA_MAX_THREADS


def test_nanoda_threads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(g3_replay.NANODA_THREADS_ENV, "nanoda-default")
    assert g3_replay.nanoda_threads({}, 1)[0] is None
    monkeypatch.setenv(g3_replay.NANODA_THREADS_ENV, "7")
    assert g3_replay.nanoda_threads({}, 1)[0] == 7
    for bad in ("13", "0", "many"):
        monkeypatch.setenv(g3_replay.NANODA_THREADS_ENV, bad)
        with pytest.raises(GateError):
            g3_replay.nanoda_threads({}, 1)
    monkeypatch.delenv(g3_replay.NANODA_THREADS_ENV)
    assert g3_replay.nanoda_threads({"nanoda_threads": 5}, 3)[0] == 5
    with pytest.raises(GateError):
        g3_replay.nanoda_threads({"nanoda_threads": 24}, 1)


def test_reservation_falls_back_to_the_g3_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUSTODES_BUDGET_GB", raising=False)
    gb, why = g3_replay.reservation_gb()
    assert 1 <= gb and why


# ------------------------------------------------------------------------------------------------- self-test

def test_selftest_plan_line_when_cold() -> None:
    from tools import selftest_advanced as st
    assert st.g3_ledger_plan(REPO, "custodes", True) == "runs (--g3-cold)"
    assert st.g3_replay_ledger_env() == g3_replay.LEDGER_ENV == "CUSTODES_G3_LEDGER"


# ------------------------------------------------------------------------------------------------- sabotage

SABOTAGE = {   # name -> (original text in passledger.py, sabotaged text, the PASSLEDGER case that must catch it)
    "pass_only": ("    if verdict != REUSABLE:\n", "    if False:\n", "fail_fail_entry"),
    "pass_only_timeout": ("    if verdict != REUSABLE:\n", "    if verdict not in (REUSABLE, \"TIMEOUT\"):\n",
                          "fail_timeout_entry"),
    "record_only": ('    if entry.get("record_only") is not False:\n', "    if False:\n", "fail_record_only"),
    "signature": ("    if not v.ok:\n        return Answer(VERIFY, f\"verify: bad signature",
                  "    if False:\n        return Answer(VERIFY, f\"verify: bad signature", "fail_forged"),
    "cold_release": ('    if cold():\n        return "pass ledger refused: cold run',
                     '    if False:\n        return "pass ledger refused: cold run', "fail_release"),
    "tree_not_keyed": ("    return sorted([[n, d] for n, d in inputs] + [",
                       "    return sorted([[n, d] for n, d in inputs if not n.startswith(\"tree:\")] + [",
                       "fail_stale_key"),
}


def sabotaged_tree(tmp: Path, name: str | None, fail_case: str) -> Path:
    """The gate code and the package copied under custodes_sabotage_tmp, one sabotage applied (None: the unaltered
    control), and a fixture folder holding the planted case and the pass case."""
    top = tmp / "custodes_sabotage_tmp"
    (top / "gates").mkdir(parents=True)
    for f in ("__init__.py", "common.py", "g0_meta.py", "passledger_check.py", "g3_replay.py"):
        if (REPO / "gates" / f).exists():
            shutil.copy(REPO / "gates" / f, top / "gates" / f)
    shutil.copytree(REPO / "python" / "custodes_cert", top / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    if name is not None:
        old, new, _ = SABOTAGE[name]
        p = top / "python" / "custodes_cert" / "passledger.py"
        src = p.read_text(encoding="utf-8")
        assert src.count(old) == 1, old
        p.write_text(src.replace(old, new), encoding="utf-8")
    for case in (fail_case, "pass_reuse"):
        shutil.copytree(FIXTURES / case, top / "gates" / "fixtures" / "passledger" / case)
    (top / "gates" / "gates.toml").write_text(
        '[[gate]]\nid = "PASSLEDGER"\nscript = "passledger_check.py"\nfixtures = "fixtures/passledger"\n'
        'arg = "--case"\ncase_file = "case.toml"\n', encoding="utf-8")
    return top


def g0(top: Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, str(top / "gates" / "g0_meta.py"), "--gates",
                           str(top / "gates" / "gates.toml")], capture_output=True, text=True, timeout=600,
                          env=env, check=False)


@pytest.mark.parametrize("name", sorted(SABOTAGE))
def test_sabotage_of_each_part_is_caught_by_g0(name: str, tmp_path: Path) -> None:
    fail_case = SABOTAGE[name][2]
    control = g0(sabotaged_tree(tmp_path / "control", None, fail_case))
    assert control.returncode == 0, control.stdout[-800:]
    top = sabotaged_tree(tmp_path / "sabotaged", name, fail_case)
    try:
        r = g0(top)
        assert r.returncode == 1, r.stdout[-800:]
        assert f"PASSLEDGER fixture {fail_case}:" in r.stdout, r.stdout[-800:]
    finally:
        shutil.rmtree(top)
