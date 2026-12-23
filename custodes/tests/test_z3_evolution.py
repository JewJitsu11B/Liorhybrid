"""The four kinds of stability and exact potentials in tools/independent/z3_certs.py (v0.1.9 step 4c): Z3 confirms the corpus
and the two faults whose claim is true, refutes every other fault on the numbers for its own reason, refuses every fault of
form, and each of its conditions, taken out in a copy, lets exactly its faults through. No Lean here."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

Z3 = ROOT / "tools" / "independent" / "z3_certs.py"
CORPUS = ROOT / "python" / "corpus" / "evolution"
FAULTS = ROOT / "python" / "faults" / "evolution"
FIX = ROOT / "tools" / "independent" / "fixtures" / "z3"
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # this run's sabotage copies (unique, D6)
X, Y, ENTERS, STABLE = "x is not a mixture", "y is not a mixture", "sat: the mixture ", "x is stable"
TABLE, LARGER, HAS_ONE = "does not change by what", "has a larger potential", "the game has an exact potential"
WANT = {"ess_x_scaled": X, "ess_x_negative": X, "ess_better_reply_ignored": ENTERS, "ess_best_reply_omitted": ENTERS,
        "ess_factor_not_unit": ENTERS, "ess_second_condition_fails": ENTERS, "ess_zero_pivot": ENTERS,
        "not_ess_x_scaled": X, "not_ess_x_negative": X, "not_ess_y_scaled": Y, "not_ess_y_negative": Y,
        "not_ess_same_strategy": STABLE, "not_ess_y_loses": STABLE, "potential_one_payoff_changed": TABLE,
        "potential_not_a_maximizer": LARGER, "no_potential_loop_closes": HAS_ONE}
TRUE_CLAIM = ("ess_wrong_pivot", "no_potential_one_player")
FORM = ("ess_decimal", "ess_row_missing", "ess_best_replies_unordered", "not_ess_not_reduced", "not_ess_mixture_short",
        "potential_decimal", "potential_table_short", "potential_strategy_out_of_range", "no_potential_not_reduced",
        "no_potential_table_short", "no_potential_player_out_of_range")
NEW = {"game_ess_neutral": ENTERS, "game_not_ess_y_stays_out": "the stated y does not enter",
       "game_potential_sign_reversed": TABLE, "game_no_potential_congestion": HAS_ONE}


def z3_lines(tool: Path, *certs: Path) -> dict[str, str]:
    """The line of the tool for each certificate, by the stem of its file."""
    r = subprocess.run([sys.executable, str(tool), *[a for c in certs for a in ("--cert", str(c))]], capture_output=True,
                       text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    out = {c.stem: ln for c in certs for ln in r.stdout.splitlines() if f"/{c.stem}.json " in ln}
    assert set(out) == {c.stem for c in certs}, r.stdout + r.stderr
    return out


def test_z3_confirms_the_corpus() -> None:
    got = z3_lines(Z3, *sorted(CORPUS.glob("*.json")))
    assert len(got) == 12 and all(ln.startswith("CONFIRMED games") for ln in got.values()), got


def test_z3_judges_every_fault_by_its_claim() -> None:
    assert {p.stem for p in FAULTS.glob("*.json")} == {*WANT, *TRUE_CLAIM, *FORM}
    got = z3_lines(Z3, *sorted(FAULTS.glob("*.json")), *[FIX / f"{n}.json" for n in NEW])
    for name, why in {**WANT, **NEW}.items():
        assert got[name].startswith("REFUTED") and why in got[name], got[name]
    for name in TRUE_CLAIM:
        assert got[name].startswith("CONFIRMED"), got[name]
    for name in FORM:
        assert got[name].startswith("REFUSED") and "malformed" in got[name], got[name]


# (corpus certificate, change of its data, what the refusal says): fields that no decision uses, and keys of no kind
MISFORMED: list[tuple[str, dict[str, Any], str]] = [
    ("hawk_dove_mixed", {"y": ["1", "0"]}, "the keys must be A, x, B, L, dv"),
    ("hawk_dove_mixed", {"B": []}, "strictly increasing"),
    ("hawk_dove_mixed", {"B": [0, 0]}, "strictly increasing"),
    ("hawk_dove_mixed", {"B": [0, 2]}, "a strategy of B must be one of 0 to 1"),
    ("hawk_dove_mixed", {"B": [0, True]}, "a strategy of B must be one of 0 to 1"),
    ("hawk_dove_mixed", {"L": []}, "L must have 1 rows"),
    ("hawk_dove_mixed", {"L": [["2/2"]]}, "L has a number that is not a reduced fraction"),
    ("hawk_dove_mixed", {"dv": [2]}, "dv has a number that is not a reduced fraction"),
    ("hawk_dove_mixed", {"A": [["1", "2"]]}, "A must have 1 entries"),
    ("two_roads", {"i": 0}, "the keys must be s, u, pot, p"),
    ("two_roads", {"u": [["-4", "-2", "-3", "-6"], ["-4", "-3", "-2", "-6.0"]]}, "u has a number that is not a reduced"),
    ("matching_pennies", {"a": 2}, "a must be one of 0 to 1"),
    ("matching_pennies", {"b": -1}, "b must be one of 0 to 1"),
    ("matching_pennies", {"p": [0, 2]}, "malformed_profile"),
]


def test_z3_reads_the_form_of_every_field(tmp_path: Path) -> None:
    files: list[Path] = []
    for k, (stem, change, _) in enumerate(MISFORMED):
        cert = json.loads((CORPUS / f"{stem}.json").read_text(encoding="utf-8"))
        cert["data"].update(change)
        files.append(tmp_path / f"bad_{k}.json")
        files[-1].write_text(json.dumps(cert), encoding="utf-8")
    got = z3_lines(Z3, *files)
    for f, (stem, change, why) in zip(files, MISFORMED):
        assert got[f.stem].startswith("REFUSED") and why in got[f.stem], (stem, change, got[f.stem])


# (text in the tool, its replacement, the faults that then pass)
CUT = [
    ("def _is_mixture(v: list[Fraction]) -> bool:\n    return min(v) >= 0 and sum(v) == 1\n",
     "def _is_mixture(v: list[Fraction]) -> bool:\n    return True\n", ["ess_x_negative", "not_ess_x_scaled", "not_ess_x_negative"]),
    ("    if found is not None:\n", "    if False:\n",
     ["ess_better_reply_ignored", "ess_best_reply_omitted", "ess_factor_not_unit", "ess_second_condition_fails", "ess_zero_pivot",
      "game_ess_neutral"]),
    ("zand([zeq(first, 0), second >= 0], ctx)", "zand([zeq(first, 0), second > 0], ctx)",
     ["ess_factor_not_unit", "ess_zero_pivot", "game_ess_neutral"]),
    ("    if not _is_sat(ctx, _enters(A, x, [rv(t, ctx) for t in y], ctx)):\n", "    if False:\n", ["game_not_ess_y_stays_out"]),
    ("    if not _is_sat(ctx, zand([*changes, *[zeq(v, rv(t, ctx)) for v, t in zip(P, pot)]], ctx), \"QF_LRA\"):\n",
     "    if False:\n", ["potential_one_payoff_changed"]),
    ("    if _is_sat(ctx, zand([one, more], ctx)):\n", "    if False:\n", ["potential_not_a_maximizer"]),
    ("    if _is_sat(ctx, zand(changes, ctx), \"QF_LRA\"):\n", "    if False:\n",
     ["no_potential_loop_closes", "game_no_potential_congestion"]),
]


@pytest.mark.parametrize("old,new,passed", CUT)
def test_each_condition_of_z3_catches_exactly_its_faults(tmp_path: Path, old: str, new: str, passed: list[str]) -> None:
    src = Z3.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    cut = tmp_path / f"z3_certs_evolution_{SBT}_sabotage_tmp.py"
    cut.write_text(sbt.stub(src.replace(old, new), Z3), encoding="utf-8")
    try:
        got = z3_lines(cut, *[FAULTS / f"{n}.json" for n in WANT])
        for n in NEW:                       # one by one: a cross-check may stop the cut copy
            r = subprocess.run([sys.executable, str(cut), "--cert", str(FIX / f"{n}.json")], capture_output=True, text=True,
                               timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            got[n] = (r.stdout + r.stderr).strip()
    finally:
        cut.unlink()
    assert sorted(n for n, ln in got.items() if ln.startswith("CONFIRMED")) == sorted(passed)
    # with the equations of the table cut, the maximizer of the reversed table is no equilibrium: the cross-check stops the tool
    stopped = [n for n, ln in got.items() if "ERROR a maximizer of an exact potential that is no equilibrium" in ln]
    assert stopped == (["game_potential_sign_reversed"] if "potential_one_payoff_changed" in passed else [])


def test_the_new_faults_are_in_the_manifest() -> None:
    man = (FIX / "faults.toml").read_text(encoding="utf-8")
    for name in NEW:
        assert f'id = "z3_{name}"\nkind = "cert"\nfile = "{name}.json"\nexpect = "disagree"\n' in man, name
    for name in TRUE_CLAIM:
        assert f'[[witness_only]]\nsource = "python/faults/evolution/faults.toml"\nfault = "{name}"\n' in man, name


def test_z3_reads_the_payoffs_of_the_third_player(tmp_path: Path) -> None:
    cert = json.loads((CORPUS / "two_roads.json").read_text(encoding="utf-8"))
    cert["data"] = {"s": [2, 2, 2], "u": [["0"] * 8, ["0"] * 8, ["1", *["0"] * 7]], "pot": ["0"] * 8, "p": [0, 0, 0]}
    f = tmp_path / "third_player.json"
    f.write_text(json.dumps(cert), encoding="utf-8")
    line = z3_lines(Z3, f)[f.stem]
    assert line.startswith("REFUTED") and TABLE in line, line
