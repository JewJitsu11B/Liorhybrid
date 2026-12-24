"""The certificate kinds Q.game_ess, Q.game_not_ess, Q.game_potential and Q.game_no_potential (v0.1.9 step 4c): the corpus and
its generator, the planted faults on every Python route, the producers against the re-check script, that script with each of
its conditions taken out in turn, and the statements, the axioms and the answers of lean/Custodes/Games/{Evolution,
Potential}.lean. The fast tests read the modules only as text; the lean_kernel tests at the end compile them.

The readers of the pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there
by path. A change of a statement or a definition changes both pin files in the same commit. If only a line with a hash
differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import check_evolution as script  # noqa: E402
import gen_evolution_corpus as gen  # noqa: E402
from custodes_cert import emit, evolution, run, schema, specs, specs_evolution  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the suite itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("needs Python 3.11+ (tomllib)")

SCRIPT = ROOT / "python" / "check_evolution.py"
CORPUS = ROOT / "python" / "corpus" / "evolution"
FAULTS = ROOT / "python" / "faults" / "evolution"
PINS = Path(__file__).resolve().parent / "fixtures" / "evolution"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"
MODULES = ("Evolution", "Potential")
KINDS = {"Q.game_ess": "Evolution", "Q.game_not_ess": "Evolution", "Q.game_potential": "Potential", "Q.game_no_potential": "Potential"}
FAULT_ROWS: list[dict[str, Any]] = toml_loads((FAULTS / "faults.toml").read_text(encoding="utf-8"))["fault"]
MATH = [f for f in FAULT_ROWS if "kernel" in f["refused_by"]]
FORM = [f for f in FAULT_ROWS if "kernel" not in f["refused_by"]]


def read(path: Path) -> dict[str, Any]:
    cert: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return cert


GENUINE = {p.stem: read(p) for p in sorted(CORPUS.glob("*.json"))}
WRONG = {str(f["id"]): read(FAULTS / str(f["file"])) for f in FAULT_ROWS}


def ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(f["id"]) for f in rows]


def decoder_says(cert: dict[str, Any]) -> str | None:
    """The refusal of the Python decoder, or None."""
    try:
        specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
    except schema.SchemaError as e:
        return str(e)
    return None


# ------------------------------------------------------------------------------------------- the corpus and its generator

def test_the_corpus_holds_the_twelve_games_with_their_answers() -> None:
    """The answers of the work order: best replies and pivots, entering mixtures, potentials and loops."""
    data = {n: c["data"] for n, c in GENUINE.items()}
    assert [sum(c["spec_id"] == k for c in GENUINE.values()) for k in KINDS] == [4, 3, 3, 2]
    assert {n: (d["B"], d["dv"]) for n, d in data.items() if "B" in d} == {
        "hawk_dove_mixed": ([0, 1], ["2"]), "dilemma_defect": ([1], []), "tie_second_condition": ([0, 1], ["2"]),
        "rps_win_counts_more": ([0, 1, 2], ["1", "3/4"])}
    assert {n: (d["x"], d["y"]) for n, d in data.items() if "y" in d} == {
        "rps_uniform_not_stable": (["1/3"] * 3, ["1", "0", "0"]), "hawks_invaded_by_dove": (["1", "0"], ["0", "1"]),
        "coordination_mixed_not_stable": (["1/3", "2/3"], ["1", "0"])}
    assert {n: (d["pot"], d["p"]) for n, d in data.items() if "pot" in d} == {
        "two_roads": (["-6", "-5", "-5", "-9"], [0, 1]), "stag_hunt_hare": (["0", "-1", "-1", "2"], [1, 1]),
        "three_drivers": (["-12", "-9", "-9", "-11", "-9", "-11", "-11", "-18"], [0, 0, 1])}
    loops = {n: script.around(script.finite(d)[1], tuple(d["p"]), d["i"], d["a"], d["j"], d["b"]) for n, d in data.items() if "i" in d}
    assert loops == {"matching_pennies": -8, "jordan": -4}
    # the jordan table is the one the shipped game corpus holds
    assert data["jordan"]["u"] == read(ROOT / "python" / "corpus" / "games" / "jordan_no_pure.json")["data"]["u"]


@pytest.mark.parametrize("name", GENUINE)
def test_a_genuine_certificate_passes_the_python_routes(name: str) -> None:
    cert = GENUINE[name]
    schema.validate(cert)
    assert decoder_says(cert) is None and script.recheck(cert) is None and script.holds(cert)


@pytest.mark.parametrize("name", GENUINE)
def test_the_sidecar_keeps_to_the_stated_payoffs(name: str) -> None:
    side = toml_loads((CORPUS / f"{name}.meta.toml").read_text(encoding="utf-8"))
    assert list(side) == ["spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected"]
    assert side["spec_id"] == GENUINE[name]["spec_id"] and side["expected"] == "ACCEPT"
    assert side["scope"].startswith("This is about the stated payoffs only: a textbook or constructed game, no statement about "
                                    "animals, people or traffic. ")
    assert side["citation_status"] in ("constructed", "inherited", "unvalidated")


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copies of the two folders, which the generator then reads in place of the real ones."""
    out, faults = tmp_path / "corpus", tmp_path / "faults"
    shutil.copytree(CORPUS, out)
    shutil.copytree(FAULTS, faults)
    monkeypatch.setattr(gen, "OUT", out)
    monkeypatch.setattr(gen, "FAULTS", faults)
    return out, faults


def test_the_generated_files_are_current(capsys: pytest.CaptureFixture[str]) -> None:
    assert gen.main(["--check"]) == 0, capsys.readouterr().out


def test_the_check_names_a_changed_a_missing_and_a_stray_file(folders: tuple[Path, Path],
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    out, faults = folders
    assert gen.main(["--check"]) == 0
    capsys.readouterr()

    def said(change: Callable[[], object]) -> list[str]:
        change()
        assert gen.main(["--check"]) == 1
        return capsys.readouterr().out.splitlines()[:-1]

    one = out / "two_roads.json"
    whole = one.read_text(encoding="utf-8")
    assert said(lambda: one.write_text(whole.replace('"-9"', '"-8"'), encoding="utf-8")) == ["STALE two_roads.json"]
    assert said(lambda: one.write_text(whole.replace("\n", "\r\n"), encoding="utf-8", newline="")) == ["STALE two_roads.json"]
    assert said(one.unlink) == ["STALE two_roads.json"]
    one.write_text(whole, encoding="utf-8", newline="\n")
    assert said(lambda: (out / "other.json").write_text("{}", encoding="utf-8")) == ["STRAY other.json"]
    (out / "other.json").unlink()
    assert said(lambda: (faults / "ess_x_scaled.json").unlink()) == ["STALE ess_x_scaled.json"]
    assert said(lambda: (faults / "note.txt").write_text("", encoding="utf-8")) == ["STALE ess_x_scaled.json", "STRAY note.txt"]
    assert gen.main([]) == 0                    # written anew, only the stray file is left
    capsys.readouterr()
    assert said(lambda: None) == ["STRAY note.txt"]


@pytest.mark.parametrize("name,change,said", [
    ("dilemma_defect", {"question": "1 0"}, "dilemma_defect: not stable: the mixture 0, 1 can enter"),
    ("dilemma_defect", {"game": ["0 0 0", "0 -1 -2", "0 -2 -1"], "question": "1 0 0"}, "dilemma_defect: undecided: x is a best reply"),
    ("rps_uniform_not_stable", {"question": "1/3 1/3"}, "rps_uniform_not_stable: x is not a mixture"),
    ("two_roads", {"expect": {"p": [1, 0]}}, "two_roads: p is [0, 1], the entry expects [1, 0]: record this as a finding"),
    ("matching_pennies", {"game": gen.STAG}, "matching_pennies: every loop of two players' changes closes"),
    ("stag_hunt_hare", {"game": ["1 -1 -1 1", "-1 1 1 -1"]}, "stag_hunt_hare: the game has no exact potential")])
def test_a_wrong_entry_stops_the_generator(monkeypatch: pytest.MonkeyPatch, name: str, change: dict[str, Any], said: str) -> None:
    changed = [gen.Entry(**{**vars(e), **change}) if e.name == name else e for e in gen.ENTRIES]
    monkeypatch.setattr(gen, "ENTRIES", changed)
    with pytest.raises(SystemExit) as e:
        gen.files()
    assert str(e.value).startswith(said)


# ------------------------------------------------------------------------------------------- the planted faults

def test_the_faults_are_the_ones_of_the_work_order() -> None:
    assert {str(f["id"]): str(f["reason_recheck"]) for f in MATH} == {
        "ess_x_scaled": "x_is_dist", "ess_x_negative": "x_is_dist", "ess_better_reply_ignored": "x_best_reply",
        "ess_best_reply_omitted": "best_replies_listed", "ess_wrong_pivot": "ldl_product", "ess_factor_not_unit": "l_unit_lower",
        "ess_second_condition_fails": "pivots_positive", "ess_zero_pivot": "pivots_positive",
        "not_ess_x_scaled": "x_is_dist", "not_ess_x_negative": "x_is_dist", "not_ess_y_scaled": "y_is_dist",
        "not_ess_y_negative": "y_is_dist", "not_ess_same_strategy": "y_differs", "not_ess_y_loses": "y_refutes",
        "potential_one_payoff_changed": "potential_exact", "potential_not_a_maximizer": "p_maximizes",
        "no_potential_loop_closes": "loop_sum_nonzero", "no_potential_one_player": "loop_sum_nonzero"}
    assert {str(f["reason_recheck"]) for f in FORM} == {"malformed"} and len(FORM) == 11
    # Z3 decides the claim: it has nothing to refute where only the witness is wrong
    assert {f["id"] for f in MATH if "z3" not in f["refused_by"]} == {"ess_wrong_pivot", "no_potential_one_player"}
    assert {n for n in ids(MATH) if script.holds(WRONG[n])} == {"ess_wrong_pivot", "no_potential_one_player"}


@pytest.mark.parametrize("fault", FAULT_ROWS, ids=ids(FAULT_ROWS))
def test_a_planted_fault_is_refused_for_its_reason(fault: dict[str, Any]) -> None:
    cert = WRONG[fault["id"]]
    schema.validate(cert)                       # re-hashed: what is wrong is the claim, not the fingerprint
    why = script.recheck(cert)
    assert why is not None and why.startswith(f"{fault['reason_recheck']}: ")
    said = decoder_says(cert)
    if "schema" in fault["refused_by"]:
        assert said is not None and fault["reason_schema"] in said
    else:
        assert said is None                     # the numbers are wrong, not the form: the kernel must see them


def test_the_script_plants_the_same_faults() -> None:
    """Its literal table and the files of python/faults/evolution hold the same data under the same names."""
    kind = {k: k.removeprefix("Q.game_") for k in KINDS}
    planted = {f"{kind[GENUINE[stem]['spec_id']]}_{name}": (want, script.corrupt(GENUINE[stem], change)["data"])
               for stem, name, want, _, change in script.PLANTED}
    assert planted == {str(f["id"]): (f["reason_recheck"], WRONG[f["id"]]["data"]) for f in FAULT_ROWS}


def test_a_potential_that_is_wrong_in_one_entry_fails_on_two_moves() -> None:
    """Why the fault for potential_exact changes a payoff: each entry of a 2 x 2 potential is part of two moves."""
    data = GENUINE["stag_hunt_hare"]["data"]
    s, u = script.finite(data)
    for k in range(4):
        P = script.by_profile(s, [F(t) + (g == k) for g, t in enumerate(data["pot"])])
        off = [(q, i) for q, i, a in script.changes(s) if q[i] < a and script.gain(u, q, i, a) != P[script.changed(q, i, a)] - P[q]]
        assert len(off) == 2


# ------------------------------------------------------------------------------------------- the producers and the script agree

def test_the_stable_strategy_without_a_certificate_is_undecided() -> None:
    """`outside`: no mixture of a grid enters, and no certificate exists. The answer is not that it is not stable."""
    A, x = [[F(0)] * 3, [F(0), F(-1), F(-2)], [F(0), F(-2), F(-1)]], [F(1), F(0), F(0)]
    assert evolution.stability(A, x) == evolution.Undecided("x is a best reply, the tangent matrix is not positive definite")
    for spec_id in ("Q.game_ess", "Q.game_not_ess"):
        with pytest.raises(schema.SchemaError, match="^undecided: x is a best reply, the tangent matrix is not positive definite$"):
            specs.produce(spec_id, A, x)


def test_the_three_answers_agree_with_the_script() -> None:
    rng, seen = random.Random(4), {"Stable": 0, "Refuted": 0, "Undecided": 0}
    for _ in range(1500):
        n = rng.randint(1, 4)
        parts = [rng.choice((0, 0, 1, 2)) for _ in range(n)]
        x = [F(k, sum(parts)) for k in parts] if any(parts) else evolution.pure(n, 0)
        even = rng.random() < 0.7       # then every strategy earns 0 against x
        drawn = [[F(rng.randint(-2, 2)) for _ in range(n)] for _ in range(n)]
        A = [[t - even * sum(a * b for a, b in zip(r, x)) for t in r] for r in drawn]
        got = evolution.stability(A, x)
        seen[type(got).__name__] += 1
        assert isinstance(got, evolution.Stable) == script.certified(A, x)
        if isinstance(got, evolution.Refuted):
            assert script.not_mixture(got.y) is None and got.y != x and script.enters(A, x, got.y)
        else:
            assert not any(script.enters(A, x, script.single(n, a)) for a in range(n) if script.single(n, a) != x)
        if not isinstance(got, evolution.Undecided):
            cert = specs.produce("Q.game_ess" if isinstance(got, evolution.Stable) else "Q.game_not_ess", A, x)
            assert script.recheck(cert) is None
    assert min(seen.values()) > 20, seen


def test_a_potential_or_a_loop_for_every_game() -> None:
    rng, seen = random.Random(5), {True: 0, False: 0}
    for _ in range(300):
        s = [rng.randint(1, 3) for _ in range(rng.randint(1, 3))]
        cells = list(product(*map(range, s)))
        P = {q: F(rng.randint(-4, 4)) for q in cells}
        own = [{q[:i] + q[i + 1:]: F(rng.randint(-4, 4)) for q in cells} for i in range(len(s))]
        u = [[P[q] + own[i][q[:i] + q[i + 1:]] for q in cells] for i in range(len(s))]
        if rng.random() < 0.5:
            u[rng.randrange(len(s))][rng.randrange(len(cells))] += 1
        pot = evolution.potential(s, u, P[cells[0]])
        seen[pot is None] += 1
        cert = specs.produce("Q.game_no_potential", s, u) if pot is None else specs.produce("Q.game_potential", s, u, P[cells[0]])
        assert script.recheck(cert) is None and script.holds(cert)
        with pytest.raises(schema.SchemaError):
            specs.produce("Q.game_potential" if pot is None else "Q.game_no_potential", s, u)
    assert min(seen.values()) > 50, seen


# ------------------------------------------------------------------------------------------- the re-check script

def script_with(*changes: tuple[str, str]) -> ModuleType:
    """The script with each first text, which stands in it once, replaced by the second."""
    text = SCRIPT.read_text(encoding="utf-8")
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    mod = ModuleType("check_evolution_changed")
    mod.__file__ = str(SCRIPT)
    exec(compile(text, str(SCRIPT), "exec", dont_inherit=True), mod.__dict__)
    return mod


def outcome(mod: ModuleType, capsys: pytest.CaptureFixture[str], *args: Path) -> tuple[object, str]:
    before, sys.argv = sys.argv, [str(SCRIPT), *map(str, args)]
    capsys.readouterr()
    try:
        with pytest.raises(SystemExit) as e:
            mod.main()
    finally:
        sys.argv = before
    return e.value.code, capsys.readouterr().out


def test_the_script_passes_and_counts_the_same_twice(capsys: pytest.CaptureFixture[str]) -> None:
    first, second = (outcome(script_with(), capsys) for _ in range(2))
    assert first == second and first[0] == 0
    assert re.fullmatch(r"PASS=\d+ FAIL=0\n", first[1])


def test_the_script_reads_single_certificates(capsys: pytest.CaptureFixture[str]) -> None:
    assert outcome(script_with(), capsys, CORPUS / "hawk_dove_mixed.json", CORPUS / "two_roads.json") == (0, "PASS=2 FAIL=0\n")
    code, out = outcome(script_with(), capsys, FAULTS / "ess_second_condition_fails.json", CORPUS / "two_roads.json")
    assert (code, out) == (1, "FAIL: evolution certificate ess_second_condition_fails.json: pivots_positive: a pivot is -2\n"
                              "PASS=1 FAIL=1\n")
    assert script.recheck({"spec_id": "Q.det", "data": {}}) == "out_of_scope: not an evolution certificate"
    assert script.recheck([]) == "out_of_scope: not an evolution certificate"


def test_the_script_shares_no_code_with_the_producer() -> None:
    assert not re.search(r"^\s*(?:from|import) (?:custodes_cert|gen_)", SCRIPT.read_text(encoding="utf-8"), re.M)


# (condition of python/faults/conditions.toml, the change that takes it out, the faults that then pass)
X_IS_DIST = '    if why := not_mixture(x):\n        return f"x_is_dist: {why}"\n'
CONDITIONS: list[tuple[str, tuple[str, str], set[str]]] = [
    ("ess x_is_dist", ("    M = slopes(A, B)\n" + X_IS_DIST, "    M = slopes(A, B)\n"), {"ess_x_scaled", "ess_x_negative"}),
    ("x_best_reply", ("    if max(earned) > own:\n", "    if False:\n"), {"ess_better_reply_ignored"}),
    ("best_replies_listed", ("    if B != (tied := [a for a in range(n) if earned[a] == own]):\n", "    if (tied := []):\n"), {"ess_best_reply_omitted"}),
    ("ldl_product", (" for k in range(m)), Fr(0))) != M[i][j]:\n", " for k in range(m)), Fr(0))) is None:\n"), {"ess_wrong_pivot"}),
    ("l_unit_lower", ("        if j >= i and L[i][j] != (i == j):\n", "        if False:\n"), {"ess_factor_not_unit"}),
    ("pivots_positive", ("    if m and min(pivots) <= 0:\n", "    if False:\n"), {"ess_second_condition_fails", "ess_zero_pivot"}),
    ("not_ess x_is_dist", ('    y = vector(d, "y", len(x))\n' + X_IS_DIST, '    y = vector(d, "y", len(x))\n'), {"not_ess_x_scaled", "not_ess_x_negative"}),
    ("y_is_dist", ("    if why := not_mixture(y):\n", "    if why := None:\n"), {"not_ess_y_scaled", "not_ess_y_negative"}),
    ("y_differs", ("    if x == y:\n", "    if False:\n"), {"not_ess_same_strategy"}),
    ("y_refutes", ("    if not enters(A, x, y):\n", "    if False:\n"), {"not_ess_y_loses"}),
    ("potential_exact", ("        if gain(u, q, i, 0) != P[changed(q, i, 0)] - P[q]:\n", "        if False:\n"), {"potential_one_payoff_changed"}),
    ("p_maximizes", ("    if P[p] != max(P.values()):\n", "    if False:\n"), {"potential_not_a_maximizer"}),
    ("loop_sum_nonzero", ("    if around(u, p, i, a, j, b) == 0:\n", "    if False:\n"), {"no_potential_loop_closes", "no_potential_one_player"}),
]


@pytest.mark.parametrize("change,passing", [c[1:] for c in CONDITIONS], ids=[c[0] for c in CONDITIONS])
def test_without_one_condition_exactly_its_faults_pass(change: tuple[str, str], passing: set[str]) -> None:
    weak = script_with(change)
    assert {n for n, c in WRONG.items() if weak.recheck(c) is None} == passing
    assert all(weak.recheck(c) is None for c in GENUINE.values())


def test_a_part_between_minus_one_and_zero_is_no_mixture() -> None:
    """x = (-1/2, 3/2) meets every other condition, so a script that refuses parts of at most -1 alone accepts it."""
    cert = ess(A=[["0", "0"], ["2", "2/3"]], x=["-1/2", "3/2"], dv=["4/3"])
    assert script.recheck(cert) == "x_is_dist: an entry is -1/2"
    assert script_with(("any(t < 0 for t in x)", "any(t <= -1 for t in x)")).recheck(cert) is None


def test_the_audit_reads_every_planted_row_of_the_script() -> None:
    """tools/audit/feature_audit.py takes PLANTED from the text of the script: a call inside the list would hide all rows."""
    from tools.audit import feature_audit
    seen = [f for f in feature_audit.builtin_planted(ROOT) if f.source == "python/check_evolution.py"]
    assert [(f.fault, f.spec_id) for f in seen] == [
        (f"{stem}/{name}", json.loads((script.CORPUS / f"{stem}.json").read_text(encoding="utf-8"))["spec_id"])
        for stem, name, *_ in script.PLANTED]


def test_the_table_takes_out_the_condition_of_every_fault() -> None:
    assert sorted(n for _, _, names in CONDITIONS for n in names) == sorted(ids(MATH))


@pytest.mark.parametrize("change,seen", [
    (("determinant([r[:k] for r in M[:k]]) > 0", "determinant([r[:k] for r in M[:k]]) >= 0"), "checkESS_sound"),
    (("    return [a for a in range(n) if earned[a] == max(earned)]\n", "    return [earned.index(max(earned))]\n"), "checkESS_sound"),
    ((" and average(A, y, y) >= average(A, x, y))\n", " and average(A, y, y) > average(A, x, y))\n"), "checkESS_sound"),
    (("return [[-(average(A, v, w) + average(A, w, v)) / 2 for", "return [[-(average(A, v, w) + average(A, v, w)) / 2 for"), "checkESS_sound"),
    (("                elif values[q] != value:\n", "                elif False:\n"), "checkNoPotential_sound"),
    (("((i, a), (j, b), (i, p[i]), (j, p[j]))", "((i, a), (j, b), (i, p[i]))"), "checkNoPotential_sound"),
    (("    return gain > 0 or (", "    return gain >= 0 or ("), "checkESS_sound"),
    (('"ldl_product", True,', '"ldl_product", False,'), "planted fault hawk_dove_mixed/wrong_pivot: its claim is true"),
    (('{"A": [["1", "0"], ["1", "2"]], "dv": ["-2"]}', '{"A": [["1", "2"], ["1", "0"]], "dv": ["2"]}'),
     "planted fault tie_second_condition/second_condition_fails: expected pivots_positive, got None"),
], ids=["minor of 0", "one best reply", "tie enters", "not symmetric", "no contradiction", "three changes", "any tie", "claim", "no fault"])
def test_a_changed_script_reports_it(change: tuple[str, str], seen: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = outcome(script_with(change), capsys)
    assert code == 1 and f"FAIL: {seen}" in out


# ------------------------------------------------------------------------------------------- one form for both Python routes

def change_of(name: str) -> Callable[..., dict[str, Any]]:
    def changed(**change: object) -> dict[str, Any]:
        out: dict[str, Any] = script.corrupt(GENUINE[name], change)
        return out
    return changed


ess, not_ess = change_of("hawk_dove_mixed"), change_of("hawks_invaded_by_dove")
pot, no_pot = change_of("two_roads"), change_of("matching_pennies")


def ess_of(n: int) -> dict[str, Any]:
    """n strategies, each of which earns 1 against every other one and 0 against itself, mixed evenly."""
    M = [[F(1) + (i == j) for j in range(n - 1)] for i in range(n - 1)]
    found = evolution.factor(M)
    assert isinstance(found, tuple)
    return ess(A=[[str(int(i != j)) for j in range(n)] for i in range(n)], x=[schema.enc_q(F(1, n))] * n, B=[*range(n)],
               L=[[*map(schema.enc_q, r)] for r in found[0]], dv=[*map(schema.enc_q, found[1])])


def flat(s: list[int], cells: int, **more: object) -> dict[str, Any]:
    return pot(s=s, u=[["0"] * cells] * len(s), pot=["1/2"] * cells, p=[0] * len(s), **more)


def without(name: str, key: str) -> dict[str, Any]:
    c = change_of(name)()
    del c["data"][key]
    return c


WELL_FORMED = {
    "16 strategies": ess_of(16), "one strategy": ess(A=[["-3"]], x=["1"], B=[0], L=[], dv=[]),
    "6 players": flat([2] * 6, 64), "one player": flat([5], 5), "one profile": flat([1, 1], 1), "24 profiles": flat([2, 3, 4], 24),
}
LARGEST = {"4096 profiles": flat([64, 64], 4096)}       # the form allows it; not given to the kernel here, it takes long
MALFORMED = {
    "no strategy": ess(A=[], x=[], B=[], L=[], dv=[]), "17 strategies": ess_of(17), "A no list": ess(A="0"),
    "a row no list": ess(A=[["-1", "2"], "01"]), "a row too long": ess(A=[["-1", "2"], ["0", "1", "0"]]),
    "x too long": ess(x=["1/2", "1/2", "0"]), "x no list": ess(x="1/2"), "x number": ess(x=[0.5, "1/2"]), "x null": ess(x=None),
    "no best reply": ess(B=[]), "best reply twice": ess(B=[0, 0]), "best reply 2": ess(B=[0, 2]), "best reply -1": ess(B=[-1, 0]),
    "best reply text": ess(B=["0", "1"]), "best reply true": ess(B=[0, True]), "B a number": ess(B=1), "one best reply less": ess(B=[0]),
    "L too large": ess(L=[["1", "0"], ["0", "1"]]), "L row empty": ess(L=[[]]), "pivot more": ess(dv=["2", "1"]),
    "pivot -0": ess(dv=["-0"]), "pivot 2/1": ess(dv=["2/1"]), "pivot over 0": ess(dv=["2/0"]), "pivot padded": ess(dv=[" 2"]),
    "pivot with sign": ess(dv=["+2"]), "pivot 02": ess(dv=["02"]), "pivot in other digits": ess(dv=["\u0662"]),
    "stable without B": without("hawk_dove_mixed", "B"), "stable with a note": ess(note="1"),
    "y too short": not_ess(y=["1"]), "y decimal": not_ess(y=["0", "1.0"]), "no y": without("hawks_invaded_by_dove", "y"),
    "not stable with a list": not_ess(B=[0, 1]),
    "7 players": flat([1] * 7, 1), "no player": flat([], 0), "4097 profiles": flat([4097], 4097), "0 strategies": flat([0, 2], 0),
    "s text": pot(s=["2", "2"]), "s true": flat([True], 1), "a payoff less": pot(u=[["-4", "-2", "-3"], ["-4", "-3", "-2", "-6"]]),
    "a table less": pot(u=[["-4", "-2", "-3", "-6"]]), "a value more": pot(pot=["-6", "-5", "-5", "-9", "0"]), "p too long": pot(p=[0, 1, 0]),
    "p -1": pot(p=[0, -1]), "p number": pot(p=1), "potential without p": without("two_roads", "p"), "potential with a loop": pot(i=0),
    "i 2": no_pot(i=2), "a 2": no_pot(a=2), "b 2": no_pot(b=2), "a -1": no_pot(a=-1), "j text": no_pot(j="1"), "b null": no_pot(b=None),
    "loop without b": without("matching_pennies", "b"), "loop with a table": no_pot(pot=["0", "0", "0", "0"]),
}


@pytest.mark.parametrize("name", [*WELL_FORMED, *LARGEST])
def test_both_python_routes_accept_the_limits(name: str) -> None:
    cert = {**WELL_FORMED, **LARGEST}[name]
    assert decoder_says(cert) is None and script.recheck(cert) is None


@pytest.mark.parametrize("name", MALFORMED)
def test_both_python_routes_refuse_a_wrong_form(name: str) -> None:
    why = script.recheck(MALFORMED[name])
    assert decoder_says(MALFORMED[name]) is not None and why is not None and why.startswith("malformed: ")


@pytest.mark.parametrize("cert,reason", [
    (ess(x=["0", "0"]), "x_is_dist"), (ess(x=["1", "0"]), "x_best_reply"), (ess(x=["0", "1"]), "x_best_reply"),
    (ess(L=[["2"]], dv=["1/2"]), "l_unit_lower"), (ess(L=[["-1"]]), "l_unit_lower"),
    (change_of("dilemma_defect")(B=[0]), "best_replies_listed"), (change_of("dilemma_defect")(B=[0, 1], L=[["1"]], dv=["3"]), "best_replies_listed"),
    (change_of("rps_win_counts_more")(L=[["1", "1"], ["1/2", "1"]]), "ldl_product"),
    (not_ess(x=["1/2", "1/2"], y=["0", "1"]), "y_refutes"), (pot(pot=["-6", "-5", "-5", "-8"]), "potential_exact"),
    (pot(s=[2, 2, 2], u=[["0"] * 8, ["0"] * 8, ["1", *["0"] * 7]], pot=["0"] * 8, p=[0, 0, 0]), "potential_exact"),
    (pot(pot=["6", "5", "5", "9"]), "potential_exact"), (pot(p=[1, 1]), "p_maximizes"), (no_pot(a=0), "loop_sum_nonzero"), (no_pot(b=0), "loop_sum_nonzero"),
])
def test_a_wrong_value_is_left_to_the_kernel(cert: dict[str, Any], reason: str) -> None:
    why = script.recheck(cert)
    assert decoder_says(cert) is None and why is not None and why.startswith(f"{reason}: ")


def test_another_maximizer_and_another_constant_are_as_good() -> None:
    assert script.recheck(pot(p=[1, 0])) is None and script.recheck(pot(pot=["1", "2", "2", "-2"])) is None
    assert script.recheck(not_ess(x=["1", "0"], y=["1/2", "1/2"])) is None


# ------------------------------------------------------------------------------------------- the text of the modules and its pin

def load_readers(module: str) -> ModuleType:
    """A copy of tests/test_image_dynamics.py of its own, whose readers of the module's text (`lean_text`, `swapped`) read
    this module."""
    path = Path(__file__).resolve().with_name("test_image_dynamics.py")
    spec = importlib.util.spec_from_file_location(f"pin_readers_for_games_{module.lower()}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    setattr(mod, "LEAN", ROOT / "lean" / "Custodes" / "Games" / f"{module}.lean")
    return mod


PIN = {m: load_readers(m) for m in MODULES}
needs_mathlib: pytest.MarkDecorator = PIN["Evolution"].needs_mathlib
STANDARD: set[str] = PIN["Evolution"].STANDARD


def text_lines(module: str, source: str) -> list[str]:
    """The lines of the text pin for one module, each with the module's name in front."""
    return [f"{module}: {x}" for x in (*PIN[module].source_statements(source), PIN[module].code_line(source))]


def pinned(path: Path, module: str) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith(f"{module}: ")]


def differences(now: list[str], pin: list[str]) -> dict[str, list[str]]:
    return {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


@pytest.mark.parametrize("module", MODULES)
def test_every_statement_in_the_text_is_the_pinned_one(module: str) -> None:
    now, pin = text_lines(module, PIN[module].lean_text()), pinned(SOURCE_PIN, module)
    assert f"{module}: namespace Custodes.Games" in now
    assert now == pin, differences(now, pin)


def test_the_pins_hold_nothing_else() -> None:
    for path in (SOURCE_PIN, ELABORATED_PIN):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines == [x for m in MODULES for x in pinned(path, m)]


@pytest.mark.parametrize("module", MODULES)
def test_a_theorem_is_pinned_up_to_its_proof(module: str) -> None:
    """In the text without comments, `:=` and a proof stand behind every pinned theorem, and all its brackets are closed: no
    theorem is cut at an inner `:=`."""
    text = re.sub(r"\s+", " ", PIN[module].without_comments(PIN[module].lean_text()))
    theorems = [x.removeprefix(f"{module}: ") for x in pinned(SOURCE_PIN, module) if x.startswith(f"{module}: theorem ")]
    assert theorems
    for x in theorems:
        assert f"{x} := " in text and all(x.count(a) == x.count(b) for a, b in ("()", "[]", "{}", "⟨⟩")), x


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.match(r"^\w+: (?:theorem|def) ([\w.]+)", x))]


STATED = {
    "Evolution": ["earn", "IsESS", "IsESS.best_reply", "tangent", "checkESS", "mulVec_cast", "earn_cast", "checkESS_sound",
                  "checkNotESS", "checkNotESS_sound", "rps", "rps_no_ess", "outside", "outside_ess", "outside_not_posDef",
                  "outside_no_certificate"],
    "Potential": ["IsExactPotential", "IsExactPotential.pureNash", "exists_pureNash_of_potential", "loopSum", "loopSum_eq_zero",
                  "checkPotential", "checkPotential_sound", "checkNoPotential", "checkNoPotential_sound"]}


@pytest.mark.parametrize("module", MODULES)
def test_the_two_pins_name_the_same_declarations(module: str) -> None:
    assert stated_names(pinned(SOURCE_PIN, module)) == STATED[module]
    lines = [x.removeprefix(f"{module}: ").replace("Custodes.Games.", "", 1).split()[:2] for x in pinned(ELABORATED_PIN, module)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    made = lean - set(STATED[module])           # the unnamed instance: whether a table is a potential is decidable
    assert set(STATED[module]) <= lean and all(n.startswith("inst") for n in made) and len(made) == (module == "Potential")
    assert lean <= {name for kind, name in lines if kind == "explicit"}


@pytest.mark.parametrize("module", MODULES)
def test_the_text_has_no_open_proof_and_no_quotation_mark(module: str) -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN[module].lean_text())


# (module, label, the declarations whose pins must differ, the changes): other statements with their proofs repaired. Lean
# accepts each module with all of its changes at once and with the standard axioms (a lean_kernel test below), so only the
# pins tell. In most of them the changed statement says less.
CHANGED: list[tuple[str, str, list[str], list[tuple[str, str]]]] = [
    ("Evolution", "a bound for an equation", ["IsESS"], [
        ("    earn A y x < earn A x x ∨ (earn A y x = earn A x x ∧ earn A y y < earn A x y)\n",
         "    earn A y x < earn A x x ∨ (earn A y x ≤ earn A x x ∧ earn A y y < earn A x y)\n"),
        ("    · exact h1.1.le\n", "    · exact h1.1\n"), ("  · refine Or.inr ⟨heq, ?_⟩\n", "  · refine Or.inr ⟨heq.le, ?_⟩\n"),
        ("    refine ⟨by rw [e1, e2], ?_⟩\n", "    refine ⟨le_of_eq (e1.trans e2.symm), ?_⟩\n")]),
    ("Evolution", "sound with a second best reply", ["checkESS_sound"], [
        ("(h : checkESS A x o r L dv = true) :", "(h : checkESS A x o r L dv = true) (_h1 : 0 < m) :")]),
    ("Evolution", "a checker that refuses more", ["checkESS"], [
        ("  decide (IsDist x) && decide (∀ a,", "  decide (IsDist x ∧ 1 < n) && decide (∀ a,"),
        ("  obtain ⟨⟨⟨hx, hle⟩, hB⟩, hL⟩ := h\n", "  obtain ⟨⟨⟨⟨hx, _⟩, hle⟩, hB⟩, hL⟩ := h\n")]),
    ("Evolution", "also for what is no mixture", ["checkNotESS_sound"], [
        ("    IsDist (fun a => (x a : ℝ)) ∧ ¬ IsESS", "    ¬ IsESS"), ("  refine ⟨isDist_cast x hx, fun hs => ?_⟩\n", "  intro hs\n")]),
    ("Evolution", "only with rock in use", ["rps_no_ess"], [
        ("∀ x : Fin 3 → ℝ, ¬ IsESS", "∀ x : Fin 3 → ℝ, 0 < x 0 → ¬ IsESS"), ("  intro x hx\n", "  intro x _ hx\n")]),
    ("Evolution", "for pivots of 1", ["outside_no_certificate"], [
        ("∀ L dv, checkESS outside", "∀ L dv, (∀ i, dv i = 1) → checkESS outside"), ("  intro L dv\n", "  intro L dv _\n")]),
    ("Potential", "for two players", ["exists_pureNash_of_potential"], [
        ("(h : IsExactPotential u P) : ∃ p, IsPureNash u p", "(h : IsExactPotential u P) (_h2 : N = 2) : ∃ p, IsPureNash u p")]),
    ("Potential", "no word on the equilibrium", ["checkPotential_sound"], [
        ("(∀ q, P q ≤ P p) ∧ IsPureNash u p := by\n", "(∀ q, P q ≤ P p) := by\n"), ("⟨h.1, h.2, h.1.pureNash h.2⟩", "⟨h.1, h.2⟩")]),
    ("Potential", "positive sums only", ["checkNoPotential"], [
        ("decide (loopSum u p i a j b ≠ 0)", "decide (0 < loopSum u p i a j b)"),
        (" := of_decide_eq_true h\n", " := (of_decide_eq_true h : 0 < loopSum u p i a j b).ne'\n")]),
    ("Potential", "rational functions only", ["checkNoPotential_sound"], [
        ("¬ ∃ P : Profile N s → ℝ, IsExactPotential (ru u) P", "¬ ∃ P : Profile N s → ℚ, IsExactPotential u P"),
        ("  apply h2\n  have e : loopSum (ru u) p i a j b = ((loopSum u p i a j b : ℚ) : ℝ) := by\n    simp [loopSum, ru]\n"
         "  rw [e] at h1\n  exact_mod_cast h1\n", "  exact h2 h1\n")]),
]


@pytest.mark.parametrize("module,names,changes", [(m, n, c) for m, _, n, c in CHANGED], ids=[f"{m}: {x}" for m, x, _, _ in CHANGED])
def test_another_statement_is_seen_in_the_text(module: str, names: list[str], changes: list[tuple[str, str]]) -> None:
    now = text_lines(module, PIN[module].swapped(*changes))
    assert stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in now]) == names


# (module, a text in it, what it becomes, the declaration that states it): changes that make a definition wrong or weaker
@pytest.mark.parametrize("module,old,new,name", [
    ("Evolution", "K := x ⬝ᵥ A *ᵥ y", "K := y ⬝ᵥ A *ᵥ x", "earn"),
    ("Evolution", "earn A y y < earn A x y)", "earn A y y ≤ earn A x y)", "IsESS"),
    ("Evolution", "  IsDist x ∧ ∀ y, IsDist y → y ≠ x →", "  ∀ y, IsDist y → y ≠ x →", "IsESS"),
    ("Evolution", "    + (A o o + A o o)) / 2", "    + (A o o + A o o))", "tangent"),
    ("Evolution", "= earn A x x ↔ a = o", "= earn A x x ← a = o", "checkESS"),
    ("Evolution", "decide (∀ a, (A *ᵥ x) a ≤ earn A x x)", "true", "checkESS"),
    ("Evolution", " &&\n    Custodes.Cert.checkLDL_Q (tangent A o r) L dv", "", "checkESS"),
    ("Evolution", " && decide (IsDist y)", "", "checkNotESS"),
    ("Evolution", " && decide (y ≠ x)", "", "checkNotESS"),
    ("Evolution", "earn A x y ≤ earn A y y))", "earn A x y ≤ earn A y x))", "checkNotESS"),
    ("Evolution", "!![0, -1, 1; 1, 0, -1; -1, 1, 0]", "!![0, -1, 2; 1, 0, -1; -1, 1, 0]", "rps"),
    ("Evolution", "!![0, 0, 0; 0, -1, -2; 0, -2, -1]", "!![0, 0, 0; 0, -1, 0; 0, 0, -1]", "outside"),
    ("Potential", "u i (Function.update p i a) - u i p = P", "u i (Function.update p i a) - u i p ≤ P", "IsExactPotential"),
    ("Potential", " + (u j p - u j p₃)", "", "loopSum"),
    ("Potential", "let p₃ := Function.update p₂ i (p i)", "let p₃ := Function.update p₂ i a", "loopSum"),
    ("Potential", " && decide (∀ q, P q ≤ P p)", "", "checkPotential"),
    ("Potential", "decide (IsExactPotential u P) && ", "", "checkPotential"),
    ("Potential", "decide (loopSum u p i a j b ≠ 0)", "decide (loopSum u p i a j b = 0)", "checkNoPotential"),
])
def test_a_wrong_definition_is_seen_in_the_text(module: str, old: str, new: str, name: str) -> None:
    now = text_lines(module, PIN[module].swapped((old, new)))
    assert stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the modules compile

def lean_run(path: Path) -> tuple[int, str]:
    r = subprocess.run(["lake", "env", "lean", str(path)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def axioms_in(out: str) -> dict[str, set[str]]:
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.Games\.([\w.]+)' depends on axioms: \[([^\]]*)\]", out)}
    return found | {n: set() for n in re.findall(r"'Custodes\.Games\.([\w.]+)' does not depend on any axioms", out)}


def by_lean(module: str, source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (its .olean is not used, those of its imports are). Returns Lean's exit
    code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem ([\w.]+)", source, re.M)
    path = tmp_path / f"{module}Copy.lean"
    path.write_text(source + "".join(f"\n#print axioms Custodes.Games.{n}" for n in names) + str(PIN[module].PRINT_STATEMENTS),
                    encoding="utf-8")
    code, out = lean_run(path)
    axioms = axioms_in(out)
    assert set(axioms) == set(names) and len(names) == len(set(names)) > 0, out
    return code, axioms, [f"{module}: {x}" for x in re.findall(r"^STATED (.*)$", out, re.M)], out


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_the_lean_module_compiles_with_standard_axioms_only(module: str, tmp_path: Path) -> None:
    code, axioms, stated, out = by_lean(module, PIN[module].lean_text(), tmp_path)
    assert code == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - STANDARD) for n, a in axioms.items() if a - STANDARD} == {}, out
    assert stated == pinned(ELABORATED_PIN, module), differences(stated, pinned(ELABORATED_PIN, module))


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_other_statements_that_lean_accepts_are_caught(module: str, tmp_path: Path) -> None:
    """Every row of CHANGED for the module at once: Lean accepts it with the standard axioms, and both pins name each change."""
    rows = [(names, changes) for m, _, names, changes in CHANGED if m == module]
    src = PIN[module].swapped(*(change for _, changes in rows for change in changes))
    code, axioms, stated, out = by_lean(module, src, tmp_path)
    assert code == 0 and all(a <= STANDARD for a in axioms.values()), out
    names = sorted(n for row, _ in rows for n in row)
    gone = {x.split()[2].removeprefix("Custodes.Games.") for x in pinned(ELABORATED_PIN, module) if x not in stated}
    # each line that differs belongs to a changed declaration, as itself or as a side proof of it
    assert {next(t for t in sorted(STATED[module], key=len, reverse=True) if n == t or n.startswith(f"{t}.")) for n in gone} == set(names), out
    assert sorted(stated_names([x for x in pinned(SOURCE_PIN, module)[:-1] if x not in text_lines(module, src)])) == names


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The end of the main proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    src = PIN["Evolution"].swapped(("    rw [f1, heq] at pos'\n    linarith\n", "    sorry\n"))
    code, axioms, _, out = by_lean("Evolution", src, tmp_path)
    assert code == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"checkESS_sound"}, out


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> None:
    """The import header of the four kinds, which the wiring step writes into emit.IMPORTS."""
    for spec_id, module in KINDS.items():
        monkeypatch.setitem(emit.IMPORTS, spec_id, ("Custodes.Matrix.Transport", f"Custodes.Games.{module}"))


STABLE = "Custodes.Games.IsESS (A.map (Rat.cast : ℚ → ℝ)) (fun a => (x a : ℝ))"
CLAIMS = {
    "Q.game_ess": STABLE,
    "Q.game_not_ess": f"Custodes.Games.IsDist (fun a => (x a : ℝ)) ∧ ¬ {STABLE}",
    "Q.game_potential": "Custodes.Games.IsExactPotential u pot ∧ (∀ q, pot q ≤ pot p) ∧ Custodes.Games.IsPureNash u p",
    "Q.game_no_potential": "¬ ∃ P : Custodes.Games.Profile 2 s → ℝ, Custodes.Games.IsExactPotential (Custodes.Games.ru u) P"}


@pytest.mark.usefixtures("wired")
@pytest.mark.parametrize("name", ["hawk_dove_mixed", "coordination_mixed_not_stable", "two_roads", "matching_pennies"])
def test_the_emitted_text(name: str) -> None:
    spec_id = GENUINE[name]["spec_id"]
    src, theorem = emit.emit(GENUINE[name])
    assert f"import Custodes.Matrix.Transport\nimport Custodes.Games.{KINDS[spec_id]}\n" in src
    assert theorem in f"{src.split('namespace ')[1].split()[0]}.result"
    assert f"theorem result : {CLAIMS[spec_id]} :=\n" in src and src.count("by decide +kernel") == 1


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_decides_every_certificate_and_fault(tmp_path: Path) -> None:
    """Every genuine certificate and every limit with its emitted claim, every fault of the numbers as `= false`; then the
    same faults as `= true`, each of which must be an error."""
    parts = ["import Custodes.Games.Evolution", "import Custodes.Games.Potential", "set_option maxRecDepth 1000000"]
    refused: list[str] = []
    for i, (name, cert) in enumerate({**GENUINE, **WELL_FORMED, **{f: WRONG[f] for f in ids(MATH)}}.items()):
        text = specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
        if name in WRONG:
            define, check = text.split("\n\n")[0], text.split("theorem cert : ")[1].split(" = true")[0]
            text = f"{define}\ntheorem refused : {check} = false := by decide +kernel\n"
            refused.append(f"open C{i} in example : {check} = true := by decide +kernel")
        parts.append(f"namespace C{i}\n{text}end C{i}")
    path = tmp_path / "Certificates.lean"
    accepted = "\n".join(parts)
    path.write_text(accepted + "\n" + "\n".join(refused) + "\n", encoding="utf-8")
    code, out = lean_run(path)
    first = accepted.count("\n") + 2
    assert code == 1 and [int(x) for x in re.findall(r"Certificates\.lean:(\d+):\d+: error", out)] == [*range(first, first + len(MATH))], out
    assert ": warning" not in out and len(refused) == len(MATH) == 18


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.usefixtures("wired")
@pytest.mark.parametrize("name,verdict", [("dilemma_defect", "ACCEPT"), ("three_drivers", "ACCEPT"), ("jordan", "ACCEPT"),
                                          ("ess_second_condition_fails", "REJECT"), ("no_potential_one_player", "REJECT"),
                                          ("ess_best_replies_unordered", "ERROR")])
def test_the_whole_kernel_route(name: str, verdict: str) -> None:
    v = run.run_cert({**GENUINE, **WRONG}[name])
    assert v["verdict"] == verdict, v
    assert verdict != "ERROR" or str(v["reason"]).startswith("schema:"), v


def test_the_specs_are_registered_with_one_text_for_every_certificate() -> None:
    checks = {"Q.game_ess": "checkESS A x o r L dv", "Q.game_not_ess": "checkNotESS A x y", "Q.game_potential": "checkPotential u pot p",
              "Q.game_no_potential": "checkNoPotential u p i a j b"}
    assert list(specs_evolution.SPECS) == list(checks) == list(KINDS)
    for spec_id, check in checks.items():
        s = specs.get(spec_id)
        assert (s.field, s.check, s.sound) == ("Q", f"Custodes.Games.{check}", f"Custodes.Games.{check.split()[0]}_sound")
        assert s.statement.replace("{N}", "2") == CLAIMS[spec_id]
        assert s is specs_evolution.SPECS[spec_id] and specs.PRODUCERS[spec_id] is specs_evolution.PRODUCERS[spec_id]
