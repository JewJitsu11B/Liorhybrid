"""Signaling games (v0.1.9 step 3): the corpus python/corpus/signaling with its generator, the independent re-check
python/check_signaling.py with its planted false entries, and the statements of lean/Custodes/Games/Signaling.lean. The fast
tests read the module only as text. The lean_kernel tests at the end compile it, read the axioms of every theorem and compare
every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there
by path. A change of a statement or a definition changes both pin files in the same commit. If only the hash in the last line
of the text pin differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import schema  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
SCRIPT, GENERATOR = ROOT / "python" / "check_signaling.py", ROOT / "python" / "gen_signaling_corpus.py"
CORPUS = ROOT / "python" / "corpus" / "signaling"
LEAN = ROOT / "lean" / "Custodes" / "Games" / "Signaling.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "signaling"
SOURCE_PIN, ELABORATED_PIN = PINS / "source_statements.txt", PINS / "elaborated_statements.txt"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_signaling_under_test")
GEN = load(GENERATOR, "gen_signaling_corpus_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_signaling")
setattr(PIN, "LEAN", LEAN)      # `lean_text` and `swapped` of this copy read the module of this step
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib
ENTRIES = CHK.corpus()


def write(cert: dict[str, Any], path: Path) -> Path:
    """An altered certificate gets the hash of its present content, so that a refusal is about the game."""
    path.write_text(json.dumps(schema.make(cert["spec_id"], cert["field"], cert["data"])), encoding="utf-8")
    return path


def run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the corpus

# Written by hand from the work order of the step: payoffs of a player who gets 1 when the act matches the state, and of one
# who gets 1 for act 0, row = sender strategy, column = receiver strategy; the pure equilibria of the two games.
MATCH = "2/3 2/3 1/3 1/3  2/3 1 0 1/3  2/3 0 1 1/3  2/3 1/3 2/3 1/3".split()
ACT0 = "1 1 0 0  1 2/3 1/3 0  1 1/3 2/3 0  1 0 1 0".split()
TABLES = {"common": [MATCH, MATCH], "conflict": [ACT0, MATCH]}
EQUILIBRIA = {"common": {(0, 0), (1, 1), (2, 2), (3, 0)}, "conflict": {(0, 0), (0, 1), (3, 0), (3, 2)}}
# certificate: kind, game, word for the sender, what the certificate says beside the table, payoffs
STATED: dict[str, tuple[str, str, str, dict[str, object], tuple[str, str]]] = {
    "common_separating_equilibrium": ("Q.game_pure_nash", "common", "separating", {"p": [1, 1]}, ("1", "1")),
    "common_separating_efficient": ("Q.game_pareto_efficient", "common", "separating", {"p": [1, 1]}, ("1", "1")),
    "common_pooling_equilibrium": ("Q.game_pure_nash", "common", "pooling", {"p": [0, 0]}, ("2/3", "2/3")),
    "common_pooling_dominated": ("Q.game_pareto_dominated", "common", "pooling", {"p": [0, 0], "q": [1, 1]}, ("2/3", "2/3")),
    "conflict_pooling_equilibrium": ("Q.game_pure_nash", "conflict", "pooling", {"p": [0, 0]}, ("1", "2/3")),
    "conflict_pooling_efficient": ("Q.game_pareto_efficient", "conflict", "pooling", {"p": [0, 0]}, ("1", "2/3")),
    "conflict_separating_refuted": ("Q.game_interval_reject", "conflict", "separating", {"p": [1, 1]}, ("2/3", "1")),
    "conflict_babbling_mixed": ("Q.game_mixed_nash", "conflict", "says nothing",
                                {"sigma": [["1/2", "0", "0", "1/2"], ["1", "0", "0", "0"]]}, ("1", "2/3")),
    "conflict_babbling_correlated": ("Q.game_correlated", "conflict", "says nothing",
                                     {"pi": ["1/2", *["0"] * 11, "1/2", *["0"] * 3]}, ("1", "2/3")),
}
THEOREMS = {"pooling_exists", "state_free_sender_unheard", "conflict_no_separating"}
SCOPE = "This is about the stated game only: it does not say what a message means, that any speaker plays it so, or why. "
FINITE = "a small finite game of this kind; the continuous model of the cited paper is not formalized"
# of the twelve sidecars, one after the other in the order of their names. If only this differs, a sentence of a sidecar
# changed: read the diff of the sidecars before the new hash is written here
SIDECARS = "fa085608e52068775e612977b04e37487dd02ecda07a2d3265d6a6b0b5741bba"


def test_the_corpus_holds_the_stated_games_and_nothing_else() -> None:
    assert {name for name, (_, cert) in ENTRIES.items() if cert is not None} == set(STATED)
    assert {name for name, (_, cert) in ENTRIES.items() if cert is None} == THEOREMS
    assert len(list(CORPUS.iterdir())) == 9 + 12
    for name, (kind, game, word, says, pays) in STATED.items():
        side, cert = ENTRIES[name]
        tables = {k: TABLES[game] for k in (("lo", "hi") if kind == "Q.game_interval_reject" else ("u",))}
        assert cert["spec_id"] == side["spec_id"] == kind and cert["data"] == {"s": [4, 4], **tables, **says}, name
        assert (side["game"], side["prior"], side["sender"]) == (game, ["2/3", "1/3"], word), name
        assert f"pays ({pays[0]}, {pays[1]})" in side["claim"], name
    assert hashlib.sha256(b"".join(p.read_bytes() for p in sorted(CORPUS.glob("*.meta.toml")))).hexdigest() == SIDECARS


def test_every_sidecar_has_its_keys_and_its_scope_sentence() -> None:
    every = {"source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict"}
    for name, (side, cert) in ENTRIES.items():
        assert set(side) == every | ({"decl", "module", "family"} if cert is None else {"spec_id", "game", "prior", "sender", "link"}), name
        assert side["scope"].startswith(SCOPE) and len(side["scope"]) > len(SCOPE), name
        assert side["citation_status"] == "unvalidated" and side["source"].startswith("constructed; "), name
        assert (FINITE in side["scope"]) == ("V. Crawford and J. Sobel" in side["source"]) == (not name.startswith(("common", "pooling"))), name
        if cert is None:
            assert (side["decl"], side["module"]) == (f"Custodes.Games.Signaling.{name}", "lean/Custodes/Games/Signaling.lean")
            assert side["family"] == "semiotics_signaling" and f"\ntheorem {name} " in PIN.lean_text()


# ------------------------------------------------------------------------------------------- the generator

def test_the_generator_finds_its_files_on_disk() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"12 fixtures checked in {CORPUS}\n", r.stdout + r.stderr


STALE = [
    ("payoff in a claim", "conflict_pooling_equilibrium.meta.toml", "pays (1, 2/3)", "pays (1, 1/3)"),
    ("prior", "common_pooling_equilibrium.meta.toml", '["2/3", "1/3"]', '["1/3", "2/3"]'),
    ("theorem", "pooling_exists.meta.toml", "at least one act", "at least two acts"),
    ("certificate", "conflict_babbling_mixed.json", '"1/2"', '"1/3"'),
    ("matchTbl", "Signaling.lean", "def matchTbl : List ℚ := [2/3, 2/3, 1/3,", "def matchTbl : List ℚ := [2/3, 2/3, 2/3,"),
    ("act0Tbl", "Signaling.lean", "0, 1, 0, 1, 0]\n", "0, 1, 0, 1, 1]\n"),
    ("prior of the common game", "Signaling.lean", "⟨![2/3, 1/3], fun _ ω", "⟨![1/3, 2/3], fun _ ω"),
    ("payoff of the conflict game", "Signaling.lean", "(if a = 0 then 1 else 0)", "(if a = 1 then 1 else 0)"),
    ("babble", "Signaling.lean", "ℚ := ![1/2, 0, 0, 1/2]", "ℚ := ![0, 1/2, 1/2, 0]"),
    ("mixture of the theorem", "Signaling.lean", "S4 ![[1/2, 0, 0, 1/2], [1", "S4 ![[1/2, 0, 1/2, 0], [1"),
]


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The generator reads a copy of the corpus and of the module."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    shutil.copy(LEAN, tmp_path / "corpus" / ".." / LEAN.name)
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")
    monkeypatch.setattr(GEN, "LEAN", tmp_path / LEAN.name)
    return tmp_path


@pytest.mark.parametrize("file,old,new", [s[1:] for s in STALE], ids=[s[0] for s in STALE])
def test_an_altered_number_is_stale(copied: Path, capsys: pytest.CaptureFixture[str], file: str, old: str, new: str) -> None:
    path = copied / file if file == LEAN.name else copied / "corpus" / file
    text = path.read_text(encoding="utf-8")
    assert old in text and GEN.main(["--check"]) == 0
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    capsys.readouterr()
    assert GEN.main(["--check"]) == 1 and capsys.readouterr().out.startswith(f"STALE {file}\n12 fixtures checked")


def test_a_missing_and_an_extra_file_are_stale(copied: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (copied / "corpus" / "pooling_exists.meta.toml").rename(copied / "corpus" / "pooling.meta.toml")
    assert GEN.main(["--check"]) == 1
    assert capsys.readouterr().out.startswith("STALE pooling.meta.toml\nSTALE pooling_exists.meta.toml\n12 ")


@pytest.mark.parametrize("name,change", [
    ("common_pooling_dominated", {"stated": [2, 2]}), ("common_pooling_equilibrium", {"pays": ("2/3", "1/3")}),
    ("conflict_babbling_correlated", {"pays": ("2/3", "2/3")})])
def test_a_value_that_is_not_the_stated_one_stops_the_generator(monkeypatch: pytest.MonkeyPatch, name: str, change: dict[str, object]) -> None:
    monkeypatch.setattr(GEN, "FIXTURES", [fx._replace(**change) if fx.name == name else fx for fx in GEN.FIXTURES])
    with pytest.raises(SystemExit, match=f"{name}: found .* record this as a finding"):
        GEN.render()


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    # certificates with sidecars, their number, twelve entries, the separating strategies, two lists of equilibria, seven false entries
    for _ in range(2):
        r = run(SCRIPT)
        assert r.returncode == 0 and r.stdout == f"PASS={1 + 1 + 12 + 1 + 2 + 7} FAIL=0\n", r.stdout + r.stderr


def test_every_planted_entry_is_refused_for_its_named_reason(tmp_path: Path) -> None:
    assert [p[0] for p in CHK.PLANTED] == ["pooling_called_separating", "table_entry_changed", "prior_swapped", "strategies_misnumbered",
                                           "prior_not_a_distribution", "separating_claimed_equilibrium", "informative_called_babbling"]
    assert not {p[0] for p in CHK.PLANTED} & set(ENTRIES)
    for name, _how, want, (stem, changes) in CHK.PLANTED:
        side, cert = CHK.altered(ENTRIES[stem], changes)
        assert str(CHK.recheck(side, cert)).startswith(want + ":"), name
        write(cert, tmp_path / f"{name}.json")
    # why this script is needed: the re-check of the games accepts all of these certificates but one
    r = run(ROOT / "python" / "check_games.py", *sorted(tmp_path.glob("*.json")))
    assert re.findall(r"^FAIL (\w+)", r.stdout, re.M) == ["separating_claimed_equilibrium"], r.stdout + r.stderr


def test_the_tables_of_the_planted_entries_are_what_their_names_say() -> None:
    def table(prior: tuple[Fraction, Fraction], order: list[int]) -> list[str]:
        f = [CHK.STRATEGIES[k] for k in order]
        return [str(CHK.expected(prior, CHK.act_is_state, x, y)) for x, y in product(f, f)]
    third = Fraction(1, 3)
    want = {"prior_swapped": table((third, 2 * third), [0, 1, 2, 3]), "strategies_misnumbered": table((2 * third, third), [0, 2, 1, 3]),
            "prior_not_a_distribution": table((2 * third, 2 * third), [0, 1, 2, 3]), "table_entry_changed": [*MATCH[:5], "5/6", *MATCH[6:]],
            "informative_called_babbling": MATCH}
    assert {name: rows[0].split() for name, _, _, (_, ch) in CHK.PLANTED if (rows := ch.get("u"))} == want
    assert all(rows[0] == rows[1] for *_, (_, ch) in CHK.PLANTED if (rows := ch.get("u")))
    assert table((2 * third, third), [0, 1, 2, 3]) == MATCH


SWAPPED = [" ".join(str(1 - Fraction(x)) if x in ("1/3", "2/3") else x for x in MATCH)] * 2
CODES = ["1/2" if k in (5, 10) else "0" for k in range(16)]        # half the time the truthful code, half the time its mirror
FALSE = [
    ("another prior", "common_pooling_equilibrium", {"prior": ["1/3", "2/3"], "u": SWAPPED}, "prior_mismatch: 1/3, 2/3, and the game common has"),
    ("negative prior", "common_pooling_equilibrium", {"prior": ["4/3", "-1/3"]}, "prior_invalid"),
    ("table of the other game", "conflict_pooling_equilibrium", {"game": "common", "link": f"{CHK.NAMESPACE}.common_table"}, "table_mismatch: player 0"),
    ("theorem of the other game", "conflict_pooling_equilibrium", {"link": f"{CHK.NAMESPACE}.common_table"}, "link_mismatch"),
    ("unknown game", "conflict_pooling_equilibrium", {"game": "third"}, "kind_mismatch"),
    ("other sizes", "common_pooling_equilibrium", {"s": [16, 1]}, "table_mismatch: sizes"),
    ("one box side", "conflict_separating_refuted", {"hi": [" ".join(MATCH)] * 2}, "table_mismatch: player 0"),
    ("another kind", "common_pooling_equilibrium", {"spec_id": "Q.game_pareto_efficient"}, "kind_mismatch"),
    ("another verdict", "common_pooling_equilibrium", {"expected_verdict": "no_equilibrium"}, "verdict_mismatch"),
    ("refusal expected", "common_pooling_equilibrium", {"expected": "REJECT"}, "verdict_mismatch"),
    ("mirror called pooling", "common_separating_equilibrium", {"p": [2, 2], "sender": "pooling"}, "label_mismatch"),
    ("unknown word", "common_separating_equilibrium", {"sender": "honest"}, "label_mismatch"),
    ("codes told apart by the answer", "conflict_babbling_correlated",
     {"game": "common", "link": f"{CHK.NAMESPACE}.common_table", "u": [" ".join(MATCH)] * 2, "pi": CODES}, "message_informative"),
    ("payoffs", "common_pooling_equilibrium", {"claim": "it pays (2/3, 1/3)"}, "payoff_mismatch"),
    ("no payoffs", "common_pooling_equilibrium", {"claim": "a pure equilibrium"}, "payoff_mismatch"),
    ("payoff of the change", "conflict_separating_refuted", {"claim": "it pays (2/3, 1), and by always sending message 0 the sender would get 2/3"},
     "payoff_mismatch: by always"),
    ("not efficient", "common_separating_efficient", {"p": [0, 0], "sender": "pooling"}, "not_efficient"),
    ("not dominated by it", "common_pooling_dominated", {"q": [3, 0]}, "not_dominated"),
    ("equilibrium refuted", "conflict_separating_refuted", {"p": [0, 0], "sender": "pooling"}, "is_an_equilibrium"),
    ("mixture that a player leaves", "conflict_babbling_mixed", {"sigma": [["1/2", "0", "0", "1/2"], ["0", "0", "0", "1"]]}, "not_an_equilibrium: the receiver"),
    ("draw that a player leaves", "conflict_babbling_correlated", {"pi": ["1/2", *["0"] * 14, "1/2"]}, "not_an_equilibrium"),
    ("no distribution", "conflict_babbling_mixed", {"sigma": [["1/2", "0", "0", "1/3"], ["1", "0", "0", "0"]]}, "malformed: ValueError: not a dist"),
    ("negative mass", "conflict_babbling_correlated", {"pi": ["3/2", "-1/2", *["0"] * 14]}, "malformed: ValueError: not a dist"),
    ("negative strategy", "common_pooling_equilibrium", {"p": [0, -4]}, "malformed: ValueError: not a pair"),
    ("no strategy", "common_pooling_equilibrium", {"p": [0, 4]}, "malformed: ValueError: not a pair"),
    ("unknown theorem", "pooling_exists", {"decl": f"{CHK.NAMESPACE}.pooling_always"}, "theorem_unknown"),
    ("theorem elsewhere", "pooling_exists", {"module": "lean/Custodes/Games/Normal.lean"}, "theorem_unknown"),
    ("other theorem's verdict", "pooling_exists", {"expected_verdict": "answered_alike"}, "verdict_mismatch"),
]


@pytest.mark.parametrize("stem,changes,why", [f[1:] for f in FALSE], ids=[f[0] for f in FALSE])
def test_a_false_entry_is_refused(stem: str, changes: dict[str, object], why: str) -> None:
    assert str(CHK.recheck(*CHK.altered(ENTRIES[stem], changes))).startswith(why)


ALWAYS_0, TRUTHFUL = [["1", "0", "0", "0"]] * 2, [["0", "1", "0", "0"]] * 2
# (label, certificate, changes of its data, changes of its sidecar, a key that its kind does not have, the reason without that
# key). The entry is false of the profile `p`, which is what its kind speaks of, and true of what the added key says.
HIDDEN: list[tuple[str, str, dict[str, object], dict[str, str], tuple[str, object], str]] = [
    ("truthful code called pooling", "common_separating_equilibrium", {}, {"sender": "pooling", "claim": "it pays (2/3, 2/3)"},
     ("sigma", ALWAYS_0), "label_mismatch"),
    ("pooling called separating", "common_pooling_equilibrium", {}, {"sender": "separating", "claim": "it pays (1, 1)"},
     ("pi", ["1" if k == 5 else "0" for k in range(16)]), "label_mismatch"),
    ("no equilibrium of the common game", "common_pooling_equilibrium", {"p": [0, 3]}, {}, ("sigma", ALWAYS_0), "not_an_equilibrium"),
    ("no equilibrium of the conflict game", "conflict_pooling_equilibrium", {"p": [0, 2]}, {}, ("sigma", ALWAYS_0), "not_an_equilibrium"),
    ("equilibrium refuted", "conflict_separating_refuted", {"p": [0, 0]}, {}, ("sigma", TRUTHFUL), "label_mismatch"),
    ("not efficient", "common_separating_efficient", {"p": [2, 1]}, {}, ("sigma", TRUTHFUL), "not_efficient"),
]


@pytest.mark.parametrize("stem,data,side,extra,hidden", [h[1:] for h in HIDDEN], ids=[h[0] for h in HIDDEN])
def test_a_key_of_another_kind_hides_nothing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stem: str, data: dict[str, object],
                                             side: dict[str, str], extra: tuple[str, object], hidden: str) -> None:
    before, cert = ENTRIES[stem]
    says = {**before, **side}
    assert str(CHK.recheck(says, {**cert, "data": {**cert["data"], **data}})).startswith(f"{hidden}: ")
    entry = says, {**cert, "data": {**cert["data"], **data, extra[0]: extra[1]}}
    assert str(CHK.recheck(*entry)).startswith("keys_mismatch: ")
    monkeypatch.setattr(CHK, "corpus", lambda: {**ENTRIES, stem: entry})      # the whole script with this entry in the corpus
    monkeypatch.setattr(CHK, "npass", 0)
    monkeypatch.setattr(CHK, "nfail", 0)
    with pytest.raises(SystemExit) as end:
        CHK.main()
    assert end.value.code == 1 and f"FAIL {stem}: keys_mismatch: " in capsys.readouterr().out


def test_a_certificate_holds_the_data_of_its_kind_and_nothing_else() -> None:
    """For all nine: one key too many, one too few, and a key of another kind in the place of one of its own."""
    value: dict[str, Any] = {k: v for _, cert in ENTRIES.values() if cert is not None for k, v in cert["data"].items()} | {"eps": "0"}
    assert set(value) == {"s", "u", "lo", "hi", "p", "q", "sigma", "pi", "eps"}
    for stem in STATED:
        side, cert = ENTRIES[stem]
        own = set(cert["data"])
        for keys in [own ^ {k} for k in value] + [own - {a} | {b} for a in own for b in set(value) - own]:
            why = CHK.recheck(side, {**cert, "data": {k: cert["data"].get(k, value[k]) for k in keys}})
            assert str(why).startswith("keys_mismatch: "), (stem, sorted(keys), why)


@pytest.mark.parametrize("game", ["common", "conflict"])
def test_every_pair_of_strategies_is_decided_as_the_lists_say(game: str) -> None:
    """All 16 pairs as an equilibrium, as no equilibrium and as an efficient outcome, with either word for the sender."""
    u = [[Fraction(x) for x in t] for t in TABLES[game]]
    for (x, y), word in product(product(range(4), repeat=2), ("separating", "pooling")):
        a, b = u[0][4 * x + y], u[1][4 * x + y]
        best = u[0][y]      # what strategy 0, always message 0, gives against the same receiver
        efficient = not any(c >= a and d >= b and (c, d) != (a, b) for c, d in zip(*u, strict=True))
        for stem, holds in ((f"{game}_pooling_equilibrium", (x, y) in EQUILIBRIA[game]), (f"{game}_{'separating' if game == 'common' else 'pooling'}_efficient", efficient),
                            ("conflict_separating_refuted", (x, y) not in EQUILIBRIA[game])):
            claim = f"it pays ({a}, {b}), and by always sending message 0 the sender would get {best}"
            same = {"game": game, "link": f"{CHK.NAMESPACE}.{game}_table", "p": [x, y], "sender": word, "claim": claim}
            tables = {k: [" ".join(t) for t in TABLES[game]] for k in ("u", "lo", "hi") if k in ENTRIES[stem][1]["data"]}
            why = CHK.recheck(*CHK.altered(ENTRIES[stem], {**same, **tables}))
            assert (why is None) == (holds and word == ("separating" if x in (1, 2) else "pooling")), (stem, x, y, word, why)


def test_the_general_theorems_are_tried_on_games_that_can_fail_them() -> None:
    """The grids hold equilibria of the kind the theorem speaks of, and without a hypothesis some of them break it."""
    even, sure = (Fraction(2, 3), Fraction(1, 3)), (Fraction(1), Fraction(0))
    assert [sum(CHK.heard(p, w)[0] for w in ((0, 1, 2), (2, 0, 1), (1, 2, 0))) for p in (even, (Fraction(1, 5), Fraction(4, 5)))] == [450, 450]
    assert CHK.heard(even, (0, 1, 2))[1] == 0
    assert CHK.heard(even, (0, 0, 1))[1] > 0      # a sender who does not mind which of two acts
    assert CHK.heard(sure, (0, 1, 2))[1] > 0      # a state of probability 0


SCRIPT_SABOTAGE = [
    ("message index exchanged", "        act = g[message]\n", "        act = g[1 - message]\n", "FAIL common_separating_equilibrium: table_mismatch"),
    ("prior left out", "        total += p * gain(state, act)\n", "        total += gain(state, act)\n", "FAIL common_pooling_equilibrium: table_mismatch"),
    ("only the sender tested", '    for who, player in enumerate(("sender", "receiver")):\n', '    for who, player in enumerate(("sender",)):\n',
     "FAIL pure equilibria of the common game"),
    ("only the receiver tested", '    for who, player in enumerate(("sender", "receiver")):\n', '    for who, player in [(1, "receiver")]:\n',
     "FAIL planted separating_claimed_equilibrium/truthful_code_in_the_conflict_game: expected not_an_equilibrium, got payoff_mismatch"),
    ("label read from the sidecar", "    if word not in words(law):\n", "    if word not in words(law) | {word}:\n",
     "FAIL planted pooling_called_separating/wrong_word_for_the_sender: expected label_mismatch, got None"),
    ("every message says nothing", "        if said[0] != said[1]:\n", "        if False:\n", "FAIL planted informative_called_babbling/"),
    ("sum of the prior", "    if min(prior) < 0 or sum(prior) != 1:\n", "    if min(prior) < 0:\n", "FAIL planted prior_not_a_distribution/"),
    ("table not compared", "                if entry != (true := expected(prior, game[i], f, g)):\n", "                if entry != (true := entry):\n",
     "FAIL planted table_entry_changed/entry_1_1_is_five_sixths_for_both_players: expected table_mismatch, got None"),
    ("an indifferent sender", "((0, 1, 2), (2, 0, 1), (1, 2, 0))", "((0, 0, 1),)", "FAIL state_free_sender_unheard: answers_differ"),
    ("an impossible state", "(Fraction(1, 5), Fraction(4, 5))", "(Fraction(1), Fraction(0))", "FAIL state_free_sender_unheard: answers_differ"),
    ("one act only", " for act in (0, 1)):\n", " for act in (0,)):\n", "FAIL pooling_exists: no_pooling_equilibrium"),
    ("the other game", 'temptation(PRIOR, GAMES["conflict"], ', 'temptation(PRIOR, GAMES["common"], ', "FAIL conflict_no_separating: separating_equilibrium"),
]


@pytest.mark.parametrize("old,new,seen", [s[1:] for s in SCRIPT_SABOTAGE], ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1
    sab = tmp_path / f"check_signaling_{SBT}_sabotage_tmp.py"
    sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
    r = run(sab)
    assert r.returncode == 1 and seen in r.stdout, r.stdout[-800:] + r.stderr[-800:]


def refuted(tmp_path: Path) -> Path:
    """The certificate of the pooling equilibrium with the truthful code and its reading put in its place."""
    cert = json.loads((CORPUS / "conflict_pooling_equilibrium.json").read_text(encoding="utf-8"))
    cert["data"]["p"] = [1, 1]
    return write(cert, tmp_path / "truthful_code.json")


def test_the_refuted_copy_is_a_well_formed_certificate(tmp_path: Path) -> None:
    """The kernel test below needs this: a copy that the schema refuses never reaches Lean."""
    cert, shipped = (json.loads(p.read_text(encoding="utf-8")) for p in (refuted(tmp_path), CORPUS / "conflict_pooling_equilibrium.json"))
    schema.validate(cert)
    assert {k for k in shipped["data"] if shipped["data"][k] != cert["data"][k]} == {"p"} and set(cert) == set(shipped)


def test_the_shared_routes_accept_the_nine_and_refuse_the_truthful_code(tmp_path: Path) -> None:
    nine, bad = sorted(CORPUS.glob("*.json")), refuted(tmp_path)
    games, z3 = ROOT / "python" / "check_games.py", ROOT / "tools" / "independent" / "z3_certs.py"
    r = run(games, *nine)
    assert r.returncode == 0 and "FAIL=0" in r.stdout, r.stdout + r.stderr
    r = run(games, bad)
    assert r.returncode == 1 and "FAIL truthful_code: no profitable unilateral deviation from p" in r.stdout, r.stdout + r.stderr
    r = run(z3, *(x for f in nine for x in ("--cert", f)))
    assert r.returncode == 0 and "PASS=9 FAIL=0" in r.stdout, r.stdout + r.stderr
    r = run(z3, "--cert", bad)
    assert r.returncode == 1 and "sat: a profitable deviation exists" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- the statements are pinned

def stated_names(lines: list[str]) -> list[str]:
    """The declarations of these commands by name; an instance has none and counts as `instance`."""
    return [m[1] or "instance" for x in lines if (m := re.match(r"(?:theorem|def|abbrev|structure) ([\w.]+)|instance ", x))]


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert "namespace Custodes.Games.Signaling" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    lines = [x.replace("Custodes.Games.Signaling.", "", 1).split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert len(text) == 33 and text.count("instance") == 3 and len(set(text)) == 31
    assert set(text) - {"instance"} <= lean <= {name for kind, name in lines if kind == "explicit"}
    made = {name for name in lean - set(text) if not name.startswith("Game.")}      # Lean names the instances itself
    assert made == {"instDecidableIsEquilibrium", "instDecidableSeparating", "instDecidablePooling"}
    bare = {name for kind, name in lines if kind == "def"} - {name for kind, name in lines if kind == "equation"}
    assert bare == {"Game.noConfusion", "Game.noConfusionType", "Game.mk.noConfusion", "Game.recOn"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declaration whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts the
# module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("not Pooling", "Separating", [
        ("(f : Fin w → Fin 2) : Prop := Function.Injective f", "(f : Fin w → Fin 2) : Prop := ¬ ∀ ω ω', f ω = f ω'"),
        ("fun e => absurd (hs e) (by decide)", "fun e => hs (Fin.forall_fin_two.2 ⟨Fin.forall_fin_two.2 ⟨rfl, e⟩, Fin.forall_fin_two.2 ⟨e.symm, rfl⟩⟩)")]),
    ("message 0 only", "pooling_always", [("(m : Fin 2) (a : Fin k)\n", "(m : Fin 2) (_h : m = 0) (a : Fin k)\n"),
                                          ("pooling_always G 0 a fun", "pooling_always G 0 rfl a fun")]),
    ("two states only", "pooling_exists", [("[NeZero k] (G : Game w k)", "[NeZero k] (G : Game 2 k)")]),
    ("acts in order", "state_free_sender_unheard", [("(hinj : Function.Injective c)", "(hinj : StrictMono c)"), ("hne (hinj e)", "hne (hinj.injective e)")]),
    ("numbers used twice", "strat_bijective", [("Function.Bijective strat", "Function.Surjective strat"), ("strat_bijective.2 f'", "strat_bijective f'"),
                                               ("strat_bijective.2 g'", "strat_bijective g'")]),
    ("one direction for a word", "labels", [("(Separating (strat x) ↔", "(Separating (strat x) →")]),
    ("only a distribution", "nash_iff_equilibrium", [("(G : Game 2 2) (p : Profile 2 S4) :", "(G : Game 2 2) (p : Profile 2 S4) (_h : IsDist G.prior) :")]),
    ("one of the priors", "prior_isDist", [("IsDist common.prior ∧", "IsDist common.prior ∨")]),
    ("the sender's table only", "common_table", [
        ("![matchTbl, matchTbl] = tableOf common := by\n  funext i p; revert i p;", "![matchTbl, matchTbl] 0 = tableOf common 0 := by\n  funext p; revert p;")]),
    ("the receiver's table only", "conflict_table", [
        ("![act0Tbl, matchTbl] = tableOf conflict := by\n  funext i p; revert i p;", "![act0Tbl, matchTbl] 1 = tableOf conflict 1 := by\n  funext p; revert p;")]),
    ("no other equilibrium", "common_equilibria", [("IsEquilibrium common (strat x) (strat y) ↔", "IsEquilibrium common (strat x) (strat y) →")]),
    ("two strategies only", "conflict_equilibria", [("conflict_equilibria : ∀ x y : Fin 4, IsEquilibrium", "conflict_equilibria : ∀ x y : Fin 4, x < 2 → IsEquilibrium"),
                                                    ("(strat y) ↔\n    (x, y) ∈ ([(0, 0), (0, 1), (3, 0)", "(strat y) → (x < 2 ∧ y < 2) ∧\n    (x, y) ∈ ([(0, 0), (0, 1), (3, 0)")]),
    ("one pair only", "conflict_no_separating", [("∀ f g : Fin 2 → Fin 2, IsEquilibrium conflict f g → ¬ Separating f",
                                                  "IsEquilibrium conflict (strat 1) (strat 1) → ¬ Separating (strat 1)")]),
    ("at most", "deception_gain", [("conflict.ev 0 (strat 0) (strat 1) = 1", "conflict.ev 0 (strat 0) (strat 1) ≤ 1")]),
    ("at most half", "babbling_says_nothing", [("sends babble ω m = 1/2", "sends babble ω m ≤ 1/2")]),
    ("state 0 only", "truthful_says_all", [("∀ ω m, sends (dirac 1) ω m = if ω = m", "∀ m, sends (dirac 1) 0 m = if 0 = m")]),
    ("only a mixture", "babbling_equilibrium", [
        ("IsMixedNash (ru (tableOf conflict)) (rσ (mixedOfLists S4 ![[1/2, 0, 0, 1/2], [1, 0, 0, 0]])) :=\n  mixedNash_sound (by decide +kernel)",
         "IsMixed (rσ (mixedOfLists S4 ![[1/2, 0, 0, 1/2], [1, 0, 0, 0]])) :=\n  (mixedNash_sound (u := tableOf conflict) (by decide +kernel)).1")]),
]
# (old, new, the declaration): a definition or a number changed, or a hypothesis that the proof needs
CHANGED = [
    ("  prior : Fin w → ℚ\n", "  prior : Fin w → ℕ\n", "Game"),
    ("G.prior ω * G.v i ω (g (f ω))", "G.v i ω (g (f ω))", "Game.ev"),
    (" ∧ ∀ g' : Fin 2 → Fin k, G.ev 1 f g' ≤ G.ev 1 f g\n", "\n", "IsEquilibrium"),
    ("Prop := ∀ ω ω', f ω = f ω'", "Prop := ∃ ω ω', f ω = f ω'", "Pooling"),
    ("![0, 1], ![1, 0]", "![1, 0], ![0, 1]", "strat"),
    ("ℕ := ![4, 4]", "ℕ := ![4, 2]", "S4"),
    ("G.ev i (strat (p 0)) (strat (p 1))\n", "G.ev i (strat (p 1)) (strat (p 0))\n", "tableOf"),
    ("⟨![2/3, 1/3], fun _", "⟨![1/2, 1/2], fun _", "common"),
    ("(if a = 0 then 1 else 0)", "(if ω = a then 1 else 0)", "conflict"),
    ("[2/3, 2/3, 1/3, 1/3, 2/3, 1,", "[2/3, 2/3, 1/3, 1/3, 2/3, 5/6,", "matchTbl"),
    ("[1, 1, 0, 0, 1, 2/3,", "[1, 1, 0, 0, 1, 1/3,", "act0Tbl"),
    ("if strat x ω = m then σ x", "if strat x m = ω then σ x", "sends"),
    ("ℚ := ![1/2, 0, 0, 1/2]", "ℚ := ![0, 1/2, 1/2, 0]", "babble"),
    ("(hp : ∀ ω, 0 < G.prior ω)", "(hp : ∀ ω, 0 ≤ G.prior ω)", "state_free_sender_unheard"),
    (" (hs : Separating f) : g 0 = g 1", " : g 0 = g 1", "state_free_sender_unheard"),
    ("(2, 2), (3, 0)]", "(3, 0)]", "common_equilibria"),
    ("(3, 0), (3, 2)]", "(3, 0)]", "conflict_equilibria"),
    ("(strat 1) (strat 1) = 2/3 ∧", "(strat 1) (strat 1) = 1/3 ∧", "deception_gain"),
]


def test_the_two_tables_change_every_declaration() -> None:
    assert {n for _, n, _ in WEAKENED} | {n for _, _, n in CHANGED} | {"instance"} == set(stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("name,changes", [w[1:] for w in WEAKENED] + [(n, [(old, new)]) for old, new, n in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(name: str, changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the module compiles

def print_statements() -> str:
    """The shared text that prints every declaration, without the equations that Lean 4.35.0 refuses to derive: those of some
    helpers it makes for the structure `Game` itself. Their type and value are printed like the others, and
    `test_the_two_pins_name_the_same_declarations` fixes which they are."""
    line = "    if c matches .defnInfo _ && !n.isInternalDetail then\n"
    shared = str(PIN.PRINT_STATEMENTS)
    assert shared.count(line) == 1
    return shared.replace(line, line.replace(" then", " && (← getEnv).areRealizationsEnabledForConst n then"))


def by_lean(source: str, tmp_path: Path, more: str = "") -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) with `more` behind it. Returns Lean's exit code,
    the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    copy = tmp_path / "SignalingCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms Custodes.Games.Signaling.{n}" for n in names) + (more or print_statements()), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.Games\.Signaling\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(r"'Custodes\.Games\.Signaling\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) == 16, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = by_lean(PIN.lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """One proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = by_lean(PIN.swapped(("  ⟨fun _ => le_rfl, fun g' => ha (g' m)⟩\n", "  sorry\n")), tmp_path)
    assert rc == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"pooling_always", "pooling_exists"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = by_lean(src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = {n for _, n, _ in WEAKENED}
    # `X._proof_1` and the like are parts of the declaration X
    gone = {x.split()[1].removeprefix("Custodes.Games.Signaling.").split("._")[0] for x in PIN.pinned(ELABORATED_PIN) if x not in stated}
    assert gone == {*names, "instDecidableSeparating"}, out
    assert set(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# The hypotheses of `state_free_sender_unheard` can be met, and without either of two of them the conclusion fails: a receiver
# who always gets 0 and answers act 1; a state of probability 0; a sender who does not mind which act.
HYPOTHESES = """
namespace Custodes.Games.Signaling
def deaf : Game 2 2 := ⟨![2/3, 1/3], fun i _ a => if i = 0 then ![0, 1] a else 0⟩
theorem met : (∀ ω a, deaf.v 0 ω a = (![0, 1] : Fin 2 → ℚ) a) ∧ Function.Injective (![0, 1] : Fin 2 → ℚ) ∧
    (∀ ω, 0 < deaf.prior ω) ∧ IsEquilibrium deaf ![0, 1] ![1, 1] ∧ Separating ![0, 1] := by decide +kernel
def sure : Game 2 2 := ⟨![1, 0], fun _ _ a => ![0, 1] a⟩
theorem impossible_state : (∀ ω, 0 ≤ sure.prior ω) ∧ IsEquilibrium sure ![0, 1] ![1, 0] ∧ Separating ![0, 1] := by decide +kernel
def easy : Game 2 2 := ⟨![2/3, 1/3], fun i ω a => if i = 0 then 0 else (if ω = a then 1 else 0)⟩
theorem indifferent : (∀ ω, 0 < easy.prior ω) ∧ IsEquilibrium easy ![0, 1] ![0, 1] ∧ Separating ![0, 1] := by decide +kernel
example : IsPureNash (tableOf conflict) (mkProfile S4 ![1, 1] (by decide)) := by decide +kernel
end Custodes.Games.Signaling
"""


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_hypotheses_can_be_met_and_are_needed(tmp_path: Path) -> None:
    """The last line of HYPOTHESES is false and is the only one that Lean refuses."""
    source = PIN.lean_text()
    rc, _, _, out = by_lean(source, tmp_path, HYPOTHESES)
    errors = [int(x) for x in re.findall(r"SignalingCopy\.lean:(\d+):\d+: error", out)]
    text = (tmp_path / "SignalingCopy.lean").read_text(encoding="utf-8").splitlines()
    assert rc == 1 and len(errors) == 1 and text[errors[0] - 1].startswith("example : IsPureNash"), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_refuses_the_truthful_code(tmp_path: Path) -> None:
    r = run("-m", "custodes_cert.run", refuted(tmp_path))
    assert r.returncode == 1 and "REJECT" in r.stdout, r.stdout + r.stderr
