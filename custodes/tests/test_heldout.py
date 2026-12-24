"""Shortest walks, perfect equilibria and the prisoner's dilemma played twice (v0.1.9 step 4b): the corpus python/corpus/heldout
with its generator, the independent re-check python/check_heldout.py with its planted false entries, and the statements of three
Lean modules. The fast tests read the modules only as text. The lean_kernel tests at the end compile them, read the axioms of
every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by
path. Each pin file holds the three modules one after the other. A change of a statement or a definition changes both files in
the same commit. If only a line with a hash differs in the text pin, a proof changed: read the diff of the module before the new
hash goes into the pin."""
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
SCRIPT, GENERATOR = ROOT / "python" / "check_heldout.py", ROOT / "python" / "gen_heldout_corpus.py"
CORPUS = ROOT / "python" / "corpus" / "heldout"
LEAN = ROOT / "lean" / "Custodes"
PINS = Path(__file__).resolve().parent / "fixtures" / "heldout"
SOURCE_PIN, ELABORATED_PIN = PINS / "source_statements.txt", PINS / "elaborated_statements.txt"
# module: its file, its namespace, the number of its theorems
MODULES = {"ShortestPath": ("Optimization/ShortestPath.lean", "Custodes.LP.ShortestPath", 9),
           "Repeated": ("Games/Repeated.lean", "Custodes.Games.Repeated", 9),
           "Perfect": ("Games/Perfect.lean", "Custodes.Games.Perfect", 17)}


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_heldout_under_test")
GEN = load(GENERATOR, "gen_heldout_corpus_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_heldout")
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib
ENTRIES = CHK.corpus()


def swapped(module: str, *pairs: tuple[str, str]) -> str:
    """The text of the module, with these parts replaced; the shared reader is pointed at it first."""
    setattr(PIN, "LEAN", LEAN / MODULES[module][0])
    return str(PIN.swapped(*pairs))


def write(cert: dict[str, Any], path: Path) -> Path:
    """An altered certificate gets the hash of its present content, so that a refusal is about the graph or the game."""
    path.write_text(json.dumps(schema.make(cert["spec_id"], cert["field"], cert["data"])), encoding="utf-8")
    return path


def run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the corpus

# Written by hand from the work order of the step. Rows: the plan of player 0; columns: the plan of player 1.
MINE = "66333300 66335511 88443300 88445511 85854141 85856262".replace("", " ").split() + "10 6 10 6 4 1 4 1 10 6 10 6 6 2 6 2".split()
OTHER = ("6 6 8 8 8 8 10 10 6 6 8 8 5 5 6 6 3 3 4 4 8 8 10 10 3 3 4 4 5 5 6 6 3 5 3 5 4 6 4 6 3 5 3 5 1 2 1 2 0 1 0 1 4 6 4 6 "
         "0 1 0 1 1 2 1 2").split()
TWICE, ONE_FIRST = [MINE, OTHER], [["1", "0", "0", "0"]] * 2
STEPS = [["1", "0", "0"], ["0", "1", "0"], ["-1", "1", "0"], ["-1", "0", "1"], ["0", "-1", "1"]]
STATED: dict[str, tuple[str, dict[str, object]]] = {
    "shortest_path_optimal": ("Q.lp_optimal", {"A": STEPS, "b": ["1", "4", "2", "6", "3"], "c": ["0", "0", "1"], "x": ["1", "3", "6"],
                                               "y": ["1", "0", "1", "0", "1"], "v": "6"}),
    "shortest_path_unreachable": ("Q.lp_unbounded", {"A": STEPS[:3], "b": ["1", "4", "2"], "c": ["0", "0", "1"], "x": ["0", "0", "0"],
                                                     "r": ["0", "0", "1"]}),
    "repeated_defect_equilibrium": ("Q.game_pure_nash", {"s": [8, 8], "u": TWICE, "p": [7, 7]}),
    "repeated_defect_dominated": ("Q.game_pareto_dominated", {"s": [8, 8], "u": TWICE, "p": [7, 7], "q": [0, 0]}),
    "repeated_copy_refuted": ("Q.game_interval_reject", {"s": [8, 8], "lo": TWICE, "hi": TWICE, "p": [1, 1]}),
    "both_second_equilibrium": ("Q.game_pure_nash", {"s": [2, 2], "u": ONE_FIRST, "p": [1, 1]})}
DECLS = {"shortest_walk": "Custodes.LP.ShortestPath.shortest", "both_first_perfect": "Custodes.Games.Perfect.perfect_both_first",
         "both_second_not_perfect": "Custodes.Games.Perfect.not_perfect_both_second",
         "support_not_enough": "Custodes.Games.Perfect.support_is_not_enough", "full_strategies": "Custodes.Games.Repeated.full_equilibrium"}
SCOPE = ("This is about the stated numbers only: a textbook or constructed instance, no result of any paper and no statement about "
         "people. It covers a general kind of claim for documents that are not yet read. ")
# of the eleven sidecars, one after the other in the order of their names. If only this differs, a sentence of a sidecar
# changed: read the diff of the sidecars before the new hash is written here
SIDECARS = "0326ec9011b54b1ce025308b2fdc31bee2ffe70060016e9d496dc7875b998a61"


def test_the_corpus_holds_the_stated_entries_and_nothing_else() -> None:
    assert {name for name, (_, cert) in ENTRIES.items() if cert is not None} == set(STATED)
    assert {name: side["decl"] for name, (side, cert) in ENTRIES.items() if cert is None} == DECLS
    assert len(list(CORPUS.iterdir())) == 6 + 11
    for name, (kind, data) in STATED.items():
        side, cert = ENTRIES[name]
        assert cert["spec_id"] == side["spec_id"] == kind and cert["data"] == data, name
    assert hashlib.sha256(b"".join(p.read_bytes() for p in sorted(CORPUS.glob("*.meta.toml")))).hexdigest() == SIDECARS


def test_every_sidecar_has_its_scope_and_names_what_stands_in_a_module() -> None:
    texts = {f"lean/Custodes/{file}": (space, swapped(name)) for name, (file, space, _) in MODULES.items()}
    for name, (side, cert) in ENTRIES.items():
        assert side["scope"].startswith(SCOPE) and len(side["scope"]) > len(SCOPE), name
        selten = side.get("family") == "games_perfect"
        assert side["citation_status"] == ("unvalidated" if selten else "constructed") and ("R. Selten" in side["source"]) == selten, name
        assert side["source"].startswith("constructed"), name
        space, _, word = str(side["link" if cert else "decl"]).rpartition(".")
        module = next(m for m, (s, _) in texts.items() if s == space)
        assert re.search(rf"\n(?:theorem|def) {word} ", texts[module][1]) and side.get("module", module) == module, name


# ------------------------------------------------------------------------------------------- the generator

def test_the_generator_finds_its_files_on_disk() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"11 fixtures checked in {CORPUS}\n", r.stdout + r.stderr


STALE = [
    ("length in a claim", "shortest_walk.meta.toml", "with length 6", "with length 5"),
    ("edge", "shortest_path_optimal.meta.toml", '"1 3 6"', '"1 3 5"'),
    ("belief", "support_not_enough.meta.toml", "4/15", "3/15"),
    ("certificate", "repeated_defect_equilibrium.json", '"10"', '"11"'),
    ("graph", "ShortestPath.lean", "![(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 3)]", "![(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 2)]"),
    ("cut", "ShortestPath.lean", "def cut : Edges 3 3 := ![(0, 1, 1)", "def cut : Edges 3 3 := ![(0, 1, 2)"),
    ("program", "ShortestPath.lean", "-1, 0, 1; 0, -1, 1]", "-1, 0, 1; 0, 1, 1]"),
    ("program of the cut graph", "ShortestPath.lean", "cost cut = ![1, 4, 2]", "cost cut = ![1, 4, 3]"),
    ("walk", "ShortestPath.lean", "theorem shortest : IsWalk graph 0 [0, 2, 4] 3", "theorem shortest : IsWalk graph 0 [1, 4] 3"),
    ("flow", "ShortestPath.lean", "(y := ![1, 0, 1, 0, 1])", "(y := ![1, 0, 1, 1, 0])"),
    ("ray", "ShortestPath.lean", "(r := ![0, 0, 1])", "(r := ![0, 0, 2])"),
    ("one round", "Repeated.lean", "![![3, 0], ![5, 1]]", "![![3, 0], ![4, 1]]"),
    ("t0", "Repeated.lean", "[6, 6, 3, 3, 3, 3, 0, 0,", "[6, 6, 3, 3, 3, 3, 0, 1,"),
    ("t1", "Repeated.lean", "1, 2, 1, 2]\n", "1, 2, 1, 1]\n"),
    ("the wrong table", "Repeated.lean", "dropped 1 1 7 = 10", "dropped 1 1 7 = 9"),
    ("both", "Perfect.lean", "![[1, 0, 0, 0], [1, 0, 0, 0]]", "![[1, 0, 0, 0], [1, 0, 0, 1]]"),
    ("profile", "Perfect.lean", "mixedOfLists S2 ![[0, 1], [0, 1]]", "mixedOfLists S2 ![[0, 1], [1, 0]]"),
    ("chances", "Perfect.lean", "S2 ![[1/2, 1/2], [1/2, 1/2]]", "S2 ![[1/2, 1/2], [1/3, 2/3]]"),
    ("row game", "Perfect.lean", "4, 1, 3, 3, 1]", "4, 1, 3, 3, 2]"),
    ("mixture", "Perfect.lean", "S3 ![[1/2, 1/2, 0], [0, 0, 1]]", "S3 ![[1/2, 1/2, 0], [0, 1, 0]]"),
    ("belief of the theorem", "Perfect.lean", "S3 [1/30, 4/15,", "S3 [1/30, 3/15,"),
    ("dominator", "Perfect.lean", "(![0, 0, 1] : Fin 3 → ℚ)", "(![0, 1, 0] : Fin 3 → ℚ)"),
]


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The generator reads a copy of the corpus and of the three modules."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    for file, *_ in MODULES.values():
        (tmp_path / file).parent.mkdir(exist_ok=True)
        shutil.copy(LEAN / file, tmp_path / file)
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")
    monkeypatch.setattr(GEN, "LEAN", tmp_path)
    return tmp_path


@pytest.mark.parametrize("file,old,new", [s[1:] for s in STALE], ids=[s[0] for s in STALE])
def test_an_altered_number_is_stale(copied: Path, capsys: pytest.CaptureFixture[str], file: str, old: str, new: str) -> None:
    path = copied / MODULES[file[:-5]][0] if file.endswith(".lean") else copied / "corpus" / file
    text = path.read_text(encoding="utf-8")
    assert old in text and GEN.main(["--check"]) == 0
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    capsys.readouterr()
    assert GEN.main(["--check"]) == 1 and capsys.readouterr().out.startswith(f"STALE {file}\n11 fixtures checked")


def test_a_missing_and_an_extra_file_are_stale(copied: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (copied / "corpus" / "shortest_walk.meta.toml").rename(copied / "corpus" / "a_walk.meta.toml")
    assert GEN.main(["--check"]) == 1
    assert capsys.readouterr().out.startswith("STALE a_walk.meta.toml\nSTALE shortest_walk.meta.toml\n11 ")


@pytest.mark.parametrize("name,stated", [("shortest_path_optimal", {"v": "7"}), ("shortest_path_unreachable", {"r": ["0", "0", "2"]}),
                                         ("repeated_defect_dominated", {"q": [1, 1]})])
def test_a_value_that_is_not_the_stated_one_stops_the_generator(monkeypatch: pytest.MonkeyPatch, name: str, stated: dict[str, object]) -> None:
    monkeypatch.setattr(GEN, "FIXTURES", [fx._replace(stated=stated) if fx.name == name else fx for fx in GEN.FIXTURES])
    with pytest.raises(SystemExit, match=f"{name}: found .* record this as a finding"):
        GEN.render()


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    # certificates with sidecars, their number, eleven entries, the walks of three graphs, the pure equilibria, the table without
    # memory, dominated mixtures in two games, ten false entries
    for _ in range(2):
        r = run(SCRIPT)
        assert r.returncode == 0 and r.stdout == f"PASS={1 + 1 + 11 + 3 + 1 + 1 + 2 + 10} FAIL=0\n", r.stdout + r.stderr


def test_every_planted_entry_is_refused_for_its_named_reason(tmp_path: Path) -> None:
    assert [(p[0], p[2]) for p in CHK.PLANTED] == [
        ("potential_breaks_edge", "edge_broken"), ("edge_reversed", "graph_mismatch"), ("path_too_long", "not_shortest"),
        ("reachable_called_unreachable", "walk_exists"), ("tau_not_a_reply", "not_a_best_reply"), ("tau_with_a_zero", "not_completely_mixed"),
        ("dominator_does_not_dominate", "not_dominating"), ("history_dropped", "table_mismatch"), ("replies_exchanged", "table_mismatch"),
        ("copy_called_equilibrium", "not_an_equilibrium")]
    assert not {p[0] for p in CHK.PLANTED} & set(ENTRIES)
    lp: list[Path] = []
    games: list[Path] = []
    for name, _how, want, (stem, changes) in CHK.PLANTED:
        side, cert = CHK.altered(ENTRIES[stem], changes)
        assert str(CHK.recheck(side, cert)).startswith(want + ":"), name
        if cert is not None:
            (games if cert["spec_id"].startswith("Q.game_") else lp).append(write(cert, tmp_path / f"{name}.json"))
    # why this script is needed: the shared re-checks and Z3 accept three of these certificates, which are true of their own numbers
    z3 = ROOT / "tools" / "independent" / "z3_certs.py"
    for script, files, refused in (("check_lp.py", lp, ["potential_breaks_edge", "reachable_called_unreachable"]),
                                   ("check_games.py", games, ["copy_called_equilibrium"])):
        r = run(ROOT / "python" / script, *files)
        assert r.returncode == 1 and sorted(set(re.findall(r"^FAIL (\w+)", r.stdout, re.M))) == refused, r.stdout + r.stderr
        good = [f for f in files if f.stem not in refused]
        r = run(z3, *(x for f in good for x in ("--cert", f)))
        assert r.returncode == 0 and f"PASS={len(good)} FAIL=0" in r.stdout and len(good) == len(files) - len(refused), r.stdout + r.stderr


def test_the_shared_routes_accept_the_six() -> None:
    lp, games = sorted(CORPUS.glob("shortest_path_*.json")), sorted({*CORPUS.glob("repeated_*.json"), *CORPUS.glob("both_*.json")})
    z3 = [ROOT / "tools" / "independent" / "z3_certs.py", *(x for f in [*lp, *games] for x in ("--cert", f))]
    for args, count in (([ROOT / "python" / "check_lp.py", *lp], "PASS=9 FAIL=0"), ([ROOT / "python" / "check_games.py", *games], "PASS=6 FAIL=0"),
                        (z3, "PASS=6 FAIL=0")):
        r = run(*args)
        assert r.returncode == 0 and count in r.stdout, r.stdout + r.stderr


def test_the_tables_of_the_planted_entries_are_what_their_names_say() -> None:
    """Computed here a second time, with letters: C cooperates, D defects."""
    pays = {"CC": (3, 3), "CD": (0, 5), "DC": (5, 0), "DD": (1, 1)}
    plans = ["".join(x) for x in product("CD", repeat=3)]       # the first act, the answer to C, the answer to D

    def table(order: list[str], memory: bool) -> list[str]:
        def both(p: str, q: str) -> tuple[int, int]:
            one, two = p[0] + q[0], (p[1 + (q[0] == "D")] + q[1 + (p[0] == "D")]) if memory else p[1] + q[1]
            return pays[one][0] + pays[two][0], pays[one][1] + pays[two][1]
        return [" ".join(str(both(p, q)[i]) for p, q in product(order, order)) for i in (0, 1)]
    found = {name: ch["data.u"] for name, _, _, (_, ch) in CHK.PLANTED if "data.u" in ch}
    assert found == {"history_dropped": table(plans, False), "replies_exchanged": table([p[0] + p[2] + p[1] for p in plans], True)}
    assert table(plans, True) == [" ".join(MINE), " ".join(OTHER)]
    assert sum((a, b) != (c, d) for a, b, c, d in zip(MINE, OTHER, *(t.split() for t in table(plans, False)), strict=True)) == 28


SP, UN, DE, DO, CO = "shortest_path_optimal", "shortest_path_unreachable", "repeated_defect_equilibrium", "repeated_defect_dominated", "repeated_copy_refuted"
P1, P2, P3, FU = "both_first_perfect", "both_second_not_perfect", "support_not_enough", "full_strategies"
PERFECT, PATHS = "Custodes.Games.Perfect.", "Custodes.LP.ShortestPath."
FALSE: list[tuple[str, str, dict[str, object], str]] = [
    ("another length", SP, {"edges": ["0 1 1", "0 2 4", "1 2 2", "1 3 6", "2 3 2"]}, "graph_mismatch: these edges"),
    ("edges of the other graph", UN, {"link": f"{PATHS}graph_program"}, "graph_mismatch: these edges"),
    ("nodes that are not there", "shortest_walk", {"edges": ["1/2 4/3 1", "-1/2 5/2 4", "3/2 7/3 2", "4/3 7/2 6", "5/2 10/3 3"]}, "graph_mismatch: these edges"),
    ("edges in another order", SP, {"edges": ["0 2 4", "0 1 1", "1 2 2", "1 3 6", "2 3 3"]}, "graph_mismatch: these edges"),
    ("unknown graph", SP, {"link": f"{PATHS}rows"}, "link_unknown"),
    ("a game for a graph", SP, {"link": f"{PERFECT}both"}, "link_unknown"),
    ("another bound", SP, {"data.b": ["1", "4", "2", "6", "4"]}, "graph_mismatch: row 4"),
    ("another target", SP, {"data.c": ["0", "1", "0"]}, "graph_mismatch: the objective"),
    ("a row less", SP, {"data.A": ["1 0 0"], "data.b": ["1"]}, "malformed: ValueError: not 5 rows"),
    ("negative potential", SP, {"data.x": ["-1", "1", "4"]}, "negative_potential"),
    ("potential too low", SP, {"data.x": ["1", "3", "5"]}, "bound_wrong"),
    ("another value", SP, {"data.v": "7"}, "bound_wrong"),
    ("no flow into the target", SP, {"data.y": ["1", "0", "1", "0", "0"]}, "flow_broken: node 3"),
    ("a flow along a longer walk", SP, {"data.y": ["0", "1", "0", "0", "1"]}, "flow_broken: (0, 1, 0, 0, 1) does not"),
    ("a negative flow of the right cost", SP, {"data.y": ["0", "1", "1", "-1", "2"]}, "flow_broken: (0, 1, 1, -1, 2) does not"),
    ("a flow against the walk", SP, {"data.y": ["0", "0", "0", "1", "0"]}, "flow_broken: node 1 keeps -1"),
    ("a longer walk", SP, {"walk": "0 3"}, "not_shortest: (0, 3) has length 7"),
    ("edges that do not meet", "shortest_walk", {"walk": "1 3"}, "not_a_walk"),
    ("a walk that ends early", "shortest_walk", {"walk": "0 2"}, "not_a_walk"),
    ("an edge that is not there", "shortest_walk", {"walk": "0 2 -1"}, "not_a_walk"),
    ("no ray", UN, {"data.r": ["0", "0", "0"]}, "ray_broken"),
    ("a ray against an edge", UN, {"data.r": ["0", "1", "1"]}, "ray_broken"),
    ("a negative ray", UN, {"data.r": ["-1", "-1", "1"]}, "ray_broken"),
    ("a ray that grows from the start", UN, {"data.r": ["1", "1", "1"]}, "ray_broken"),
    ("no feasible start", UN, {"data.x": ["2", "0", "0"]}, "edge_broken"),
    ("other sizes", DE, {"data.s": [4, 16]}, "table_mismatch: sizes"),
    ("the small game", DE, {"link": f"{PERFECT}both"}, "keys_mismatch"),
    ("one box side", CO, {"data.hi": [" ".join(["6"] * 64)] * 2}, "table_mismatch: player 0 at (0, 2)"),
    ("other plans", DE, {"plans": ["1 1 1", "1 1 0"]}, "plan_mismatch"),
    ("another equilibrium", DE, {"data.p": [3, 3], "plans": ["0 1 1", "0 1 1"]}, "not_an_equilibrium"),
    ("no strategy", DE, {"data.p": [7, 8]}, "malformed: ValueError: not a pair"),
    ("negative strategy", DE, {"data.p": [7, -1]}, "malformed: ValueError: not a pair"),
    ("true for one", DE, {"data.p": [True, 1]}, "malformed: ValueError: not a pair"),
    ("not dominated by itself", DO, {"data.q": [7, 7]}, "not_dominated"),
    ("worse for one", DO, {"data.q": [7, 0]}, "not_dominated"),
    ("worse for player 0", DO, {"data.q": [1, 7]}, "not_dominated: (1, 7) pays (1, 6)"),
    ("equilibrium refuted", CO, {"data.p": [7, 7], "plans": ["1 1 1", "1 1 1"]}, "is_an_equilibrium"),
    ("half of a pair", "both_second_equilibrium", {"data.p": [0, 1]}, "not_an_equilibrium"),
    ("another kind", DE, {"spec_id": "Q.game_pareto_dominated"}, "kind_mismatch"),
    ("another verdict", DE, {"expected_verdict": "only_equilibrium"}, "verdict_mismatch"),
    ("refusal expected", SP, {"expected": "REJECT"}, "verdict_mismatch"),
    ("not perfect called perfect", P2, {"expected_verdict": "perfect"}, "verdict_mismatch"),
    ("unknown theorem", FU, {"decl": "Custodes.Games.Repeated.defection_only"}, "theorem_unknown"),
    ("theorem elsewhere", P1, {"module": "lean/Custodes/Games/Repeated.lean"}, "theorem_unknown"),
    ("another family", "shortest_walk", {"family": "games_perfect"}, "theorem_unknown"),
    ("no distribution", P1, {"tau": ["1/2 1/2", "1/3 1/3"]}, "not_a_distribution"),
    ("negative mass", P1, {"tau": ["3/2 -1/2", "1/2 1/2"]}, "not_a_distribution"),
    ("no equilibrium", P1, {"profile": ["1/2 1/2", "1 0"]}, "not_an_equilibrium: player 0"),
    ("the other player gains", P1, {"profile": ["1 0", "1/2 1/2"]}, "not_an_equilibrium: player 1"),
    ("a chance close to nothing", P1, {"profile": ["0 1", "0 1"], "tau": ["1/1000 999/1000"] * 2}, "not_a_best_reply: player 0"),
    ("unknown game", P1, {"game": "Custodes.Games.Repeated.repeated_table"}, "link_unknown"),
    ("another profile than the theorem's", P1, {"game": f"{PERFECT}rowGame", "profile": ["0 0 1", "0 0 1"], "tau": ["1/3 1/3 1/3"] * 2}, "theorem_mismatch"),
    ("another game than the theorem's", P2, {"game": f"{PERFECT}rowGame", "profile": ["1/2 1/2 0", "0 0 1"], "dominator": "0 0 1"}, "theorem_mismatch"),
    ("dominated by itself", P2, {"dominator": "0 1"}, "not_dominating"),
    ("dominated by a used strategy", P3, {"dominator": "1 0 0"}, "not_dominating"),
    ("a belief with a zero", P3, {"beliefs": ["1 0 0 0 0 0 0 0 0", "1/30 4/15 1/30 1/30 4/15 1/30 1/30 4/15 1/30"]}, "belief_invalid"),
    ("beliefs exchanged", P3, {"beliefs": ["1/30 4/15 1/30 1/30 4/15 1/30 1/30 4/15 1/30", "4/15 1/30 1/30 4/15 1/30 1/30 4/15 1/30 1/30"]},
     "not_undominated: strategy 0"),
    ("one belief for two strategies", P3, {"beliefs": ["1/9 1/9 1/9 1/9 1/9 1/9 1/9 1/9 1/9"]}, "malformed: ValueError: not 2 rows"),
    ("another only equilibrium", FU, {"plans": ["0 0 1", "0 0 1"]}, "other_equilibria"),
    ("two plans for one", FU, {"plans": ["1 1 1", "1 1 0"]}, "other_equilibria"),
]


@pytest.mark.parametrize("stem,changes,why", [f[1:] for f in FALSE], ids=[f[0] for f in FALSE])
def test_a_false_entry_is_refused(stem: str, changes: dict[str, object], why: str) -> None:
    assert str(CHK.recheck(*CHK.altered(ENTRIES[stem], changes))).startswith(why)


@pytest.mark.parametrize("stem", [SP, UN, "shortest_walk"])
def test_an_edge_with_a_fraction_in_place_of_a_node_is_refused(stem: str) -> None:
    """Each number of each edge, moved by a half up and down: a node number is compared as it stands and not cut to a whole one."""
    edges = [str(edge).split() for edge in ENTRIES[stem][0]["edges"]]
    for (k, edge), at, half in product(enumerate(edges), range(3), (Fraction(1, 2), Fraction(-1, 2))):
        moved = " ".join([*edge[:at], str(Fraction(edge[at]) + half), *edge[at + 1:]])
        new = [moved if i == k else " ".join(e) for i, e in enumerate(edges)]
        assert str(CHK.recheck(*CHK.altered(ENTRIES[stem], {"edges": new}))).startswith("graph_mismatch: these edges"), new


# the first two edges exchanged: in the sidecar alone, and in everything that counts edges. The second entry is right in itself, but it
# is not the program that the module calls graph_program
EXCHANGED = ["0 2 4", "0 1 1", "1 2 2", "1 3 6", "2 3 3"]
RENUMBERED: dict[str, object] = {
    "edges": EXCHANGED, "walk": "1 2 4", "data.A": ["0 1 0", "1 0 0", "-1 1 0", "-1 0 1", "0 -1 1"], "data.b": ["4", "1", "2", "6", "3"],
    "data.y": ["0", "1", "1", "0", "1"], "claim": str(ENTRIES[SP][0]["claim"]).replace("by the edges 0, 2, 4", "by the edges 1, 2, 4")}
ORDERED = 'need(rows(side["edges"], len(side["edges"]), 3) == [[Fraction(a), Fraction(b), w] for a, b, w in edges],'
ANY_ORDER = 'need(sorted(rows(side["edges"], len(side["edges"]), 3)) == sorted([Fraction(a), Fraction(b), w] for a, b, w in edges),'
TABLE_READ = "need(all(w >= 0 for *_, w in edges), "


@pytest.mark.parametrize("changes,own", [({"edges": EXCHANGED}, False), (RENUMBERED, True)], ids=["in the sidecar alone", "everywhere"])
def test_edges_in_another_order_are_refused_and_a_script_that_ignores_the_order_is_noticed(tmp_path: Path, changes: dict[str, object], own: bool) -> None:
    entry = CHK.altered(ENTRIES[SP], changes)
    assert str(CHK.recheck(*entry)).startswith("graph_mismatch: these edges")
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(ORDERED) == src.count(TABLE_READ) == 1
    weak = src.replace(ORDERED, ANY_ORDER)
    if own:     # the numbers of the edges are then those of the sidecar
        weak = weak.replace(TABLE_READ, 'edges = [(int(a), int(b), w) for a, b, w in rows(side["edges"], len(side["edges"]), 3)]\n    ' + TABLE_READ)
    sab = tmp_path / f"check_heldout_order_{SBT}_sabotage_tmp.py"
    sab.write_text(sbt.stub(weak, SCRIPT), encoding="utf-8")
    assert load(sab, "check_heldout_any_order").recheck(*entry) is None


@pytest.mark.parametrize("stem", sorted(ENTRIES))
def test_a_claim_is_the_decided_sentence_and_nothing_more(stem: str) -> None:
    claim = str(ENTRIES[stem][0]["claim"])
    others = [f"{claim}, and it is the only one", claim[1:], *(claim[:m.start()] + str((int(m[0]) + 1) % 10) + claim[m.end():] for m in re.finditer(r"\d", claim))]
    others += [str(side["claim"]) for name, (side, _) in ENTRIES.items() if name != stem]
    assert len(others) > 12
    for text in others:
        assert str(CHK.recheck(*CHK.altered(ENTRIES[stem], {"claim": text}))).startswith("claim_mismatch: decided is: "), text


@pytest.mark.parametrize("stem", sorted(ENTRIES))
def test_an_entry_holds_the_keys_of_its_kind_and_nothing_else(stem: str) -> None:
    """One key too many or too few, in the sidecar and in the certificate; the added keys are true of other entries."""
    side, cert = ENTRIES[stem]
    sides = {k: v for s, _ in ENTRIES.values() for k, v in s.items()} | {"note": "x"}
    datas = {k: v for _, c in ENTRIES.values() if c is not None for k, v in c["data"].items()} | {"sigma": ONE_FIRST, "eps": "0"}
    assert set(datas) == {"A", "b", "c", "x", "y", "v", "r", "s", "u", "p", "q", "lo", "hi", "sigma", "eps"} and len(sides) == 21
    for key in sides:
        why = CHK.recheck({k: side.get(k, sides[k]) for k in set(side) ^ {key}}, cert)
        assert str(why).startswith("keys_mismatch: " if key not in side else ("keys_mismatch: ", "malformed: KeyError: ")), (key, why)
    for key in datas if cert else ():
        why = CHK.recheck(side, {**cert, "data": {k: cert["data"].get(k, datas[k]) for k in set(cert["data"]) ^ {key}}})
        assert str(why).startswith("keys_mismatch: "), (key, why)


WITNESSES: list[tuple[str, dict[str, object], tuple[str, str]]] = [
    (P1, {"tau": ["1/3 2/3", "1/5 4/5"]}, ("profile (1/2, 1/2), (1/2, 1/2)", "profile (1/3, 2/3), (1/5, 4/5)")),
    (P2, {"dominator": "1/2 1/2"}, ("mixture (1, 0) earns (1, 0)", "mixture (1/2, 1/2) earns (1/2, 0)")),
    (P3, {"dominator": "1/10 0 9/10"}, ("mixture (0, 0, 1) earns (3, 3, 1)", "mixture (1/10, 0, 9/10) earns (31/10, 27/10, 1)")),
    (P3, {"beliefs": ["1/2 1/20 1/20 1/8 1/40 1/40 1/8 1/20 1/20", "1/30 4/15 1/30 1/30 4/15 1/30 1/30 4/15 1/30"]}, ("no mixture", "no mixture"))]


@pytest.mark.parametrize("stem,witness,words", WITNESSES)
def test_another_true_witness_is_accepted(stem: str, witness: dict[str, object], words: tuple[str, str]) -> None:
    claim = str(ENTRIES[stem][0]["claim"])
    assert claim.count(words[0]) == 1
    assert CHK.recheck(*CHK.altered(ENTRIES[stem], {**witness, "claim": claim.replace(*words)})) is None


@pytest.mark.parametrize("x,y", list(product(range(8), repeat=2)))
def test_every_pair_of_plans_is_decided_as_the_tables_say(x: int, y: int) -> None:
    u = [[int(n) for n in t] for t in TWICE]
    a, b = u[0][8 * x + y], u[1][8 * x + y]
    best = [max(u[0][y::8]), max(u[1][8 * x:8 * x + 8])]
    same = {"data.p": [x, y], "plans": [f"{k // 4} {k // 2 % 2} {k % 2}" for k in (x, y)]}
    # a true entry is refused only for its sentence, and that names the payoffs; a false one before
    true = [str(CHK.recheck(*CHK.altered(ENTRIES[stem], {**same, "claim": ""}))) for stem in (DE, CO, DO)]
    assert true[0].startswith("claim_mismatch: " if best == [a, b] else "not_an_equilibrium: ")
    assert true[1].startswith("is_an_equilibrium: " if best == [a, b] else "claim_mismatch: ")
    assert true[2].startswith("claim_mismatch: " if a <= 6 and b <= 6 and (a, b) != (6, 6) else "not_dominated: ")
    assert all(f"({x}, {y}) " in t and f"pays ({a}, {b})" in t for t in true if t.startswith("claim_mismatch"))
    assert (best == [a, b]) == ((x, y) == (7, 7))


def test_a_negative_length_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The listing of walks is right only without negative lengths, also if a graph is added to the script."""
    monkeypatch.setitem(CHK.GRAPHS, f"{PATHS}shortest", [(0, 3, Fraction(-1))])
    entry = CHK.altered(ENTRIES["shortest_walk"], {"edges": ["0 3 -1"], "walk": "0"})
    assert str(CHK.recheck(*entry)).startswith("negative_length: ")


def test_one_profile_is_not_enough_for_three_players() -> None:
    """What `perfect_of_tau` says of two players fails for three. Player 0 gets 0 for strategy 0, and for strategy 1 the entry
    of `one` at the strategies of the others, who get 0 always. Strategy 0 is a best reply to (0, 0) and to even chances, and to
    no profile in which the others play 1 with chances between 0 and 1/2: there strategy 1 earns q (1 - 2 r) + r (1 - 2 q)."""
    one = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): -2}

    def earns(q: Fraction, r: Fraction) -> Fraction:
        return sum((v * (q if a else 1 - q) * (r if b else 1 - r) for (a, b), v in one.items()), Fraction(0))
    half = Fraction(1, 2)
    assert earns(Fraction(0), Fraction(0)) == 0 == earns(half, half)
    small = [Fraction(k, 40) for k in range(1, 20)]
    assert all(earns(q, r) == q * (1 - 2 * r) + r * (1 - 2 * q) > 0 for q, r in product(small, small))


SCRIPT_SABOTAGE = [
    ("chances of nothing", "need(all(min(part) > 0 for part in tau),", "need(all(min(part) >= 0 for part in tau),",
     "FAIL planted tau_with_a_zero/second_strategies_against_themselves: expected not_completely_mixed, got theorem_mismatch"),
    ("nothing more against any", "for x, y in zip(a, b, strict=True)) and a != b\n", "for x, y in zip(a, b, strict=True))\n",
     "FAIL dominated mixtures and best replies in both: "),
    ("reply to the own act", "c, d = p[1][2 * a + b], q[1][2 * b + a]\n", "c, d = p[1][2 * b + a], q[1][2 * a + b]\n",
     "FAIL repeated_defect_equilibrium: table_mismatch"),
    ("last edge not checked", "    return at == TARGET\n", "    return True\n", "FAIL two ways of finding the walks of "),
    ("edges need not meet", "or edges[k][0] != at:\n", "or False:\n", "FAIL two ways of finding the walks of "),
    ("walks of two edges only", "    for _ in range(NODES):\n", "    for _ in range(NODES - 1):\n", "FAIL shortest_walk: not_shortest"),
    ("potentials not compared", 'need(x[b] - x[a] <= w, f"edge_broken', 'need(True, f"edge_broken',
     "FAIL planted potential_breaks_edge/potentials_1_4_6_with_the_right_value: expected edge_broken, got None"),
    ("program not compared", "need(entries == true and bound == w,", "need(True,", "FAIL planted edge_reversed/"),
    ("walks not listed", "need(not found, ", "need(True, ", "FAIL planted reachable_called_unreachable/"),
    ("table not compared", "need(entry == pay(x, y)[i], ", "need(True, ",
     "FAIL planted history_dropped/second_act_always_answers_cooperation: expected table_mismatch, got None"),
    ("only player 0 tested", "zip(changes(game, x, y), game[1](x, y), strict=True))", "zip(changes(game, x, y)[:1], game[1](x, y)[:1], strict=True))",
     "FAIL pure equilibria of the game played twice: "),
    ("replies not tested", "need(is_best_reply(game, who, parts[who], tau[1 - who]), ", "need(True, ", "FAIL planted tau_not_a_reply/"),
    ("dominance not tested", "need(weakly_dominates(game, mixture, parts[0]), ", "need(True, ", "FAIL planted dominator_does_not_dominate/"),
    ("player 1 counted as player 0", "{p: max(pays[p, q][1] for q in FULL) for p in FULL}", "{p: max(pays[p, q][0] for q in FULL) for p in FULL}",
     "FAIL full_strategies: other_equilibria"),
]


@pytest.mark.parametrize("old,new,seen", [s[1:] for s in SCRIPT_SABOTAGE], ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1
    sab = tmp_path / f"check_heldout_{SBT}_sabotage_tmp.py"
    sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
    r = run(sab)
    assert r.returncode == 1 and seen in r.stdout, r.stdout[-800:] + r.stderr[-800:]


def refuted(tmp_path: Path) -> Path:
    """The certificate of the equilibrium with the plan that cooperates and then copies in its place."""
    cert = json.loads((CORPUS / "repeated_defect_equilibrium.json").read_text(encoding="utf-8"))
    cert["data"]["p"] = [1, 1]
    return write(cert, tmp_path / "copy_plan.json")


def test_the_refuted_copy_is_a_well_formed_certificate(tmp_path: Path) -> None:
    """The kernel test below needs this: a copy that the schema refuses never reaches Lean."""
    cert, shipped = (json.loads(p.read_text(encoding="utf-8")) for p in (refuted(tmp_path), CORPUS / "repeated_defect_equilibrium.json"))
    schema.validate(cert)
    assert {k for k in shipped["data"] if shipped["data"][k] != cert["data"][k]} == {"p"} and set(cert) == set(shipped)


# ------------------------------------------------------------------------------------------- the statements are pinned

def stated_names(lines: list[str]) -> list[str]:
    """The declarations of these commands by name; an instance without one counts as `instance`."""
    return [m[1] or m[2] or "instance" for x in lines if (m := re.match(r"(?:theorem|def|abbrev) ([\w.]+)|instance (\w+)?", x))]


def source_lines(module: str, *pairs: tuple[str, str]) -> list[str]:
    text = swapped(module, *pairs)
    return [*map(str, PIN.source_statements(text)), str(PIN.code_line(text))]


def pinned_part(module: str) -> list[str]:
    """The lines of one module in the text pin, which holds each module from its imports to its hash."""
    lines: list[str] = PIN.pinned(SOURCE_PIN)
    ends = [k + 1 for k, x in enumerate(lines) if x.startswith("sha256 ")]
    parts = [lines[a:b] for a, b in zip([0, *ends], ends, strict=False)]
    assert len(parts) == len(MODULES) and ends[-1] == len(lines)
    return parts[list(MODULES).index(module)]


@pytest.mark.parametrize("module", MODULES)
def test_every_statement_in_the_text_is_the_pinned_one(module: str) -> None:
    now, pin = source_lines(module), pinned_part(module)
    assert f"namespace {MODULES[module][1]}" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


# what Lean makes itself and names, beside the declarations of the text
MADE: dict[str, set[str]] = {"ShortestPath": set(), "Repeated": {"instDecidableIsEq"},
                             "Perfect": {"instDecidableIsCompletelyMixed", "instDecidableIsBestReply", "instDecidableWeaklyDominates"}}
DECLARED = {"ShortestPath": 19, "Repeated": 22, "Perfect": 37}


@pytest.mark.parametrize("module", MODULES)
def test_the_two_pins_name_the_same_declarations(module: str) -> None:
    text, space = stated_names(pinned_part(module)), MODULES[module][1] + "."
    lines = [(x.split()[0], x.split()[1].removeprefix(space)) for x in PIN.pinned(ELABORATED_PIN) if x.split()[1].startswith(space)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert len(text) == DECLARED[module] and text.count("instance") == len(MADE[module]) and len(set(text) - {"instance"}) == len(text) - len(MADE[module])
    assert set(text) - {"instance"} | MADE[module] == lean <= {name for kind, name in lines if kind == "explicit"}
    assert {name for kind, name in lines if kind == "def"} == {name for kind, name in lines if kind == "equation"}


@pytest.mark.parametrize("module", MODULES)
def test_the_text_has_no_open_proof_and_no_quotation_mark(module: str) -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", swapped(module))


NO_LOSS = "(hw : ∀ e, 0 ≤ cost E e) "
SURE = "(hp : ∀ i a, σ i a = 0 ∨ σ i a = 1) "
PURE_PART = "(hp : ∀ a, μ a = 0 ∨ μ a = 1) "


def one_plan(n: int, entries: str) -> str:
    """The proof that this dominator is one strategy, for the size that Lean computes."""
    mu = f"(![{entries}] : Fin {n} → ℚ)"
    return f"(show ∀ a : Fin {n}, {mu} a = 0 ∨ {mu} a = 1 by decide +kernel)"


# (module, label, the declaration whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts
# each module with all of its rows at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, str, str, list[tuple[str, str]]]] = [
    ("ShortestPath", "no negative length", "le_walk", [
        ("(rv (cost E)) x) :\n    ∀ (p", f"(rv (cost E)) x) {NO_LOSS}:\n    ∀ (p"), ("le_walk E hx p _ b h2", "le_walk E hx hw p _ b h2"),
        (":= optimal_sound h\n  have w := le_walk E hx' p", ":= optimal_sound h\n  have w := le_walk E hx' hw p"),
        ("unbounded_sound h ((length E p : ℚ) : ℝ)\n  have w := le_walk E hx' p", "unbounded_sound h ((length E p : ℚ) : ℝ)\n  have w := le_walk E hx' hw p")]),
    ("ShortestPath", "no negative length in an optimal program", "shortest_of_optimal", [
        ("(target t) x y v = true) (p", f"(target t) x y v = true) {NO_LOSS}(p"),
        ("(y := ![1, 0, 1, 0, 1]) (by decide +kernel) p", "(y := ![1, 0, 1, 0, 1]) (by decide +kernel) (by decide +kernel) p")]),
    ("ShortestPath", "no negative length in an unbounded program", "unreachable_of_unbounded", [
        ("(target t) x r = true) (p", f"(target t) x r = true) {NO_LOSS}(p"),
        ("(r := ![0, 0, 1]) (by decide +kernel) p", "(r := ![0, 0, 1]) (by decide +kernel) (by decide +kernel) p")]),
    ("ShortestPath", "target left out", "graph_program", [(" ∧ target (2 : Fin 3) = ![0, 0, 1] :=", " :=")]),
    ("ShortestPath", "lengths left out", "cut_program", [(" ∧ cost cut = ![1, 4, 2] :=", " :=")]),
    ("ShortestPath", "a lower bound", "shortest", [
        ("p 3 → 6 ≤ length graph p", "p 3 → 5 ≤ length graph p"),
        ("fun p hp =>\n    shortest_of_optimal (t := 2)", "fun p hp => le_trans (by norm_num : (5 : ℚ) ≤ 6) <|\n    shortest_of_optimal (t := 2)")]),
    ("ShortestPath", "short walks only", "no_way", [
        ("no_way : ∀ p, ¬ IsWalk cut 0 p 3 := fun p hp", "no_way : ∀ p : List (Fin 3), p.length < 3 → ¬ IsWalk cut 0 p 3 := fun p _ hp")]),
    ("Repeated", "numbers used twice", "plan_bijective", [("Function.Bijective fun x", "Function.Surjective fun x")]),
    ("Repeated", "the table of player 0 only", "repeated_table", [
        ("ofTable S8 ![t0, t1] = fun i p => total i (p 0) (p 1) := by\n  funext i p; revert i p;",
         "ofTable S8 ![t0, t1] 0 = fun p => total 0 (p 0) (p 1) := by\n  funext p; revert p;"),
        ("  rw [repeated_table]\n",
         "  rw [show ofTable S8 ![t0, t1] = fun i p => total i (p 0) (p 1) by funext i p; revert i p; decide +kernel]\n")]),
    ("Repeated", "one direction", "nash_iff", [
        ("![t0, t1]) p ↔ IsEq", "![t0, t1]) p → IsEq"),
        ("  constructor\n  · intro h\n    exact ⟨fun a => h 0 a, fun b => h 1 b⟩\n  · rintro ⟨h0, h1⟩\n    exact Fin.forall_fin_two.2 ⟨fun a => h0 a, fun b => h1 b⟩\n",
         "  intro h\n  exact ⟨fun a => h 0 a, fun b => h 1 b⟩\n")]),
    ("Repeated", "no other equilibrium", "defection_only", [("IsEq x y ↔ x = 7", "IsEq x y → x = 7")]),
    ("Repeated", "the wrong table without its equilibrium", "history_matters", [
        ("dropped 1 1 7 = 10 ∧\n    (∀ a, dropped 0 a 7 ≤ dropped 0 7 7) ∧ ∀ b, dropped 1 7 b ≤ dropped 1 7 7 :=", "dropped 1 1 7 = 10 :=")]),
    ("Repeated", "the gain left out", "copy_refuted", [(" ∧ total 0 3 1 = 8 :=", " :=")]),
    ("Repeated", "no other pair of full strategies", "full_equilibrium", [
        ("totalFull 1 P Q' ≤ totalFull 1 P Q) ↔\n", "totalFull 1 P Q' ≤ totalFull 1 P Q) →\n")]),
    ("Perfect", "a mixture without the strategy", "not_weaklyDominated_of_belief", [
        ("(μ : Fin (s i) → K) : ¬ WeaklyDominates u i μ (dirac a) := by\n  rintro ⟨hμ, hle, p₀, hp₀⟩\n",
         "(μ : Fin (s i) → K) : ¬ (WeaklyDominates u i μ (dirac a) ∧ μ a = 0) := by\n  rintro ⟨⟨hμ, hle, p₀, hp₀⟩, -⟩\n")]),
    ("Perfect", "only a mixture", "perfect_isMixedNash", [
        ("IsPerfect u σ) :\n    IsMixedNash u σ := by", "IsPerfect u σ) :\n    IsMixed σ := by"),
        ("  exact ⟨hm, fun i ρ hρ => payoff_le_of_pure u σ i _ (key i) ρ hρ⟩\n", "  exact hm\n")]),
    ("Perfect", "one strategy that dominates", "not_perfect_of_dominated", [
        ("(h : WeaklyDominates u i μ (σ i)) :", f"(h : WeaklyDominates u i μ (σ i)) {PURE_PART.replace('hp', '_hp')}:"),
        ("⟨isDist_cast μ h1, fun p => ?_, p, ?_⟩\n", "⟨isDist_cast μ h1, fun p => ?_, p, ?_⟩ (fun a => by exact_mod_cast hp a)\n")]),
    ("Perfect", "profiles without a mixture", "perfect_of_tau", [
        ("(h : ∀ i, IsBestReply u τ i (σ i)) :", f"(h : ∀ i, IsBestReply u τ i (σ i)) {SURE.replace('hp', '_hp')}:"),
        ("fun i a => ?_⟩ fun i a => ?_\n  · have := h2.2", "fun i a => ?_⟩ (fun i a => ?_) fun i a => by have h := hp i a; simp only [rσ]; exact_mod_cast h\n  · have := h2.2")]),
    ("Perfect", "checked profiles without a mixture", "perfect_sound", [("checkPerfect u σ τ = true) :", f"checkPerfect u σ τ = true) {SURE}:")]),
    ("Perfect", "one checked strategy that dominates", "notPerfect_sound", [
        ("checkNotPerfect u σ i μ = true) :", f"checkNotPerfect u σ i μ = true) {PURE_PART}:")]),
    ("Perfect", "a checked mixture without the strategy", "admissible_sound", [
        ("¬ WeaklyDominates (ru u) i μ (dirac a) := by", "¬ (WeaklyDominates (ru u) i μ (dirac a) ∧ μ a = 0) := by")]),
    ("Perfect", "only an equilibrium", "perfect_both_first", [
        ("IsPerfect (ru both) (rσ firsts) :=\n  perfect_sound (τ := evens) (by", "IsMixedNash (ru both) (rσ firsts) :=\n  mixedNash_sound (by")]),
    ("Perfect", "not said to be an equilibrium", "not_perfect_both_second", [
        ("IsMixedNash (ru both) (rσ seconds) ∧ ¬ IsPerfect", "¬ IsPerfect"),
        ("  ⟨mixedNash_sound (by decide +kernel), notPerfect_sound (i := 0) (μ := (![1, 0] : Fin 2 → ℚ)) (by decide +kernel)⟩",
         f"  notPerfect_sound (i := 0) (μ := (![1, 0] : Fin 2 → ℚ)) (by decide +kernel) {one_plan(2, '1, 0')}")]),
    ("Perfect", "only the check", "undominated_is_not_enough", [
        ("(beliefOfList S2 [0, 1, 0, 0]) = true ∧\n    ¬ IsPerfect (ru both) (rσ seconds) :=\n  ⟨by decide +kernel, not_perfect_both_second.2⟩",
         "(beliefOfList S2 [0, 1, 0, 0]) = true :=\n  by decide +kernel")]),
    ("Perfect", "the used strategies left out", "support_is_not_enough", [
        ("    (∀ μ : Fin (S3 0) → ℝ, ¬ WeaklyDominates (ru rowGame) 0 μ (dirac ⟨0, by decide⟩)) ∧\n"
         "    (∀ μ : Fin (S3 0) → ℝ, ¬ WeaklyDominates (ru rowGame) 0 μ (dirac ⟨1, by decide⟩)) ∧\n", ""),
        ("admissible_sound (β := nearFirst) (by decide +kernel),\n    admissible_sound (β := nearSecond) (by decide +kernel),\n    notPerfect",
         "notPerfect"),
        ("(μ := (![0, 0, 1] : Fin 3 → ℚ)) (by decide +kernel)⟩", f"(μ := (![0, 0, 1] : Fin 3 → ℚ)) (by decide +kernel) {one_plan(3, '0, 0, 1')}⟩")]),
]
# (module, old, new, the declaration): a definition or a number changed, a hypothesis that the proof needs left out, or a lemma
# that the other proofs use
CHANGED = [
    ("ShortestPath", "Fin (n + 1) × Fin (n + 1) × ℚ", "Fin (n + 1) × Fin (n + 1) × ℕ", "Edges"),
    ("ShortestPath", "  | a, [], b => a = b\n", "  | _, [], _ => True\n", "IsWalk"),
    ("ShortestPath", "haveI := decWalk E (E e).2.1 p b; ", "haveI := decWalk E (E e).1 p b; ", "decWalk"),
    ("ShortestPath", "(p.map fun e => (E e).2.2).sum", "(p.map fun e => |(E e).2.2|).sum", "length"),
    ("ShortestPath", "then 1 else 0) - (if", "then 1 else 0) + (if", "rows"),
    ("ShortestPath", "Fin m → ℚ := fun e => (E e).2.2", "Fin m → ℚ := fun e => |(E e).2.2|", "cost"),
    ("ShortestPath", "if j = t then 1 else 0", "if j = t then 2 else 0", "target"),
    ("ShortestPath", "vecCons 0 x", "vecCons 1 x", "pot"),
    ("ShortestPath", "x j = pot x v := by", "x j ≤ pot x v := by", "sum_ite_pot"),
    ("ShortestPath", "*ᵥ x) e = pot", "*ᵥ x) e ≤ pot", "row_eq"),
    ("ShortestPath", "(1, 3, 6), (2, 3, 3)]", "(1, 3, 6), (2, 3, 2)]", "graph"),
    ("ShortestPath", "Edges 3 3 := ![(0, 1, 1)", "Edges 3 3 := ![(0, 3, 1)", "cut"),
    ("ShortestPath", "[0, 2, 4] 3 ∧ length graph [0, 2, 4] = 6", "[0, 2, 4] 3 ∧ length graph [0, 2, 4] = 7", "shortest"),
    ("Repeated", "![5, 1]]", "![4, 1]]", "pd"),
    ("Repeated", "⟨x.val / 4, by omega⟩", "⟨x.val / 5, by omega⟩", "first"),
    ("Repeated", "if seen = 0 then", "if seen = 1 then", "reply"),
    ("Repeated", "(reply x (first y)) (reply y (first x))\n", "(reply x (first x)) (reply y (first y))\n", "total"),
    ("Repeated", "(reply x 0) (reply y 0)\n", "(reply x 0) (reply y 1)\n", "dropped"),
    ("Repeated", "ℕ := ![8, 8]", "ℕ := ![8, 4]", "S8"),
    ("Repeated", "def t0 : List ℚ := [6, 6,", "def t0 : List ℚ := [6, 5,", "t0"),
    ("Repeated", "def t1 : List ℚ := [6, 6,", "def t1 : List ℚ := [6, 5,", "t1"),
    ("Repeated", " ∧ ∀ b, total 1 x b ≤ total 1 x y\n", "\n", "IsEq"),
    ("Repeated", "by unfold IsEq; infer_instance", "Classical.dec _", "instance"),
    ("Repeated", "Fin 2 × (Fin 2 → Fin 2 → Fin 2)", "Fin 2 × (Fin 2 → Fin 2)", "Full"),
    ("Repeated", "(P.2 P.1 Q.1) (Q.2 Q.1 P.1)", "(P.2 Q.1 P.1) (Q.2 P.1 Q.1)", "totalFull"),
    ("Repeated", "2 * (P.2 P.1 0).val", "2 * (P.2 0 0).val", "reduce"),
    ("Repeated", "totalFull i P Q = total i", "totalFull i P Q ≤ total i", "totalFull_eq"),
    ("Repeated", "Function.Surjective reduce", "Function.Injective reduce", "reduce_surjective"),
    ("Perfect", "∀ i a, 0 < σ i a\n", "∀ i a, 0 ≤ σ i a\n", "IsCompletelyMixed"),
    ("Perfect", "  ∀ a, payoff u (Function.update τ i (dirac a)) i ≤", "  ∃ a, payoff u (Function.update τ i (dirac a)) i ≤", "IsBestReply"),
    ("Perfect", "∃ p : Profile N s, ∑ b, ρ b * u i (Function.update p i b) <", "∃ p : Profile N s, ∑ b, ρ b * u i (Function.update p i b) ≤", "WeaklyDominates"),
    ("Perfect", "  unfold IsCompletelyMixed; infer_instance", "  exact Classical.dec _", "instance"),
    ("Perfect", "by unfold IsBestReply; infer_instance", "Classical.dec _", "instance"),
    ("Perfect", "  unfold WeaklyDominates; infer_instance", "  exact Classical.dec _", "instance"),
    ("Perfect", " (h : ∑ a, σ i a = 1) :", " :", "payoff_as_belief"),
    ("Perfect", "(hβ : ∀ p, 0 < β p)", "(hβ : ∀ p, 0 ≤ β p)", "not_weaklyDominated_of_belief"),
    ("Perfect", " ∧ Tendsto τ atTop (𝓝 σ) ∧\n", " ∧\n", "IsPerfect"),
    ("Perfect", "Continuous fun σ : (i : Fin N)", "Measurable fun σ : (i : Fin N)", "continuous_payoff_update"),
    ("Perfect", "j ≠ i → (univ.erase i", "i < j → (univ.erase i", "erase_two"),
    ("Perfect", "\n    (hij : j ≠ i) (ρ", "\n    (ρ", "payoff_two"),
    ("Perfect", "(e : ℝ) (i : Fin 2)\n", "(e : ℝ) (_he : 0 < e) (i : Fin 2)\n", "payoff_line"),
    ("Perfect", "IsDist (dirac a : Fin n → ℝ) :=", "0 ≤ (dirac a : Fin n → ℝ) :=", "isDist_dirac"),
    ("Perfect", "(hσ : IsMixedNash u σ) (hτ", "(hσ : IsMixed σ) (hτ", "perfect_of_tau"),
    ("Perfect", " && decide (IsCompletelyMixed τ) &&", " &&", "checkPerfect"),
    ("Perfect", "decide (WeaklyDominates u i μ (σ i))", "decide (WeaklyDominates u i (σ i) μ)", "checkNotPerfect"),
    ("Perfect", "decide (∀ p, 0 < β p) &&", "decide (∀ p, 0 ≤ β p) &&", "checkAdmissible"),
    ("Perfect", "ℕ := ![2, 2]", "ℕ := ![2, 3]", "S2"),
    ("Perfect", "![[1, 0, 0, 0], [1, 0, 0, 0]]", "![[1, 0, 0, 0], [1, 0, 0, 1]]", "both"),
    ("Perfect", "S2 ![[1, 0], [1, 0]]", "S2 ![[1, 0], [0, 1]]", "firsts"),
    ("Perfect", "S2 ![[0, 1], [0, 1]]", "S2 ![[0, 1], [1, 0]]", "seconds"),
    ("Perfect", "S2 ![[1/2, 1/2], [1/2, 1/2]]", "S2 ![[1/2, 1/2], [1, 0]]", "evens"),
    ("Perfect", "ℕ := ![3, 3]", "ℕ := ![3, 2]", "S3"),
    ("Perfect", "4, 1, 3, 3, 1]", "4, 1, 3, 3, 0]", "rowGame"),
    ("Perfect", "![[1/2, 1/2, 0],", "![[1, 0, 0],", "halves"),
    ("Perfect", "beliefOfList S3 [4/15, 1/30, 1/30,", "beliefOfList S3 [3/10, 0, 1/30,", "nearFirst"),
    ("Perfect", "beliefOfList S3 [1/30, 4/15, 1/30,", "beliefOfList S3 [0, 3/10, 1/30,", "nearSecond"),
]


@pytest.mark.parametrize("module", MODULES)
def test_the_two_tables_change_every_declaration(module: str) -> None:
    names = [n for m, _, n, _ in WEAKENED if m == module] + [n for m, _, _, n in CHANGED if m == module]
    assert set(names) == set(stated_names(pinned_part(module)))


@pytest.mark.parametrize("module,name,changes", [(m, n, ch) for m, _, n, ch in WEAKENED] + [(m, n, [(old, new)]) for m, old, new, n in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(module: str, name: str, changes: list[tuple[str, str]]) -> None:
    now = source_lines(module, *changes)
    assert stated_names([x for x in pinned_part(module) if x not in now]) == [name]


# ------------------------------------------------------------------------------------------- the modules compile

def by_lean(module: str, source: str, tmp_path: Path, more: str = "") -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) with `more` behind it. Returns Lean's exit code,
    the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names, space = re.findall(r"^theorem (\w+)", source, re.M), MODULES[module][1]
    copy = tmp_path / f"{module}Copy.lean"
    copy.write_text(source + "".join(f"\n#print axioms {space}.{n}" for n in names) + (more or str(PIN.PRINT_STATEMENTS)), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    dots = re.escape(space)
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in re.finditer(rf"'{dots}\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(rf"'{dots}\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) == MODULES[module][2], out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


def elaborated_part(module: str) -> list[str]:
    return [x for x in PIN.pinned(ELABORATED_PIN) if x.split()[1].startswith(MODULES[module][1] + ".")]


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path, module: str) -> None:
    rc, axioms, stated, out = by_lean(module, swapped(module), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = elaborated_part(module)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """One proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    src = swapped("ShortestPath", ("    rw [l, ← h1]; push_cast; linarith\n", "    sorry\n"))
    rc, axioms, _, out = by_lean("ShortestPath", src, tmp_path)
    assert rc == 0 and {n for n, a in axioms.items() if "sorryAx" in a} == {"le_walk", "shortest_of_optimal", "unreachable_of_unbounded",
                                                                            "shortest", "no_way"}, out


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path, module: str) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = swapped(module, *(change for m, _, _, changes in WEAKENED if m == module for change in changes))
    rc, axioms, stated, out = by_lean(module, src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = {n for m, _, n, _ in WEAKENED if m == module}
    # `X._proof_1` and the like are parts of the declaration X
    gone = {x.split()[1].removeprefix(MODULES[module][1] + ".").split("._")[0] for x in elaborated_part(module) if x not in stated}
    assert gone == names, out
    assert set(stated_names([x for x in pinned_part(module) if x not in PIN.source_statements(src)])) == names


# True lines and one false line behind each module: a walk that uses an edge twice, and a graph with a negative length, where a
# certificate that passes is still right; the plan that copies is no equilibrium; the second strategies are no best reply to even
# chances, and a belief with a zero does not pass.
BEHIND = {"ShortestPath": """
def loop : Edges 3 2 := ![(0, 1, 1), (1, 0, 1), (1, 2, 1)]
example : IsWalk loop 0 [0, 1, 0, 2] 2 ∧ length loop [0, 1, 0, 2] = 4 := by decide +kernel
def refund : Edges 2 2 := ![(0, 1, 3), (1, 2, -1)]
example : ∀ p, IsWalk refund 0 p 2 → 2 ≤ length refund p := fun p hp =>
  shortest_of_optimal (t := 1) (x := ![3, 2]) (y := ![1, 1]) (by decide +kernel) p hp
example : IsWalk graph 0 [1, 4] 3 ∧ length graph [1, 4] = 6 := by decide +kernel
""", "Repeated": """
example : ¬ IsEq 1 1 ∧ ¬ IsEq 0 0 ∧ (List.finRange 8).countP (fun x => decide (IsEq x 7)) = 1 := by decide +kernel
example : IsEq 1 1 := by decide +kernel
""", "Perfect": """
example : checkPerfect both firsts evens = true ∧ checkPerfect both seconds evens = false ∧
    checkNotPerfect both seconds 0 (![1, 0] : Fin 2 → ℚ) = true ∧ checkNotPerfect both firsts 0 (![0, 1] : Fin 2 → ℚ) = false ∧
    checkAdmissible both 0 ⟨1, by decide⟩ (beliefOfList S2 [0, 1, 0, 0]) = false := by decide +kernel
example : checkPerfect both seconds seconds = true := by decide +kernel
"""}


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_lean_accepts_the_true_lines_and_refuses_the_false_one(tmp_path: Path, module: str) -> None:
    more = f"\nnamespace {MODULES[module][1]}{BEHIND[module]}end {MODULES[module][1]}\n"
    rc, _, _, out = by_lean(module, swapped(module), tmp_path, more)
    errors = [int(x) for x in re.findall(rf"{module}Copy\.lean:(\d+):\d+: error", out)]
    text = (tmp_path / f"{module}Copy.lean").read_text(encoding="utf-8").splitlines()
    assert rc == 1 and [text[e - 1] for e in errors] == [BEHIND[module].splitlines()[-1]], out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_refuses_the_plan_that_copies(tmp_path: Path) -> None:
    r = run("-m", "custodes_cert.run", refuted(tmp_path))
    assert r.returncode == 1 and "REJECT" in r.stdout, r.stdout + r.stderr
