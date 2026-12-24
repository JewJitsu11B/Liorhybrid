#!/usr/bin/env python3
"""Write python/corpus/heldout: three general kinds of claims about graphs and games, on textbook or constructed numbers. Six
certificates <name>.json, made by the untrusted producers in custodes_cert, each with a sidecar <name>.meta.toml, and five
sidecars without a certificate for theorems of three Lean modules (Optimization/ShortestPath, Games/Perfect, Games/Repeated).

    python python/gen_heldout_corpus.py [--check]

--check regenerates in memory and prints STALE <file> for every file that differs, is missing or is not made here, and for
each Lean module in which a number of the corpus does not stand as it does here.

  graph      nodes 0 to 3 and five edges (start, end, length); `cut` has the first three. The program has a potential for the
             nodes 1 to 3 and a row for each edge: potential of the end minus potential of the start <= length
  repeated   the prisoner's dilemma with the payoffs 5, 3, 1, 0, played twice. Plan 4 a + 2 r + q does `a` first, then `r`
             after cooperation and `q` after defection; act 0 cooperates, act 1 defects
  both       both players get 1 if both choose their first strategy, and 0 otherwise
  row game   player 0 picks a row of three numbers, player 1 a column and gets 0 always

Edges, plans and payoffs are written once, and the programs and tables are computed from them. The witnesses are also stated by
hand: a producer that finds another one stops the run, so that a disagreement is seen and not overwritten."""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "heldout"
LEAN = HERE.parent / "lean" / "Custodes"
PATHS, PERFECT, REPEATED = "Optimization/ShortestPath.lean", "Games/Perfect.lean", "Games/Repeated.lean"
NAMESPACE = {PATHS: "Custodes.LP.ShortestPath", PERFECT: "Custodes.Games.Perfect", REPEATED: "Custodes.Games.Repeated"}
FAMILY = {PATHS: "shortest_path", PERFECT: "games_perfect", REPEATED: "games_repeated"}

Row = list[F]
Value = str | list[str]
Edge = tuple[int, int, int]


def row(*v: object) -> Row:
    return [F(str(x)) for x in v]


def text(r: Row, sep: str = ", ") -> str:
    return sep.join(map(str, r))


# ------------------------------------------------------------------------------------------- the instances

GRAPH: list[Edge] = [(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 3)]
CUT = GRAPH[:3]
GOAL = row(0, 0, 1)                                              # node 3 is the target
STAGE = {(0, 0): (3, 3), (0, 1): (0, 5), (1, 0): (5, 0), (1, 1): (1, 1)}
BOTH = row(1, 0, 0, 0)
ROW_GAME = [row(4, 0, 1), row(0, 4, 1), row(3, 3, 1)]
HALVES = [row("1/2", "1/2", 0), row(0, 0, 1)]
NEAR = [row("4/15", "1/30", "1/30") * 3, row("1/30", "4/15", "1/30") * 3]       # beliefs over the nine profiles
FIRSTS, SECONDS, EVENS = [row(1, 0)] * 2, [row(0, 1)] * 2, [row("1/2", "1/2")] * 2


def program(edges: list[Edge]) -> tuple[list[Row], Row]:
    return [row(*(int(b == j) - int(a == j) for j in (1, 2, 3))) for a, b, _ in edges], row(*(w for *_, w in edges))


def plan(x: int) -> tuple[int, int, int]:
    return x // 4, x // 2 % 2, x % 2


def twice(x: int, y: int, memory: bool = True) -> tuple[int, int]:
    """What the two players get in both rounds together."""
    p, q = plan(x), plan(y)
    one, two = STAGE[p[0], q[0]], STAGE[p[1 + (q[0] if memory else 0)], q[1 + (p[0] if memory else 0)]]
    return one[0] + two[0], one[1] + two[1]


TWICE = [row(*(twice(x, y)[i] for x, y in product(range(8), repeat=2))) for i in (0, 1)]

# ------------------------------------------------------------------------------------------- the texts

# Step 13a looks for the first sentence, character by character.
SCOPE = ("This is about the stated numbers only: a textbook or constructed instance, no result of any paper and no statement about "
         "people. It covers a general kind of claim for documents that are not yet read.")
TEXTBOOK = "constructed; the prisoner's dilemma with the textbook payoffs 5, 3, 1 and 0, played twice"
SELTEN = ("constructed; the notion of a perfect equilibrium is that of R. Selten, Reexamination of the perfectness concept for "
          "equilibrium points in extensive games, International Journal of Game Theory 4, 1975, 25-55")
LENGTHS = "an edge is written as start, end, length; no length is negative; a walk may use an edge more than once"
MEMORY = "both players know both first acts before the second round, and the payoffs of the two rounds are added"
AT_ONCE = "two players who choose at the same time; the payoffs as stated"
TWO = "Two rounds and pure strategies only; nothing about more rounds, an end that is not known, or later payoffs that count less."
ONE_FIRST = "in the game in which both players get 1 if both choose their first strategy and 0 otherwise, "
IN_TWICE = "in the prisoner's dilemma played twice the pair of plans "
SEVEN = "plan 7: defect first, defect after cooperation, defect after defection"


def written(edges: list[Edge]) -> list[str]:
    return [f"{a} {b} {w}" for a, b, w in edges]


class Fixture(NamedTuple):
    """One entry. With `spec_id` a certificate is made from `args`, and the producer must return `stated`; without it `name` is
    beside the theorem `decl` of the module. `more` are the numbers of the instance in the sidecar."""
    name: str
    spec_id: str
    module: str
    decl: str
    args: tuple[object, ...]
    stated: dict[str, object]
    more: dict[str, Value]
    source: str
    assumptions: str
    claim: str
    limit: str
    verdict: str


FIXTURES = [
    Fixture("shortest_path_optimal", "Q.lp_optimal", PATHS, "graph_program", (*program(GRAPH), GOAL),
            {"x": ["1", "3", "6"], "y": ["1", "0", "1", "0", "1"], "v": "6"}, {"edges": written(GRAPH), "walk": "0 2 4"}, "constructed", LENGTHS,
            "the largest potential of node 3 in the program of the graph with 5 edges is 6, the length of a shortest walk from node 0 to node 3, "
            "by the edges 0, 2, 4",
            "That the value belongs to a walk is not in the certificate; the walk is given beside it.", "optimal"),
    Fixture("shortest_path_unreachable", "Q.lp_unbounded", PATHS, "cut_program", (*program(CUT), GOAL),
            {"x": ["0", "0", "0"], "r": ["0", "0", "1"]}, {"edges": written(CUT)}, "constructed", LENGTHS,
            "the potential of node 3 in the program of the graph with 3 edges has no upper bound, and no walk leads from node 0 to node 3",
            "One target node only.", "unreachable"),
    Fixture("repeated_defect_equilibrium", "Q.game_pure_nash", REPEATED, "repeated_table", ([8, 8], TWICE, [7, 7]),
            {"p": [7, 7]}, {"plans": ["1 1 1", "1 1 1"]}, TEXTBOOK, MEMORY,
            f"{IN_TWICE}(7, 7) is a pure equilibrium and pays (2, 2) ({SEVEN})",
            f"{TWO} That it is the only pure equilibrium is the theorem defection_only.", "pure_equilibrium"),
    Fixture("repeated_defect_dominated", "Q.game_pareto_dominated", REPEATED, "repeated_table", ([8, 8], TWICE, [7, 7]),
            {"p": [7, 7], "q": [0, 0]}, {"plans": ["1 1 1", "1 1 1"]}, TEXTBOOK, MEMORY,
            f"{IN_TWICE}(7, 7) pays (2, 2), and the pair (0, 0) pays (6, 6), more for both players (plan 0: cooperate first, cooperate after "
            f"cooperation, cooperate after defection; {SEVEN})",
            f"{TWO} That players leave the worse pair is not claimed.", "dominated"),
    Fixture("repeated_copy_refuted", "Q.game_interval_reject", REPEATED, "repeated_table", ([8, 8], TWICE, TWICE, [1, 1]),
            {"p": [1, 1]}, {"plans": ["0 0 1", "0 0 1"]}, TEXTBOOK, MEMORY,
            f"{IN_TWICE}(1, 1) pays (6, 6) and is no equilibrium: by changing alone to plan 2 or plan 3 player 0 gets 8, the most that any plan "
            "gets there (plan 1: cooperate first, cooperate after cooperation, defect after defection)",
            f"{TWO} The certificate is of the kind for payoffs between two tables; here both tables are the same.", "no_equilibrium"),
    Fixture("both_second_equilibrium", "Q.game_pure_nash", PERFECT, "both", ([2, 2], [BOTH, BOTH], [1, 1]),
            {"p": [1, 1]}, {}, "constructed", AT_ONCE,
            f"{ONE_FIRST}the pair of strategies (1, 1) is a pure equilibrium and pays (0, 0)",
            "Strategies are numbered from 0. A certificate of this kind says nothing about perfection: this equilibrium is not perfect, by the "
            "theorem not_perfect_both_second.", "pure_equilibrium"),
    Fixture("shortest_walk", "", PATHS, "shortest", (), {}, {"edges": written(GRAPH), "walk": "0 2 4"}, "constructed", LENGTHS,
            "in the graph with 5 edges the edges 0, 2, 4 lead from node 0 to node 3 with length 6, and no walk from node 0 to node 3 is shorter",
            "That no other walk is as short is not claimed.", "shortest"),
    Fixture("both_first_perfect", "", PERFECT, "perfect_both_first", (), {},
            {"game": f"{NAMESPACE[PERFECT]}.both", "profile": [text(r, " ") for r in FIRSTS], "tau": [text(r, " ") for r in EVENS]}, SELTEN, AT_ONCE,
            f"{ONE_FIRST}the profile (1, 0), (1, 0) is a perfect equilibrium: it is an equilibrium, and each part of it is a best reply to the "
            "completely mixed profile (1/2, 1/2), (1/2, 1/2)",
            "Two players; that players make mistakes in this way is not claimed.", "perfect"),
    Fixture("both_second_not_perfect", "", PERFECT, "not_perfect_both_second", (), {},
            {"game": f"{NAMESPACE[PERFECT]}.both", "profile": [text(r, " ") for r in SECONDS], "dominator": text(FIRSTS[0], " ")}, SELTEN, AT_ONCE,
            f"{ONE_FIRST}the profile (0, 1), (0, 1) is an equilibrium and is not perfect: against the strategies of player 1 the part of player 0 "
            "earns (0, 0), and the mixture (1, 0) earns (1, 0)",
            "A strategy that no mixture strictly dominates can still be part of such an equilibrium, by the theorem undominated_is_not_enough.",
            "not_perfect"),
    Fixture("support_not_enough", "", PERFECT, "support_is_not_enough", (), {},
            {"game": f"{NAMESPACE[PERFECT]}.rowGame", "profile": [text(r, " ") for r in HALVES], "dominator": text(HALVES[1], " "),
             "beliefs": [text(r, " ") for r in NEAR]}, SELTEN, AT_ONCE,
            "in the game in which player 0 gets the entry of the rows (4, 0, 1), (0, 4, 1), (3, 3, 1) and player 1 gets 0, the profile (1/2, 1/2, "
            "0), (0, 0, 1) is an equilibrium and is not perfect: against the strategies of player 1 the part of player 0 earns (2, 2, 1), and the "
            "mixture (0, 0, 1) earns (3, 3, 1); no mixture weakly dominates strategy 0 or strategy 1 by itself",
            "So a test of the used strategies one by one is not enough; that a test of the whole mixture is enough for two players is not claimed.",
            "not_perfect"),
    Fixture("full_strategies", "", REPEATED, "full_equilibrium", (), {}, {"plans": ["1 1 1", "1 1 1"]}, TEXTBOOK, MEMORY,
            "in the prisoner's dilemma played twice, with a second act that may look at both first acts, each player has 32 full strategies, and a "
            f"pair of them is an equilibrium exactly when both follow plan 7, which 16 of the 1024 pairs do ({SEVEN})",
            TWO, "only_equilibrium"),
]


# ------------------------------------------------------------------------------------------- the Lean modules

def vec(r: Row) -> str:
    return f"![{text(r)}]"


def matrix(rows: list[Row]) -> str:
    return "!![" + "; ".join(map(text, rows)) + "]"


def table(name: str, r: Row) -> str:
    return f"def {name} : List ℚ := [{text(r[:32])},\n  {text(r[32:])}]\n"


def lean_lines() -> dict[str, list[str]]:
    """The pieces of the modules that hold a number of the corpus; each must stand in its module exactly once."""
    graph, cut = (", ".join(f"({a}, {b}, {w})" for a, b, w in edges) for edges in (GRAPH, CUT))
    (rows, cost), (cut_rows, cut_cost) = program(GRAPH), program(CUT)
    pd = ", ".join("![" + ", ".join(vec(row(*(STAGE[a, b][i] for b in (0, 1)))) for a in (0, 1)) + "]" for i in (0, 1))
    (mine, other), (no_mine, no_other) = twice(1, 7), twice(1, 7, memory=False)

    def mixed(name: str, size: str, rows: list[Row]) -> str:
        return f"def {name} : (i : Fin 2) → Fin ({size} i) → ℚ := mixedOfLists {size} ![[{text(rows[0])}], [{text(rows[1])}]]\n"
    return {
        PATHS: [f"def graph : Edges 5 3 := ![{graph}]\n", f"def cut : Edges 3 3 := ![{cut}]\n",
                f"theorem graph_program : rows graph = {matrix(rows)} ∧\n    cost graph = {vec(cost)} ∧ target (2 : Fin 3) = {vec(GOAL)} :=",
                f"theorem cut_program : rows cut = {matrix(cut_rows)} ∧ cost cut = {vec(cut_cost)} :=",
                "theorem shortest : IsWalk graph 0 [0, 2, 4] 3 ∧ length graph [0, 2, 4] = 6 ∧\n    ∀ p, IsWalk graph 0 p 3 → 6 ≤ length graph p :=",
                "(t := 2) (x := ![1, 3, 6]) (y := ![1, 0, 1, 0, 1])", "(t := 2) (x := ![0, 0, 0]) (r := ![0, 0, 1])"],
        REPEATED: [table("t0", TWICE[0]), table("t1", TWICE[1]), f"(![{pd}] :", "IsEq x y ↔ x = 7 ∧ y = 7 :=",
                   f"total 0 1 7 = {mine} ∧ total 1 1 7 = {other} ∧ dropped 0 1 7 = {no_mine} ∧ dropped 1 1 7 = {no_other} ∧",
                   f"total 0 1 1 = {twice(1, 1)[0]} ∧ total 0 3 1 = {twice(3, 1)[0]} :="],
        PERFECT: [f"ofTable S2 ![[{text(BOTH)}], [{text(BOTH)}]]\n", mixed("firsts", "S2", FIRSTS), mixed("seconds", "S2", SECONDS),
                  mixed("evens", "S2", EVENS), mixed("halves", "S3", HALVES),
                  f"ofTable S3 ![[{', '.join(map(text, ROW_GAME))}], [{text(row(*[0] * 9))}]]\n",
                  f"def nearFirst : Profile 2 S3 → ℚ := beliefOfList S3 [{text(NEAR[0])}]\n",
                  f"def nearSecond : Profile 2 S3 → ℚ := beliefOfList S3 [{text(NEAR[1])}]\n",
                  f"(μ := ({vec(FIRSTS[0])} : Fin 2 → ℚ))", f"(μ := ({vec(HALVES[1])} : Fin 3 → ℚ))"]}


# ------------------------------------------------------------------------------------------- the files

def toml_value(v: Value) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(map(toml_value, v)) + "]"
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render() -> dict[str, str]:
    """Every file of the corpus, name to text."""
    out: dict[str, str] = {}
    for fx in FIXTURES:
        module, full = f"lean/Custodes/{fx.module}", f"{NAMESPACE[fx.module]}.{fx.decl}"
        head: dict[str, Value] = {"decl": full, "module": module, "family": FAMILY[fx.module]}
        about = f"a theorem of {module}; there is no certificate file"
        if fx.spec_id:
            cert = specs.produce(fx.spec_id, *fx.args)
            found = {k: cert["data"].get(k) for k in fx.stated}
            if found != fx.stated:
                raise SystemExit(f"{fx.name}: found {found}, stated {fx.stated}: record this as a finding, do not overwrite it")
            out[f"{fx.name}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
            head = {"spec_id": fx.spec_id, "link": full}
            about = f"{fx.name}.json (not part of the hashed certificate)"
        side = {**head, **fx.more, "source": fx.source, "citation_status": "unvalidated" if fx.source == SELTEN else "constructed",
                "assumptions": fx.assumptions, "claim": fx.claim, "scope": f"{SCOPE} {fx.limit}", "expected": "ACCEPT",
                "expected_verdict": fx.verdict}
        out[f"{fx.name}.meta.toml"] = f"# provenance for {about}\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in side.items())
    return out


def main(argv: list[str]) -> int:
    files, stale = render(), list[str]()
    if "--check" in argv:
        on_disk = {p.name: p.read_bytes() for p in OUT.iterdir()} if OUT.is_dir() else {}
        stale = sorted(name for name in {*files, *on_disk} if name not in files or on_disk.get(name) != files[name].encode())
        for module, lines in lean_lines().items():
            lean = (LEAN / module).read_text(encoding="utf-8")
            stale += [Path(module).name] if any(lean.count(line) != 1 for line in lines) else []
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (OUT / name).write_text(content, encoding="utf-8", newline="\n")
    print("".join(f"STALE {name}\n" for name in stale)
          + f"{len(FIXTURES)} fixtures {'checked' if '--check' in argv else 'written'} in {OUT}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
