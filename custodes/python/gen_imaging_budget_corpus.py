#!/usr/bin/env python3
"""Write the corpus of the error budget of a chain of stages (v0.1.9 step 10; lean/Custodes/Imaging/Budget.lean).

    python/corpus/imaging_budget/<name>.json       the certificate (Q.lp_optimal or Q.lp_iis), by the untrusted producers
    python/corpus/imaging_budget/<name>.meta.toml  the plan it belongs to, what it says about the plan, and its scope

    python python/gen_imaging_budget_corpus.py [--check]

The plan is written once, as PLAN. The program, its right sides, the allowances and their worth are computed from it, and
the producers must find the values that ENTRIES states. --check regenerates in memory and prints `STALE <file>` for each
file that differs or does not belong to the folder, and for the Lean module when the plan `demo` or one of its theorems
does not stand there exactly once with the numbers of this corpus.

An irreducible set of a plan is neither the only one nor one with the fewest stages; no sidecar says so.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "imaging_budget"
LEAN = HERE.parent / "lean" / "Custodes" / "Imaging" / "Budget.lean"
Row = list[F]


def q(*v: object) -> Row:
    return [F(str(x)) for x in v]


class Plan(NamedTuple):
    factors: Row
    floors: Row
    ceilings: Row
    gains: Row


class Entry(NamedTuple):
    name: str
    theorem: str                 # the theorem of the module that states the same certificate
    budget: F
    stages: list[int] | None     # the named stages, or None for the best split
    expected: dict[str, object]  # what the producer must find


# three stages, the middle one triples what reaches it; stages are numbered from 0
PLAN = Plan(factors=q(1, 3, 1), floors=q(1, "1/2", "1/2"), ceilings=q(3, 2, 2), gains=q(6, 1, 3))
ENTRIES = [
    Entry("split_optimal", "demo_split", F(6), None,
          {"x": ["1/6", "0", "3/2"], "y": ["2", "0", "0", "1"], "v": "11/2"}),
    Entry("floors_over_three_first", "demo_budget_3", F(3), [0, 1],
          {"farkas": ["1/5", "3/5", "1/5", "0"], "points": [["1", "1/2", "0"], ["0", "1/2", "0"], ["1", "0", "0"]]}),
    Entry("floors_over_three_second", "demo_budget_3_other", F(3), [0, 2],
          {"farkas": ["1/5", "3/5", "0", "1/5"], "points": [["1", "0", "1/2"], ["0", "0", "1/2"], ["1", "0", "0"]]}),
    Entry("floor_over_five_halves", "demo_budget_5_2", F(5, 2), [0],
          {"farkas": ["1/4", "3/4", "0", "0"], "points": [["1", "0", "0"], ["0", "0", "0"]]}),
]

SCOPE = "This is about the stated numbers only: a constructed chain of three stages, no statement about any program, device or image."
ASSUMPTIONS = ("stages are numbered from 0; the factors, floors, ceilings and worths are given, not measured; an error costs at "
               "the end what the factors of the later stages allow at most; worth grows in proportion to the allowance; the chain "
               "starts without an error")


def dot(u: Sequence[F], v: Sequence[F]) -> F:
    return sum((a * b for a, b in zip(u, v, strict=True)), F(0))


def weights(factors: Row) -> Row:
    """What one unit of error of each stage costs at the end: the product of the factors of the later stages."""
    out = [F(1)]
    for f in reversed(factors[1:]):
        out.insert(0, out[0] * f)
    return out


def unit(i: int, n: int, value: int) -> Row:
    return [F(value if j == i else 0) for j in range(n)]


def split_program(p: Plan, budget: F) -> tuple[list[Row], Row]:
    """The program of the parts above the floors: the budget row, then one row for each ceiling."""
    w, n = weights(p.factors), len(p.factors)
    return ([w, *(unit(i, n, 1) for i in range(n))],
            [budget - dot(w, p.floors), *(hi - lo for lo, hi in zip(p.floors, p.ceilings, strict=True))])


def floor_program(p: Plan, budget: F) -> tuple[list[Row], Row]:
    """The program of the allowances: the budget row, then one row for each floor."""
    n = len(p.factors)
    return [weights(p.factors), *(unit(i, n, -1) for i in range(n))], [budget, *(-lo for lo in p.floors)]


# ------------------------------------------------------------------------------------------- sidecars

def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def toml_list(v: Row) -> str:
    return "[" + ", ".join(toml_str(str(x)) for x in v) + "]"


def words(v: Sequence[object]) -> str:
    return ", ".join(map(str, v))


def split_sidecar(p: Plan, e: Entry, x: Row, price: F, value: F) -> tuple[str, dict[str, str]]:
    allowances = [lo + t for lo, t in zip(p.floors, x, strict=True)]
    cost, worth, base = dot(weights(p.factors), allowances), dot(p.gains, allowances), dot(p.gains, p.floors)
    if cost != e.budget or worth != value + base:
        raise SystemExit(f"{e.name}: cost {cost} of {e.budget}, worth {worth} against {value} + {base}: the claim below is not true")
    claim = (f"The best split of the budget {e.budget} gives the three stages the allowances {words(allowances)}: they are within "
             f"floors and ceilings, cost {cost}, are worth {worth}, and no other split within the plan is worth more. The "
             f"certificate holds the parts above the floors, {words(x)}, whose value is {value}; the floors are worth the other "
             f"{base}. For another budget the best worth grows by at most {price} for each unit. The allowances meet the budget "
             f"with equality, so a verdict that needs a bound strictly below its budget abstains at {e.budget} and passes at "
             f"{e.budget + F(1, 2)}.")
    return claim, {"allowances": toml_list(allowances), "worth": toml_str(str(worth)), "price": toml_str(str(price))}


def set_sidecar(p: Plan, e: Entry, stages: list[int]) -> tuple[str, dict[str, str]]:
    costs = [w * lo for w, lo in zip(weights(p.factors), p.floors, strict=True)]
    mine = [costs[i] for i in stages]
    if sum(mine) <= e.budget or any(sum(mine) - c > e.budget for c in mine) or min(p.floors) < 0:
        raise SystemExit(f"{e.name}: the floors of the stages {stages} cost {words(mine)}: the claim below is not true")
    if len(stages) == 1:
        claim = f"The floor of stage {stages[0]} alone costs {mine[0]} at the end, more than the budget {e.budget}."
    else:
        claim = (f"The floors of the stages {' and '.join(map(str, stages))} cost {' + '.join(map(str, mine))} = {sum(mine)} at the "
                 f"end, more than the budget {e.budget}; without any one of these stages the rest of them fits.")
    claim += (" Every floor is at least 0, so no split keeps this plan at this budget. It is not claimed that these are "
              "the only stages in conflict, nor that no set with fewer stages is.")
    return claim, {"named_stages": str(stages)}


def render(p: Plan, e: Entry) -> tuple[str, str, dict[str, object]]:
    """The certificate, its sidecar and the certificate's data."""
    if e.stages is None:
        spec_id, link = "Q.lp_optimal", "demo_program"
        cert = specs.produce(spec_id, *split_program(p, e.budget), p.gains)
    else:
        spec_id, link = "Q.lp_iis", "demo_floor_program"
        cert = specs.produce(spec_id, *floor_program(p, e.budget), [0, *(i + 1 for i in e.stages)])
    data: dict[str, object] = cert["data"]
    found = {k: data[k] for k in e.expected}
    if found != e.expected:
        raise SystemExit(f"{e.name}: the producer found {found}, stated is {e.expected}: record this as a finding, do not overwrite it")
    if e.stages is None:
        x, y = (q(*v) for v in (cert["data"]["x"], cert["data"]["y"]))
        claim, own = split_sidecar(p, e, x, y[0], F(cert["data"]["v"]))
    else:
        claim, own = set_sidecar(p, e, e.stages)
    head = {"spec_id": spec_id, "source": "constructed", "citation_status": "constructed", "assumptions": ASSUMPTIONS, "claim": claim,
            "scope": SCOPE, "expected": "ACCEPT", "link": f"Custodes.Imaging.Budget.{link}"}
    rows = {**{k: toml_str(v) for k, v in head.items()}, "factors": toml_list(p.factors), "floors": toml_list(p.floors),
            "ceilings": toml_list(p.ceilings), "gains": toml_list(p.gains), "budget": toml_str(str(e.budget)), **own}
    side = f"# the plan and the meaning of {e.name}.json (not part of the hashed certificate)\n"
    return json.dumps(cert, indent=1, ensure_ascii=False) + "\n", side + "".join(f"{k} = {v}\n" for k, v in rows.items()), data


# ------------------------------------------------------------------------------------------- the Lean module

def vec(v: Sequence[object]) -> str:
    return f"![{words(v)}]"


def mat(rows: list[Row]) -> str:
    return "!![" + "; ".join(words(r) for r in rows) + "]"


def arg(x: object) -> str:
    return f"({x})" if "/" in str(x) else str(x)


def lean_statements(p: Plan, data: dict[str, dict[str, object]]) -> list[str]:
    """What the module must state, exactly once each, with the numbers of the plan and of the certificates."""
    out = [f"def demo : Plan {len(p.factors)} := ⟨{', '.join(vec(v) for v in p)}⟩"]
    split = [e for e in ENTRIES if e.stages is None]
    for e in split:
        a, b = split_program(p, e.budget)
        d = data[e.name]
        x, y, v = q(*_strings(d["x"])), _strings(d["y"]), F(str(d["v"]))
        allow = vec([lo + t for lo, t in zip(p.floors, x, strict=True)])
        worth = v + dot(p.gains, p.floors)
        at = arg(e.budget)
        out += [f"theorem demo_program : demo.A = {mat(a)} ∧ demo.b {at} = {vec(b)} :=",
                f"theorem {e.theorem} : LP.checkOptimal demo.A (demo.b {at}) demo.gain {vec(x)} {vec(y)} {arg(v)} = true :=",
                f"theorem demo_best : demo.Keeps {at} {allow} ∧ demo.worth {allow} = {worth} ∧ "
                f"∀ e, demo.Keeps {at} e → demo.worth e ≤ {worth} :="]
    sets = [e for e in ENTRIES if e.stages is not None]
    budgets = list(dict.fromkeys(e.budget for e in sets))
    out.append(f"theorem demo_floor_program : demo.Af = {mat(floor_program(p, budgets[0])[0])} ∧ "
               + " ∧ ".join(f"demo.bf {arg(t)} = {vec(floor_program(p, t)[1])}" for t in budgets) + " :=")
    for e in sets:
        d = data[e.name]
        points = ", ".join(vec(_strings(x)) for x in _items(d["points"]))
        out.append(f"theorem {e.theorem} : IIS.checkIIS demo.Af (demo.bf {arg(e.budget)}) {d['rows']} {vec(_strings(d['farkas']))} "
                   f"[{points}] = true :=")
    return out


def _items(v: object) -> list[object]:
    if not isinstance(v, list):
        raise SystemExit(f"not a list: {v!r}")
    return cast("list[object]", v)


def _strings(v: object) -> list[str]:
    return [str(x) for x in _items(v)]


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files: dict[str, str] = {}
    data: dict[str, dict[str, object]] = {}
    for e in ENTRIES:
        files[f"{e.name}.json"], files[f"{e.name}.meta.toml"], data[e.name] = render(PLAN, e)
    stale: list[str] = []
    if check:
        stale += [n for n, text in files.items() if not (OUT / n).is_file() or (OUT / n).read_text(encoding="utf-8") != text]
        stale += sorted(p.name for p in OUT.glob("*") if p.name not in files)
        module = " ".join(LEAN.read_text(encoding="utf-8").split())
        stale += [f"{LEAN.name}: not there exactly once: {s}" for s in lean_statements(PLAN, data) if module.count(s) != 1]
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for n, text in files.items():
            (OUT / n).write_text(text, encoding="utf-8", newline="\n")
    for line in stale:
        print(f"STALE {line}")
    print(f"{len(ENTRIES)} fixtures {'checked' if check else 'written'} in {OUT}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
