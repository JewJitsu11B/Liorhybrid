#!/usr/bin/env python3
"""Independent exact re-check of the error budget of a chain of stages: what the certificates of
python/corpus/imaging_budget say about the plan in their sidecars. It shares no code and no method with
lean/Custodes/Imaging/Budget.lean, with the generator or with custodes_cert.

A certificate of a linear program says nothing about stages. Whether it is a true certificate is for its own checkers
(the kernel, python/check_lp.py, Z3). Here it is decided whether it belongs to the plan and whether the plan is as stated:

  cost              the own errors are run through the chain, d -> factor * d + own error; a stage's weight is what its
                    unit error has become at the end
  program           rebuilt row by row from the sidecar and compared with the certificate's
  best split        every corner of the box between floors and ceilings, and every point on an edge of it where the budget
                    is met, is listed; the best worth of the plan is at one of them
  price             the best worth is found again for four other budgets and for every budget at which it can change its
                    slope; none may lie above the stated line
  stages in         every set of stages is listed; a set is irreducible when its floors do not fit and those of every
  conflict          proper subset do

`recheck` returns None or a named reason. The entries of the corpus must pass, and each false one of PLANTED must be
refused for its named reason. The number of cases doubles with each stage: this is for a corpus of small plans.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_imaging_budget.py
"""
from __future__ import annotations

import copy
import json
import sys
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any, NamedTuple, cast

CORPUS = Path(__file__).resolve().parent / "corpus" / "imaging_budget"
OTHER_BUDGETS = (Fraction(5), Fraction(13, 2), Fraction(7), Fraction(12))
FIRST_SENTENCE = ("This is about the stated numbers only: a constructed chain of three stages, no statement about any program, "
                  "device or image.")
PLAN_KEYS = {"spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected", "link", "factors", "floors",
             "ceilings", "gains", "budget"}
KINDS = {"Q.lp_optimal": ("demo_program", {"allowances", "worth", "price"}), "Q.lp_iis": ("demo_floor_program", {"named_stages"})}
Table = dict[str, Any]
Point = tuple[Fraction, ...]
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- the plan

class Chain(NamedTuple):
    factors: Point
    floors: Point
    ceilings: Point
    gains: Point
    budget: Fraction


def numbers(v: Any) -> Point:
    items = cast("list[object]", v) if isinstance(v, list) else [None]
    if not all(isinstance(x, str) for x in items):
        raise ValueError(f"not a list of fractions: {v!r}")
    return tuple(Fraction(str(x)) for x in items)


def chain_of(side: Table) -> Chain:
    c = Chain(numbers(side["factors"]), numbers(side["floors"]), numbers(side["ceilings"]), numbers(side["gains"]),
              Fraction(side["budget"]))
    if not c.factors or not len(c.factors) == len(c.floors) == len(c.ceilings) == len(c.gains):
        raise ValueError("factors, floors, ceilings and gains need one number for each stage")
    return c


def at_the_end(c: Chain, own: Point) -> Fraction:
    """The error at the end of the chain when stage i adds own[i] to the enlarged error that reaches it."""
    d = Fraction(0)
    for factor, e in zip(c.factors, own, strict=True):
        d = factor * d + e
    return d


def unit(c: Chain, i: int, size: int = 1) -> Point:
    return tuple(Fraction(size if j == i else 0) for j in range(len(c.factors)))


def weights(c: Chain) -> Point:
    return tuple(at_the_end(c, unit(c, i)) for i in range(len(c.factors)))


def worth(c: Chain, e: Point) -> Fraction:
    return sum((g * x for g, x in zip(c.gains, e, strict=True)), Fraction(0))


def corners(c: Chain) -> list[Point]:
    """The corners of the box between floors and ceilings; none when a floor lies above its ceiling."""
    if any(lo > hi for lo, hi in zip(c.floors, c.ceilings, strict=True)):
        return []
    return list(product(*zip(c.floors, c.ceilings, strict=True)))


def candidates(c: Chain, budget: Fraction) -> list[Point]:
    """Every vertex of the splits within the plan: a corner that fits, or a point of an edge that costs the whole budget."""
    out: list[Point] = []
    for e in corners(c):
        rest = budget - at_the_end(c, e)
        if rest >= 0:
            out.append(e)
        for i, w in enumerate(weights(c)):
            if w != 0 and c.floors[i] <= e[i] + rest / w <= c.ceilings[i]:
                out.append((*e[:i], e[i] + rest / w, *e[i + 1:]))
    return out


def best(c: Chain, budget: Fraction) -> Fraction | None:
    """The best worth of a split within the plan at this budget, or None when no split fits."""
    return max((worth(c, e) for e in candidates(c, budget)), default=None)


def fits(c: Chain, stages: tuple[int, ...]) -> bool:
    """Whether allowances of at least 0 give these stages their floors within the budget."""
    least = tuple(max(lo, Fraction(0)) if i in stages else Fraction(0) for i, lo in enumerate(c.floors))
    return min(weights(c)) < 0 or at_the_end(c, least) <= c.budget      # a negative weight pays for everything


def irreducible(c: Chain, stages: tuple[int, ...]) -> bool:
    smaller = [s for k in range(len(stages)) for s in combinations(stages, k)]
    return not fits(c, stages) and all(fits(c, s) for s in smaller)


# ------------------------------------------------------------------------------------------- one entry

def recheck(side: Table, cert: Table) -> str | None:
    """None when the sidecar's statement about its plan is decided true and the certificate belongs to it, else a named
    reason."""
    try:
        return form(side, cert) or (split if cert["spec_id"] == "Q.lp_optimal" else conflict)(chain_of(side), side, cert["data"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return f"malformed: {type(e).__name__}: {e}"


def form(side: Table, cert: Table) -> str | None:
    if cert["spec_id"] not in KINDS or side["spec_id"] != cert["spec_id"]:
        return f"kind_mismatch: sidecar {side['spec_id']}, certificate {cert['spec_id']}"
    link, own = KINDS[cert["spec_id"]]
    if set(side) != PLAN_KEYS | own:
        return f"keys_mismatch: {sorted(set(side) ^ (PLAN_KEYS | own))}"
    if side["link"] != f"Custodes.Imaging.Budget.{link}":
        return f"link_mismatch: {side['link']}"
    if not str(side["scope"]).startswith(FIRST_SENTENCE):
        return "scope_missing: the scope does not begin with the sentence of this corpus"
    return None if side["expected"] == "ACCEPT" else f"expected_mismatch: {side['expected']}"


def program_differs(data: Table, rows: list[Point], right: Point) -> str | None:
    """The certificate's program against the one rebuilt from the plan, row by row."""
    if len(data["A"]) != len(rows) or len(data["b"]) != len(rows):
        return f"program_mismatch: {len(data['A'])} rows, the plan has {len(rows)}"
    for i, (row, t) in enumerate(zip(rows, right, strict=True)):
        if (numbers(data["A"][i]), Fraction(data["b"][i])) != (row, t):
            return f"program_mismatch: row {i} is {data['A'][i]} <= {data['b'][i]}, the plan has {[*map(str, row)]} <= {t}"
    return None


def split(c: Chain, side: Table, data: Table) -> str | None:
    n = len(c.factors)
    room = tuple(hi - lo for lo, hi in zip(c.floors, c.ceilings, strict=True))
    if why := program_differs(data, [weights(c), *(unit(c, i) for i in range(n))], (c.budget - at_the_end(c, c.floors), *room)):
        return why
    if numbers(data["c"]) != c.gains:
        return f"program_mismatch: the objective is {data['c']}, the plan has {[*map(str, c.gains)]}"
    e, stated, price = numbers(side["allowances"]), Fraction(side["worth"]), Fraction(side["price"])
    if len(e) != n:
        return f"malformed: {len(e)} allowances for {n} stages"
    for i in range(n):
        if e[i] < c.floors[i]:
            return f"floor_broken: stage {i} is allowed {e[i]}, its floor is {c.floors[i]}"
        if e[i] > c.ceilings[i]:
            return f"ceiling_broken: stage {i} is allowed {e[i]}, its ceiling is {c.ceilings[i]}"
    if not at_the_end(c, e) <= c.budget:
        return f"over_budget: the split costs {at_the_end(c, e)} of {c.budget}"
    if stated != worth(c, e):
        return f"worth_mismatch: the split is worth {worth(c, e)}, not {stated}"
    top = best(c, c.budget)
    if top != stated:
        return f"not_best: a split of the same budget is worth {top}, this one {stated}"
    if price != Fraction(data["y"][0]):
        return f"price_mismatch: the certificate has {data['y'][0]} for its budget row, not {price}"
    for t in (*OTHER_BUDGETS, *(at_the_end(c, corner) for corner in corners(c))):
        other = best(c, t)
        if price < 0 or (other is not None and other > stated + price * (t - c.budget)):
            return f"price_mismatch: at budget {t} a split is worth {other}, the price {price} allows {stated + price * (t - c.budget)}"
    if numbers(data["x"]) != tuple(a - lo for a, lo in zip(e, c.floors, strict=True)):
        return f"witness_mismatch: the certificate has {data['x']} above the floors"
    if Fraction(data["v"]) + worth(c, c.floors) != stated:
        return f"witness_mismatch: value {data['v']} and floors worth {worth(c, c.floors)} do not make {stated}"
    return None


def conflict(c: Chain, side: Table, data: Table) -> str | None:
    n = len(c.factors)
    if why := program_differs(data, [weights(c), *(unit(c, i, -1) for i in range(n))], (c.budget, *(-lo for lo in c.floors))):
        return why
    stages = tuple(i for i in range(n) if i in side["named_stages"])
    if side["named_stages"] != list(stages) or data["rows"] != [0, *(i + 1 for i in stages)]:
        return f"stages_mismatch: stages {side['named_stages']}, rows {data['rows']}"
    if fits(c, stages):
        return f"floors_fit: the floors of the stages {list(stages)} fit into {c.budget}"
    if not irreducible(c, stages):
        return f"not_irreducible: fewer of the stages {list(stages)} do not fit into {c.budget} either"
    return None


# The false entries: (name, what is wrong, named reason, the entry it is made from, the changes of its sidecar, the changes
# of its certificate's data). The first three fields are read by tools/audit/feature_audit.py.
PLANTED: list[tuple[str, str, str, str, Table, Table]] = [
    ("split_over_budget", "costs_7_of_6", "over_budget", "split_optimal",
     {"allowances": ["3/2", "1/2", "2"], "worth": "31/2"}, {"x": ["1/2", "0", "3/2"]}),
    ("set_not_minimal", "stage_1_is_not_needed", "not_irreducible", "floors_over_three_first",
     {"budget": "5/2"}, {"b": ["5/2", "-1", "-1/2", "-1/2"]}),
    ("split_below_floor", "stage_1_gets_half_its_floor", "floor_broken", "split_optimal",
     {"allowances": ["5/4", "1/4", "2"], "worth": "55/4"}, {"x": ["1/4", "-1/4", "3/2"], "v": "23/4"}),
    ("split_not_best", "fits_and_is_worth_less", "not_best", "split_optimal",
     {"allowances": ["1", "1", "2"], "worth": "13"}, {"x": ["0", "1/2", "3/2"], "v": "5"}),
    ("weights_of_earlier_stages", "a_true_certificate_of_another_plan", "program_mismatch", "split_optimal",
     {"allowances": ["3", "1/2", "5/6"], "worth": "21", "price": "1"},
     {"A": [["1", "1", "3"], ["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]], "b": ["3", "2", "3/2", "3/2"],
      "x": ["2", "0", "1/3"], "y": ["1", "5", "0", "0"], "v": "13"}),
    ("shifted_value_as_worth", "the_floors_are_left_out", "worth_mismatch", "split_optimal", {"worth": "11/2"}, {}),
    ("set_can_be_met", "two_cheap_stages_named", "floors_fit", "floors_over_three_first",
     {"named_stages": [1, 2]}, {"rows": [0, 2, 3], "farkas": ["1", "0", "1", "1"]}),
    ("price_overstated", "price_3_for_2", "price_mismatch", "split_optimal", {"price": "3"}, {"y": ["3", "0", "0", "1"]}),
]


def read(stem: str) -> tuple[Table, Table]:
    """The sidecar and the certificate of an entry."""
    if sys.version_info >= (3, 11):
        import tomllib
        return (tomllib.loads((CORPUS / f"{stem}.meta.toml").read_text(encoding="utf-8")),
                json.loads((CORPUS / f"{stem}.json").read_text(encoding="utf-8")))
    raise SystemExit("check_imaging_budget.py needs Python 3.11 or newer (tomllib) to read the sidecars")


def planted_entry(base: str, side_changes: Table, data_changes: Table) -> tuple[Table, Table]:
    side, cert = copy.deepcopy(read(base))
    return {**side, **side_changes}, {**cert, "data": {**cert["data"], **data_changes}}


def main() -> None:
    for p in sorted(CORPUS.glob("*.json")):
        why = recheck(*read(p.stem))
        ok(why is None, f"{p.stem}: {why}")
    for name, how, want, base, side_changes, data_changes in PLANTED:
        why = recheck(*planted_entry(base, side_changes, data_changes))
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
