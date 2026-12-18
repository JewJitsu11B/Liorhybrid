#!/usr/bin/env python3
"""Arrow base-case CNF encoder (F3b feasibility spike for Custodiet Scientiam v0.1.7).

Encodes: there is a social welfare function for N voters and M alternatives (default 2 and 3) that maps
every profile of strict rankings to a strict social ranking and satisfies Pareto, independence of
irrelevant alternatives (IIA) and non-dictatorship. Arrow's theorem says this is impossible; for the
base case the CNF is unsatisfiable. The approach follows Tang and Lin (2009), citation unvalidated.

Variables. For every profile R (a tuple of N rankings) and every unordered pair {x, y} with x < y,
the variable p(R, x, y) is true when society ranks x above y at R and false when it ranks y above x.
Using one variable per unordered pair makes asymmetry and completeness hold by construction.

Clauses.
  transitivity  for M = 3, forbid the two social 3-cycles at every profile (for M > 3, every ordered triple)
  Pareto        if every voter ranks x above y at R, society ranks x above y at R (unit clause)
  IIA           for each pair {x, y} and profiles R, R' that agree on {x, y} voter by voter,
                p(R, x, y) <-> p(R', x, y). Mode "all" writes every pair of profiles (the literal axiom);
                mode "chain" links consecutive profiles in each class (equivalent, smaller).
  nondictator   for each voter i, some profile and pair where i ranks x above y and society does not.

The scope of the resulting certificate is this finite instance only. The step from the base case to
the general theorem is a cited result, never certified by this CNF.

Usage: arrow_cnf.py [--voters N] [--alts M] [--iia all|chain] [--drop AXIOM] [-o out.cnf] [--z3]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from collections import defaultdict
from typing import Any


def build(voters: int, alts: int, iia: str, drop: set[str]) -> tuple[int, list[list[int]], dict[str, int]]:
    rankings = list(itertools.permutations(range(alts)))  # best first
    profiles = list(itertools.product(rankings, repeat=voters))
    pairs = list(itertools.combinations(range(alts), 2))
    var: dict[tuple[int, int, int], int] = {}
    for r in range(len(profiles)):
        for x, y in pairs:
            var[(r, x, y)] = len(var) + 1

    def lit(r: int, x: int, y: int) -> int:
        """Literal for 'society ranks x above y at profile r'."""
        return var[(r, x, y)] if x < y else -var[(r, y, x)]

    def above(ranking: tuple[int, ...], x: int, y: int) -> bool:
        return ranking.index(x) < ranking.index(y)

    clauses: list[list[int]] = []
    counts: dict[str, int] = {}

    def add(kind: str, c: list[int]) -> None:
        if kind in drop:
            return
        clauses.append(c)
        counts[kind] = counts.get(kind, 0) + 1

    for r in range(len(profiles)):
        for x, y, z in itertools.permutations(range(alts), 3):
            if alts == 3 and not (x < y and x < z):
                continue  # for 3 alternatives the two cycles starting at 0 cover every cyclic triple
            # not (x>y and y>z and z>x): forbids the cycle x>y>z>x
            add("transitivity", [-lit(r, x, y), -lit(r, y, z), -lit(r, z, x)])
    for r, prof in enumerate(profiles):
        for x, y in itertools.permutations(range(alts), 2):
            if all(above(b, x, y) for b in prof):
                add("pareto", [lit(r, x, y)])
    for x, y in pairs:
        classes: dict[tuple[bool, ...], list[int]] = defaultdict(list)
        for r, prof in enumerate(profiles):
            classes[tuple(above(b, x, y) for b in prof)].append(r)
        for members in classes.values():
            links = (
                itertools.combinations(members, 2) if iia == "all" else zip(members, members[1:])
            )
            for r1, r2 in links:
                add("iia", [-lit(r1, x, y), lit(r2, x, y)])
                add("iia", [lit(r1, x, y), -lit(r2, x, y)])
    for i in range(voters):
        c: list[int] = []
        for r, prof in enumerate(profiles):
            for x, y in itertools.permutations(range(alts), 2):
                if above(prof[i], x, y):
                    c.append(-lit(r, x, y))
        add("nondictator", c)
    return len(var), clauses, counts


def dimacs(nvars: int, clauses: list[list[int]], header: list[str]) -> str:
    out = [f"c {h}" for h in header]
    out.append(f"p cnf {nvars} {len(clauses)}")
    out.extend(" ".join(map(str, c)) + " 0" for c in clauses)
    return "\n".join(out) + "\n"


def z3_decide(nvars: int, clauses: list[list[int]]) -> str:
    import importlib
    # already installed in the custodes venv; used only as a sanity check. Untyped: the one Any boundary.
    z3: Any = importlib.import_module("z3")

    z3.set_param("parallel.enable", False)
    s = z3.Solver()
    b: list[Any] = [None] + [z3.Bool(f"v{i}") for i in range(1, nvars + 1)]
    for c in clauses:
        s.add(z3.Or([b[l] if l > 0 else z3.Not(b[-l]) for l in c]))
    return str(s.check())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voters", type=int, default=2)
    ap.add_argument("--alts", type=int, default=3)
    ap.add_argument("--iia", choices=["all", "chain"], default="all")
    ap.add_argument("--drop", action="append", default=[], choices=["transitivity", "pareto", "iia", "nondictator"])
    ap.add_argument("-o", "--out")
    ap.add_argument("--z3", action="store_true")
    a = ap.parse_args()
    nvars, clauses, counts = build(a.voters, a.alts, a.iia, set(a.drop))
    lits = sum(len(c) for c in clauses)
    summary = (
        f"voters={a.voters} alts={a.alts} iia={a.iia} drop={','.join(a.drop) or '-'} "
        f"vars={nvars} clauses={len(clauses)} literals={lits} "
        + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    if a.out:
        header = [
            "Arrow base case (Tang and Lin 2009, citation unvalidated); finite instance only",
            summary,
        ]
        with open(a.out, "w", newline="\n") as f:
            f.write(dimacs(nvars, clauses, header))
    if a.z3:
        summary += f" z3={z3_decide(nvars, clauses)}"
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
