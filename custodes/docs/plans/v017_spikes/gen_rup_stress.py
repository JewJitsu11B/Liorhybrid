#!/usr/bin/env python3
"""Kernel-cost probe for the owned RUP checker (F2prep/Rup.lean), without any SAT solver.

The complete CNF over k variables (all 2^k full clauses) is unsatisfiable and has a known resolution
refutation: resolve away the last variable level by level, one RUP step with two hints each. This writes
~/f2prep/mod/F2prep/RupStress<k>.lean, which has the kernel check that refutation with `decide +kernel`.
k = 10 gives 1024 clauses and 1023 steps, close to the Arrow base case (992 clauses, IIA over all pairs).

Usage: gen_rup_stress.py k
"""
import itertools
import sys
from pathlib import Path


def main() -> None:
    k = int(sys.argv[1])
    clauses = []
    ids = {}
    for signs in itertools.product((1, -1), repeat=k):
        c = tuple(s * (v + 1) for v, s in enumerate(signs))
        clauses.append(list(c))
        ids[c] = len(clauses)
    steps = []
    nxt = len(clauses) + 1
    level = dict(ids)
    for v in range(k, 0, -1):
        new = {}
        for c, cid in level.items():
            if c[-1] == v:
                base = c[:-1]
                steps.append((nxt, list(base), [cid, level[base + (-v,)]]))
                new[base] = nxt
                nxt += 1
        level = new
    lines = ["import F2prep.Rup", "", "namespace F2prep.RupStress", "open F2prep.Rup", ""]
    chunk = 64
    names = []
    for i in range(0, len(clauses), chunk):
        names.append(f"f{i // chunk}")
        body = ", ".join("[" + ", ".join(map(str, c)) + "]" for c in clauses[i:i + chunk])
        lines.append(f"def {names[-1]} : List Clause := [{body}]")
    lines.append("def cnf : List Clause := " + " ++ ".join(names))
    snames = []
    for i in range(0, len(steps), chunk):
        snames.append(f"s{i // chunk}")
        body = ", ".join(f"({a}, [{', '.join(map(str, c))}], [{', '.join(map(str, h))}])"
                         for a, c, h in steps[i:i + chunk])
        lines.append(f"def {snames[-1]} : List Step := [{body}]")
    lines.append("def proof : List Step := " + " ++ ".join(snames))
    lines += ["", "theorem cnf_unsat : Unsat cnf := check_sound cnf proof (by decide +kernel)", "",
              "end F2prep.RupStress", "", "#print axioms F2prep.RupStress.cnf_unsat", ""]
    out = Path.home() / "f2prep" / "mod" / "F2prep" / f"RupStress{k}.lean"
    out.write_text("\n".join(lines))
    print(f"k={k} clauses={len(clauses)} steps={len(steps)} -> {out}")


if __name__ == "__main__":
    main()
