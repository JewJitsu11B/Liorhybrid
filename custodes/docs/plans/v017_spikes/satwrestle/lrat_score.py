"""Independent LRAT checker and scorer for the solver contest (shares no code with any solver).

Usage: lrat_score.py CNF LRAT  ->  prints one JSON line.

Checks every addition step by unit propagation over its hints, in order (RUP). A negative hint marks a RAT
step: it is counted and the proof is disqualified (the owned Lean checker is RUP-only). The proof must end
in the empty clause. Then trims: walks back from the empty clause through the hints and keeps only the steps
it reaches; that core is what a Lean certificate would contain.
"""
import json
import sys


def read_cnf(path):
    clauses, cur = [], []
    with open(path) as f:
        for line in f:
            if line[:1] in ("c", "p") or not line.strip():
                continue
            for tok in line.split():
                v = int(tok)
                if v == 0:
                    clauses.append(cur)
                    cur = []
                else:
                    cur.append(v)
    return clauses


def main(cnf_path, lrat_path):
    db = {i + 1: c for i, c in enumerate(read_cnf(cnf_path))}
    width = {i: len(c) for i, c in db.items()}   # every clause ever added, for the visit count
    n_input = len(db)
    steps = {}            # id -> (clause, hints)
    order = []
    rat = 0
    dels = 0
    bad = None
    empty_id = None
    with open(lrat_path) as f:
        for ln, line in enumerate(f, 1):
            t = line.split()
            if not t or t[0] == "c":
                continue
            sid = int(t[0])
            if t[1] == "d":
                for x in t[2:]:
                    x = int(x)
                    if x:
                        db.pop(x, None)
                        dels += 1
                continue
            nums = [int(x) for x in t[1:]]
            z = nums.index(0)
            clause, hints = nums[:z], nums[z + 1:-1]
            if any(h < 0 for h in hints):
                rat += 1
                bad = bad or f"RAT step at line {ln}"
                db[sid] = clause
                continue
            # RUP: falsify the clause, then the hints must propagate to a conflict, in order.
            assign = {-l for l in clause}
            ok = False
            for h in hints:
                c = db.get(h)
                if c is None:
                    bad = bad or f"step {sid}: hint {h} not in database"
                    break
                unassigned = [l for l in c if -l not in assign]
                if any(l in assign for l in c):
                    bad = bad or f"step {sid}: hint {h} already satisfied"
                    break
                if not unassigned:
                    ok = True
                    break
                if len(unassigned) == 1:
                    assign.add(unassigned[0])
                else:
                    bad = bad or f"step {sid}: hint {h} not unit"
                    break
            if not ok:
                bad = bad or f"step {sid}: no conflict"
                break
            db[sid] = clause
            width[sid] = len(clause)
            steps[sid] = (clause, hints)
            order.append(sid)
            if not clause:
                empty_id = sid
                break
    if empty_id is None and bad is None:
        bad = "no empty clause"
    # trim: steps reachable from the empty clause
    core = set()
    if empty_id is not None:
        stack = [empty_id]
        while stack:
            s = stack.pop()
            if s in core or s not in steps:
                continue
            core.add(s)
            stack.extend(h for h in steps[s][1] if h > n_input)
    used_inputs = set()
    for s in core:
        used_inputs.update(h for h in steps[s][1] if h <= n_input)
    print(json.dumps({
        "valid_rup": bad is None,
        "error": bad,
        "rat_steps": rat,
        "steps": len(order),
        "deletions": dels,
        "hints": sum(len(steps[s][1]) for s in order),
        "core_steps": len(core),
        "core_hints": sum(len(steps[s][1]) for s in core),
        "core_lit_visits": sum(width[h] for s in core for h in steps[s][1]),
        "core_max_hints": max((len(steps[s][1]) for s in core), default=0),
        "core_max_width": max((len(steps[s][0]) for s in core), default=0),
        "inputs_used": len(used_inputs),
        "inputs": n_input,
    }))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
