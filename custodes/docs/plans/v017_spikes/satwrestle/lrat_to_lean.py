"""Turn (CNF, LRAT) into a Lean module checked by the prototype RUP checker (F2prep.Rup) with decide +kernel.

Usage: lrat_to_lean.py CNF LRAT MODNAME  -> writes ~/f2prep/mod/F2prep/MODNAME.lean

The proof is trimmed to the steps the empty clause depends on (untrusted preprocessing: the kernel checks
whatever is emitted). The CNF is the full input, so the theorem is Unsat of the whole Arrow CNF.
"""
import sys
from pathlib import Path


def read_cnf(path):
    out, cur = [], []
    for line in open(path):
        if line[:1] in ("c", "p") or not line.strip():
            continue
        for t in line.split():
            v = int(t)
            if v == 0:
                out.append(cur)
                cur = []
            else:
                cur.append(v)
    return out


def main(cnf, lrat, mod):
    clauses = read_cnf(cnf)
    n = len(clauses)
    steps, empty = {}, None
    for line in open(lrat):
        t = line.split()
        if not t or t[1] == "d":
            continue
        nums = [int(x) for x in t[1:]]
        z = nums.index(0)
        sid = int(t[0])
        steps[sid] = (nums[:z], nums[z + 1:-1])
        if z == 0:
            empty = sid
            break
    core, stack = set(), [empty]
    while stack:
        s = stack.pop()
        if s in core or s not in steps:
            continue
        core.add(s)
        stack.extend(h for h in steps[s][1] if h > n)
    proof = [(s, *steps[s]) for s in sorted(core)]
    L = ["import F2prep.Rup", "", "set_option maxHeartbeats 0", "set_option maxRecDepth 100000", "", f"namespace F2prep.{mod}", "open F2prep.Rup", ""]
    names = []
    for i in range(0, n, 32):
        names.append(f"f{i // 32}")
        L.append(f"def {names[-1]} : List Clause := [" + ", ".join("[" + ", ".join(map(str, c)) + "]" for c in clauses[i:i + 32]) + "]")
    L.append("def cnf : List Clause := " + " ++ ".join(names))
    sn = []
    for i in range(0, len(proof), 2):
        sn.append(f"s{i // 2}")
        L.append(f"def {sn[-1]} : List Step := [" + ", ".join(
            f"({a}, [{', '.join(map(str, c))}], [{', '.join(map(str, h))}])" for a, c, h in proof[i:i + 2]) + "]")
    L.append("def proof : List Step := " + " ++ ".join(sn))
    L += ["", "theorem cnf_unsat : Unsat cnf := check_sound cnf proof (by decide +kernel)", "",
          f"end F2prep.{mod}", "", f"#print axioms F2prep.{mod}.cnf_unsat", ""]
    out = Path.home() / "f2prep" / "mod" / "F2prep" / f"{mod}.lean"
    out.write_text("\n".join(L))
    print(f"{mod}: {n} input clauses, {len(proof)} proof steps, {sum(len(h) for _, _, h in proof)} hints -> {out.name}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
