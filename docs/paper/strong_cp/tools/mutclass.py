"""Classify the silent survivors of tools/mutate.py (exit 0 and byte-identical output).

A silent survivor is either killed by a stronger check or justified. This tool sorts them into the classes below by
comparing the original and mutated source line; every class is a reason the mutant cannot change a verdict on the
inputs the script checks. A survivor that fits no class is printed as OTHER and needs a written justification.

  CONJ      a conjunction weakened to a disjunction (or a condition forced with `or True` / `and False`) inside a check
            whose every conjunct holds: the mutant can only differ if a conjunct fails, which is itself a FAIL
  BOUNDARY  < <-> <=, > <-> >=: equal only at the boundary value, which no checked quantity attains
  SELFTEST  inside a harness self-test (a test of the test); the assertion still holds on the mutated arguments
  FAILPATH  text built only when a check fails (failure message, assertion message, countermodel print, diagnostic
            list), or the exit call sys.exit(None),
            which exits 0 like exit_code(0) when no check fails
  THRESHOLD a number compared with <, <=, >, >= moved (a tolerance loosened, a bound shifted by 1) without crossing
            the checked value; a wrong value is caught by the value's own mutants
  SPELLING  the same value written differently: 1e-40 / 1E-40, a None default (Pint: None = dimensionless), the start
            of a sum (Fr(0), sp.Integer(0) against Python's 0), a z3 symbol name,
            an unused dataclass default, a type alias
  JUSTIFIED an OTHER survivor whose source line has a written justification in the --justify file
            (lines "<script basename> <line> <reason>"; the reason applies to every silent survivor on that line)

Usage: python3 tools/mutclass.py <mutate output> [--script SCRIPT] [--justify FILE]
prints per-class counts, the justified survivors with their reasons, and the OTHER survivors.
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable

import libcst as cst

SURV = re.compile(r"SURVIVED \[(silent|output)\] #(\d+) line (\d+)\n   - (.*)\n   \+ (.*)")


def classify(before: str, after: str, selftest_lines: set[int], line: int) -> str:
    if line in selftest_lines or "self-test" in before:
        return "SELFTEST"
    if selftest_lines and re.match(r"^(PASSES|FAILS): list\[int\] = \[0\]$", before.strip()):
        return "SELFTEST"     # the self-test sets both counters and resets them to 0 before the first check
    if "sys.exit(None)" in after or "countermodel" in before:
        return "FAILPATH"
    if before.strip().startswith("assert ") and before.split(",")[0] == after.split(",")[0] and '"' in before.split(",", 1)[-1]:
        return "FAILPATH"     # only the message of an assertion changed
    sym = re.compile(r'(ints|z3\.Int|z3\.Real)\((f?"[^"]*"|None)')
    if sym.search(before) and sym.sub("SYM(", before) == sym.sub("SYM(", after):
        return "SPELLING"     # a z3 symbol name: names do not affect satisfiability
    if any(k in before for k in ("bad.append", "certified ", ".join(bad)", "FAIL", "falsifying")):
        return "FAILPATH"
    b, a = before.replace(" ", ""), after.replace(" ", "")
    if a.replace("or", "and", 1) == b or (" or " in after and after.replace(" or ", " and ") == before.replace(" or ", " and ")
                                           and after.count(" or ") > before.count(" or ")):
        return "CONJ"
    if "orTrue" in a or "andFalse" in a:
        return "CONJ"
    head = before.rstrip()
    if after.startswith(head) and after[len(head):].lstrip().startswith("or "):   # multi-line conjunction
        return "CONJ"
    for x, y in (("<=", "<"), (">=", ">")):
        if a.replace(x, y) == b.replace(x, y) and a != b:
            return "BOUNDARY"
    num = r"[0-9][0-9.eE+-]*"
    cmp_r = re.compile(r"(<=|>=|<|>) *(" + num + ")|(" + num + r") *(<=|>=|<|>)")
    if cmp_r.sub("CMP", before) == cmp_r.sub("CMP", after) and before != after:
        return "THRESHOLD"
    for zero in ("Fr(0)", "sp.Integer(0)"):    # sum(..., zero) -> sum(...): the default start 0 is the same zero
        if zero in before and after == before.replace(", " + zero + ")", ", )", 1):
            return "SPELLING"
    parts = before.split('"dimensionless"')
    if any(after == '"dimensionless"'.join(parts[:k]) + "None" + '"dimensionless"'.join(parts[k:])
           for k in range(1, len(parts))):
        return "SPELLING"     # Pint's unit None is dimensionless
    if a.lower() == b.lower() and re.search(r"\d[eE]-?\d", before):
        return "SPELLING"
    if re.match(r"^\w+(: [\w\[\], .|]+)? = ", before) and ("= None" in after and "= None" not in before):
        return "SPELLING"
    return "OTHER"


def full_change(script: str) -> Callable[[int], tuple[str, str]]:
    """For a mutant whose first line is unchanged (the change is on a continuation line of a multi-line statement),
    rebuild it with mutmut and return the removed and added lines, each joined into one string."""
    from mutmut.mutation.file_mutation import create_mutations, deep_replace
    code = open(script, encoding="utf-8").read()
    here = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="mutclass_")
    with open(os.path.join(tmp, "setup.cfg"), "w", encoding="utf-8") as fh:   # mutmut reads its config from cwd
        fh.write("[mutmut]\nsource_paths=.\n")
    os.chdir(tmp)
    try:
        module, muts, _, _ = create_mutations(script, code)
    finally:
        os.chdir(here)

    def change(idx: int) -> tuple[str, str]:
        m = muts[idx]
        tree = deep_replace(module, m.original_node, m.mutated_node)
        assert isinstance(tree, cst.Module)
        new = tree.code
        d = [ln for ln in difflib.unified_diff(code.splitlines(), new.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
        return " ".join(ln[1:].strip() for ln in d if ln[0] == "-"), " ".join(ln[1:].strip() for ln in d if ln[0] == "+")
    return change


def selftest_span(script: str) -> set[int]:
    """Line numbers of the body of `def selftest` (if any)."""
    lines = open(script, encoding="utf-8").read().splitlines()
    out: set[int] = set()
    inside = False
    for k, ln in enumerate(lines, 1):
        if ln.startswith("def selftest"):
            inside = True
            continue
        if inside and ln and not ln.startswith((" ", "\t")):
            inside = False
        if inside:
            out.add(k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--script", default="")
    ap.add_argument("--justify", default="")
    a = ap.parse_args()
    why: dict[int, str] = {}
    if a.justify and a.script:
        base = a.script.split("/")[-1]
        for ln in open(a.justify, encoding="utf-8").read().splitlines():
            parts = ln.split(maxsplit=2)
            if len(parts) == 3 and parts[0] == base and parts[1].isdigit():
                why[int(parts[1])] = parts[2]
    txt = open(a.report, encoding="utf-8").read()
    st = selftest_span(a.script) if a.script else set()
    change = full_change(os.path.abspath(a.script)) if a.script else None
    cnt: Counter[str] = Counter()
    other: list[str] = []
    just: list[str] = []
    for kind, idx, line, before, after in SURV.findall(txt):
        if kind != "silent":
            continue
        if before.strip() == after.strip() and change is not None:
            before, after = change(int(idx))
        c = classify(before, after, st, int(line))
        if c == "OTHER" and int(line) in why:
            c = "JUSTIFIED"
            just.append(f"#{idx} line {line}: {why[int(line)]}")
        cnt[c] += 1
        if c == "OTHER":
            other.append(f"#{idx} line {line}\n   - {before}\n   + {after}")
    print(" ".join(f"{k} {cnt[k]}" for k in ("CONJ", "BOUNDARY", "THRESHOLD", "SELFTEST", "FAILPATH", "SPELLING", "JUSTIFIED", "OTHER")))
    for j in just:
        print("JUSTIFIED", j)
    for o in other:
        print(o)


if __name__ == "__main__":
    main()
