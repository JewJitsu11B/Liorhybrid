#!/usr/bin/env python3
"""Independent re-check of the Boolean certificates (family F3b, field B): the PROOF only.

Decision 2 (Sam, 17 December 2026): what an Arrow CNF means is certified inside Lean only (`arrowCNF_sound`);
this script never encodes an instance and never decides what a CNF means. It re-reads the CNF and the LRAT and
checks every RUP step with its own unit propagation, sharing no code with custodes_cert (neither the producer
nor the spec decoders) and none with the Lean checker (lean/Custodes/Social/Rup.lean):

  form     every literal nonzero, every variable in 1..nvars, step ids strictly increasing and above the input
           clause count, every hint a positive id below its own step;
  steps    for each step, the negation of its clause is assumed; each hint, in order, must name a clause present
           (an input clause or an earlier step), and under the assumptions it must be falsified (conflict: the
           step holds) or unit (its one open literal is assumed); a hint clause with two open literals, or the
           hints running out without a conflict, refuses the step;
  result   some step derives the empty clause.

B.sat_unsat carries its CNF. B.arrow_base does not (Lean generates it); its proof is re-checked against the DIMACS
file the pinned producer refuted, copied in python/corpus/sat/src/ and pinned below by sha256. That the file is the
CNF Lean generates is proved in Lean (`ArrowDimacs.file_eq`, three voters), not here.

Each certificate has a sidecar (`<name>.meta.toml`) whose `expected` is ACCEPT or REJECT; the corpus of satisfiable
CNFs (python/corpus/sat/satisfiable/) must be REJECTed, and there the sidecar's recorded satisfying assignment is
evaluated against the CNF (evaluation only). A certificate given on the command line without a sidecar is expected
to be ACCEPTed.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_sat.py [certificate.json ...]     (default: python/corpus/sat/**/*.json)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus" / "sat"
SRC = CORPUS / "src"
# (voters, alts, iia_mode) -> the producer's DIMACS file and its sha256
PINNED = {
    (2, 3, "all"): ("arrow_2x3_all.cnf", "83a868d86a21b205d9f23fc2e8762c80252895dd90e23ac241cd2c0a69da9a4d"),
    (3, 3, "all"): ("arrow_3x3_all.cnf", "e63c4581955b40118c7beb2b4f6f504f28ecf18ac478c9520cfadda8f2f9ddb3"),
}
MAX_STEPS = 1_000_000
npass = nfail = 0


def ok(name: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def read_dimacs(text: str) -> tuple[int, list[list[int]]]:
    nvars = -1
    clauses: list[list[int]] = []
    cur: list[int] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] == "c":
            continue
        if s[0] == "p":
            nvars = int(s.split()[2])
            continue
        for tok in s.split():
            x = int(tok)
            if x == 0:
                clauses.append(cur)
                cur = []
            else:
                cur.append(x)
    if cur or nvars < 0:
        raise ValueError("malformed DIMACS file")
    return nvars, clauses


def form(nvars: int, cnf: list[Any], lrat: list[Any], nclauses: int | None) -> str | None:
    """None if the certificate is well formed, else the reason."""
    for k, c0 in enumerate(cnf):
        if not isinstance(c0, list):
            return f"form: clause {k + 1} is not a list"
        c: list[Any] = c0  # pyright: ignore[reportUnknownVariableType]
        for x in c:
            if not is_int(x):
                return f"form: clause {k + 1} has a non-integer literal"
            if x == 0:
                return f"form: literal 0 in clause {k + 1}"
            if abs(x) > nvars:
                return f"form: variable {abs(x)} of clause {k + 1} outside 1..{nvars}"
    if not lrat or len(lrat) > MAX_STEPS:
        return "form: the proof has no steps (or too many)"
    last = nclauses if nclauses is not None else 0
    for k, s0 in enumerate(lrat):
        s: list[Any] = s0 if isinstance(s0, list) else []  # pyright: ignore[reportUnknownVariableType]
        if not (len(s) == 3 and is_int(s[0]) and isinstance(s[1], list) and isinstance(s[2], list)):
            return f"form: step {k} is not [id, [literals], [hints]]"
        if s[0] <= last:
            return f"form: step ids strictly increase above the input clauses (step {k} has id {s[0]} after {last})"
        last = s[0]
        lits: list[Any] = s[1]  # pyright: ignore[reportUnknownVariableType]
        hints: list[Any] = s[2]  # pyright: ignore[reportUnknownVariableType]
        for x in lits:
            if not is_int(x) or x == 0:
                return f"form: literal 0 (or a non-integer) in step {s[0]}"
            if abs(x) > nvars:
                return f"form: variable {abs(x)} of step {s[0]} outside 1..{nvars}"
        for h in hints:
            if not is_int(h) or h <= 0:
                return f"form: hint {h!r} of step {s[0]} is not a positive id (RAT hints are not accepted)"
            if h >= s[0]:
                return f"form: hint {h} of step {s[0]} does not refer to an earlier id"
    return None


def rup(cnf: list[list[int]], lrat: list[list[Any]]) -> str | None:
    """None if every step is a RUP consequence with its hints and the empty clause is derived."""
    db: dict[int, list[int]] = {i + 1: c for i, c in enumerate(cnf)}
    empty = False
    for sid, clause, hints in lrat:
        val: dict[int, bool] = {}
        for x in clause:              # assume the negation of the step clause
            val[abs(x)] = x < 0
        conflict = False
        for h in hints:
            c = db.get(h)
            if c is None:
                return f"step {sid}: hint {h} names no clause present"
            open_lits = [x for x in c if val.get(abs(x)) != (x < 0)]   # x not falsified
            if not open_lits:
                conflict = True
                break
            if len(open_lits) > 1:
                return f"step {sid}: hint {h} is neither unit nor falsified"
            u = open_lits[0]
            val[abs(u)] = u > 0
        if not conflict:
            return f"step {sid}: no conflict after its hints"
        db[sid] = list(clause)
        if not clause:
            empty = True
    if not empty:
        return "no step derives the empty clause"
    return None


def sidecar(path: Path) -> dict[str, Any] | None:
    side = path.with_name(path.stem + ".meta.toml")
    if not side.exists():
        return None
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(side.read_text())
    raise SystemExit("check_sat.py needs Python 3.11+ (tomllib) to read sidecars")


def satisfies(true_vars: set[int], cnf: list[list[int]]) -> bool:
    return all(any((x in true_vars) if x > 0 else (-x not in true_vars) for x in c) for c in cnf)


def verdict(cert: dict[str, Any]) -> tuple[str | None, list[list[int]] | None]:
    """(None or the reason for refusing, the CNF read)."""
    spec, data0 = cert.get("spec_id"), cert.get("data")
    if cert.get("schema") != "custodes.cert/1" or cert.get("field") != "B" or not isinstance(data0, dict):
        return "envelope: not a custodes.cert/1 certificate of field B", None
    data = cast("dict[str, Any]", data0)
    core = {k: cert[k] for k in ("schema", "spec_id", "field", "data")}
    canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(canon.encode()).hexdigest() != cert.get("sha256"):
        return "envelope: sha256 does not match the content", None
    lrat0: object = data.get("lrat")
    if not isinstance(lrat0, list):
        return "form: lrat is not a list", None
    lrat: list[Any] = lrat0  # pyright: ignore[reportUnknownVariableType]
    if spec == "B.sat_unsat":
        nvars, cnf0 = data.get("nvars"), data.get("cnf")
        if not (isinstance(nvars, int) and is_int(nvars)) or not isinstance(cnf0, list):
            return "form: nvars and cnf", None
        cnf = cast("list[list[int]]", cnf0)
        why = form(nvars, cnf, lrat, len(cnf))
        return (why or rup(cnf, lrat)), cnf
    if spec == "B.arrow_base":
        key = cast("tuple[int, int, str]", (data.get("voters"), data.get("alts"), data.get("iia_mode")))
        if key not in PINNED:
            return f"no pinned DIMACS file for the instance {key}", None
        name, pin = PINNED[key]
        p = SRC / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != pin:
            return f"pinned DIMACS file {name}: missing or sha256 differs from the pin", None
        nvars, cnf = read_dimacs(p.read_text())
        why = form(nvars, [], lrat, len(cnf))
        return (why or rup(cnf, lrat)), cnf
    return f"unknown spec {spec!r}", None


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check_file(path: Path) -> None:
    cert = json.loads(path.read_text(), object_pairs_hook=once)
    meta = sidecar(path)
    expected = meta.get("expected", "ACCEPT") if meta else "ACCEPT"
    why, cnf = verdict(cert)
    name = path.name
    if expected == "ACCEPT":
        ok(f"{name}: {why}", why is None)
    else:
        ok(f"{name}: expected REJECT, but the proof is accepted", why is not None)
        assign = (meta or {}).get("satisfying_assignment")
        if assign is not None and cnf is not None:
            ok(f"{name}: the recorded assignment does not satisfy the CNF", satisfies(set(assign), cnf))


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] or sorted(CORPUS.glob("*.json")) + sorted((CORPUS / "satisfiable").glob("*.json"))
    for f in files:
        try:
            check_file(f)
        except (ValueError, KeyError, TypeError, OSError) as e:
            ok(f"{f.name}: unreadable ({e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
