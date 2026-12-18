#!/usr/bin/env python3
"""Write the Boolean-certificate corpus (family F3b, field B) and its planted faults.

    python python/gen_sat_corpus.py            write python/corpus/sat/ and python/faults/sat/
    python python/gen_sat_corpus.py --check    regenerate in memory and compare with the files (exit 1 on a diff)
    python python/gen_sat_corpus.py --solve    first re-run the pinned producer on pigeonhole_4_3 (CaDiCaL plus
                                               drat-trim, custodes_cert.sat) and replace its stored LRAT

Inputs (python/corpus/sat/src/, copies of what the pinned producer was given and wrote; sha256 in the sidecars):
the Arrow DIMACS files and LRAT proofs of step 12 (`ArrowBase.lean` refutes `arrowCNF` with the same proofs), and
the LRAT of pigeonhole_4_3. The satisfiable Arrow CNFs (one axiom group dropped) are written by the untrusted
encoder tools/sat/arrow_cnf.py; Z3 finds the satisfying assignment each sidecar records. Nothing here is trusted:
the kernel checks every certificate, python/check_sat.py re-checks every proof.

Corpus (ACCEPT): poc_3var, pigeonhole_4_3 (B.sat_unsat), arrow_2x3, arrow_3x3 (B.arrow_base). Satisfiable
(REJECT, python/corpus/sat/satisfiable/): arrow_2x3_drop_<axiom> for the four axiom groups, each the 2x3 CNF without
that group, with the arrow_2x3 proof attached.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from custodes_cert import schema, specs  # noqa: E402
from custodes_cert import sat as satp  # noqa: E402

CORPUS = HERE / "corpus" / "sat"
SRC = CORPUS / "src"
SATIS = CORPUS / "satisfiable"
FAULTS = HERE / "faults" / "sat"
ENCODER = HERE.parent / "tools" / "sat" / "arrow_cnf.py"
GROUPS = ("transitivity", "pareto", "iia", "nondictator")
ARROW = ("Arrow 1951 (theorem); Tang and Lin 2009 (the SAT encoding and the reduction from the base case); "
         "both citations validated, docs/CITATIONS_VALIDATED.md rows arrow1951 and tanglin2009")
PRODUCER = "CaDiCaL 3.1.1 (DRAT) and drat-trim 2e3b2dc0 (LRAT), pins in tools/sat/pins.toml; untrusted"

Files = dict[Path, str]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def toml_val(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_val(x) for x in cast("list[object]", v)) + "]"
    return json.dumps(str(v), ensure_ascii=False)


def sidecar(name: str, fields: dict[str, object]) -> str:
    out = [f"# provenance for {name}.json (not part of the hashed certificate)"]
    out += [f"{k} = {toml_val(v)}" for k, v in fields.items()]
    return "\n".join(out) + "\n"


def cert_text(spec_id: str, data: dict[str, Any]) -> str:
    c = schema.make(spec_id, specs.get(spec_id).field, data)
    return json.dumps(c, separators=(",", ":"), ensure_ascii=False) + "\n"


def encoder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("arrow_cnf", ENCODER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pigeonhole(p: int, h: int) -> tuple[int, list[list[int]]]:
    """p pigeons, h holes; variable 3 i + j + 1 (for h = 3) says pigeon i sits in hole j."""
    def v(i: int, j: int) -> int:
        return i * h + j + 1
    cl = [[v(i, j) for j in range(h)] for i in range(p)]
    cl += [[-v(i, j), -v(k, j)] for j in range(h) for i in range(p) for k in range(i + 1, p)]
    return p * h, cl


def z3_model(nvars: int, clauses: list[list[int]]) -> list[int]:
    z3: Any = importlib.import_module("z3")   # untyped third-party module: the one Any boundary

    z3.set_param("parallel.enable", False)
    s = z3.Solver()
    b = [z3.Bool(f"v{i}") for i in range(nvars + 1)]
    for c in clauses:
        s.add(z3.Or([b[x] if x > 0 else z3.Not(b[-x]) for x in c]))
    if s.check() != z3.sat:
        raise SystemExit("gen_sat_corpus: expected a satisfiable CNF")
    m = s.model()
    return [v for v in range(1, nvars + 1) if z3.is_true(m.eval(b[v], model_completion=True))]


def recorded_assignment(path: Path) -> list[int] | None:
    if not path.exists():
        return None
    if sys.version_info >= (3, 11):
        import tomllib
        a = tomllib.loads(path.read_text()).get("satisfying_assignment")
        return [int(x) for x in a] if isinstance(a, list) else None
    raise SystemExit("gen_sat_corpus.py needs Python 3.11+ (tomllib)")


def build(solve: bool) -> Files:
    out: Files = {}
    enc = encoder()

    def put(d: Path, name: str, spec_id: str, data: dict[str, Any], meta: dict[str, object]) -> None:
        out[d / f"{name}.json"] = cert_text(spec_id, data)
        out[d / f"{name}.meta.toml"] = sidecar(name, {"spec_id": spec_id, **meta})

    # poc_3var: the proof of concept of Rup.lean (cnf3, lrat3), in DIMACS literals
    poc_steps: list[tuple[int, list[int], list[int]]] = [(5, [2], [1, 2]), (6, [], [5, 3, 4])]
    put(CORPUS, "poc_3var", "B.sat_unsat",
        specs.produce("B.sat_unsat", 3, [[1, 2], [-1, 2], [-2, 3], [-2, -3]],
                      poc_steps)["data"],
        {"source": "constructed (the proof of concept of lean/Custodes/Social/Rup.lean, cnf3 and lrat3)",
         "citation_status": "constructed", "assumptions": "none",
         "claim": "(x1 or x2), (not x1 or x2), (not x2 or x3), (not x2 or not x3) has no satisfying assignment",
         "scope": specs_sat_scope("B.sat_unsat"), "expected": "ACCEPT"})

    # pigeonhole_4_3: 4 pigeons do not fit in 3 holes
    nv, php = pigeonhole(4, 3)
    lp = SRC / "pigeonhole_4_3.lrat"
    if solve:
        lp.write_text(satp.solve_text(nv, php))
    ltext = lp.read_text()
    steps = satp.read_lrat(ltext, len(php))
    put(CORPUS, "pigeonhole_4_3", "B.sat_unsat", specs.produce("B.sat_unsat", nv, php, steps)["data"],
        {"source": "constructed; the classic pigeonhole formula (Cook and Reckhow 1979 for its proof complexity, "
                   "citation validated, docs/CITATIONS_VALIDATED.md row cookreckhow1979)",
         "citation_status": "constructed",
         "assumptions": "variable 3 i + j + 1 says pigeon i (0..3) sits in hole j (0..2)",
         "claim": "no assignment puts every one of 4 pigeons in one of 3 holes with no hole holding two",
         "scope": specs_sat_scope("B.sat_unsat"), "expected": "ACCEPT", "producer": PRODUCER,
         "lrat_file": "src/pigeonhole_4_3.lrat", "lrat_sha256": sha(ltext.encode())})

    # the Arrow base cases (the LRAT of step 12; the CNF is Lean's)
    proofs: dict[int, list[satp.Step]] = {}
    for voters in (2, 3):
        cnf_p = SRC / f"arrow_{voters}x3_all.cnf"
        lrat_p = SRC / f"cad_drat_arrow_{voters}x3_all_0.lrat"
        _, cnf = satp.read_dimacs(cnf_p.read_text())
        proof = satp.read_lrat(lrat_p.read_text(), len(cnf))
        proofs[voters] = proof
        put(CORPUS, f"arrow_{voters}x3", "B.arrow_base", specs.produce("B.arrow_base", voters, 3, proof)["data"],
            {"source": ARROW, "citation_status": "validated",
             "assumptions": f"{voters} voters, 3 alternatives, strict rankings; IIA over every pair of profiles "
                            f"(iia_mode all, decision 1)",
             "claim": f"no social welfare function for {voters} voters and 3 alternatives satisfies Pareto, "
                      f"IIA and non-dictatorship",
             "scope": specs_sat_scope("B.arrow_base").format(voters=voters, alts=3), "expected": "ACCEPT",
             "library_theorem": f"Custodes.Social.ArrowBase.arrow_{voters}x3", "iia_mode": "all",
             "producer": PRODUCER, "cnf_file": f"src/{cnf_p.name}", "cnf_sha256": sha(cnf_p.read_bytes()),
             "cnf_meaning": "the CNF is generated inside Lean (Arrow.arrowCNF); the file is what the producer "
                            "was given" + (" (ArrowDimacs.file_eq proves them equal)" if voters == 3 else ""),
             "lrat_file": f"src/{lrat_p.name}", "lrat_sha256": sha(lrat_p.read_bytes())})

    # satisfiable: one axiom group dropped from the 2x3 CNF; the arrow_2x3 proof attached must be refused
    for g in GROUPS:
        nv2, cl, _ = enc.build(2, 3, "all", {g})
        name = f"arrow_2x3_drop_{g}"
        side = SATIS / f"{name}.meta.toml"
        model = recorded_assignment(side)
        if model is None or not satp.satisfies(set(model), cl):
            model = z3_model(nv2, cl)
        if not satp.satisfies(set(model), cl):
            raise SystemExit(f"gen_sat_corpus: the assignment for {name} does not satisfy its CNF")
        put(SATIS, name, "B.sat_unsat", specs.produce("B.sat_unsat", nv2, cl, proofs[2])["data"],
            {"source": "constructed from the 2x3 Arrow encoding (tools/sat/arrow_cnf.py, untrusted) with the "
                       f"{g} group dropped", "citation_status": "constructed",
             "assumptions": f"2 voters, 3 alternatives, IIA over every pair of profiles, no {g} clauses",
             "claim": "the CNF is unsatisfiable (FALSE: it is satisfiable, so every proof must be refused)",
             "scope": specs_sat_scope("B.sat_unsat"), "expected": "REJECT", "dropped": g,
             "satisfying_assignment": model,
             "assignment_source": "Z3 (z3-solver, the custodes pin), true variables listed; evaluated by "
                                  "python/check_sat.py"})
    out.update(faults(php, nv, steps, proofs[2], enc))
    return out


def specs_sat_scope(spec_id: str) -> str:
    from custodes_cert import specs_sat
    return specs_sat.SCOPE[spec_id]


Fault = dict[str, object]


def faults(php: list[list[int]], nv: int, steps: list[satp.Step], arrow2: list[satp.Step], enc: ModuleType) -> Files:
    out: Files = {}
    man: list[Fault] = []

    def raw(name: str, spec_id: str, data: dict[str, Any], fault: Fault) -> None:
        # written with a correct sha256 over the corrupted data: only the content is wrong
        out[FAULTS / f"{name}.json"] = cert_text(spec_id, data)
        man.append({"id": name, "file": f"{name}.json", "spec_id": spec_id, **fault})

    def lr(ss: list[satp.Step]) -> list[list[object]]:
        return [[i, list(c), list(h)] for i, c, h in ss]

    base: dict[str, Any] = {"nvars": nv, "cnf": [list(c) for c in php], "lrat": lr(steps)}
    n = len(php)

    def with_lrat(ss: list[satp.Step]) -> dict[str, Any]:
        return {**base, "lrat": lr(ss)}

    # a hint pointing at a later clause (here: the step's own id)
    s2 = [(i, list(c), list(h)) for i, c, h in steps]
    i0, c0, h0 = s2[0]
    s2[0] = (i0, c0, h0[:-1] + [s2[1][0]])
    raw("sat_hint_later", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["schema", "recheck"], "reason_schema": "does not refer to an earlier id",
         "reason_recheck": "does not refer to an earlier id",
         "why": "the last hint of the first step names the second step, which comes later"})
    # the hint list one short
    s2 = [(i, list(c), list(h)) for i, c, h in steps]
    i0, c0, h0 = s2[-1]
    s2[-1] = (i0, c0, h0[:-1])
    raw("sat_hint_short", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["kernel", "recheck"], "reason_recheck": "no conflict after its hints",
         "why": "the last hint of the last step dropped: propagation ends without a conflict"})
    # a step clause with a flipped literal
    s2 = [(i, list(c), list(h)) for i, c, h in steps]
    j = next(k for k, s in enumerate(s2) if s[1])
    i0, c0, h0 = s2[j]
    s2[j] = (i0, [-c0[0]] + c0[1:], h0)
    raw("sat_flipped_literal", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["kernel", "recheck"], "reason_recheck": f"step {i0}:",
         "why": f"the first literal of step {i0}'s clause flipped: its hints no longer refute the negation"})
    # the final empty clause missing
    s2 = [s for s in steps if s[1]]
    raw("sat_no_empty", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["kernel", "recheck"], "reason_recheck": "no step derives the empty clause",
         "why": "the step deriving the empty clause removed; every other step still checks"})
    # a deleted input clause (CNF weakened; later clause ids shift down by one)
    used = next(h for _, _, hs in steps for h in hs if h <= n)
    cnf2 = [list(c) for k, c in enumerate(php) if k != used - 1]
    raw("sat_input_deleted", "B.sat_unsat", {**base, "cnf": cnf2},
        {"refused_by": ["kernel", "recheck", "z3"], "reason_z3": "REFUTED",
         "reason_recheck": "step ",
         "why": f"input clause {used} (the first the proof uses) deleted: the CNF is weakened to a satisfiable "
                f"one and the hints point at shifted clauses"})
    # a literal 0 inside a clause
    cnf2 = [list(c) for c in php]
    cnf2[0] = cnf2[0][:1] + [0] + cnf2[0][1:]
    raw("sat_literal_zero", "B.sat_unsat", {**base, "cnf": cnf2},
        {"refused_by": ["schema", "recheck"], "reason_schema": "literal 0", "reason_recheck": "form: literal 0",
         "why": "a 0 inside the first clause: in DIMACS it ends the clause; Rup.ofInt would read it as not-x0"})
    # a literal 0 as a step clause: an extra step [0] inserted before the empty clause, with the empty clause's
    # hints (so it is not used later and its RUP check succeeds). Rup.ofInt reads 0 as a literal of a variable 0
    # no clause mentions, so the kernel would accept it; only the form check refuses it.
    fin = steps[-1]
    zid = max(fin[2]) + 1
    assert zid < fin[0], "no free id below the empty clause"
    s2 = [(i, list(c), list(h)) for i, c, h in steps[:-1]] + [(zid, [0], list(fin[2])), fin]
    raw("sat_step_literal_zero", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["schema", "recheck"], "reason_schema": "literal 0", "reason_recheck": "form: literal 0",
         "why": f"an extra step {zid} whose clause is [0], inserted before the empty clause; a valid RUP step "
                f"under Rup.ofInt, so only the form check refuses it"})
    # a step id reused for a different clause: an extra step after the empty clause reuses the last id for a
    # copy of input clause 1 (a valid RUP step; the kernel would accept the reuse, which Rup.lean shows sound)
    last = steps[-1][0]
    s2 = [(i, list(c), list(h)) for i, c, h in steps] + [(last, list(php[0]), [1])]
    raw("sat_id_reused", "B.sat_unsat", with_lrat(s2),
        {"refused_by": ["schema", "recheck"], "reason_schema": "ids strictly increase",
         "reason_recheck": "step ids strictly increase",
         "why": f"an extra step reuses id {last} (the empty clause's) for input clause 1; ids must strictly "
                f"increase"})
    # the arrow_2x3 proof attached to the 2x3 CNF without IIA (satisfiable)
    nv2, cl, _ = enc.build(2, 3, "all", {"iia"})
    raw("sat_lrat_on_drop_iia", "B.sat_unsat", {"nvars": nv2, "cnf": cl, "lrat": lr(arrow2)},
        {"refused_by": ["kernel", "recheck", "z3"], "reason_z3": "REFUTED", "reason_recheck": "step ",
         "why": "the LRAT of arrow_2x3 attached to arrow_2x3_drop_iia, whose CNF is satisfiable"})
    # B.arrow_base corruptions
    a2: dict[str, Any] = {"voters": 2, "alts": 3, "iia_mode": "all", "lrat": lr(arrow2)}
    s2 = [(i, list(c), list(h)) for i, c, h in arrow2]
    i0, c0, h0 = s2[-1]
    s2[-1] = (i0, c0, h0[:-1])
    raw("arrow_hint_short", "B.arrow_base", {**a2, "lrat": lr(s2)},
        {"refused_by": ["kernel", "recheck"], "reason_recheck": "no conflict after its hints",
         "why": "arrow_2x3 with the last hint of its last step dropped"})
    raw("arrow_iia_chain", "B.arrow_base", {**a2, "iia_mode": "chain"},
        {"refused_by": ["schema", "recheck"], "reason_schema": "iia_mode must be one of",
         "reason_recheck": "no pinned DIMACS file",
         "why": "the chain IIA encoding was removed from every shipped file (decision 1)"})
    raw("arrow_two_alternatives", "B.arrow_base", {**a2, "alts": 2},
        {"refused_by": ["schema", "recheck", "z3"], "reason_schema": "outside 1..4", "reason_z3": "REFUSED",
         "reason_recheck": "no pinned DIMACS file",
         "why": "the 2x3 proof attached to 2 voters and 2 alternatives, whose CNF has 4 variables (Arrow needs "
                "3 alternatives; that claim is false and no instance file is pinned for it)"})
    raw("arrow_voters_swapped", "B.arrow_base", {**a2, "voters": 3},
        {"refused_by": ["kernel", "recheck"], "reason_recheck": "step ",
         "why": "the 2x3 proof attached to the 3x3 instance: its hints name the wrong clauses"})
    head = ["# Planted faults for the Boolean certificates (python/gen_sat_corpus.py writes this file).",
            "# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's",
            "# message (schema: the SchemaError text, also refused by the Rust arm; recheck: a FAIL line of",
            "# python/check_sat.py; kernel: the verdict REJECT; z3: REFUTED (Z3 decides the claim false) or",
            "# REFUSED (out of the instances Z3 is given). A fault without z3 is not a claim Z3 can tell apart",
            "# (an LRAT-only corruption: caught by the kernel and check_sat.py, never by Z3). tools/sat_faults.py",
            "# runs every layer.", ""]
    body: list[str] = []
    for f in man:
        body.append("[[fault]]")
        body += [f"{k} = {toml_val(v)}" for k, v in f.items()]
        body.append("")
    out[FAULTS / "faults.toml"] = "\n".join(head + body)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--solve", action="store_true")
    a = ap.parse_args(argv)
    files = build(a.solve and not a.check)
    if a.check:
        bad = [p for p, t in files.items() if not p.exists() or p.read_text() != t]
        for p in bad:
            print(f"DIFF {p.relative_to(HERE.parent)}")
        print(f"gen_sat_corpus --check: {len(files) - len(bad)}/{len(files)} files current")
        return 1 if bad else 0
    for p, t in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="\n") as fh:
            fh.write(t)
    print(f"gen_sat_corpus: wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
