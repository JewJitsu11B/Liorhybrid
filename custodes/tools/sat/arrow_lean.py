"""Write the Lean modules that close the Arrow base cases end to end (F3b, plan step 12).

Usage:
  arrow_lean.py --out LEANDIR [--inst DIR] [--proofs DIR] [--prefix cad_drat_arrow] [--seed 0] [--max-heartbeats N]

--inst and --proofs default to python/corpus/sat/src/, the corpus copies of the producer's input and output (step
14; the originals were under ~/satwrestle). Reads the DIMACS files the pinned producer was given (`DIR/arrow_<V>x3_all.cnf`) and the LRAT proofs it
wrote (`DIR/<prefix>_<V>x3_all_<seed>.lrat`, CaDiCaL 3.1.1 plus drat-trim, pins in `pins.toml`), and
writes two modules under `LEANDIR/Custodes/Social/`:

* `ArrowBase.lean`: the trimmed LRAT steps as data, and for 2 and 3 voters (IIA encoding "all", decided by
  Sam 2026-12-17) the theorem that `Rup.check (arrowCNF V 3) proof` holds (so `arrowCNF V 3` is unsatisfiable) and
  the impossibility statement for that instance through `Arrow.arrow_of_unsat`. The CNF is never written
  as data: it is the one `Arrow.lean` generates. Planted faults: one input clause dropped (the same proof
  is refused), the non-dictatorship clause of voter 0 dropped and each axiom group dropped (each of these
  CNFs is satisfied by an explicit assignment, so no proof of any kind can refute it).
* `ArrowDimacs.lean`: the producer's DIMACS files verbatim as `Int` data, with
  `ofDimacs file = arrowCNF 3 3` proved by the kernel. This is the proof that the
  Lean-generated CNF is the file the producer refuted, clause for clause and variable for variable.

Everything here is untrusted preprocessing: the kernel checks whatever is emitted. The satisfying
assignments come from Z3 (axiom groups) or are built directly (the voter-0 dictatorship); the kernel
re-checks each one with `satB`.

Each module gets a sidecar `<Module>.meta.toml` naming this generator. `--max-heartbeats N` (decision 4) writes
`set_option maxHeartbeats N in` before each kernel check theorem and declares `max_heartbeats = N` in the sidecar;
G2 refuses N above the ceiling of gates/heartbeat_policy.toml, and any raise the sidecar does not declare. Without
it no option is written (the measured instances pass under the default limit).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # the custodes/ folder
from tools.sat import rup_lean  # noqa: E402

Clause = list[int]
GROUPS = ["transitivity", "pareto", "iia", "nondictator"]


def load_encoder() -> ModuleType:
    """The Python encoder the producer's DIMACS files were written with (moved here from the spike folder in
    step 14; untrusted, used only for fault witnesses)."""
    path = HERE / "arrow_cnf.py"
    spec = importlib.util.spec_from_file_location("arrow_cnf", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def z3_model(nvars: int, clauses: list[Clause]) -> list[int]:
    z3: Any = importlib.import_module("z3")   # untyped third-party module: the one Any boundary

    z3.set_param("parallel.enable", False)
    s = z3.Solver()
    b = [z3.Bool(f"v{i}") for i in range(nvars + 1)]
    for c in clauses:
        s.add(z3.Or([b[x] if x > 0 else z3.Not(b[-x]) for x in c]))
    if s.check() != z3.sat:
        raise SystemExit("arrow_lean: expected a satisfiable CNF")
    m = s.model()
    return [v for v in range(1, nvars + 1) if z3.is_true(m.eval(b[v], model_completion=True))]


def dictator_model(voters: int, alts: int) -> list[int]:
    """Voter 0 as dictator: society copies voter 0's ranking at every profile."""
    rankings = list(itertools.permutations(range(alts)))
    profiles = list(itertools.product(rankings, repeat=voters))
    pairs = list(itertools.combinations(range(alts), 2))
    true: list[int] = []
    for r, prof in enumerate(profiles):
        for k, (x, y) in enumerate(pairs):
            if prof[0].index(x) < prof[0].index(y):
                true.append(r * len(pairs) + k + 1)
    return true


def satisfies(true: list[int], clauses: list[Clause]) -> bool:
    t = set(true)
    return all(any((x in t) if x > 0 else (-x not in t) for x in c) for c in clauses)


def bits(true: list[int]) -> int:
    return sum(1 << v for v in true)


def write_base(args: argparse.Namespace, enc: ModuleType) -> str:
    e = rup_lean.Emitter()
    out: list[str] = []
    thms: list[str] = []
    ns = "Custodes.Social.ArrowBase"
    srcs: list[str] = []
    proofs: dict[tuple[int, str], tuple[list[Clause], list[rup_lean.Step]]] = {}
    for voters in (2, 3):
        for mode in ("all",):
            cnf_p = args.inst / f"arrow_{voters}x3_{mode}.cnf"
            lrat_p = args.proofs / f"{args.prefix}_{voters}x3_{mode}_{args.seed}.lrat"
            cnf = rup_lean.read_cnf(cnf_p)
            proof = rup_lean.read_lrat(lrat_p, len(cnf))
            proofs[(voters, mode)] = (cnf, proof)
            srcs.append(f"  {lrat_p.name}  sha256 {sha256(lrat_p)}")
            tag = f"{voters}x3"
            sn: list[str] = []
            for k, (sid, c, h) in enumerate(proof):
                name = f"s{tag}_{k}"
                cl = e.value(f"c{tag}_{k}", "Clause", [rup_lean.code(x) for x in c])
                hs = e.value(f"h{tag}_{k}", "List Nat", h)
                e.lines.append(f"def {name} : Step := ({sid}, {cl}, {hs})")
                sn.append(name)
            e.emit(f"proof_{tag}", "List Step", sn)
            e.lines.append("")
            thms += [
                f"/-- The pinned producer's refutation of `arrowCNF {voters} 3`, checked by the kernel. -/",
                *([f"set_option maxHeartbeats {args.max_heartbeats} in"] if args.max_heartbeats else []),
                f"theorem check_{tag} : check (arrowCNF {voters} 3) proof_{tag} = true := by decide +kernel",
                "",
                f"theorem unsat_{tag} : Unsat (arrowCNF {voters} 3) :=",
                f"  check_sound _ _ check_{tag}",
                "",
                f"/-- No social welfare function for {voters} voters and 3 alternatives satisfies Pareto, IIA and",
                f"non-dictatorship (finite instance only). -/",
                f"theorem arrow_{tag} : ¬ ∃ F : SWF {voters} 3, Pareto F ∧ IIA F ∧ NonDictatorial F :=",
                f"  arrow_of_unsat unsat_{tag}",
                "",
            ]
    # planted faults, on the three-voter instance
    faults: list[str] = ["/-! ## Planted faults (three voters) -/", ""]
    for mode in ("all",):
        cnf, proof = proofs[(3, mode)]
        used = next(h for _, _, hs in proof for h in hs if h <= len(cnf))
        faults += [
            f"/-- One axiom clause dropped (input clause {used}, the first the proof uses as a hint): the same",
            "proof is refused, so the theorem cannot be obtained from the weakened CNF with it. -/",
            f"theorem fault_drop_clause :",
            f"    check ((arrowCNF 3 3).eraseIdx {used - 1}) proof_3x3 = false := by decide +kernel",
            "",
        ]
    cnf_all = proofs[(3, "all")][0]
    nd0 = len(cnf_all) - 3
    without = cnf_all[:nd0] + cnf_all[nd0 + 1:]
    dic = dictator_model(3, 3)
    if not satisfies(dic, without):
        raise SystemExit("arrow_lean: the dictator assignment does not satisfy the CNF without voter 0's clause")
    faults += [
        "/-- Voter 0's non-dictatorship clause dropped: voter 0 as dictator satisfies the rest, so no refutation",
        "of any kind exists for this CNF (any LRAT attached to it is refused). -/",
        "theorem fault_drop_nd0_sat :",
        f"    Sat (bitsAssign {bits(dic)}) ((arrowCNF 3 3).eraseIdx {nd0}) :=",
        "  sat_of_satB (by decide +kernel)",
        "",
        "theorem fault_drop_nd0_refused :",
        f"    check ((arrowCNF 3 3).eraseIdx {nd0}) proof_3x3 = false :=",
        "  no_refutation_of_sat fault_drop_nd0_sat _",
        "",
    ]
    for g, name in enumerate(GROUPS):
        nv, cl, _ = enc.build(3, 3, "all", {name})
        model = z3_model(nv, cl)
        if not satisfies(model, cl):
            raise SystemExit(f"arrow_lean: Z3's model for the CNF without {name} does not satisfy it")
        faults += [
            f"/-- Axiom group `{name}` dropped: satisfiable (assignment found by Z3, checked here). -/",
            f"theorem fault_drop_{name}_sat :",
            f"    Sat (bitsAssign {bits(model)}) (arrowCNFWithout 3 3 {g}) :=",
            "  sat_of_satB (by decide +kernel)",
            "",
        ]
    head = [
        "import Custodes.Social.Arrow",
        "",
        "/-! # Arrow base cases, closed end to end (F3b; generated by `tools/sat/arrow_lean.py`)",
        "",
        "The LRAT steps below are the pinned producer's proofs (CaDiCaL 3.1.1 writing DRAT, drat-trim",
        "`2e3b2dc0` converting to LRAT; `tools/sat/pins.toml`), trimmed to the empty clause's core. They refute",
        "the CNF `Arrow.arrowCNF` generates inside Lean, not a data copy of it. Neither tool is trusted: the",
        "kernel checks every step with `Rup.check`. Default heartbeat limit, no options.",
        "",
        "Sources:",
        *srcs,
        "",
        "Scope: each theorem is the finite statement for its instance. Arrow's general theorem is not",
        "certified here (Arrow 1951; Tang and Lin 2009 for the reduction from the base case; both cited).",
        "-/",
        "",
        f"namespace {ns}",
        "",
        "open Custodes.Social.Rup Custodes.Social.Arrow",
        "",
        "noncomputable section",
        "",
    ]
    out = head + e.lines + thms + faults + ["end", "", f"end {ns}", ""]
    return "\n".join(out)


def write_dimacs(args: argparse.Namespace) -> str:
    e = rup_lean.Emitter()
    thms: list[str] = []
    srcs: list[str] = []
    for mode in ("all",):
        p = args.inst / f"arrow_3x3_{mode}.cnf"
        cnf = rup_lean.read_cnf(p)
        srcs.append(f"  {p.name}  sha256 {sha256(p)}  ({len(cnf)} clauses)")
        items = [e.value(f"w{mode}", "List Int", c) for c in cnf]
        e.emit("file_3x3", "List (List Int)", items, 32)
        thms += [
            f"/-- The DIMACS file the producer refuted is, read through `ofDimacs`, exactly `arrowCNF 3 3`. -/",
            f"theorem file_eq : ofDimacs file_3x3 = arrowCNF 3 3 := by decide +kernel",
            "",
            f"theorem file_unsatZ : UnsatZ file_3x3 :=",
            f"  unsatZ_of_unsat (by rw [file_eq]; exact ArrowBase.unsat_3x3)",
            "",
        ]
    ns = "Custodes.Social.ArrowDimacs"
    head = [
        "import Custodes.Social.ArrowBase",
        "",
        "/-! # The producer's DIMACS files and the Lean-generated Arrow CNF are the same (generated by",
        "`tools/sat/arrow_lean.py`)",
        "",
        "The files below were given to the pinned producer (CaDiCaL plus drat-trim). They are copied here",
        "verbatim as `Int` literals; the kernel proves that their `Nat` reading is `Arrow.arrowCNF 3 3`,",
        "so the producer's proof refers to the clauses and variables of the generated CNF.",
        "",
        "Sources:",
        *srcs,
        "-/",
        "",
        f"namespace {ns}",
        "",
        "open Custodes.Social Custodes.Social.Rup Custodes.Social.Arrow",
        "",
        "noncomputable section",
        "",
    ]
    return "\n".join(head + e.lines + [""] + thms + ["end", "", f"end {ns}", ""])


def sidecar(module: str, heartbeats: int | None) -> str:
    """The generated module's sidecar: who wrote it, and the declared heartbeat raise if any (G2 reads it)."""
    out = [f"# sidecar of {module}.lean (G2 heartbeat rule, decision 4; not part of the Lean build)",
           'generated_by = "tools/sat/arrow_lean.py"']
    if heartbeats is not None:
        out.append(f"max_heartbeats = {heartbeats}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = HERE.parents[1] / "python" / "corpus" / "sat" / "src"
    ap.add_argument("--inst", type=Path, default=src)
    ap.add_argument("--proofs", type=Path, default=src)
    ap.add_argument("--out", type=Path, required=True, help="the Lean package directory (custodes/lean)")
    ap.add_argument("--prefix", default="cad_drat_arrow")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-heartbeats", type=int, default=None,
                    help="declared heartbeat raise for the kernel checks (decision 4; G2 bounds it)")
    a = ap.parse_args()
    if a.max_heartbeats is not None and a.max_heartbeats <= 0:
        raise SystemExit("arrow_lean: --max-heartbeats must be a positive integer (0 would lift the limit)")
    enc = load_encoder()
    d = a.out / "Custodes" / "Social"
    (d / "ArrowBase.lean").write_text(write_base(a, enc), newline="\n")
    (d / "ArrowDimacs.lean").write_text(write_dimacs(a), newline="\n")
    (d / "ArrowBase.meta.toml").write_text(sidecar("ArrowBase", a.max_heartbeats), newline="\n")
    (d / "ArrowDimacs.meta.toml").write_text(sidecar("ArrowDimacs", None), newline="\n")
    print(f"arrow_lean: wrote {d / 'ArrowBase.lean'} and {d / 'ArrowDimacs.lean'}")


if __name__ == "__main__":
    main()
