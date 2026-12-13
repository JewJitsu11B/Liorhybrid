# Project memory

## Writing mathematics papers
Every paper (LaTeX or PDF build) follows `docs/paper_standard/PAPER_STANDARD.md`. Start from
`docs/paper_standard/template.tex`. Before releasing a paper, run its pre-release checklist (§9) and
the three-person peer audit (§8).

Author block: Sam Leizerman · LIOR Research Initiative · samleizerman@outlook.com · ORCID 0009-0000-0133-2291.

## Type-check protocol
- Lean 4 v4.35.0 + Mathlib, run from `canonicalization/lean`:
  `PATH=$HOME/.elan/bin:$PATH lake env lean <file>`.
- No `sorry`, `admit`, `native_decide` or added axioms.
- `#print axioms` for every cited theorem, and the result is ⊆ {propext, Classical.choice, Quot.sound}.
- Back each formal claim with an independent Python check (exact arithmetic or sympy) that prints PASS/FAIL counts.

## Standard salvo (all proofs and code must pass; details in PAPER_STANDARD.md §7)
| Tool | Responsibility |
|---|---|
| mypy | Static type consistency: `mypy --ignore-missing-imports --follow-imports=silent <file>`, 0 errors |
| Pyright | Independent static type analysis: `pyright <file>`, 0 errors |
| beartype | Runtime type enforcement: run scripts via `tools/bt_run.py` (beartype.claw); every function fully annotated |
| jaxtyping | Tensor shapes and dtypes on every numpy/torch array argument and return |
| SymPy | Exact symbolic algebra and identities |
| Lean 4 + Mathlib + PhysLean | Machine-checked proofs; PhysLean bridge theorems for physics claims it covers |

- Computational validity (code, types, runtime), mathematical validity (derivations, identities), physical validity
  (consistency with established physics).
- Adding types must leave each script's output byte-identical to a saved baseline. Use private seeded RNGs, never the global one.
- No blanket ignores or `Any`; a targeted ignore names its code and its reason. If a tool does not apply, record why.

## Falsification and certified numerics (details in PAPER_STANDARD.md §7)
| Tool | Run it on |
|---|---|
| Z3 | finite existence / non-existence / impossibility claims; small countermodels to conjectures |
| Hypothesis | claims quantified over a family; keep every counterexample as an `@example` |
| python-flint / Arb | every floating-point number or sign stated in the text (certified enclosures) |
| SageMath | group orders, representations, homology, invariants, counts (second implementation) |
| Cadabra | tensor-index identities |
| Pint | formulas with physical units |
| CrossHair | contracts on check-script helpers |
| mutmut | every check script; surviving mutants are killed or justified |

- Install: `pip install z3-solver hypothesis python-flint mutmut`; SageMath via Miniforge +
  `mamba create -n sage -c conda-forge sage python=3.12`; run with `PATH=/opt/miniforge/envs/sage/bin:$PATH sage <script>.py`
  (GAP is not found otherwise).
- Run every tool of both tables on every paper without being asked. Install it if it is missing. A tool counts as
  "not applicable" only after the paper has been searched for its trigger and none was found; record the reason. A tool
  that was not run is never reported as not applicable, and is never listed as a verification.
- Scripts go in `<paper>/falsify/<tool>/`, print PASS/FAIL, and pass the standard salvo. Run mutmut on a scratch copy.
- A Stop hook (`.claude/settings.json`) runs `docs/paper_standard/verify_gate.py`. It blocks stopping until every paper
  directory has a `verify_stamp.json` from a fully passing `tools/run_all.py` that matches the current sources, a
  `falsify/<tool>/` script for each falsification tool (or a `- tool: reason` line in `falsify/NOT_APPLICABLE.md`),
  and `falsify/mutmut/RESULTS.md`. Run `python3 docs/paper_standard/verify_gate.py` to see what is missing.
- Tags: Z3 on a named finite bound and Arb certified enclosures may support Computation; Hypothesis and high-precision
  floats only numerical; Lean remains the authority for Lean tags. A disagreement between implementations is blocking.

## Bibliography
- Every paper has a `.bib` file (IEEE numeric order of first citation), even when the PDF is not built by LaTeX.
- `python3 docs/paper_standard/check_refs.py <paper>/references.bib` must report FAIL 0.
- For a reportlab paper, the `.bib` and the printed list must agree: for n-lemmas run
  `python3 tools/check_bib.py` from `docs/paper/nlemmas` (FAIL 0). Change both together when references change.

## Review requests
"Review" or "audit" means checking mathematical rigor and correctness against the standard. It never
means copy-editing or style advice; do copy-editing only when explicitly asked.
