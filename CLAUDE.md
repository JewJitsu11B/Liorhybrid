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

## Verification salvo (every proof and every script, including agents' scripts, must pass all six)
| Tool | Responsibility | Command / requirement |
|---|---|---|
| mypy | static type consistency | `mypy --strict --follow-imports=silent <file>`: no issues |
| Pyright | independent static type analysis | `# pyright: strict` header; `pyright <file>`: 0 errors. Only library-stub gaps may be relaxed (`reportMissingTypeStubs`, `reportUnknownMemberType`), and the header must say so |
| beartype | runtime type enforcement | `@beartype` on every function |
| jaxtyping | tensor shapes and numerical types | `@jaxtyped(typechecker=beartype)` with shape/dtype annotations on every array function; include a numpy cross-check of the exact identities |
| SymPy | exact symbolic algebra and identities | exact arithmetic, printing `N PASS / M FAIL`; run with `python3 -I`, 0 FAIL |
| Lean 4 + Mathlib + PhysLean | machine-checked proofs and formalized physics | the protocol above; use PhysLean (`Physlib.*`) where it has the object (e.g. `PauliMatrix.pauliMatrix`) |

Report each tool's result separately. Never present a script or proof as verified until all six pass.

## Review requests
"Review" or "audit" means checking mathematical rigor and correctness against the standard. It never
means copy-editing or style advice; do copy-editing only when explicitly asked.
