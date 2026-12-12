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

## Review requests
"Review" or "audit" means checking mathematical rigor and correctness against the standard. It never
means copy-editing or style advice; do copy-editing only when explicitly asked.
