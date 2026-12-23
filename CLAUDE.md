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

## Verification battery (the standard salvo)
Lean is one layer, not the whole check. Every paper, script or claim gets the full battery: run every
tool that is categorically applicable, and for each one that is not, record "N/A: <reason>" in the
paper's Appendix A battery table. Never report "verified" on Lean alone. Details: PAPER_STANDARD.md §7.

| Tool | Checks |
|---|---|
| mypy (`--strict`) | static type consistency |
| Pyright | independent static type analysis |
| beartype | runtime type enforcement |
| jaxtyping | array shapes and dtypes |
| SymPy | exact symbolic algebra and identities |
| Lean 4 + Mathlib + PhysLean (Physlib) | machine-checked proofs, formalised physics |
| Hypothesis | property-based testing, counterexample search |
| Z3 | constraint satisfiability, logical consistency (prove by refuting the negation) |
| python-flint / Arb | rigorous interval numerics with certified error bounds |
| SageMath | independent computer algebra and group theory (`PATH=/opt/miniforge/envs/sage/bin:$PATH sage`) |
| Cadabra (`cadabra2-cli`) | tensor algebra, index symmetries |
| Pint | physical units and dimensional consistency |
| CrossHair | symbolic execution of Python against contracts |
| mutmut | mutation testing: do the tests catch planted errors? |

Supporting tools (always run alongside the battery; installed by the setup script):
TeX Live (latex-recommended/extra, science, fonts-recommended, bibtex-extra, publishers), latexmk /
pdflatex / bibtex, `check_refs.py`, a PDF glyph check, poppler-utils (pdftotext, pdfinfo, pdftoppm),
pytest, the paper's `check_*.py` exact-arithmetic scripts, and Miniforge/mamba (hosts SageMath).
Run everything with `docs/paper_standard/run_battery.sh <paper_dir>` (add `--full` for CrossHair and mutmut).

Scope and limits: the battery establishes internal mathematical correctness within the formalized
scope. It does not establish empirical validity; empirical premises stay labelled "taken as given".
All tools are installed by the cloud environment's setup script.

## Review requests
"Review" or "audit" means checking mathematical rigor and correctness against the standard. It never
means copy-editing or style advice; do copy-editing only when explicitly asked.

## Language
Use American English everywhere: chat replies, papers, reports, figures, code comments, commit messages.
Exceptions, kept exactly as published: verbatim quotations, titles, names, URLs and citation keys.
Never edit a hash-locked file just to change its spelling.
