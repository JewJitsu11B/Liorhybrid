# Lior Theory

"Lior Theory: A Closed Field Theory of Matter, Quanta, Gauge Fields, Gravity and Memory", Sam Leizerman, edition of
29 December 2026. DOI: 10.5281/zenodo.25674081.

## Files

| File | Content |
|---|---|
| `Lior_Theory.pdf` | the paper, 87 pages |
| `Lior_Theory_readers_edition.pdf` | the same paper with guide boxes on minds and games, 92 pages |
| `Lior_Theory_supplement.pdf` | scripts and readers, 5 pages |
| `Lior_Theory_source.zip` | LaTeX source, figures, scripts with their outputs, `fingerprints.json` |
| `Lior_Theory_lean.zip` | two Lake projects, `library/` and `older/`, for Lean 4.35.0 and Mathlib v4.35.0 |
| `Lior_Theory_certificates.zip` | signed records and reports of the checks for the library of the edition of 26 December 2026 |
| `receipt.json` | hashes of the files of this edition, what was checked, and what was not |
| `approval.json` | the author's recorded sign-off of `receipt.json` and `SHA256SUMS`; without it the edition is not signed off |
| `SHA256SUMS` | hashes of the files |

## What is verified

- The library of the edition of 26 December 2026 passed five checks of Custodiet; the records are in the certificates.
- 133 modules were added since. Two independent kernels, nanoda and leanchecker, accept all 97,936 declarations that
  were checked for this edition. The only axioms are `propext`, `Classical.choice` and `Quot.sound`.
- Custodiet as a whole has not passed the added modules. Its checks of axioms, names and versions pass. Its check of the
  source text reports one finding, the letters "admit" inside the name `singlet_admitted`, which the author excepted;
  that is not a pass. Its replay check was not run on them.
- That a Lean statement says what the text says was compared by readers, not by a program.

The measurement extension has axioms of its own, listed apart from the axioms of the field theory. The theorem on remote
settings is conditional on the assumptions that it names.

## Building

- Paper: build `paper_final.tex` or `paper_guide_final.tex` in `Lior_Theory_source.zip`; `supplement.tex` takes its
  reference numbers from the paper.
- Lean: `lake exe cache get`, then `lake build` in `library/`, and `lake build CalChecks CalWitness` in `older/`.
  The files `VSW` in `library/` are witnesses of the check and not part of the default build.
