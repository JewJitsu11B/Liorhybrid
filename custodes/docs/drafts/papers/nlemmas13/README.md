# n-Lemmas 13: corrected edition cr1

**Machine-review draft, pending author review.** Every page carries "DRAFT: machine review, pending author review".

- Source: *Critical Infeasibility: n-Lemmas, Higher-Order Obstructions and the One-State Trilemma* (paper 13, 42 pp).
- Source DOI: [10.5281/zenodo.25391995](https://doi.org/10.5281/zenodo.25391995)
- `nlemmas13_cr1.pdf`: the corrected edition (journal form) from the machine review of 18 December 2026 with
  Custodiet Scientiam 0.1.8.1.
- `comparison_cr1.pdf`: the corrected edition compared with the source, change by change.

## Claims and corrections

105 claims (cert 1, cited 11, lean 42, numeric 49, physical 2). Verdicts: verified 86, verified with an added
hypothesis 1, refuted 1, cited 10, not formalized 5, out of scope 2.

3 corrections: error 0, gap 0, imprecision 2, presentation 1. The weakest-link game is "not a trilemma" only for
K = {eff, safe}; Definition 6.1 should read Omega_1; Proposition 2.12 is missing its "(a)" label.

## Axioms

A1 to A9 (added by the review) take as given the data (X, K, sigma), the agent and game readings, the poster's
data, the states, moves and regimes, the degrees of satisfaction, the continuous flows, the encodings and the cited
mathematics; no result of another paper by the author is used in any proof.
Lean: 52 theorems, every one with axioms within propext, Classical.choice and Quot.sound; no sorry.

## cr2 (18 December 2026): figures reconstructed

`nlemmas13_cr2.pdf` supersedes `nlemmas13_cr1.pdf`. Text and corrections are unchanged; every source figure is now
reconstructed in LaTeX (tikz-cd, TikZ, pgfplots), checked side by side against the source page, and captioned
"Reconstructed from the source PDF, p. N". No image of the source is included.
