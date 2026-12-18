# Field Theoretic Self-Attention, Category edition 3: corrected edition cr1

**Machine-review draft, pending author review.** Every page carries "DRAFT: machine review, pending author review".

- Source: *What in the Hol_gamma Bloch Ball, Batman?! Or, Field Theoretic Self-Attention: A Canonicalization of
  Born, Lorentz, and Killing*, Category edition 3 (18 pp).
- Source DOI: none (the Category edition is not on Zenodo).
- `fta_category3_cr1.pdf`: the corrected edition (journal form) from the machine review of 18 December 2026 with
  Custodiet Scientiam 0.1.8.1.
- `comparison_cr1.pdf`: the corrected edition compared with the source, change by change.

## Claims and corrections

87 claims (cert 1, cited 7, lean 47, numeric 23, physical 9). Verdicts: verified 54, verified with an added
hypothesis 9, refuted 3, cited 8, not formalized 4, out of scope 9.

11 corrections: error 3, gap 2, imprecision 4, presentation 2 (C10 was imprecision in the blind phase and was
downgraded to presentation after the answer key). The errors: the decay branch alone cannot reach the boundary,
but pure states occur with every decay branch active; the Killing reading at rank one is the square of the Born
readout; the isometry group of det on Herm(2) is O(1,3), of which SL(2,C) reaches only SO+(1,3).

## Axioms

A1 to A5 fix the carrier M2(C) = C (x) H, its central unit h, the channel amplitudes
Z_a = A_a e^{-H_a/tau_E} + B_a e^{h S_a/hbar_eff} (A_a + B_a = 1, A_a in [0,1]), the source current and the observer;
A6 takes the Causal Accumulation Law as a modeling input and A7 the physical definitions; open assumptions O1 to O3.
Lean: 46 theorems, every one with axioms within propext, Classical.choice and Quot.sound; no sorry.

## cr2 (18 December 2026): figures reconstructed

`fta_category3_cr2.pdf` supersedes `fta_category3_cr1.pdf`. Text and corrections are unchanged; every source figure is now
reconstructed in LaTeX (tikz-cd, TikZ, pgfplots), checked side by side against the source page, and captioned
"Reconstructed from the source PDF, p. N". No image of the source is included.
