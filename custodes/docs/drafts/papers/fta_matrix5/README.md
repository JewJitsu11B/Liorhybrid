# Field Theoretic Self-Attention, Matrix edition 5: corrected edition cr1

**Machine-review draft, pending author review.** Every page carries "DRAFT: machine review, pending author review".

- Source: *What in the Hol_gamma Bloch Ball, Batman?! Or, Field Theoretic Self-Attention: A Canonicalization of
  Born, Lorentz, and Killing*, Matrix edition 5 (19 pp).
- Source DOI: [10.5281/zenodo.25392026](https://doi.org/10.5281/zenodo.25392026)
- `fta_matrix5_cr1.pdf`: the corrected edition (journal form) from the machine review of 18 December 2026 with
  Custodiet Scientiam 0.1.8.1.
- `comparison_cr1.pdf`: the corrected edition compared with the source, change by change.

## Claims and corrections

113 claims (cert 7, cited 14, lean 48, numeric 37, physical 7). Verdicts: verified 79, verified with an added
hypothesis 7, refuted 2, cited 14, not formalized 4, out of scope 7.

9 corrections: error 2, gap 3, imprecision 3, presentation 1, as filed in the review's `corrections.md`. The
integration summary counts C9 ("tr and det on Herm(2)") as presentation after the answer key (the author's
`cat_aut_real_readouts`), which gives imprecision 2, presentation 2. The errors: the Bloch-ball row needs
`<q>_0 >= |<q>_1|` with q != 0 (a strict inequality drops the pure states); the identity
-det h = (1/4) kappa(A, A) holds for the real Killing form, not for the gl(2) form displayed on p. 12.

## Axioms

A1 and A2 are the physical input; A3 to A7 fix the carrier (J = sum_a Z_a e_a with
Z_a = A_a e^{-H_a/tau_E} + B_a e^{h S_a/hbar_eff}, A_a + B_a = 1, A_a in [0,1]), its symmetry and the observer; A8 to
A12 fix the law and the inputs of the limits and examples; open assumptions O1 to O5 are listed separately.
Lean: every `#print axioms` within propext, Classical.choice and Quot.sound; no sorry, admit, native_decide or axiom.

## cr2 (18 December 2026): figures reconstructed

`fta_matrix5_cr2.pdf` supersedes `fta_matrix5_cr1.pdf`. Text and corrections are unchanged; every source figure is now
reconstructed in LaTeX (tikz-cd, TikZ, pgfplots), checked side by side against the source page, and captioned
"Reconstructed from the source PDF, p. N". No image of the source is included.
