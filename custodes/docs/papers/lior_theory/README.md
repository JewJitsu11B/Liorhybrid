# Lior Theory

"Lior Theory: From the Closure of a Biquaternionic Source to Its Field Equations", Sam Leizerman, 26 December 2026,
42 pages, with a supplement on scripts and readers.

The paper covers what is solved to date: the kinematics of the closure `J J†`, the step from the accumulation law to a
massive wave and a first-order pair, and field equations for matter, links and coframe from one action.

## What is proved and what is assumed

- The table in Section 5 lists for each part what is derived, what is put in and what is open. The action is a
  postulate. The form of the action follows, up to constants, from an extension of the law to every field that is
  stated as four assumptions.
- The mass bound (Theorem 41) and neutral matter (Theorem 42) hold under the condition that the components
  anticommute. That condition is not derived.
- The paper as a whole is **not** formally verified from end to end. Appendix A names the Lean theorem behind each tag,
  the steps that are pencil proofs, and the limits of the formal version (Theorem 43).

## Files

- `Lior_Theory.pdf`, `Lior_Theory_Supplement.pdf`
- `Lior_Theory_source.zip`: `paper.tex`, `supplement.tex`, `references.bib`, `figsrc/`, `scripts/` with their outputs,
  `fingerprints.json`, and `lean_e2e/` with the 32 files of Theorem 43 and their SHA-256 list (Lean 4.35.0, Mathlib
  v4.35.0; the files are modules of a library named `E2E`).
- `SHA256SUMS`
