# Lior Theory

"Lior Theory: From the Closure of a Biquaternionic Source to Its Field Equations", Sam Leizerman, 26 December 2026,
42 pages, with a supplement on scripts and readers.

The paper covers what is solved to date: the kinematics of the closure `J J†`, the step from the accumulation law to a
massive wave and a first-order pair, and field equations for matter, links and coframe from one action.

## Axioms, results and open questions

- The table in Section 5 lists for each part what is derived, the axioms and what is open. The action is an axiom of
  Part III. Its form follows, up to constants, from the law extended to every field (Theorem 34); that extended law is
  then the axiom, with the parts (L), (D), (M) and (R).
- Section 4.10 has an axiom of its own, anticommuting components, for the mass bound (Theorem 41) and neutral matter
  (Theorem 42).
- The paper as a whole is **not** formally verified from end to end. Appendix A names the Lean theorem behind each tag,
  the steps that are pencil proofs, and the limits of the formal version (Theorem 43).

## Files

- `Lior_Theory.pdf`, `Lior_Theory_Supplement.pdf`
- `Lior_Theory_source.zip`: `paper.tex`, `supplement.tex`, `references.bib`, `figsrc/`, `scripts/` with their outputs,
  `fingerprints.json`, and `lean_e2e/` with the 32 files of Theorem 43 and their SHA-256 list (Lean 4.35.0, Mathlib
  v4.35.0; the files are modules of a library named `E2E`).
  Build `paper.tex` first; `supplement.tex` takes its reference numbers from it.
- `SHA256SUMS`
