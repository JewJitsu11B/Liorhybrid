# The Fiber of the Marginalization Map

"The Fiber of the Marginalization Map: Sheaves, Copulas and Bayesian Weighting as Steps of One Reconstruction Problem",
Sam Leizerman, 31 December 2026, 11 pages. DOI reserved: 10.5281/zenodo.25856422 (it resolves once the Zenodo record is
published).

## Files

| File | Content |
|---|---|
| `Fiber_of_the_Marginalization_Map.pdf` | the paper |
| `Fiber_of_the_Marginalization_Map_source.zip` | LaTeX source, references and `fingerprints.json` |
| `Fiber_of_the_Marginalization_Map_lean.zip` | the Lean project, for Lean 4.35.0 and Mathlib v4.35.0 |
| `Fiber_of_the_Marginalization_Map_custodiet.zip` | the signed report of Custodiet, the claim list, the registry of statements and the settings of the run |
| `receipt.json`, `SHA256SUMS`, `approval.json` | hashes of the files above, the limits of what was checked, and the author's recorded sign-off |

## What is verified

- Custodiet 0.1.9.1 passed the project in gates G1, G2, G3, G4 and G7 without a finding, in one signed run on the final text.
- G1 and G2: no gap and no axiom other than `propext`, `Classical.choice` and `Quot.sound`.
- G3: `leanchecker` and `nanoda` accept the file.
- G4: the 35 theorems named in the paper have their registered statements, and their conditions can be met.
- 72 single-byte changes, drawn at random in the files that the signed receipt covers, were all refused.
- That a Lean statement says what the paper says was compared by an AI model, statement by statement, not by a program.
- Two remarks in Appendix A have no formal proof. Both are standard, and no proof uses them.

## Use in this project

Part 8f of the [plan for v0.1.10](../../plans/versions/v0.1.10/PLAN.md) applies the same idea to the claim library: a
claim is determined if all admissible assignments agree on it, and open if two of them differ.

License of the paper: CC BY-NC-ND 4.0. All checks were made inside the research program; nobody outside it has refereed
the paper.
