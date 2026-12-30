# The Lior Lattice

"The Lior Lattice: The Standard Model along an Ordered Chain of Exceptional and Clifford Algebras", Sam Leizerman,
30 December 2026, 54 pages. DOI reserved: 10.5281/zenodo.25803600 (it resolves once the Zenodo record is published).

## Files

| File | Content |
|---|---|
| `Lior_Lattice.pdf` | the paper |
| `Lior_Lattice_source.zip` | LaTeX source and figures |
| `receipt.json`, `SHA256SUMS`, `approval.json` | hashes of the signed files, the limits of what was checked, and the author's recorded sign-off |
| `Lior_Lattice_lean.zip` | the Lean files, one Lake project for Lean 4.35.0 and Mathlib v4.35.0 |
| `Lior_Lattice_scripts.zip` | the scripts that Appendix D and `fingerprints.json` name |
| `checks/` | theorems and axioms by module, and the end of the build and replay logs |
| `SHA256SUMS_package` | hashes of the files that were added beside the signed ones |

`SHA256SUMS` and `approval.json` cover the paper, its source and the receipt. The Lean and script archives were put
together afterwards from the files that the paper names, and the sign-off does not cover them.

## The Lean project

| Library | Content |
|---|---|
| `LiorLattice` | the 50 files of Appendix D other than `FusionRT`, one folder for each group (`W1`, `Y3`, ...) |
| `FusionRT` | the root and charge computations for Result 17 and the remark after Result 6 |
| `SC`, `SR` | the development behind Result 5; final theorem `thetaBar_eq_zero` in `SC/Medium.lean` |

In the working folders three file names occur more than once, so each group has its own folder here and the `import`
lines name it. Nothing else in the files was changed. `ORIGINAL_SHA256.txt` lists the hash of each file before that
change; for 25 of the 50 files it is the hash printed in Appendix D.

## What is verified

- All 83 Lean files compile together as one project, without an error. They hold 2337 theorems, lemmas that Lean
  generates included. No theorem uses an axiom other than `propext`, `Classical.choice` and `Quot.sound`.
- `leanchecker`, the replay in the kernel of Lean, accepts all 83 modules of the project. Appendix D says which files
  a second kernel, nanoda, accepted before.
- That a Lean statement says what the paper says was compared by readers, not by a program.
- The Lean files have no signed declaration record in this folder, and Custodiet as a whole was not run on them.
- Appendix D names what is not formalized.

## Building

- Lean: `lake exe cache get`, then `lake build`.
- Paper: build `sm_v11.tex` in the source archive.
- The scripts are kept byte for byte, because the paper identifies some of them by hash. A few read or write under
  `T:/tmp/claude`, the working folder in which they ran; that path has to be adapted.

License of the paper: CC BY-NC-ND 4.0. All checks were made inside the research program; nobody outside it has refereed
the paper.
