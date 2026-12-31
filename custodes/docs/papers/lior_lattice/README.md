# The Lior Lattice

"The Lior Lattice: The Standard Model along an Ordered Chain of Exceptional and Clifford Algebras", Sam Leizerman,
30 December 2026, 63 pages, version 11, revision 7. DOI reserved: 10.5281/zenodo.25803600 (it resolves once the Zenodo record is published).

## Files

| File | Content |
|---|---|
| `Lior_Lattice.pdf` | the paper |
| `Lior_Lattice_source.zip` | LaTeX source and figures |
| `Lior_Lattice_lean.zip` | the Lean files, one Lake project for Lean 4.35.0 and Mathlib v4.35.0 |
| `Lior_Lattice_custodiet.zip` | the signed report of Custodiet, the claim list, the registry of statements and the settings of the run |
| `receipt.json`, `SHA256SUMS`, `approval.json` | hashes of the files above, the limits of what was checked, and the author's recorded sign-off |
| `Lior_Lattice_scripts.zip` | the scripts that Appendix D and `fingerprints.json` name |
| `checks/kernels.txt` | output of the full kernel run of 30 December 2026 |
| `SHA256SUMS_package` | hashes of the files that were added beside the signed ones |

The sign-off covers the files in `SHA256SUMS`. The scripts, the kernel output and this file were added beside them.

## The Lean project

| Library | Content |
|---|---|
| `LiorLattice` | the files of Appendix D other than `FusionRT`, one folder for each group (`W1`, `Y3`, ...); `LC` holds the constants |
| `FusionRT` | the root and charge computations for Result 17 and the remark after Result 6 |
| `SC`, `SR` | the development behind Result 5; final theorem `thetaBar_eq_zero` in `SC/Medium.lean` |

In the working folders three file names occur more than once, so each group has its own folder here and the `import`
lines name it. Nothing else in those files was changed; `LC` was written for this project. `ORIGINAL_SHA256.txt` lists the hash of each file before that
change; for 25 of the 50 files it is the hash printed in Appendix D.

## What is verified

- Custodiet 0.1.9.1 passed the project in gates G1, G2, G3, G4 and G7 without a finding, in one signed run on the final text.
- G1 and G2: no gap and no axiom other than `propext`, `Classical.choice` and `Quot.sound`.
- G3: `leanchecker` and `nanoda` accept all 92 modules. The signed run reused the certificates of the full run in `checks/kernels.txt`.
- G4: the 67 theorems named for the paper have their registered statements, and their conditions can be met.
- Each of the 89 entries of the claim list names what it rests on. 16 of the 29 numbered results rest wholly or partly on proof by hand, computation or citation, as the paper marks them.
- That a Lean statement says what the paper says was compared by a reader, an AI model, not by a program.
- Appendix D names what is not formalized.

## Building

- Lean: `lake exe cache get`, then `lake build`.
- Paper: build `sm_v11.tex` in the source archive.
- The scripts are kept byte for byte, because the paper identifies some of them by hash. A few read or write under
  `T:/tmp/claude`, the working folder in which they ran; that path has to be adapted.

License of the paper: CC BY-NC-ND 4.0. All checks were made inside the research program; nobody outside it has refereed
the paper.
