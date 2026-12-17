# Advanced self-test: docs/explainer/gluing_obstructions.tex

**ADVANCED SELFTEST PASS WITH SKIPS** (180 s, 12 jobs)

Everything that ran held (37 claims, 19 faults caught), but parts were skipped.

## A: the paper's claims, recomputed

| kind | claim | paper | recomputed | result |
|---|---|---|---|---|
| count | gluing | 1,121 | 1,121 | held |
| count | smith | 2,030 | 2,030 | held |
| count | rp2 | 38 | 38 | held |
| count | goodness | 47 | 47 | held |
| count | refine | 108 | 108 | held |
| count | projplanes | 74 | 74 | held |
| count | hp2 | 4,598 | 4,598 | held |
| count | hurwitz | 6,206 | 6,206 | held |
| count | marginal | 358 | 358 | held |
| count | nonabelian | 176 | 176 | held |
| count | cadabra | 11 | 11 | held |
| count | kan | 255,831 | 255,831 | held |
| count | verdicts | 101,692 | 101,692 | held |
| count | mediation | 2,016 | 2,016 | held |
| total | row_surfaces | 1,121 | 1,121 | held |
| total | row_hidden_defects | 2,068 | 2,068 | held |
| total | row_projective | 10,878 | 10,878 | held |
| total | row_refine | 155 | 155 | held |
| total | row_marginal | 358 | 358 | held |
| total | row_nonabelian | 187 | 187 | held |
| total | core_total | 14,767 | 14,767 | held |
| total | inference_total | 359,539 | 359,539 | held |
| total | inference_row | 359,539 | 359,539 | held |
| version | Lean (cited projects) | 4.35.0 | 4.35.0 | held |
| version | three Lean 4 projects at one version | 3 at v4.35.0 | 3 at ['v4.35.0'] | held |
| version | Mathlib | 56a0058 | 56a005855ea17e0b0958f73ec801ae140b0a1679 | held |
| version | Physlib | 8c87bdf | 8c87bdfb015de47e82da811567aaa7a2a05353f4 | held |
| version | certificate library does not depend on Physlib | no Physlib | mathlib, plausible, LeanSearchClient, importGraph, proofwidgets, aesop, Qq, batteries, Cli | held |
| version | sympy | 1.14.0 | 1.14.0 | held |
| version | python-flint | 0.9.0 | 0.9.0 | held |
| version | hypothesis | 6.173.2 | 6.173.2 | held |
| version | lean4export | 3.1.0 | 3.1.0 | held |
| version | Cadabra2 | 2.4.5 | 2.4.5.4-0ubuntu1 | held |
| version | nanoda | 0.4.19 | binary reports no version | not checkable: not checkable: nanoda_bin has no --version; G3 does not pin it (the paper notes it as unpinned) |
| version | rev. 8 commit exists | 62c0d633b364 | commit | held |
| gate | G0 supervises G3 | G0 tests the gates on planted faults | G3 listed | held |
| gate | lean4export version enforced | lean4export 3.1.0 (presented as pinned) | G3 checks only that the export format starts with 3. | not checkable: the paper lists it without the 'not pinned' note given to nanoda and Cadabra2 |

Lean tags in the paper: 103 (checked by G4 on the real targets).

## Gates on the real targets

```
skipped
```

## B: planted faults

| layer | fault | caught | why | s |
|---|---|---|---|---|
| code | code_marginal_dot | yes | check_marginal reported FAIL=126 | 0.76 |
| code | code_kan_admissible | yes | check_kan_bounds reported FAIL=2298 | 0.79 |
| code | code_verdicts_consistency | yes | check_verdicts reported FAIL=782 | 2.05 |
| code | code_hurwitz_cayley_dickson | yes | check_hurwitz reported FAIL=786 | 0.27 |
| code | code_mediation_nie | yes | check_mediation_example reported FAIL=130 | 0.81 |
| code | code_lp_dot | yes | check_lp reported FAIL=19 | 0.31 |
| code | code_games_strict_deviation | yes | check_games reported FAIL=5 | 0.31 |
| kernel | kernel_gluing_witness | yes | the kernel refused it: Tactic `decide` failed to reduce | 37.4 |
| kernel | kernel_rp2_inverse | yes | the kernel refused it: Tactic `decide` proved that the proposition | 10.8 |
| kernel | kernel_dihedral_holonomy | yes | the kernel refused it: Tactic `decide` proved that the proposition | 3.3 |
| kernel | kernel_refine_circle | yes | the kernel refused it: Tactic `decide` proved that the proposition | 3.4 |
| kernel | kernel_marginal_global | yes | the kernel refused it: Tactic `decide` failed to reduce | 3.0 |
| kernel | kernel_sedenion_zero_divisor | yes | the kernel refused it: Tactic `decide` failed to reduce | 3.8 |
| kernel | kernel_cp2_pairing | yes | the kernel refused it: Tactic `decide` proved that the proposition | 5.3 |
| kernel | kernel_lp_wrong_optimum | yes | the kernel refused it: Tactic `decide` failed to reduce | 3.5 |
| kernel | kernel_lp_checker_ignores_value | yes | the kernel refused it:  | 3.6 |
| kernel | kernel_game_not_nash | yes | the kernel refused it: Tactic `decide` proved that the proposition | 3.5 |
| kernel | kernel_game_checker_accepts_all | yes | the kernel refused it: Application type mismatch: The argument | 3.5 |
| kernel | kernel_hp2_chunk | yes | the kernel refused it: (kernel) application type mismatch | 134.6 |

## Re-check scripts (A side, run once)

| script | PASS | FAIL | exit | s |
|---|---|---|---|---|
| cadabra | 11 | 0 | 0 | 4.28 |
| check_algebra | 296 | 0 | 0 | 1.05 |
| check_certs | 21 | 0 | 0 | 0.4 |
| check_explainer_figs | 8 | 0 | 0 | 0.02 |
| check_games | 67 | 0 | 0 | 0.39 |
| check_generated | 2598 | 0 | 0 | 2.09 |
| check_gluing | 1121 | 0 | 0 | 0.66 |
| check_goodness | 47 | 0 | 0 | 0.72 |
| check_hp2_sparse | 4598 | 0 | 0 | 0.06 |
| check_hurwitz | 6206 | 0 | 0 | 0.29 |
| check_inference_figs | 8 | 0 | 0 | 0.03 |
| check_kan_bounds | 255831 | 0 | 0 | 1.05 |
| check_lp | 32 | 0 | 0 | 0.4 |
| check_marginal | 358 | 0 | 0 | 0.98 |
| check_mediation_example | 2016 | 0 | 0 | 1.03 |
| check_nonabelian | 64 | 0 | 0 | 0.46 |
| check_nonabelian_lie | 60 | 0 | 0 | 0.08 |
| check_nonabelian_sphere | 24 | 0 | 0 | 1.83 |
| check_posters | 238 | 0 | 0 | 2.77 |
| check_projplanes | 74 | 0 | 0 | 3.73 |
| check_refine | 108 | 0 | 0 | 1.02 |
| check_rp2_simplicial | 38 | 0 | 0 | 0.43 |
| check_sm_hypercharge | 28 | 0 | 0 | 0.46 |
| check_smith | 2030 | 0 | 0 | 0.52 |
| check_verdicts | 101692 | 0 | 0 | 2.89 |

## Findings (no verdict, for the author)

- nanoda: not checkable: nanoda_bin has no --version; G3 does not pin it (the paper notes it as unpinned)
- lean4export version enforced: the paper lists it without the 'not pinned' note given to nanoda and Cadabra2
- code_marginal_dot: check_marginal.py keeps its own copy of the data and does not read Marginal.lean, so a data fault cannot reach it
- code_lp_dot: check_lp.py re-derives optima from the corpus JSON and reads no Lean data, so a data fault cannot reach it
- code_games_strict_deviation: a deviation that ties is not profitable; demanding a strict loss refuses every true equilibrium

## Not tested, by design

Statement fidelity (whether a cited Lean statement means what the prose says) is the paper's own trusted row; background results (Leray, Hurwitz, Adams, classification of surfaces, Tsirelson) are cited, not certified. Timing and memory figures in the paper describe another machine and are not judged.

## Skipped

- gate run on the real targets (--skip-gates)
- gate faults under G0

## Checkout unchanged

Yes: every source file hashed the same before and after.
